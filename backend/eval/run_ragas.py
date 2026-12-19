"""Standalone zero-budget, public-safe RAGAS evaluation runner for Kivi.

Evaluates Kivi's real local Hybrid RRF + cross-encoder retrieval and structured
Gemini citation generation over the 18-chunk, 12-query public corpus in
``backend/eval/benchmark_dataset.json`` using:
- Local ``BAAI/bge-small-en-v1.5`` embeddings (0 external embedding API calls).
- Gemini Free Tier judge LLM (``temperature=0``) with exponential backoff and
  automatic model fallback on ``429``/``503``.

Run from D:\\kivi\\backend:
    D:\\kivi\\.venv\\Scripts\\python.exe -m eval.run_ragas
    D:\\kivi\\.venv\\Scripts\\python.exe -m eval.run_ragas --reuse-samples
    D:\\kivi\\.venv\\Scripts\\python.exe -m eval.run_ragas --reuse-samples --resume
"""

from __future__ import annotations

import os

# Disable anonymous RAGAS telemetry BEFORE importing ragas.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

import argparse
import asyncio
import json
import math
import random
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import warnings

import instructor
from openai import AsyncOpenAI

with warnings.catch_warnings():
    warnings.filterwarnings(
        "ignore",
        message=r".*langchain-community.*",
        category=DeprecationWarning,
    )
    import ragas
    from ragas.embeddings.base import BaseRagasEmbedding
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerRelevancy,
        ContextPrecisionWithoutReference,
        ContextRecall,
        Faithfulness,
    )

from config import settings
from eval.metrics import evaluate_citation_faithfulness
from eval.run_benchmark import _chunk_uuid, _dense_rank, _lexical_rank, _tokenize
from generation.citations import (
    CITATION_RESPONSE_SCHEMA,
    CITATION_SYSTEM_INSTRUCTION,
    parse_and_verify_citations,
)
from generation.context import build_rag_context
from generation.llm_client import LLMError, LLMRateLimitError, LLMUnavailableError, generate_text
from ingestion.embeddings import embed_query, embed_texts
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank_candidates

_EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = _EVAL_DIR / "benchmark_dataset.json"
DEFAULT_REFERENCES_PATH = _EVAL_DIR / "ragas_references.json"
DEFAULT_SAMPLES_PATH = _EVAL_DIR / "ragas_samples.json"
DEFAULT_REPORT_PATH = _EVAL_DIR / "ragas_report.json"

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
METRIC_KEYS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision_without_reference",
    "context_recall",
)

_TRANSIENT_HINT_RE = re.compile(
    r"(429|503|500|502|504|rate.?limit|quota|resource.?exhausted|overloaded|unavailable|timeout|timed out|connection)",
    re.IGNORECASE,
)


class LocalBgeRagasEmbedding(BaseRagasEmbedding):
    """RAGAS embedding adapter wrapping Kivi's local BAAI/bge-small-en-v1.5 CPU model."""

    def __init__(
        self,
        model_name: str | None = None,
        *,
        embed_texts_fn: Callable[..., list[list[float]]] | None = None,
        embed_query_fn: Callable[..., list[float]] | None = None,
    ) -> None:
        super().__init__()
        self.model_name = (model_name or settings.embedding_model_name).strip()
        self._embed_texts_fn = embed_texts_fn or embed_texts
        self._embed_query_fn = embed_query_fn or embed_query

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        _ = kwargs
        cleaned = (text or "").strip()
        if not cleaned:
            return [0.0] * settings.embedding_dim
        return self._embed_query_fn(cleaned, model_name=self.model_name)

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text, **kwargs)

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        _ = kwargs
        if not texts:
            return []
        cleaned = [t.strip() if isinstance(t, str) else "" for t in texts]
        non_empty_indices = [i for i, t in enumerate(cleaned) if t]
        if not non_empty_indices:
            return [[0.0] * settings.embedding_dim for _ in cleaned]
        vectors = self._embed_texts_fn(
            [cleaned[i] for i in non_empty_indices],
            model_name=self.model_name,
        )
        out: list[list[float]] = [[0.0] * settings.embedding_dim for _ in cleaned]
        for idx, vec in zip(non_empty_indices, vectors):
            out[idx] = vec
        return out

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_texts, texts, **kwargs)


def build_model_chain(primary_model: str | None = None) -> list[str]:
    """Build ordered, deduplicated Gemini model chain starting with the primary model."""
    primary = (primary_model or settings.gemini_generation_model).strip()
    if not primary:
        raise ValueError("Primary Gemini model must not be empty.")
    fallbacks = settings.get_gemini_fallback_models(primary)
    return [primary, *fallbacks]


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def compute_nan_safe_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute NaN-safe mean scores and completeness counts across scored rows."""
    summary: dict[str, Any] = {
        "total_rows": len(rows),
        "metrics": {},
    }
    for key in METRIC_KEYS:
        valid_values: list[float] = []
        nan_query_ids: list[str] = []
        for row in rows:
            val = row.get(key)
            if _is_finite_number(val):
                valid_values.append(float(val))
            else:
                nan_query_ids.append(str(row.get("query_id", "unknown")))
        mean_val = (sum(valid_values) / len(valid_values)) if valid_values else None
        summary["metrics"][key] = {
            "mean": round(mean_val, 4) if mean_val is not None else None,
            "scored_count": len(valid_values),
            "nan_count": len(nan_query_ids),
            "nan_query_ids": nan_query_ids,
        }
    return summary


def format_markdown_report(report: dict[str, Any]) -> str:
    """Format a concise Markdown summary table from a RAGAS report dictionary."""
    meta = report.get("metadata", {})
    metrics = report.get("summary", {}).get("metrics", {})

    def _fmt(metric_key: str) -> str:
        entry = metrics.get(metric_key, {})
        val = entry.get("mean")
        if val is None or not _is_finite_number(val):
            return "N/A"
        return f"{float(val):.4f}"

    def _fmt_count(metric_key: str) -> str:
        entry = metrics.get(metric_key, {})
        scored = entry.get("scored_count", 0)
        nans = entry.get("nan_count", 0)
        return f"{scored}/{scored + nans}" if nans else f"{scored}/{scored}"

    lines = [
        "### RAGAS Evaluation Summary",
        "",
        f"- **Dataset:** `{meta.get('dataset', 'benchmark_dataset.json')}` "
        f"({meta.get('sample_count', 0)} queries)",
        f"- **References:** `{meta.get('references', 'ragas_references.json')}` (for Context Recall)",
        f"- **Judge LLM:** `{meta.get('judge_model', 'unknown')}` (temperature=0)",
        f"- **Embeddings:** `{meta.get('embedding_model', 'BAAI/bge-small-en-v1.5')}` (local CPU, 0 API calls)",
        f"- **RAGAS Version:** `{meta.get('ragas_version', ragas.__version__)}`",
        "",
        "| Metric | Score | Valid Rows |",
        "|---|---:|---:|",
        f"| Faithfulness | {_fmt('faithfulness')} | {_fmt_count('faithfulness')} |",
        f"| Answer Relevancy | {_fmt('answer_relevancy')} | {_fmt_count('answer_relevancy')} |",
        f"| Context Precision | {_fmt('context_precision_without_reference')} | {_fmt_count('context_precision_without_reference')} |",
        f"| Context Recall | {_fmt('context_recall')} | {_fmt_count('context_recall')} |",
    ]
    return "\n".join(lines)


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_references(references_path: Path = DEFAULT_REFERENCES_PATH) -> dict[str, str]:
    """Load query_id -> ground-truth reference mapping."""
    if not references_path.exists():
        raise FileNotFoundError(f"References file not found: {references_path}")
    raw = load_json(references_path)
    return {str(k): str(v).strip() for k, v in raw.items()}


def attach_references(
    samples_payload: dict[str, Any],
    references: dict[str, str],
) -> bool:
    """Attach reference answers to each sample; return True if any sample changed."""
    changed = False
    for sample in samples_payload.get("samples", []):
        qid = str(sample.get("query_id", ""))
        ref = references.get(qid, "")
        if not ref:
            raise ValueError(f"Missing ground-truth reference for query_id={qid!r}")
        if sample.get("reference") != ref:
            sample["reference"] = ref
            changed = True
    return changed


def _build_idf(corpus: Sequence[dict[str, Any]]) -> dict[str, float]:
    n_docs = len(corpus)
    df: Counter[str] = Counter()
    for doc in corpus:
        df.update(set(_tokenize(doc["content"])))
    return {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in df.items()
    }


def _collect_single_sample(
    item: dict[str, Any],
    corpus: list[dict[str, Any]],
    idf: dict[str, float],
    corpus_vecs: list[list[float]],
    doc_titles: dict[Any, str],
    id_by_uuid: dict[Any, str],
    *,
    top_k: int,
    cand_limit: int,
) -> dict[str, Any]:
    query = item["query"]
    lex_results = _lexical_rank(query, corpus, idf, top_k=cand_limit)
    vec_results = _dense_rank(query, corpus, corpus_vecs, top_k=cand_limit)
    hybrid_results = reciprocal_rank_fusion(
        vector_results=vec_results,
        lexical_results=lex_results,
        k=settings.rrf_k,
        top_k=cand_limit,
    )
    reranked = rerank_candidates(query=query, candidates=hybrid_results, top_k=top_k)
    retrieved = [r.candidate for r in reranked]
    retrieved_ids = [id_by_uuid[c.chunk_id] for c in retrieved]

    context_str = build_rag_context(retrieved, doc_titles)
    prompt = f"Retrieved evidence:\n{context_str}\n\nUser question: {query}"

    raw_output = generate_text(
        prompt,
        system_instruction=CITATION_SYSTEM_INSTRUCTION,
        model=settings.gemini_generation_model,
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=CITATION_RESPONSE_SCHEMA,
    )
    structured = parse_and_verify_citations(
        raw_text=raw_output,
        retrieved_chunks=retrieved,
        document_titles=doc_titles,
    )
    faith = evaluate_citation_faithfulness(
        structured.answer,
        [
            {"evidence_index": c.evidence_index, "chunk_id": id_by_uuid[c.chunk_id]}
            for c in structured.citations
        ],
        retrieved_ids,
    )

    return {
        "query_id": item["id"],
        "category": item.get("category", "unknown"),
        "user_input": query,
        "retrieved_contexts": [c.content for c in retrieved],
        "retrieved_chunk_ids": retrieved_ids,
        "relevant_chunk_ids": item.get("relevant_chunk_ids", []),
        "reference": item.get("reference", ""),
        "response": structured.answer,
        "document_titles": [doc_titles[c.document_id] for c in retrieved],
        "citation_count": len(structured.citations),
        "insufficient_evidence": structured.insufficient_evidence,
        "grounding_rate": round(float(faith["grounding_rate"]), 4),
    }


def collect_samples(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    samples_path: Path = DEFAULT_SAMPLES_PATH,
    *,
    references_path: Path = DEFAULT_REFERENCES_PATH,
    top_k: int = 5,
    delay_seconds: float = 4.0,
) -> dict[str, Any]:
    """Stage 1: Run Kivi's local Hybrid RRF + Reranker and Gemini citation generation."""
    if not settings.gemini_api_key.strip():
        raise RuntimeError("GEMINI_API_KEY is not configured in environment/.env.")

    data = load_json(dataset_path)
    references = load_references(references_path)
    corpus: list[dict[str, Any]] = data["corpus"]
    queries: list[dict[str, Any]] = [
        {**q, "reference": references[str(q["id"])]} for q in data["queries"]
    ]

    id_by_uuid = {_chunk_uuid(doc["chunk_id"]): doc["chunk_id"] for doc in corpus}
    doc_titles = {
        _chunk_uuid(doc["document_title"]): doc["document_title"] for doc in corpus
    }
    idf = _build_idf(corpus)
    corpus_vecs = embed_texts([doc["content"] for doc in corpus])
    cand_limit = max(top_k * 2, settings.reranker_candidate_limit)

    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(queries):
        print(f"[Stage 1 {idx + 1}/{len(queries)}] Collecting {item['id']}: {item['query']}")
        try:
            sample = _collect_single_sample(
                item,
                corpus,
                idf,
                corpus_vecs,
                doc_titles,
                id_by_uuid,
                top_k=top_k,
                cand_limit=cand_limit,
            )
        except (LLMRateLimitError, LLMUnavailableError, LLMError) as exc:
            raise RuntimeError(
                f"Stage 1 failed on query {item['id']}: {type(exc).__name__}: {exc}"
            ) from exc

        samples.append(sample)
        print(
            f"  -> citations={sample['citation_count']}, "
            f"grounding_rate={sample['grounding_rate']:.2f}, "
            f"insufficient={sample['insufficient_evidence']}"
        )

        payload = {
            "metadata": {
                "dataset": dataset_path.name,
                "corpus_size": len(corpus),
                "sample_count": len(samples),
                "top_k": top_k,
                "generation_model": settings.gemini_generation_model,
                "embedding_model": settings.embedding_model_name,
                "reranker_model": settings.reranker_model_name,
                "collected_at": datetime.now(timezone.utc).isoformat(),
            },
            "samples": samples,
        }
        save_json(samples_path, payload)

        if idx < len(queries) - 1 and delay_seconds > 0:
            time.sleep(delay_seconds)

    return load_json(samples_path)


def _is_transient_judge_error(exc: Exception) -> bool:
    name = type(exc).__name__.lower()
    if any(tok in name for tok in ("ratelimit", "timeout", "connection", "apiconnection", "internalserver")):
        return True
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int) and (status_code == 429 or status_code >= 500):
        return True
    return bool(_TRANSIENT_HINT_RE.search(str(exc)))


def _make_judge_metrics(
    model_name: str,
    api_key: str,
    embeddings: LocalBgeRagasEmbedding,
) -> tuple[
    Faithfulness,
    AnswerRelevancy,
    ContextPrecisionWithoutReference,
    ContextRecall,
    AsyncOpenAI,
]:
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        timeout=settings.gemini_timeout_seconds,
        max_retries=0,  # We handle retries + model fallback explicitly.
    )
    llm = llm_factory(
        model=model_name,
        provider="openai",
        client=client,
        adapter="instructor",
        mode=instructor.Mode.JSON,
        temperature=0.0,
    )
    return (
        Faithfulness(llm=llm),
        AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=3),
        ContextPrecisionWithoutReference(llm=llm),
        ContextRecall(llm=llm),
        client,
    )


async def _score_metric_with_retry(
    metric_key: str,
    sample: dict[str, Any],
    model_chain: list[str],
    api_key: str,
    embeddings: LocalBgeRagasEmbedding,
    *,
    max_retries_per_model: int,
    stats: dict[str, Any],
) -> tuple[float, str]:
    last_exc: Exception | None = None
    for model_idx, model_name in enumerate(model_chain):
        faith_m, rel_m, cp_m, cr_m, client = _make_judge_metrics(
            model_name, api_key, embeddings
        )
        try:
            for attempt in range(max_retries_per_model + 1):
                try:
                    if metric_key == "faithfulness":
                        res = await faith_m.ascore(
                            user_input=sample["user_input"],
                            response=sample["response"],
                            retrieved_contexts=sample["retrieved_contexts"],
                        )
                    elif metric_key == "answer_relevancy":
                        res = await rel_m.ascore(
                            user_input=sample["user_input"],
                            response=sample["response"],
                        )
                    elif metric_key == "context_recall":
                        res = await cr_m.ascore(
                            user_input=sample["user_input"],
                            retrieved_contexts=sample["retrieved_contexts"],
                            reference=sample["reference"],
                        )
                    else:
                        res = await cp_m.ascore(
                            user_input=sample["user_input"],
                            response=sample["response"],
                            retrieved_contexts=sample["retrieved_contexts"],
                        )

                    val = float(res.value)
                    if not math.isfinite(val):
                        raise ValueError(f"Metric {metric_key} returned non-finite value: {val}")
                    if model_idx > 0:
                        stats["fallbacks_triggered"] += 1
                    stats["models_used"].add(model_name)
                    return round(val, 4), model_name
                except Exception as exc:
                    last_exc = exc
                    if not _is_transient_judge_error(exc):
                        # Non-transient parsing/schema error: allow 1 retry or fallback.
                        if attempt < 1:
                            stats["retries"] += 1
                            await asyncio.sleep(2.0)
                            continue
                        break

                    stats["retries"] += 1
                    is_last_attempt = attempt >= max_retries_per_model
                    is_last_model = model_idx >= len(model_chain) - 1
                    if is_last_attempt and is_last_model:
                        break
                    base_delay = min(30.0, 2.5 * (2**attempt))
                    delay = base_delay + random.uniform(0.0, 0.3 * base_delay)
                    print(
                        f"    [retry] {sample['query_id']}.{metric_key} model={model_name} "
                        f"attempt={attempt + 1}/{max_retries_per_model + 1} "
                        f"({type(exc).__name__}); sleeping {delay:.1f}s"
                    )
                    await asyncio.sleep(delay)
        finally:
            await client.close()

    assert last_exc is not None
    raise last_exc


def _row_is_complete(row: dict[str, Any]) -> bool:
    return all(_is_finite_number(row.get(k)) for k in METRIC_KEYS)


async def score_samples_with_ragas_async(
    samples_payload: dict[str, Any],
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    resume: bool = False,
    judge_delay_seconds: float = 5.0,
    max_retries_per_model: int = 2,
    primary_judge_model: str | None = None,
) -> dict[str, Any]:
    """Stage 2: Sequentially score saved samples with RAGAS reference-free metrics."""
    api_key = settings.gemini_api_key.strip()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured in environment/.env.")

    samples: list[dict[str, Any]] = samples_payload["samples"]
    model_chain = build_model_chain(primary_judge_model)
    embeddings = LocalBgeRagasEmbedding(model_name=settings.embedding_model_name)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and report_path.exists():
        prev = load_json(report_path)
        for row in prev.get("results", []):
            qid = str(row.get("query_id", ""))
            if qid:
                existing_by_id[qid] = row

    stats: dict[str, Any] = {
        "retries": 0,
        "fallbacks_triggered": 0,
        "models_used": set(),
    }

    results: list[dict[str, Any]] = []
    for idx, sample in enumerate(samples):
        qid = str(sample["query_id"])
        prev_row = existing_by_id.get(qid)
        if prev_row and _row_is_complete(prev_row):
            print(f"[Stage 2 {idx + 1}/{len(samples)}] Skipping already-scored {qid} (--resume)")
            for m_name in prev_row.get("judge_models", {}).values():
                if isinstance(m_name, str) and m_name:
                    stats["models_used"].add(m_name)
            results.append(prev_row)
            continue

        row: dict[str, Any] = {
            "query_id": qid,
            "category": sample.get("category", "unknown"),
            "user_input": sample["user_input"],
            "grounding_rate": sample.get("grounding_rate"),
            "judge_models": dict(prev_row.get("judge_models", {})) if prev_row else {},
            "errors": {},
        }
        missing_metrics: list[str] = []
        for metric_key in METRIC_KEYS:
            if prev_row and _is_finite_number(prev_row.get(metric_key)):
                row[metric_key] = float(prev_row[metric_key])
                used = row["judge_models"].get(metric_key)
                if isinstance(used, str) and used:
                    stats["models_used"].add(used)
            else:
                missing_metrics.append(metric_key)

        print(
            f"[Stage 2 {idx + 1}/{len(samples)}] Scoring {qid}: "
            f"missing={missing_metrics}"
        )

        for metric_key in missing_metrics:
            try:
                score_val, used_model = await _score_metric_with_retry(
                    metric_key,
                    sample,
                    model_chain,
                    api_key,
                    embeddings,
                    max_retries_per_model=max_retries_per_model,
                    stats=stats,
                )
                row[metric_key] = score_val
                row["judge_models"][metric_key] = used_model
            except Exception as exc:
                row[metric_key] = None
                row["errors"][metric_key] = f"{type(exc).__name__}: {exc}"
                print(f"    [error] {qid}.{metric_key}: {type(exc).__name__}: {exc}")

        print(
            f"  -> faithfulness={row.get('faithfulness')}, "
            f"answer_relevancy={row.get('answer_relevancy')}, "
            f"context_precision={row.get('context_precision_without_reference')}, "
            f"context_recall={row.get('context_recall')}"
        )
        results.append(row)

        report_payload = {
            "metadata": {
                "dataset": samples_payload.get("metadata", {}).get(
                    "dataset", DEFAULT_DATASET_PATH.name
                ),
                "references": DEFAULT_REFERENCES_PATH.name,
                "ragas_version": ragas.__version__,
                "judge_model": model_chain[0],
                "fallback_models": model_chain[1:],
                "models_used": sorted(stats["models_used"]),
                "embedding_model": settings.embedding_model_name,
                "generation_model": samples_payload.get("metadata", {}).get(
                    "generation_model", settings.gemini_generation_model
                ),
                "sample_count": len(results),
                "retries": stats["retries"],
                "fallbacks_triggered": stats["fallbacks_triggered"],
                "evaluated_at": datetime.now(timezone.utc).isoformat(),
            },
            "summary": compute_nan_safe_summary(results),
            "results": results,
        }
        save_json(report_path, report_payload)

        if idx < len(samples) - 1 and judge_delay_seconds > 0:
            await asyncio.sleep(judge_delay_seconds)

    return load_json(report_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Kivi's zero-budget RAGAS evaluation over benchmark_dataset.json."
    )
    parser.add_argument(
        "--reuse-samples",
        action="store_true",
        help="Skip Stage 1 and score existing backend/eval/ragas_samples.json.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip already-scored rows in backend/eval/ragas_report.json.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Retrieved contexts per query.")
    parser.add_argument(
        "--sample-delay",
        type=float,
        default=4.0,
        help="Seconds to pause between Stage 1 Gemini generation calls.",
    )
    parser.add_argument(
        "--judge-delay",
        type=float,
        default=5.0,
        help="Seconds to pause between Stage 2 RAGAS scored rows.",
    )
    parser.add_argument(
        "--judge-model",
        type=str,
        default=None,
        help="Override primary Gemini judge model (defaults to settings.gemini_generation_model).",
    )
    args = parser.parse_args()

    if args.reuse_samples:
        if not DEFAULT_SAMPLES_PATH.exists():
            raise FileNotFoundError(
                f"Cannot reuse samples: {DEFAULT_SAMPLES_PATH} does not exist."
            )
        samples_payload = load_json(DEFAULT_SAMPLES_PATH)
        references = load_references(DEFAULT_REFERENCES_PATH)
        if attach_references(samples_payload, references):
            save_json(DEFAULT_SAMPLES_PATH, samples_payload)
            print(
                f"Attached ground-truth references to {DEFAULT_SAMPLES_PATH}"
            )
        print(f"Reusing {len(samples_payload['samples'])} samples from {DEFAULT_SAMPLES_PATH}")
    else:
        samples_payload = collect_samples(
            DEFAULT_DATASET_PATH,
            DEFAULT_SAMPLES_PATH,
            top_k=args.top_k,
            delay_seconds=args.sample_delay,
        )

    report = asyncio.run(
        score_samples_with_ragas_async(
            samples_payload,
            DEFAULT_REPORT_PATH,
            resume=args.resume,
            judge_delay_seconds=args.judge_delay,
            primary_judge_model=args.judge_model,
        )
    )
    print()
    print(format_markdown_report(report))


if __name__ == "__main__":
    main()
