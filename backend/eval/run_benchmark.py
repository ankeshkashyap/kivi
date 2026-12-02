"""Local zero-budget retrieval & citation faithfulness benchmark runner.

Run from D:\\kivi\\backend:
    D:\\kivi\\.venv\\Scripts\\python.exe -m eval.run_benchmark
    D:\\kivi\\.venv\\Scripts\\python.exe -m eval.run_benchmark --rerank
"""

from __future__ import annotations

import argparse
import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from config import settings
from eval.metrics import evaluate_citation_faithfulness, mrr, ndcg_at_k, recall_at_k
from ingestion.embeddings import embed_query, embed_texts
from retrieval.fusion import reciprocal_rank_fusion
from retrieval.reranker import rerank_candidates
from retrieval.search import _cosine_similarity
from schemas import SearchResult

_DATASET_PATH = Path(__file__).resolve().parent / "benchmark_dataset.json"
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _chunk_uuid(chunk_id: str) -> uuid.UUID:
    return uuid.uuid5(uuid.NAMESPACE_DNS, f"kivi-eval:{chunk_id}")


def _lexical_rank(
    query: str,
    corpus: list[dict[str, Any]],
    idf: dict[str, float],
    top_k: int,
) -> list[SearchResult]:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return []

    scored: list[tuple[dict[str, Any], float]] = []
    for idx, doc in enumerate(corpus):
        tokens = _tokenize(doc["content"])
        if not tokens:
            continue
        tf = Counter(tokens)
        score = sum(
            (1.0 + math.log(tf[t])) * idf.get(t, 1.0)
            for t in q_tokens
            if t in tf
        )
        if score > 0.0:
            scored.append((doc, score))

    scored.sort(key=lambda item: (-item[1], item[0]["chunk_id"]))
    return [
        SearchResult(
            chunk_id=_chunk_uuid(doc["chunk_id"]),
            document_id=_chunk_uuid(doc["document_title"]),
            chunk_index=idx,
            page_number=doc.get("page_number"),
            section_heading=None,
            content=doc["content"],
            score=round(score, 6),
        )
        for idx, (doc, score) in enumerate(scored[:top_k])
    ]


def _dense_rank(
    query: str,
    corpus: list[dict[str, Any]],
    corpus_vecs: list[list[float]],
    top_k: int,
) -> list[SearchResult]:
    q_vec = embed_query(query)
    scored = [
        (idx, doc, _cosine_similarity(vec, q_vec))
        for idx, (doc, vec) in enumerate(zip(corpus, corpus_vecs))
    ]
    scored.sort(key=lambda item: (-item[2], item[1]["chunk_id"]))
    return [
        SearchResult(
            chunk_id=_chunk_uuid(doc["chunk_id"]),
            document_id=_chunk_uuid(doc["document_title"]),
            chunk_index=idx,
            page_number=doc.get("page_number"),
            section_heading=None,
            content=doc["content"],
            score=round(score, 6),
        )
        for idx, doc, score in scored[:top_k]
    ]


def run_benchmark(top_k: int = 5, use_reranker: bool = False) -> None:
    """Execute Lexical-Only, Dense-Only, and Hybrid RRF (+ optional Rerank) benchmarks."""
    data = json.loads(_DATASET_PATH.read_text(encoding="utf-8"))
    corpus: list[dict[str, Any]] = data["corpus"]
    queries: list[dict[str, Any]] = data["queries"]

    id_by_uuid = {_chunk_uuid(doc["chunk_id"]): doc["chunk_id"] for doc in corpus}

    # Precompute corpus IDF and local CPU dense embeddings once
    n_docs = len(corpus)
    df: Counter[str] = Counter()
    for doc in corpus:
        df.update(set(_tokenize(doc["content"])))
    idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    corpus_vecs = embed_texts([doc["content"] for doc in corpus])

    modes = ["Lexical-Only", "Dense-Only", "Hybrid RRF"]
    if use_reranker:
        modes.append("Hybrid RRF + Rerank")

    totals: dict[str, dict[str, float]] = {
        mode: {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0} for mode in modes
    }

    cand_limit = max(top_k * 2, settings.reranker_candidate_limit)
    for item in queries:
        q = item["query"]
        rel = item["relevant_chunk_ids"]

        lex_results = _lexical_rank(q, corpus, idf, top_k=cand_limit)
        vec_results = _dense_rank(q, corpus, corpus_vecs, top_k=cand_limit)
        hybrid_results = reciprocal_rank_fusion(
            vector_results=vec_results,
            lexical_results=lex_results,
            k=settings.rrf_k,
            top_k=cand_limit,
        )

        ranked_by_mode: dict[str, list[str]] = {
            "Lexical-Only": [id_by_uuid[r.chunk_id] for r in lex_results[:top_k]],
            "Dense-Only": [id_by_uuid[r.chunk_id] for r in vec_results[:top_k]],
            "Hybrid RRF": [id_by_uuid[r.chunk_id] for r in hybrid_results[:top_k]],
        }

        if use_reranker:
            reranked = rerank_candidates(query=q, candidates=hybrid_results, top_k=top_k)
            ranked_by_mode["Hybrid RRF + Rerank"] = [
                id_by_uuid[r.candidate.chunk_id] for r in reranked
            ]

        for mode, retrieved_ids in ranked_by_mode.items():
            totals[mode]["recall"] += recall_at_k(retrieved_ids, rel, k=top_k)
            totals[mode]["mrr"] += mrr(retrieved_ids, rel)
            totals[mode]["ndcg"] += ndcg_at_k(retrieved_ids, rel, k=top_k)

    n_queries = len(queries)
    print(f"\nKivi Local Retrieval Benchmark ({n_docs} chunks, {n_queries} queries, k={top_k})")
    print("+----------------------+----------+--------+--------+")
    print(f"| {'Mode':<20} | {'Recall@' + str(top_k):<8} | {'MRR':<6} | {'nDCG@' + str(top_k):<6} |")
    print("+----------------------+----------+--------+--------+")
    for mode in modes:
        avg_r = totals[mode]["recall"] / n_queries
        avg_m = totals[mode]["mrr"] / n_queries
        avg_n = totals[mode]["ndcg"] / n_queries
        print(f"| {mode:<20} | {avg_r:>8.4f} | {avg_m:>6.4f} | {avg_n:>6.4f} |")
    print("+----------------------+----------+--------+--------+")

    print("\nCitation Faithfulness Checks:")
    for sample in data.get("citation_samples", []):
        report = evaluate_citation_faithfulness(
            sample["answer_text"],
            sample["citations"],
            sample["valid_chunk_ids"],
        )
        print(
            f"- {sample['name']}: grounding_rate={report['grounding_rate']:.2f} "
            f"({report['valid_markers']}/{report['total_markers']}), "
            f"orphans={report['orphan_indices']}, ungrounded={report['ungrounded_indices']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Kivi local retrieval benchmark.")
    parser.add_argument("--top-k", type=int, default=5, help="Cutoff K for Recall@K and nDCG@K.")
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Also evaluate local CPU cross-encoder reranking over Hybrid RRF.",
    )
    args = parser.parse_args()
    run_benchmark(top_k=args.top_k, use_reranker=args.rerank)


if __name__ == "__main__":
    main()
