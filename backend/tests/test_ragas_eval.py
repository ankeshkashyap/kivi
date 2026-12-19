"""Offline unit tests for Kivi's RAGAS evaluation runner helpers."""

from __future__ import annotations

import asyncio
import math
from pathlib import Path

from unittest.mock import patch

from config import settings
from eval.run_ragas import (
    DEFAULT_DATASET_PATH,
    DEFAULT_REFERENCES_PATH,
    LocalBgeRagasEmbedding,
    build_model_chain,
    compute_nan_safe_summary,
    format_markdown_report,
    load_json,
    load_references,
    save_json,
    score_samples_with_ragas_async,
)


def test_local_bge_ragas_embedding_adapter_offline() -> None:
    """Adapter delegates cleanly to local embed functions without external calls."""
    seen_texts: list[list[str]] = []
    seen_queries: list[str] = []

    def fake_embed_texts(texts: list[str], model_name: str | None = None) -> list[list[float]]:
        assert model_name == "BAAI/bge-small-en-v1.5"
        seen_texts.append(texts)
        return [[float(i + 1), 0.5] for i in range(len(texts))]

    def fake_embed_query(query: str, model_name: str | None = None) -> list[float]:
        assert model_name == "BAAI/bge-small-en-v1.5"
        seen_queries.append(query)
        return [0.25, 0.75]

    adapter = LocalBgeRagasEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        embed_texts_fn=fake_embed_texts,
        embed_query_fn=fake_embed_query,
    )

    assert adapter.embed_text("What is RRF?") == [0.25, 0.75]
    assert asyncio.run(adapter.aembed_text("How does DuckDB run?")) == [0.25, 0.75]
    assert seen_queries == ["What is RRF?", "How does DuckDB run?"]

    batch = adapter.embed_texts(["chunk A", "chunk B"])
    assert batch == [[1.0, 0.5], [2.0, 0.5]]
    assert seen_texts == [["chunk A", "chunk B"]]

    async_batch = asyncio.run(adapter.aembed_texts(["chunk C", ""]))
    assert async_batch[0] == [1.0, 0.5]
    assert len(async_batch[1]) == 384 and all(v == 0.0 for v in async_batch[1])


def test_samples_json_round_trip(tmp_path: Path) -> None:
    """Sample JSON serialization preserves all required evaluation fields."""
    sample_path = tmp_path / "ragas_samples.json"
    payload = {
        "metadata": {
            "dataset": "benchmark_dataset.json",
            "sample_count": 1,
            "generation_model": "gemini-3.5-flash-lite",
        },
        "samples": [
            {
                "query_id": "q01",
                "user_input": "PGVECTOR_HNSW_EF_SEARCH",
                "retrieved_contexts": ["Set PGVECTOR_HNSW_EF_SEARCH=64 in production."],
                "response": "Set PGVECTOR_HNSW_EF_SEARCH=64 [1].",
                "document_titles": ["hybrid-rag-architecture.pdf"],
                "citation_count": 1,
                "insufficient_evidence": False,
                "grounding_rate": 1.0,
            }
        ],
    }

    save_json(sample_path, payload)
    loaded = load_json(sample_path)
    assert loaded == payload


def test_compute_nan_safe_summary_and_markdown_table() -> None:
    """Aggregate calculation excludes NaN/None rows and flags them explicitly."""
    rows = [
        {
            "query_id": "q01",
            "faithfulness": 1.0,
            "answer_relevancy": 0.8,
            "context_precision_without_reference": 1.0,
            "context_recall": 1.0,
        },
        {
            "query_id": "q02",
            "faithfulness": 0.5,
            "answer_relevancy": math.nan,
            "context_precision_without_reference": None,
            "context_recall": 0.5,
        },
    ]

    summary = compute_nan_safe_summary(rows)
    assert summary["total_rows"] == 2
    assert summary["metrics"]["faithfulness"] == {
        "mean": 0.75,
        "scored_count": 2,
        "nan_count": 0,
        "nan_query_ids": [],
    }
    assert summary["metrics"]["answer_relevancy"] == {
        "mean": 0.8,
        "scored_count": 1,
        "nan_count": 1,
        "nan_query_ids": ["q02"],
    }
    assert summary["metrics"]["context_precision_without_reference"] == {
        "mean": 1.0,
        "scored_count": 1,
        "nan_count": 1,
        "nan_query_ids": ["q02"],
    }
    assert summary["metrics"]["context_recall"] == {
        "mean": 0.75,
        "scored_count": 2,
        "nan_count": 0,
        "nan_query_ids": [],
    }

    report = {
        "metadata": {
            "dataset": "benchmark_dataset.json",
            "references": "ragas_references.json",
            "sample_count": 2,
            "judge_model": "gemini-3.5-flash-lite",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "ragas_version": "0.4.4",
        },
        "summary": summary,
    }
    md = format_markdown_report(report)
    assert "| Faithfulness | 0.7500 | 2/2 |" in md
    assert "| Answer Relevancy | 0.8000 | 1/2 |" in md
    assert "| Context Precision | 1.0000 | 1/2 |" in md
    assert "| Context Recall | 0.7500 | 2/2 |" in md
    assert "BAAI/bge-small-en-v1.5" in md
    assert "ragas_references.json" in md


def test_ragas_references_cover_all_benchmark_queries() -> None:
    """Every query ID in benchmark_dataset.json has a non-empty ground-truth reference."""
    dataset = load_json(DEFAULT_DATASET_PATH)
    refs = load_references(DEFAULT_REFERENCES_PATH)
    query_ids = [str(q["id"]) for q in dataset["queries"]]
    assert len(query_ids) == 12
    for qid in query_ids:
        assert qid in refs, f"Missing reference for {qid}"
        assert refs[qid].strip(), f"Blank reference for {qid}"


def test_per_metric_resume_only_calls_judge_for_missing_metrics(tmp_path: Path) -> None:
    """--resume preserves existing non-NaN metrics and scores only missing ones."""
    report_path = tmp_path / "ragas_report.json"
    save_json(
        report_path,
        {
            "metadata": {"dataset": "benchmark_dataset.json"},
            "results": [
                {
                    "query_id": "q01",
                    "category": "lexical",
                    "user_input": "PGVECTOR_HNSW_EF_SEARCH",
                    "grounding_rate": 1.0,
                    "faithfulness": 1.0,
                    "answer_relevancy": 0.6306,
                    "context_precision_without_reference": 1.0,
                    "judge_models": {
                        "faithfulness": "gemini-3.5-flash-lite",
                        "answer_relevancy": "gemini-3.5-flash-lite",
                        "context_precision_without_reference": "gemini-3.5-flash-lite",
                    },
                    "errors": {},
                }
            ],
        },
    )

    samples_payload = {
        "metadata": {"dataset": "benchmark_dataset.json"},
        "samples": [
            {
                "query_id": "q01",
                "category": "lexical",
                "user_input": "PGVECTOR_HNSW_EF_SEARCH",
                "retrieved_contexts": ["Set PGVECTOR_HNSW_EF_SEARCH=64."],
                "response": "Set PGVECTOR_HNSW_EF_SEARCH=64 [1].",
                "reference": "Set PGVECTOR_HNSW_EF_SEARCH=64.",
                "grounding_rate": 1.0,
            }
        ],
    }

    called_metrics: list[str] = []

    async def fake_score_metric(metric_key: str, *_args: object, **_kwargs: object) -> tuple[float, str]:
        called_metrics.append(metric_key)
        return 1.0, "gemini-3.5-flash-lite"

    with (
        patch.object(settings, "gemini_api_key", "test-key"),
        patch("eval.run_ragas._score_metric_with_retry", side_effect=fake_score_metric),
    ):
        report = asyncio.run(
            score_samples_with_ragas_async(
                samples_payload,
                report_path,
                resume=True,
                judge_delay_seconds=0.0,
            )
        )

    assert called_metrics == ["context_recall"]
    row = report["results"][0]
    assert row["faithfulness"] == 1.0
    assert row["answer_relevancy"] == 0.6306
    assert row["context_precision_without_reference"] == 1.0
    assert row["context_recall"] == 1.0
    assert report["summary"]["metrics"]["context_recall"]["mean"] == 1.0


def test_build_model_chain_starts_with_primary_and_deduplicates() -> None:
    chain = build_model_chain("gemini-3.5-flash-lite")
    assert chain[0] == "gemini-3.5-flash-lite"
    assert len(chain) == len({m.lower() for m in chain})
