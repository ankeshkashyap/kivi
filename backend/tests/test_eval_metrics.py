"""Offline unit tests for retrieval evaluation metrics, citation faithfulness, and dataset schema."""

from __future__ import annotations

import json
import math
from pathlib import Path

from eval.metrics import evaluate_citation_faithfulness, mrr, ndcg_at_k, recall_at_k

_DATASET_PATH = Path(__file__).resolve().parent.parent / "eval" / "benchmark_dataset.json"


def test_recall_at_k_edge_cases():
    """Handles perfect recall, partial recall, duplicates, empty inputs, and k <= 0."""
    assert recall_at_k(["c1", "c2", "c3"], ["c1", "c3"], k=3) == 1.0
    assert recall_at_k(["c1", "c2", "c3"], ["c1", "c4"], k=2) == 0.5
    # Duplicate IDs in retrieved list do not inflate recall or push out later items
    assert recall_at_k(["c1", "c1", "c2"], ["c1", "c2"], k=2) == 1.0
    assert recall_at_k([], ["c1"], k=5) == 0.0
    assert recall_at_k(["c1"], [], k=5) == 0.0
    assert recall_at_k(["c1"], ["c1"], k=0) == 0.0


def test_mrr_edge_cases():
    """Returns 1/rank for first relevant hit, deduplicates, and returns 0.0 on miss/empty."""
    assert mrr(["c1", "c2"], ["c1"]) == 1.0
    assert mrr(["x", "x", "c2", "c3"], ["c2", "c3"]) == 0.5
    assert mrr(["x", "y"], ["c1"]) == 0.0
    assert mrr([], ["c1"]) == 0.0
    assert mrr(["c1"], []) == 0.0


def test_ndcg_at_k_edge_cases():
    """Computes binary nDCG@K for perfect, degraded, duplicate, and empty rankings."""
    assert ndcg_at_k(["c1", "c2"], ["c1", "c2"], k=2) == 1.0
    # Hit at rank 2 only: DCG = 1/log2(3), IDCG = 1/log2(2) = 1.0
    expected = (1.0 / math.log2(3)) / 1.0
    assert math.isclose(ndcg_at_k(["x", "c1"], ["c1"], k=2), expected, rel_tol=1e-9)
    # Duplicates deduplicated cleanly
    assert ndcg_at_k(["c1", "c1", "c2"], ["c1", "c2"], k=2) == 1.0
    assert ndcg_at_k([], ["c1"], k=5) == 0.0
    assert ndcg_at_k(["c1"], ["c1"], k=0) == 0.0


def test_evaluate_citation_faithfulness():
    """Detects valid citations, orphan [N] markers, and ungrounded chunk IDs."""
    ok = evaluate_citation_faithfulness(
        "Hybrid search uses RRF [1] and reranking [2].",
        [
            {"evidence_index": 1, "chunk_id": "c1"},
            {"evidence_index": 2, "chunk_id": "c2"},
        ],
        valid_chunk_ids={"c1", "c2", "c3"},
    )
    assert ok == {
        "total_markers": 2,
        "valid_markers": 2,
        "grounding_rate": 1.0,
        "orphan_indices": [],
        "ungrounded_indices": [],
    }

    bad = evaluate_citation_faithfulness(
        "Claim one [1], orphan [9], ungrounded [2], duplicate [1].",
        [
            {"evidence_index": 1, "chunk_id": "c1"},
            {"evidence_index": 2, "chunk_id": "hallucinated-chunk"},
        ],
        valid_chunk_ids={"c1"},
    )
    assert bad["total_markers"] == 3
    assert bad["valid_markers"] == 1
    assert bad["orphan_indices"] == [9]
    assert bad["ungrounded_indices"] == [2]
    assert math.isclose(bad["grounding_rate"], 1 / 3)

    no_markers = evaluate_citation_faithfulness("Plain answer.", [], valid_chunk_ids={"c1"})
    assert no_markers["grounding_rate"] == 1.0
    assert no_markers["total_markers"] == 0


def test_benchmark_dataset_schema_integrity():
    """Validates benchmark_dataset.json has unique chunks, valid ground-truth IDs, and all categories."""
    data = json.loads(_DATASET_PATH.read_text(encoding="utf-8"))
    corpus = data["corpus"]
    queries = data["queries"]

    assert len(corpus) >= 15
    assert len(queries) >= 10

    chunk_ids = [item["chunk_id"] for item in corpus]
    assert len(chunk_ids) == len(set(chunk_ids))
    valid_ids = set(chunk_ids)

    for doc in corpus:
        assert doc["content"].strip()
        assert doc["document_title"].strip()

    categories = set()
    for q in queries:
        categories.add(q["category"])
        assert q["query"].strip()
        assert q["relevant_chunk_ids"]
        for rel_id in q["relevant_chunk_ids"]:
            assert rel_id in valid_ids

    assert categories == {"lexical", "semantic", "hybrid"}
