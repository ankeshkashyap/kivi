"""Pure-Python retrieval quality and citation faithfulness metrics."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

_MARKER_RE = re.compile(r"\[(\d+)\]")


def _dedup_ordered(items: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = str(item)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def recall_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Compute Recall@K safely handling duplicates, empty sets, and k <= 0."""
    rel_set = {str(x) for x in relevant_ids}
    if k <= 0 or not rel_set or not retrieved_ids:
        return 0.0
    top_k = _dedup_ordered(retrieved_ids)[:k]
    hits = sum(1 for cid in top_k if cid in rel_set)
    return hits / len(rel_set)


def mrr(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
) -> float:
    """Compute Mean Reciprocal Rank (1 / first_relevant_rank) for a single query."""
    rel_set = {str(x) for x in relevant_ids}
    if not rel_set or not retrieved_ids:
        return 0.0
    for rank, cid in enumerate(_dedup_ordered(retrieved_ids), start=1):
        if cid in rel_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str],
    relevant_ids: Iterable[str],
    k: int,
) -> float:
    """Compute binary-relevance nDCG@K safely handling duplicates and empty inputs."""
    rel_set = {str(x) for x in relevant_ids}
    if k <= 0 or not rel_set or not retrieved_ids:
        return 0.0

    top_k = _dedup_ordered(retrieved_ids)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, cid in enumerate(top_k, start=1)
        if cid in rel_set
    )
    ideal_hits = min(len(rel_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0.0 else 0.0


def _field(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def evaluate_citation_faithfulness(
    answer_text: str,
    citations: Sequence[Any],
    valid_chunk_ids: Iterable[str],
) -> dict[str, Any]:
    """Verify every inline [N] marker resolves to a citation backed by retrieved chunks."""
    valid_set = {str(x) for x in valid_chunk_ids}
    by_index: dict[int, Any] = {}
    for cit in citations:
        idx = _field(cit, "evidence_index")
        if isinstance(idx, int) and not isinstance(idx, bool) and idx not in by_index:
            by_index[idx] = cit

    seen_markers: list[int] = []
    seen_set: set[int] = set()
    for raw_num in _MARKER_RE.findall(answer_text or ""):
        num = int(raw_num)
        if num not in seen_set:
            seen_set.add(num)
            seen_markers.append(num)

    orphan_indices: list[int] = []
    ungrounded_indices: list[int] = []
    valid_count = 0

    for num in seen_markers:
        cit = by_index.get(num)
        if cit is None:
            orphan_indices.append(num)
            continue
        chunk_id = _field(cit, "chunk_id")
        if chunk_id is None or str(chunk_id) not in valid_set:
            ungrounded_indices.append(num)
            continue
        valid_count += 1

    total = len(seen_markers)
    return {
        "total_markers": total,
        "valid_markers": valid_count,
        "grounding_rate": (valid_count / total) if total > 0 else 1.0,
        "orphan_indices": orphan_indices,
        "ungrounded_indices": ungrounded_indices,
    }
