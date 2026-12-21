"""Co-occurrence edge builder with PMI weighting.

Implements Microsoft GraphRAG NLP mode: for each chunk, generates all
pairwise combinations of entities that co-appear, counts co-occurrences
across chunks, computes PMI to filter noise, and returns edge dicts
ready for dual-store insertion.

Reference: https://github.com/microsoft/graphrag/blob/main/packages/graphrag/
    graphrag/index/operations/build_noun_graph/build_noun_graph.py
"""

import math
from collections import defaultdict
from itertools import combinations

from app.features.knowledge_graph.service import _ENTITY_KEY_PREFIX
from app.platform.logging import get_logger

logger = get_logger(__name__)


def compute_pmi_scores(
    pair_counts: dict[tuple[str, str], int],
    entity_freq: dict[str, int],
    total_chunks: int,
) -> dict[tuple[str, str], float]:
    """Compute PMI for entity pairs given current frequencies.

    Shared by index-time (edge_builder) and query-time (graph_retriever).
    Pure function — no DB access, no side effects.

    Args:
        pair_counts: {(entity_a_id, entity_b_id): raw_count}
        entity_freq: {entity_id: mention_count}
        total_chunks: Total chunks in org (denominator for p(x)).

    Returns:
        {(entity_a_id, entity_b_id): pmi_score}
    """
    if total_chunks == 0:
        return {}

    scores = {}
    for (a, b), count in pair_counts.items():
        p_xy = count / total_chunks
        p_x = entity_freq.get(a, 1) / total_chunks
        p_y = entity_freq.get(b, 1) / total_chunks
        denom = p_x * p_y
        if denom > 0 and p_xy > 0:
            scores[(a, b)] = math.log2(p_xy / denom)

    return scores


def build_cooccurrence_edges(
    enrichment_metadata: list[dict],
    name_to_id: dict[tuple[str, str], str],
    min_count: int = 1,
    filter_negative_pmi: bool = True,
    org_total_chunks: int | None = None,
    pmi_floor: float = 0.0,
    org_entity_freq: dict[str, int] | None = None,
) -> list[dict]:
    """Build co-occurrence edges from chunk entity pairs with PMI weighting.

    For each chunk, collects all entity IDs present, generates all pairwise
    combinations, counts co-occurrences across chunks, computes PMI to
    distinguish meaningful relationships from random noise.

    Args:
        enrichment_metadata: List of chunk metadata dicts with entity name lists.
        name_to_id: Mapping from (entity_name, entity_type) to entity ID.
        min_count: Minimum raw co-occurrence count to create an edge.
        filter_negative_pmi: If True, exclude edges with negative PMI.
        org_total_chunks: Total chunks across org for PMI denominator.
        pmi_floor: Minimum PMI score for an edge to be created.
        org_entity_freq: Org-wide entity chunk frequencies. When provided,
            used instead of per-doc entity_freq for consistent PMI scope.

    Returns:
        List of edge dicts with source_entity_id, target_entity_id, weight,
        pmi_weight, relationship_type, evidence_chunk_ids.
    """
    if not enrichment_metadata or not name_to_id:
        return []

    # Step 1: For each chunk, collect entity IDs and generate pairs
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)
    pair_evidence: dict[tuple[str, str], list[str]] = defaultdict(list)
    entity_freq: dict[str, int] = defaultdict(int)

    for chunk_meta in enrichment_metadata:
        chunk_id = chunk_meta.get("chunk_id")

        # Collect all entity IDs in this chunk
        chunk_entity_ids: set[str] = set()
        for key, value in chunk_meta.items():
            if not key.startswith(_ENTITY_KEY_PREFIX):
                continue
            if not isinstance(value, list):
                continue
            entity_type = key.removeprefix(_ENTITY_KEY_PREFIX).upper()
            for name in value:
                if not name:
                    continue
                eid = name_to_id.get((name, entity_type))
                if eid:
                    chunk_entity_ids.add(eid)

        # Track entity frequencies (how many chunks each entity appears in)
        for eid in chunk_entity_ids:
            entity_freq[eid] += 1

        # Generate all pairwise combinations
        for a, b in combinations(sorted(chunk_entity_ids), 2):
            pair = (min(a, b), max(a, b))
            pair_counts[pair] += 1
            if chunk_id:
                pair_evidence[pair].append(chunk_id)

    if not pair_counts:
        return []

    # Step 2: Compute PMI (org-level denominator when provided)
    total_chunks = org_total_chunks or len(enrichment_metadata)
    # Use org-wide entity frequencies for PMI if provided (correct scope)
    pmi_entity_freq = org_entity_freq if org_entity_freq else entity_freq
    pmi_scores = compute_pmi_scores(pair_counts, pmi_entity_freq, total_chunks)

    # Step 3: Build edge dicts with filtering
    edges: list[dict] = []
    for pair, count in pair_counts.items():
        if count < min_count:
            continue

        pmi = pmi_scores.get(pair, 0.0)
        if filter_negative_pmi and pmi < 0:
            continue
        if pmi < pmi_floor:
            continue

        edges.append(
            {
                "source_entity_id": pair[0],
                "target_entity_id": pair[1],
                "relationship_type": "CO_OCCURS",
                "weight": count,
                "pmi_weight": pmi,
                "evidence_chunk_ids": pair_evidence.get(pair, []),
            }
        )

    logger.info(
        f"cooccurrence_edges_built total_pairs={len(pair_counts)} "
        f"after_filter={len(edges)}"
    )
    return edges
