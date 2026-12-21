"""Smart K: Adaptive reranker cutoff based on score distribution.

Replaces static top_k with score-distribution-aware cutoff.
Two methods work together:
  1. Z-score gap detection: finds where score drops sharply
  2. Score floor: drops chunks below absolute threshold
Takes the minimum of both (whichever says "stop" first).
"""


def compute_smart_k(
    scores: list[float],
    min_k: int = 3,
    max_k: int = 25,
    z_threshold: float = 1.5,
    score_floor: float = 0.3,
) -> int:
    """Adaptive cutoff from cross-encoder sigmoid score distribution.

    Args:
        scores: Reranker scores sorted descending (sigmoid, 0-1).
        min_k: Always keep at least this many chunks.
        max_k: Never keep more than this many.
        z_threshold: How large a gap (in std devs) triggers a cut.
        score_floor: Absolute minimum score to keep a chunk.

    Returns:
        Number of chunks to keep.
    """
    if not scores:
        return 0

    if len(scores) <= min_k:
        return len(scores)

    scores = scores[:max_k]

    # --- Method 1: Z-score gap detection ---
    gaps = [scores[i] - scores[i + 1] for i in range(len(scores) - 1)]
    z_cutoff = len(scores)  # default: no elbow found
    if gaps:
        mean_gap = sum(gaps) / len(gaps)
        std_gap = (sum((g - mean_gap) ** 2 for g in gaps) / len(gaps)) ** 0.5
        if std_gap > 1e-6:
            for i, gap in enumerate(gaps):
                z = (gap - mean_gap) / std_gap
                if z > z_threshold and (i + 1) >= min_k:
                    z_cutoff = i + 1
                    break

    # --- Method 2: Score floor ---
    floor_cutoff = len(scores)
    for i, s in enumerate(scores):
        if s < score_floor and i >= min_k:
            floor_cutoff = i
            break

    # Take whichever says "stop" first, but never below min_k
    return max(min_k, min(z_cutoff, floor_cutoff))
