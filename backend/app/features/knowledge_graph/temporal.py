"""Temporal KG utilities — freshness scoring for entities and edges.

Implements exponential decay weighting based on observation recency and
frequency. Used by link prediction (Phase 5) and stale entity detection.
"""

import math
from datetime import datetime, timezone


def compute_freshness_score(
    last_seen: datetime,
    observation_count: int,
    decay_lambda: float = 0.01,
) -> float:
    """Compute freshness score with exponential time decay.

    Score = observation_count × exp(-λ × days_since_last_seen)

    With default λ=0.01, half-life ≈ 70 days:
    - Entity seen yesterday with 10 observations → ~10.0
    - Entity seen 70 days ago with 10 observations → ~5.0
    - Entity seen 140 days ago with 10 observations → ~2.5

    Args:
        last_seen: When the entity/edge was last observed.
        observation_count: Number of times observed.
        decay_lambda: Decay rate (default 0.01, half-life ~70 days).

    Returns:
        Freshness score (always >= 0).
    """
    if observation_count <= 0:
        return 0.0

    now = datetime.now(timezone.utc)
    if last_seen.tzinfo is None:
        last_seen = last_seen.replace(tzinfo=timezone.utc)

    days_since = max((now - last_seen).total_seconds() / 86400.0, 0.0)
    return observation_count * math.exp(-decay_lambda * days_since)
