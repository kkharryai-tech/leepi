"""NullRefPackStore — no-op IRefPackStore for workflows without reference packs.

Used as default for CrossReferencerAgent (A3) until reference pack
ingestion is wired (Phase 8). Returns empty results for all queries.
"""

from typing import Any


class NullRefPackStore:
    """No-op reference pack store that returns empty results.

    Implements IRefPackStore protocol. Used when reference packs
    haven't been ingested yet (cross-reference steps still run
    but produce no matches).
    """

    async def search(
        self,
        pack_name: str,
        query: str,
        org_id: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Return empty list — no reference packs available."""
        return []

    async def search_batch(
        self,
        pack_name: str,
        queries: list[str],
        org_id: str,
        top_k: int = 10,
    ) -> list[list[dict[str, Any]]]:
        """Return empty list per query — no reference packs available."""
        return [[] for _ in queries]
