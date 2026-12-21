"""History and similarity matching service.

Provides 'similar past runs' and 'recent sources' for the UI,
using pgvector cosine distance on prompt embeddings.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from agent_service.db.models import AgentRun, UserSource

logger = logging.getLogger(__name__)

# Module-level embedding model — loaded once with gunicorn --preload (CoW)
_embedder = None


def _get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer

        from agent_service.config import config

        _embedder = SentenceTransformer(config.embedding_model)
        logger.info(f"embedding_model_loaded model={config.embedding_model}")
    return _embedder


def embed_text(text_input: str) -> list[float]:
    """Embed a text string using the sentence transformer model."""
    model = _get_embedder()
    embedding = model.encode(text_input, normalize_embeddings=True)
    return embedding.tolist()


class HistoryService:
    """Similarity matching and history queries."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_similar_runs(
        self,
        user_id: str,
        prompt: str,
        agent_slug: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Find past runs with similar prompts using pgvector cosine distance.

        Returns runs sorted by similarity (highest first), each with a
        similarity_score field (0.0 to 1.0).
        """
        if not prompt.strip():
            return []

        query_embedding = embed_text(prompt)

        # pgvector cosine distance: <=> returns distance (0 = identical)
        # similarity = 1 - distance
        query = text("""
            SELECT
                id, agent_slug, prompt, options, run_metadata,
                sections, created_at,
                1 - (prompt_embedding <=> :embedding::vector) AS similarity_score
            FROM agent_runs
            WHERE user_id = :user_id
              AND status = 'completed'
              AND prompt_embedding IS NOT NULL
              AND prompt != ''
        """)

        params: dict[str, Any] = {
            "user_id": user_id,
            "embedding": str(query_embedding),
        }

        if agent_slug:
            query = text("""
                SELECT
                    id, agent_slug, prompt, options, run_metadata,
                    sections, created_at,
                    1 - (prompt_embedding <=> :embedding::vector) AS similarity_score
                FROM agent_runs
                WHERE user_id = :user_id
                  AND agent_slug = :agent_slug
                  AND status = 'completed'
                  AND prompt_embedding IS NOT NULL
                  AND prompt != ''
                ORDER BY prompt_embedding <=> :embedding::vector
                LIMIT :limit
            """)
            params["agent_slug"] = agent_slug
        else:
            query = text("""
                SELECT
                    id, agent_slug, prompt, options, run_metadata,
                    sections, created_at,
                    1 - (prompt_embedding <=> :embedding::vector) AS similarity_score
                FROM agent_runs
                WHERE user_id = :user_id
                  AND status = 'completed'
                  AND prompt_embedding IS NOT NULL
                  AND prompt != ''
                ORDER BY prompt_embedding <=> :embedding::vector
                LIMIT :limit
            """)

        params["limit"] = limit

        result = await self._session.execute(query, params)
        rows = result.mappings().all()

        return [
            {
                "run_id": str(row["id"]),
                "agent_slug": row["agent_slug"],
                "prompt": row["prompt"],
                "options": row["options"] or {},
                "sections_count": len(row["sections"]) if row["sections"] else 0,
                "created_at": row["created_at"].isoformat(),
                "similarity_score": round(float(row["similarity_score"]), 4),
            }
            for row in rows
            if row["similarity_score"] > 0.3  # Filter out low-similarity noise
        ]

    async def get_recent_sources(
        self, user_id: str, limit: int = 10
    ) -> list[UserSource]:
        """Get most recently used sources for quick-pick suggestions."""
        result = await self._session.execute(
            select(UserSource)
            .where(UserSource.user_id == user_id)
            .order_by(UserSource.last_used_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())
