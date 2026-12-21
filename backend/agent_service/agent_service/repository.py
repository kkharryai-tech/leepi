"""Data access layer for agent runs and user sources."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from agent_service.db.models import AgentRun, RunSource, UserSource
from agent_service.schemas import Source


class AgentRepository:
    """CRUD operations for agent runs and user sources."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    # ─── Runs ───

    async def create_run(
        self,
        user_id: str,
        org_id: str,
        agent_slug: str,
        prompt: str,
        options: dict[str, Any],
        sources: list[Source],
    ) -> AgentRun:
        """Create a new agent run and link sources."""
        run = AgentRun(
            user_id=user_id,
            org_id=org_id,
            agent_slug=agent_slug,
            prompt=prompt,
            options=options,
            status="running",
        )
        self._session.add(run)
        await self._session.flush()

        # Upsert sources and link to run
        for position, source in enumerate(sources):
            user_source = await self._upsert_source(
                user_id=user_id,
                org_id=org_id,
                source=source,
            )
            run_source = RunSource(
                run_id=run.id,
                source_id=user_source.id,
                position=position,
            )
            self._session.add(run_source)

        await self._session.flush()
        return run

    async def complete_run(
        self,
        run_id: uuid.UUID,
        sections: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> None:
        """Mark a run as completed with results."""
        await self._session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id)
            .values(
                status="completed",
                sections=sections,
                run_metadata=metadata,
                completed_at=datetime.now(timezone.utc),
            )
        )

    async def fail_run(self, run_id: uuid.UUID, error: str) -> None:
        """Mark a run as failed."""
        await self._session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id)
            .values(
                status="failed",
                error=error,
                completed_at=datetime.now(timezone.utc),
            )
        )

    async def get_run(self, run_id: uuid.UUID) -> AgentRun | None:
        result = await self._session.execute(
            select(AgentRun).where(AgentRun.id == run_id)
        )
        return result.scalar_one_or_none()

    async def get_user_runs(
        self,
        user_id: str,
        agent_slug: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[AgentRun], int]:
        """Get paginated runs for a user, optionally filtered by agent."""
        query = select(AgentRun).where(
            AgentRun.user_id == user_id,
            AgentRun.status == "completed",
        )
        if agent_slug:
            query = query.where(AgentRun.agent_slug == agent_slug)

        # Count total
        from sqlalchemy import func

        count_query = select(func.count()).select_from(query.subquery())
        total = (await self._session.execute(count_query)).scalar_one()

        # Fetch page
        query = query.order_by(AgentRun.created_at.desc()).offset(offset).limit(limit)
        result = await self._session.execute(query)
        runs = list(result.scalars().all())

        return runs, total

    async def update_embedding(
        self, run_id: uuid.UUID, embedding: list[float]
    ) -> None:
        """Store the prompt embedding for similarity search."""
        await self._session.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id)
            .values(prompt_embedding=embedding)
        )

    # ─── Sources ───

    async def _upsert_source(
        self, user_id: str, org_id: str, source: Source
    ) -> UserSource:
        """Insert or update a user source (increment use_count on conflict).

        For FILE sources, the value is the full resolved text (up to 100K chars).
        We store a SHA-256 hash instead to avoid exceeding PostgreSQL's 8KB B-tree
        index row limit on the (user_id, type, value) unique constraint.
        """
        # FILE source values are resolved text — too large for the unique index
        store_value = source.value
        if source.type.value == "file" and len(source.value) > 500:
            store_value = f"file:sha256:{hashlib.sha256(source.value.encode()).hexdigest()}"

        now = datetime.now(timezone.utc)
        stmt = (
            pg_insert(UserSource)
            .values(
                id=uuid.uuid4(),
                user_id=user_id,
                org_id=org_id,
                type=source.type.value,
                value=store_value,
                label=source.label,
                last_used_at=now,
                use_count=1,
                created_at=now,
            )
            .on_conflict_do_update(
                constraint="uq_user_source",
                set_={
                    "last_used_at": now,
                    "use_count": UserSource.use_count + 1,
                    "label": source.label or UserSource.label,
                },
            )
            .returning(UserSource)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one()

    async def get_recent_sources(
        self, user_id: str, limit: int = 10
    ) -> list[UserSource]:
        """Get most recently used sources for a user."""
        result = await self._session.execute(
            select(UserSource)
            .where(UserSource.user_id == user_id)
            .order_by(UserSource.last_used_at.desc())
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_sources_for_run(
        self, run_id: uuid.UUID
    ) -> list[UserSource]:
        """Get all sources linked to a specific run."""
        result = await self._session.execute(
            select(UserSource)
            .join(RunSource, RunSource.source_id == UserSource.id)
            .where(RunSource.run_id == run_id)
            .order_by(RunSource.position)
        )
        return list(result.scalars().all())
