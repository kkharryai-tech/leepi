"""
Repository for evaluation database operations.
"""

from datetime import datetime
from typing import Optional, List, Tuple
from sqlalchemy import select, func, desc
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.observability.evaluation.models import EvaluationRun, EvaluationResult


class EvaluationRepository:
    """Database operations for evaluation runs and results."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create_run(
        self,
        organization_id: str,
        name: Optional[str] = None,
        sample_size: int = 10,
        config: Optional[dict] = None,
        git_commit: Optional[str] = None,
    ) -> EvaluationRun:
        """Create a new evaluation run."""
        run = EvaluationRun(
            organization_id=organization_id,
            name=name,
            status="pending",
            sample_size=sample_size,
            config=config,
            git_commit=git_commit,
        )
        self.session.add(run)
        await self.session.flush()
        return run

    async def get_run(
        self, run_id: str, organization_id: str
    ) -> Optional[EvaluationRun]:
        """Get an evaluation run by ID."""
        result = await self.session.execute(
            select(EvaluationRun)
            .options(selectinload(EvaluationRun.results))
            .where(
                EvaluationRun.id == run_id,
                EvaluationRun.organization_id == organization_id,
            )
        )
        return result.scalar_one_or_none()

    async def update_run(
        self,
        run: EvaluationRun,
        **kwargs,
    ) -> EvaluationRun:
        """Update an evaluation run."""
        for key, value in kwargs.items():
            if hasattr(run, key):
                setattr(run, key, value)
        await self.session.flush()
        return run

    async def list_runs(
        self,
        organization_id: str,
        page: int = 1,
        page_size: int = 20,
        status: Optional[str] = None,
    ) -> Tuple[List[EvaluationRun], int]:
        """List evaluation runs with pagination."""
        query = select(EvaluationRun).where(
            EvaluationRun.organization_id == organization_id
        )

        if status:
            query = query.where(EvaluationRun.status == status)

        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total = await self.session.scalar(count_query) or 0

        # Get paginated results
        query = query.order_by(desc(EvaluationRun.created_at))
        query = query.offset((page - 1) * page_size).limit(page_size)

        result = await self.session.execute(query)
        runs = list(result.scalars().all())

        return runs, total

    async def get_latest_run(
        self, organization_id: str
    ) -> Optional[EvaluationRun]:
        """Get the most recent completed evaluation run."""
        result = await self.session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.organization_id == organization_id,
                EvaluationRun.status == "completed",
            )
            .order_by(desc(EvaluationRun.completed_at))
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_previous_run(
        self, organization_id: str, before_id: str
    ) -> Optional[EvaluationRun]:
        """Get the previous completed run before a specific run."""
        # First get the created_at of the reference run
        ref_result = await self.session.execute(
            select(EvaluationRun.created_at).where(
                EvaluationRun.id == before_id,
                EvaluationRun.organization_id == organization_id,
            )
        )
        ref_created = ref_result.scalar_one_or_none()

        if not ref_created:
            return None

        result = await self.session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.organization_id == organization_id,
                EvaluationRun.status == "completed",
                EvaluationRun.created_at < ref_created,
            )
            .order_by(desc(EvaluationRun.created_at))
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def get_runs_in_range(
        self,
        organization_id: str,
        start_date: datetime,
        end_date: datetime,
    ) -> List[EvaluationRun]:
        """Get completed runs within a date range."""
        result = await self.session.execute(
            select(EvaluationRun)
            .where(
                EvaluationRun.organization_id == organization_id,
                EvaluationRun.status == "completed",
                EvaluationRun.completed_at >= start_date,
                EvaluationRun.completed_at <= end_date,
            )
            .order_by(EvaluationRun.completed_at)
        )
        return list(result.scalars().all())

    async def add_result(
        self,
        run_id: str,
        query: str,
        answer: str,
        contexts: Optional[list] = None,
        ground_truth: Optional[str] = None,
        faithfulness: Optional[float] = None,
        answer_relevancy: Optional[float] = None,
        context_precision: Optional[float] = None,
        context_recall: Optional[float] = None,
        metadata: Optional[dict] = None,
    ) -> EvaluationResult:
        """Add an evaluation result to a run."""
        result = EvaluationResult(
            run_id=run_id,
            query=query,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
            faithfulness=faithfulness,
            answer_relevancy=answer_relevancy,
            context_precision=context_precision,
            context_recall=context_recall,
            evaluation_metadata=metadata,
        )
        self.session.add(result)
        await self.session.flush()
        return result

    async def count_completed_runs(self, organization_id: str) -> int:
        """Count total completed evaluation runs."""
        result = await self.session.scalar(
            select(func.count())
            .select_from(EvaluationRun)
            .where(
                EvaluationRun.organization_id == organization_id,
                EvaluationRun.status == "completed",
            )
        )
        return result or 0
