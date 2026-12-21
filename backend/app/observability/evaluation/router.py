"""
API router for RAGAS evaluation endpoints.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, BackgroundTasks

from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.business.documents.dependencies import (
    get_current_user,
    CurrentUser,
)
from app.observability.evaluation.service import EvaluationService
from app.observability.evaluation.schemas import (
    EvaluationRunCreate,
    BenchmarkRunCreate,
    EvaluationRunResponse,
    EvaluationRunDetailResponse,
    LatestMetricsResponse,
    MetricsTrendResponse,
    EvaluationRunListResponse,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def get_evaluation_service(
    session: AsyncSession = Depends(get_db),
    current_user: CurrentUser = Depends(get_current_user),
) -> EvaluationService:
    """Dependency to get evaluation service."""
    return EvaluationService(session, current_user.org_id, current_user.user_id)


# =============================================================================
# Metrics Endpoints
# =============================================================================


@router.get("/metrics/latest", response_model=LatestMetricsResponse)
async def get_latest_metrics(
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    Get the latest RAGAS metrics.

    Returns current metric values and comparison to previous evaluation.
    """
    return await service.get_latest_metrics()


@router.get("/metrics/trend", response_model=MetricsTrendResponse)
async def get_metrics_trend(
    days: int = Query(30, ge=1, le=365, description="Number of days to look back"),
    granularity: str = Query("daily", description="Aggregation granularity"),
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    Get historical metrics for charting.

    Returns time-series data for all RAGAS metrics.
    """
    return await service.get_metrics_trend(days, granularity)


# =============================================================================
# Evaluation Run Endpoints
# =============================================================================


@router.get("/runs", response_model=EvaluationRunListResponse)
async def list_evaluation_runs(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    status: Optional[str] = Query(None, description="Filter by status"),
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    List evaluation runs.

    Returns paginated list of evaluation runs with summary metrics.
    """
    return await service.list_evaluation_runs(page, page_size, status)


@router.post("/runs", response_model=EvaluationRunResponse, status_code=201)
async def create_evaluation_run(
    request: EvaluationRunCreate,
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    Start a new evaluation run.

    Triggers RAGAS evaluation on sample queries. The evaluation
    runs asynchronously and results can be polled.
    """
    return await service.create_evaluation_run(
        name=request.name,
        sample_size=request.sample_size,
        config=request.config,
    )


@router.get("/runs/{run_id}", response_model=EvaluationRunDetailResponse)
async def get_evaluation_run(
    run_id: str,
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    Get a specific evaluation run.

    Returns the run details including all individual results.
    """
    run = await service.get_evaluation_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Evaluation run not found")
    return run


@router.post("/runs/benchmark", response_model=EvaluationRunResponse, status_code=201)
async def create_benchmark_run(
    request: BenchmarkRunCreate,
    service: EvaluationService = Depends(get_evaluation_service),
):
    """
    Start a benchmark evaluation run using public datasets.

    Downloads ground truth data from public datasets (SQuAD, MS MARCO,
    Natural Questions, HotpotQA), runs them through the RAG system,
    and computes RAGAS metrics with ground truth comparison.

    This is ideal for measuring baseline performance and tracking
    improvements over time with standardized datasets.
    """
    return await service.create_benchmark_run(
        dataset_sources=request.dataset_sources,
        samples_per_source=request.samples_per_source,
        name=request.name,
    )
