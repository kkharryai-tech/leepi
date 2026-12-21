"""
Pydantic schemas for RAGAS evaluation API.

Request and response schemas for:
- Running evaluations
- Fetching metrics and trends
- Viewing evaluation history
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


# =============================================================================
# Enums
# =============================================================================


class EvaluationStatus(str, Enum):
    """Status of an evaluation run."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# =============================================================================
# Core Metric Schemas
# =============================================================================


class RagasMetrics(BaseModel):
    """RAGAS evaluation metrics (0-1 scale)."""
    faithfulness: Optional[float] = Field(None, ge=0, le=1, description="How factually accurate the answer is based on context")
    answer_relevancy: Optional[float] = Field(None, ge=0, le=1, description="How relevant the answer is to the question")
    context_precision: Optional[float] = Field(None, ge=0, le=1, description="Proportion of relevant context retrieved")
    context_recall: Optional[float] = Field(None, ge=0, le=1, description="Coverage of ground truth by retrieved context")


class MetricTrendPoint(BaseModel):
    """Single data point for metric time series."""
    timestamp: datetime
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    sample_size: int = 0


# =============================================================================
# Request Schemas
# =============================================================================


class EvaluationRunCreate(BaseModel):
    """Request to start a new evaluation run."""
    name: Optional[str] = Field(None, max_length=255, description="Optional name for this run")
    sample_size: int = Field(10, ge=1, le=100, description="Number of queries to evaluate")
    use_recent_queries: bool = Field(True, description="Use recent real queries vs synthetic")
    config: Optional[Dict[str, Any]] = Field(None, description="Additional RAGAS configuration")
    git_commit: Optional[str] = Field(None, max_length=40, description="Git commit hash (auto-detected if not provided)")


class MetricsTrendQuery(BaseModel):
    """Query parameters for metrics trend."""
    days: int = Field(30, ge=1, le=365, description="Number of days to look back")
    granularity: str = Field("daily", description="Aggregation granularity: daily, weekly")


class BenchmarkRunCreate(BaseModel):
    """Request to start a benchmark evaluation run using public datasets."""
    name: Optional[str] = Field(None, max_length=255, description="Optional name for this run")
    dataset_sources: Optional[List[str]] = Field(
        None,
        description="Dataset sources: squad_v2, ms_marco, natural_questions, hotpot_qa. Default: [squad_v2]"
    )
    samples_per_source: int = Field(
        50,
        ge=10,
        le=500,
        description="Number of samples to load from each dataset"
    )


# =============================================================================
# Response Schemas
# =============================================================================


class EvaluationResultResponse(BaseModel):
    """Single query evaluation result."""
    id: str
    query: str
    answer: str
    contexts: Optional[List[str]] = None
    ground_truth: Optional[str] = None
    faithfulness: Optional[float] = None
    answer_relevancy: Optional[float] = None
    context_precision: Optional[float] = None
    context_recall: Optional[float] = None
    created_at: datetime

    class Config:
        from_attributes = True


class EvaluationRunResponse(BaseModel):
    """Evaluation run with summary metrics."""
    id: str
    name: Optional[str]
    status: EvaluationStatus
    sample_size: int
    git_commit: Optional[str] = None
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    avg_faithfulness: Optional[float]
    avg_answer_relevancy: Optional[float]
    avg_context_precision: Optional[float]
    avg_context_recall: Optional[float]
    error_message: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class EvaluationRunDetailResponse(EvaluationRunResponse):
    """Evaluation run with individual results."""
    results: List[EvaluationResultResponse] = []


class LatestMetricsResponse(BaseModel):
    """Current metric values with comparison to previous."""
    current: RagasMetrics
    previous: Optional[RagasMetrics] = None
    last_evaluation_at: Optional[datetime] = None
    total_evaluations: int = 0


class MetricsTrendResponse(BaseModel):
    """Time series data for metrics chart."""
    data: List[MetricTrendPoint]
    period_days: int


class EvaluationRunListResponse(BaseModel):
    """Paginated list of evaluation runs."""
    items: List[EvaluationRunResponse]
    total: int
    page: int
    page_size: int
    has_next: bool
    has_prev: bool
