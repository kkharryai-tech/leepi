"""
SQLAlchemy models for RAGAS evaluation tracking.

Models:
- EvaluationRun: Individual evaluation run with metadata
- EvaluationResult: Per-query RAGAS metric scores
"""

from datetime import datetime
from typing import Optional
from sqlalchemy import (
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func

from app.platform.database.base_model import BaseModel


class EvaluationRun(BaseModel):
    """
    Represents a single RAGAS evaluation run.

    Attributes:
        organization_id: Organization that owns this run
        name: Optional name/description for the run
        status: pending, running, completed, failed
        sample_size: Number of queries evaluated
        config: JSON configuration used for evaluation
        git_commit: Git commit hash when evaluation was run (7-40 chars)
        started_at: When the evaluation started
        completed_at: When the evaluation finished
        avg_faithfulness: Average faithfulness score
        avg_answer_relevancy: Average answer relevancy score
        avg_context_precision: Average context precision score
        avg_context_recall: Average context recall score
        error_message: Error details if failed
    """

    __tablename__ = "evaluation_runs"

    organization_id: Mapped[str] = mapped_column(String(36), nullable=False)
    name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending"
    )
    sample_size: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    config: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    git_commit: Mapped[Optional[str]] = mapped_column(
        String(40), nullable=True,
        comment="Git commit hash when evaluation was run"
    )

    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    # Aggregate RAGAS metrics
    avg_faithfulness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_answer_relevancy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_context_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_context_recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Relationships
    results: Mapped[list["EvaluationResult"]] = relationship(
        "EvaluationResult", back_populates="run", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("idx_eval_runs_org_created", "organization_id", "created_at"),
    )


class EvaluationResult(BaseModel):
    """
    Individual query evaluation result with RAGAS scores.

    Attributes:
        run_id: Foreign key to parent EvaluationRun
        query: The question that was evaluated
        answer: The generated answer
        contexts: Retrieved context chunks (JSON array)
        ground_truth: Optional ground truth answer
        faithfulness: Faithfulness score (0-1)
        answer_relevancy: Answer relevancy score (0-1)
        context_precision: Context precision score (0-1)
        context_recall: Context recall score (0-1)
        evaluation_metadata: Additional metadata from RAGAS
    """

    __tablename__ = "evaluation_results"

    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("evaluation_runs.id", ondelete="CASCADE"), nullable=False
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    contexts: Mapped[Optional[list]] = mapped_column(JSON, nullable=True)
    ground_truth: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # RAGAS metrics (0-1 scale)
    faithfulness: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    context_precision: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    context_recall: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    evaluation_metadata: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Relationships
    run: Mapped["EvaluationRun"] = relationship("EvaluationRun", back_populates="results")

    __table_args__ = (
        Index("idx_eval_results_run", "run_id"),
    )
