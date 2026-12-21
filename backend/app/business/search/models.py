"""
SQLAlchemy models for the Search module.

Provides SearchHistory for tracking search operations and
SavedSearch for storing reusable search configurations.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.platform.database import BaseModel, SoftDeleteMixin, TenantAwareMixin


class SearchHistory(BaseModel, TenantAwareMixin):
    """
    Tracks search operations for analytics and history features.

    Records each search query, its parameters, results, performance metrics,
    and optional user feedback. Used for:
    - Search history display
    - Analytics and performance monitoring
    - Search quality improvement
    """

    __tablename__ = "search_history"

    # Query details
    query: Mapped[str] = mapped_column(Text, nullable=False)
    query_embedding_id: Mapped[Optional[str]] = mapped_column(
        String(255), nullable=True
    )

    # Search configuration
    search_type: Mapped[str] = mapped_column(
        String(50), nullable=False
    )  # semantic, bm25, hybrid
    document_ids: Mapped[Optional[List[str]]] = mapped_column(
        JSON, nullable=True
    )  # Scoped to specific docs
    collection_ids: Mapped[Optional[List[str]]] = mapped_column(
        JSON, nullable=True
    )  # Scoped to collections

    # Results
    result_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    top_document_ids: Mapped[List[str]] = mapped_column(
        JSON, nullable=False, default=list
    )

    # Performance metrics
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    search_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    rerank_latency_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # Filters applied
    filters_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )

    # User feedback (optional)
    clicked_result_index: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    result_helpful: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    feedback_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Search scores for debugging
    min_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Reranking info
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    reranker_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    __table_args__ = (
        Index("idx_search_history_org_created", "org_id", "created_at"),
        Index("idx_search_history_user_created", "created_by_id", "created_at"),
    )

    def record_feedback(
        self,
        clicked_index: Optional[int] = None,
        helpful: Optional[bool] = None,
    ) -> None:
        """Record user feedback for this search."""
        if clicked_index is not None:
            self.clicked_result_index = clicked_index
        if helpful is not None:
            self.result_helpful = helpful
        self.feedback_at = datetime.utcnow()


class SavedSearch(BaseModel, TenantAwareMixin, SoftDeleteMixin):
    """
    Saved search configurations for reuse.

    Allows users to save search queries with their settings for quick access.
    Supports template variables in queries for dynamic searches.
    """

    __tablename__ = "saved_searches"

    # Basic info
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Search configuration
    query_template: Mapped[str] = mapped_column(
        Text, nullable=False
    )  # Can have {variables}
    search_type: Mapped[str] = mapped_column(
        String(50), nullable=False, default="hybrid"
    )
    document_ids: Mapped[Optional[List[str]]] = mapped_column(
        JSON, nullable=True
    )  # Scope to specific docs
    collection_ids: Mapped[Optional[List[str]]] = mapped_column(
        JSON, nullable=True
    )  # Scope to collections
    filters_json: Mapped[Dict[str, Any]] = mapped_column(
        JSON, nullable=False, default=dict
    )

    # Search settings
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=10)
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    semantic_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.6)
    bm25_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.4)
    min_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    # Usage tracking
    use_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Sharing
    is_shared: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    shared_with_org: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    __table_args__ = (
        UniqueConstraint("org_id", "name", "created_by_id", name="uq_saved_search_name"),
        Index("idx_saved_search_org_name", "org_id", "name"),
        Index("idx_saved_search_user", "created_by_id"),
        Index("idx_saved_searches_org_created", "org_id", "created_at"),
    )

    def increment_usage(self) -> None:
        """Increment usage count and update last used time."""
        self.use_count += 1
        self.last_used_at = datetime.utcnow()

    def render_query(self, variables: dict) -> str:
        """
        Render the query template with provided variables.

        Args:
            variables: Dictionary of variable names to values

        Returns:
            Rendered query string

        Raises:
            KeyError: If a required variable is missing
        """
        try:
            return self.query_template.format(**variables)
        except KeyError as e:
            raise ValueError(f"Missing required variable: {e}")
