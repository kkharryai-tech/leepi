"""
Diff Service Adapter.

Provides a unified interface to the diff module from within the intelligence module.
"""

from typing import Optional, Literal
from pydantic import BaseModel, Field

from app.platform.logging import get_logger
from app.features.diff.service import DiffService, IDiffService
from app.features.diff.schemas import (
    DiffType,
    DiffOptions,
    DiffStatistics,
    DocumentDiffRequest,
    DocumentDiffResponse,
)

logger = get_logger(__name__)


class CompareDocumentsRequest(BaseModel):
    """Request for document comparison."""
    doc1_id: str
    doc2_id: str
    engine: Literal["text", "semantic", "structured"] = "text"
    context_lines: int = 3


class CompareDocumentsResponse(BaseModel):
    """Response from document comparison."""
    doc1_id: str
    doc2_id: str
    engine_used: str
    total_changes: int
    additions: int
    deletions: int
    modifications: int
    similarity_score: float
    diff_content: str
    changes: list[dict] = Field(default_factory=list)


class DiffAdapter:
    """
    Adapter for the existing diff service.
    
    Provides a simplified interface for document comparison
    within the intelligence module's unified API.
    """

    def __init__(self, diff_service: IDiffService):
        self._diff_service = diff_service

    async def compare_documents(
        self,
        request: CompareDocumentsRequest,
        org_id: str,
        user_id: str,
    ) -> CompareDocumentsResponse:
        """
        Compare two documents using the underlying diff service.
        
        Args:
            request: Comparison request
            org_id: Organization ID
            user_id: User ID
            
        Returns:
            CompareDocumentsResponse with diff results
        """
        # Map engine type to DiffType
        diff_type_map = {
            "text": DiffType.TEXT,
            "semantic": DiffType.SEMANTIC,
            "structured": DiffType.STRUCTURED,
        }
        diff_type = diff_type_map.get(request.engine, DiffType.TEXT)

        # Create options
        options = DiffOptions(
            context_lines=request.context_lines,
            ignore_whitespace=True,
            ignore_case=False,
        )

        # Call diff service
        result = await self._diff_service.diff_documents(
            org_id=org_id,
            user_id=user_id,
            doc1_id=request.doc1_id,
            doc2_id=request.doc2_id,
            diff_type=diff_type,
            options=options,
        )

        logger.info(
            "documents_compared",
            doc1_id=request.doc1_id,
            doc2_id=request.doc2_id,
            engine=request.engine,
            total_changes=result.statistics.get("total_changes", 0) if result.statistics else 0,
        )

        # Convert to unified response format
        stats = result.statistics or DiffStatistics()
        return CompareDocumentsResponse(
            doc1_id=request.doc1_id,
            doc2_id=request.doc2_id,
            engine_used=request.engine,
            total_changes=stats.total_changes if hasattr(stats, 'total_changes') else 0,
            additions=stats.additions if hasattr(stats, 'additions') else 0,
            deletions=stats.deletions if hasattr(stats, 'deletions') else 0,
            modifications=stats.modifications if hasattr(stats, 'modifications') else 0,
            similarity_score=result.similarity_score if result.similarity_score is not None else 0.0,
            diff_content=result.diff_output or "",
            changes=result.changes if hasattr(result, 'changes') and result.changes else [],
        )
