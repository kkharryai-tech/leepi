"""
Diff service implementation.

The Diff service orchestrates:
- Text diff operations (line/character level)
- Semantic diff operations (embedding-based)
- Structured diff operations (JSON/XML)
- Document and version comparisons
"""

from datetime import datetime
from typing import Optional, List, Dict, Any, Protocol, runtime_checkable

from app.platform.logging import get_logger
from app.platform.events import event_bus as default_event_bus, EventBus

from app.features.diff.models import DiffResult, DiffSession
from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffRequest,
    TextDiffResponse,
    SemanticDiffRequest,
    SemanticDiffResponse,
    StructuredDiffRequest,
    StructuredDiffResponse,
    DocumentDiffRequest,
    DocumentDiffResponse,
    VersionDiffRequest,
    VersionDiffResponse,
    DiffStatistics,
    DiffHistoryItem,
    DiffHistoryResponse,
    DiffChange,
    SemanticChange,
    StructuredChange,
)
from app.features.diff.repository import (
    DiffResultRepository,
    DiffSessionRepository,
    IDiffResultRepository,
)
from app.features.diff.engines import (
    TextDiffEngine,
    SemanticDiffEngine,
    StructuredDiffEngine,
)
from app.features.diff.events import (
    DiffCreated,
    DocumentsCompared,
    VersionsCompared,
    DiffHistoryCleared,
)
from app.features.diff.exceptions import (
    DiffError,
    DiffNotFoundError,
    DocumentNotFoundError,
    VersionNotFoundError,
    BinaryContentError,
)

logger = get_logger(__name__)


def get_event_bus() -> EventBus:
    """Get the default event bus instance."""
    return default_event_bus


@runtime_checkable
class IDiffService(Protocol):
    """Protocol for diff service implementations."""

    async def diff_text(
        self,
        request: TextDiffRequest,
        org_id: str,
        user_id: str,
    ) -> TextDiffResponse:
        """Perform text diff operation."""
        ...

    async def diff_semantic(
        self,
        request: SemanticDiffRequest,
        org_id: str,
        user_id: str,
    ) -> SemanticDiffResponse:
        """Perform semantic diff operation."""
        ...

    async def diff_documents(
        self,
        request: DocumentDiffRequest,
        org_id: str,
        user_id: str,
    ) -> DocumentDiffResponse:
        """Compare two documents."""
        ...

    async def get_history(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        diff_type: Optional[str] = None,
    ) -> DiffHistoryResponse:
        """Get user's diff history."""
        ...

    async def get_diff(
        self,
        diff_id: str,
        org_id: str,
    ) -> DiffResult:
        """Get a specific diff result."""
        ...


class DiffService(IDiffService):
    """
    Main diff service implementation.

    Orchestrates diff operations using various engines:
    - TextDiffEngine for line/character diffs
    - SemanticDiffEngine for embedding-based diffs
    - StructuredDiffEngine for JSON/XML diffs
    """

    def __init__(
        self,
        diff_repo: IDiffResultRepository,
        session_repo: Optional[DiffSessionRepository] = None,
        document_service: Optional[Any] = None,
        event_bus: Optional[EventBus] = None,
        text_engine: Optional[TextDiffEngine] = None,
        semantic_engine: Optional[SemanticDiffEngine] = None,
        structured_engine: Optional[StructuredDiffEngine] = None,
    ):
        """
        Initialize the diff service.

        Args:
            diff_repo: Repository for diff results
            session_repo: Repository for diff sessions
            document_service: Service for document operations
            event_bus: Event bus for domain events
            text_engine: Engine for text diffs
            semantic_engine: Engine for semantic diffs
            structured_engine: Engine for structured diffs
        """
        self._diff_repo = diff_repo
        self._session_repo = session_repo
        self._document_service = document_service
        self._event_bus = event_bus or get_event_bus()

        # Initialize engines
        self._text_engine = text_engine or TextDiffEngine()
        self._semantic_engine = semantic_engine or SemanticDiffEngine()
        self._structured_engine = structured_engine or StructuredDiffEngine()

    async def diff_text(
        self,
        request: TextDiffRequest,
        org_id: str,
        user_id: str,
    ) -> TextDiffResponse:
        """
        Perform text diff operation.

        Args:
            request: Text diff request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Text diff response
        """
        logger.info(
            "diff_text_started",
            org_id=org_id,
            user_id=user_id,
            original_len=len(request.original),
            modified_len=len(request.modified),
        )

        options = request.options or DiffOptions()

        try:
            # Perform diff
            diff_result = self._text_engine.diff(
                request.original,
                request.modified,
                options,
            )

            # Save result
            saved = await self._diff_repo.create(
                org_id=org_id,
                user_id=user_id,
                diff_type="text",
                source_type="raw",
                original_text=request.original,
                modified_text=request.modified,
                diff_format=options.output_format.value,
                diff_output=diff_result["diff_output"],
                additions=diff_result["additions"],
                deletions=diff_result["deletions"],
                modifications=diff_result["modifications"],
                similarity_score=diff_result["similarity_score"],
                options=options.model_dump(),
            )

            # Emit event
            await self._event_bus.publish_async(
                DiffCreated(
                    org_id=org_id,
                    user_id=user_id,
                    diff_id=saved.id,
                    diff_type="text",
                    source_type="raw",
                    additions=diff_result["additions"],
                    deletions=diff_result["deletions"],
                    modifications=diff_result["modifications"],
                    similarity_score=diff_result["similarity_score"],
                )
            )

            # Build response
            changes = [
                DiffChange(**c) for c in diff_result.get("changes", [])
            ]

            statistics = DiffStatistics(
                additions=diff_result["additions"],
                deletions=diff_result["deletions"],
                modifications=diff_result["modifications"],
                total_changes=diff_result["additions"] + diff_result["deletions"] + diff_result["modifications"],
                similarity_percentage=diff_result["similarity_score"] * 100,
            )

            logger.info(
                "diff_text_completed",
                diff_id=saved.id,
                additions=diff_result["additions"],
                deletions=diff_result["deletions"],
            )

            return TextDiffResponse(
                diff_id=saved.id,
                diff_type=DiffType.TEXT,
                diff_output=diff_result["diff_output"],
                changes=changes,
                statistics=statistics,
                created_at=saved.created_at,
            )

        except ValueError as e:
            if "binary" in str(e).lower():
                raise BinaryContentError(str(e))
            raise DiffError(str(e))

    async def diff_semantic(
        self,
        request: SemanticDiffRequest,
        org_id: str,
        user_id: str,
    ) -> SemanticDiffResponse:
        """
        Perform semantic diff operation.

        Args:
            request: Semantic diff request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Semantic diff response
        """
        logger.info(
            "diff_semantic_started",
            org_id=org_id,
            user_id=user_id,
            threshold=request.similarity_threshold,
        )

        # Perform semantic diff
        diff_result = self._semantic_engine.diff(
            request.original,
            request.modified,
            similarity_threshold=request.similarity_threshold,
            chunk_by_paragraph=request.chunk_by_paragraph,
        )

        # Save result
        saved = await self._diff_repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type="semantic",
            source_type="raw",
            original_text=request.original,
            modified_text=request.modified,
            similarity_score=diff_result["similarity_score"],
            options={
                "similarity_threshold": request.similarity_threshold,
                "chunk_by_paragraph": request.chunk_by_paragraph,
            },
        )

        # Emit event
        await self._event_bus.publish_async(
            DiffCreated(
                org_id=org_id,
                user_id=user_id,
                diff_id=saved.id,
                diff_type="semantic",
                source_type="raw",
                similarity_score=diff_result["similarity_score"],
            )
        )

        # Build response
        semantic_changes = [
            SemanticChange(**c) for c in diff_result.get("semantic_changes", [])
        ]

        logger.info(
            "diff_semantic_completed",
            diff_id=saved.id,
            similarity_score=diff_result["similarity_score"],
        )

        return SemanticDiffResponse(
            diff_id=saved.id,
            diff_type=DiffType.SEMANTIC,
            similarity_score=diff_result["similarity_score"],
            semantic_changes=semantic_changes,
            created_at=saved.created_at,
        )

    async def diff_structured(
        self,
        original: str,
        modified: str,
        content_type: str,
        org_id: str,
        user_id: str,
    ) -> StructuredDiffResponse:
        """
        Perform structured diff operation (JSON/XML).

        Args:
            original: Original content
            modified: Modified content
            content_type: Content type ('json' or 'xml')
            org_id: Organization ID
            user_id: User ID

        Returns:
            Structured diff response
        """
        logger.info(
            "diff_structured_started",
            org_id=org_id,
            user_id=user_id,
            content_type=content_type,
        )

        # Perform structured diff
        diff_result = self._structured_engine.diff(
            original,
            modified,
            content_type=content_type,
        )

        # Save result
        saved = await self._diff_repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type="structured",
            source_type="raw",
            original_text=original,
            modified_text=modified,
            additions=diff_result["statistics"]["additions"],
            deletions=diff_result["statistics"]["deletions"],
            modifications=diff_result["statistics"]["modifications"],
            options={"content_type": content_type},
        )

        # Emit event
        await self._event_bus.publish_async(
            DiffCreated(
                org_id=org_id,
                user_id=user_id,
                diff_id=saved.id,
                diff_type="structured",
                source_type="raw",
                additions=diff_result["statistics"]["additions"],
                deletions=diff_result["statistics"]["deletions"],
                modifications=diff_result["statistics"]["modifications"],
            )
        )

        # Build response
        changes = [
            StructuredChange(**c) for c in diff_result.get("changes", [])
        ]

        statistics = DiffStatistics(
            additions=diff_result["statistics"]["additions"],
            deletions=diff_result["statistics"]["deletions"],
            modifications=diff_result["statistics"]["modifications"],
            total_changes=diff_result["statistics"]["total_changes"],
        )

        logger.info(
            "diff_structured_completed",
            diff_id=saved.id,
            total_changes=diff_result["statistics"]["total_changes"],
        )

        return StructuredDiffResponse(
            diff_id=saved.id,
            diff_type=DiffType.STRUCTURED,
            changes=changes,
            statistics=statistics,
            created_at=saved.created_at,
        )

    async def diff_documents(
        self,
        request: DocumentDiffRequest,
        org_id: str,
        user_id: str,
    ) -> DocumentDiffResponse:
        """
        Compare two documents.

        Args:
            request: Document diff request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Document diff response

        Raises:
            DocumentNotFoundError: If a document is not found
        """
        logger.info(
            "diff_documents_started",
            org_id=org_id,
            user_id=user_id,
            original_doc=request.original_document_id,
            modified_doc=request.modified_document_id,
        )

        # Get document contents
        if self._document_service is None:
            raise DiffError("Document service not configured")

        original_content = self._document_service.get_content(
            request.original_document_id, org_id
        )
        if original_content is None:
            raise DocumentNotFoundError(request.original_document_id)

        modified_content = self._document_service.get_content(
            request.modified_document_id, org_id
        )
        if modified_content is None:
            raise DocumentNotFoundError(request.modified_document_id)

        # Perform diff based on type
        options = request.options or DiffOptions()

        if request.diff_type == DiffType.SEMANTIC:
            diff_result = self._semantic_engine.diff(
                original_content,
                modified_content,
            )
        else:
            diff_result = self._text_engine.diff(
                original_content,
                modified_content,
                options,
            )

        # Calculate statistics
        changes_count = (
            diff_result.get("additions", 0) +
            diff_result.get("deletions", 0) +
            diff_result.get("modifications", 0)
        )

        statistics = DiffStatistics(
            additions=diff_result.get("additions", 0),
            deletions=diff_result.get("deletions", 0),
            modifications=diff_result.get("modifications", 0),
            total_changes=changes_count,
            similarity_percentage=(diff_result.get("similarity_score", 0) or 0) * 100,
        )

        # Try to save result (non-critical - diff still works without saving)
        diff_id = f"diff-{request.original_document_id[:8]}-{request.modified_document_id[:8]}"
        created_at = None
        try:
            saved = await self._diff_repo.create(
                org_id=org_id,
                user_id=user_id,
                diff_type=request.diff_type.value,
                source_type="document",
                original_document_id=request.original_document_id,
                modified_document_id=request.modified_document_id,
                diff_output=diff_result.get("diff_output"),
                additions=diff_result.get("additions", 0),
                deletions=diff_result.get("deletions", 0),
                modifications=diff_result.get("modifications", 0),
                similarity_score=diff_result.get("similarity_score"),
            )
            diff_id = saved.id
            created_at = saved.created_at

            # Emit event only if save succeeded
            await self._event_bus.publish_async(
                DocumentsCompared(
                    org_id=org_id,
                    user_id=user_id,
                    diff_id=diff_id,
                    original_document_id=request.original_document_id,
                    modified_document_id=request.modified_document_id,
                    diff_type=request.diff_type.value,
                    similarity_score=diff_result.get("similarity_score"),
                    changes_count=changes_count,
                )
            )
        except Exception as e:
            logger.warning(
                "diff_save_failed",
                error=str(e),
                message="Diff result not saved to database, but diff operation succeeded",
            )

        logger.info(
            "diff_documents_completed",
            diff_id=diff_id,
        )

        return DocumentDiffResponse(
            diff_id=diff_id,
            original_document_id=request.original_document_id,
            modified_document_id=request.modified_document_id,
            diff_type=request.diff_type,
            diff_output=diff_result.get("diff_output"),
            similarity_score=diff_result.get("similarity_score"),
            statistics=statistics,
            created_at=created_at,
        )

    async def diff_versions(
        self,
        request: VersionDiffRequest,
        org_id: str,
        user_id: str,
    ) -> VersionDiffResponse:
        """
        Compare two versions of a document.

        Args:
            request: Version diff request
            org_id: Organization ID
            user_id: User ID

        Returns:
            Version diff response

        Raises:
            VersionNotFoundError: If a version is not found
        """
        logger.info(
            "diff_versions_started",
            org_id=org_id,
            user_id=user_id,
            document_id=request.document_id,
            version_1=request.version_1,
            version_2=request.version_2,
        )

        # Get version contents
        if self._document_service is None:
            raise DiffError("Document service not configured")

        content_1 = self._document_service.get_version_content(
            request.document_id, request.version_1, org_id
        )
        if content_1 is None:
            raise VersionNotFoundError(request.document_id, request.version_1)

        content_2 = self._document_service.get_version_content(
            request.document_id, request.version_2, org_id
        )
        if content_2 is None:
            raise VersionNotFoundError(request.document_id, request.version_2)

        # Perform diff
        options = request.options or DiffOptions()
        diff_result = self._text_engine.diff(content_1, content_2, options)

        # Save result
        saved = await self._diff_repo.create(
            org_id=org_id,
            user_id=user_id,
            diff_type=request.diff_type.value,
            source_type="version",
            original_document_id=request.document_id,
            modified_document_id=request.document_id,
            original_version=request.version_1,
            modified_version=request.version_2,
            diff_output=diff_result["diff_output"],
            additions=diff_result["additions"],
            deletions=diff_result["deletions"],
            modifications=diff_result["modifications"],
            similarity_score=diff_result["similarity_score"],
        )

        # Emit event
        changes_count = (
            diff_result["additions"] +
            diff_result["deletions"] +
            diff_result["modifications"]
        )

        await self._event_bus.publish_async(
            VersionsCompared(
                org_id=org_id,
                user_id=user_id,
                diff_id=saved.id,
                document_id=request.document_id,
                version_1=request.version_1,
                version_2=request.version_2,
                diff_type=request.diff_type.value,
                changes_count=changes_count,
            )
        )

        statistics = DiffStatistics(
            additions=diff_result["additions"],
            deletions=diff_result["deletions"],
            modifications=diff_result["modifications"],
            total_changes=changes_count,
            similarity_percentage=diff_result["similarity_score"] * 100,
        )

        logger.info(
            "diff_versions_completed",
            diff_id=saved.id,
        )

        return VersionDiffResponse(
            diff_id=saved.id,
            document_id=request.document_id,
            version_1=request.version_1,
            version_2=request.version_2,
            diff_type=request.diff_type,
            diff_output=diff_result["diff_output"],
            statistics=statistics,
            created_at=saved.created_at,
        )

    async def get_history(
        self,
        org_id: str,
        user_id: str,
        page: int = 1,
        page_size: int = 20,
        diff_type: Optional[str] = None,
    ) -> DiffHistoryResponse:
        """
        Get user's diff history.

        Args:
            org_id: Organization ID
            user_id: User ID
            page: Page number
            page_size: Items per page
            diff_type: Filter by diff type

        Returns:
            Paginated history response
        """
        results, total = await self._diff_repo.get_user_history(
            org_id=org_id,
            user_id=user_id,
            page=page,
            page_size=page_size,
            diff_type=diff_type,
        )

        items = [
            DiffHistoryItem(
                id=r.id,
                diff_type=DiffType(r.diff_type),
                source_type=r.source_type,
                original_document_id=r.original_document_id,
                modified_document_id=r.modified_document_id,
                additions=r.additions,
                deletions=r.deletions,
                similarity_score=r.similarity_score,
                created_at=r.created_at,
            )
            for r in results
        ]

        return DiffHistoryResponse(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
        )

    async def get_diff(
        self,
        diff_id: str,
        org_id: str,
    ) -> DiffResult:
        """
        Get a specific diff result.

        Args:
            diff_id: Diff result ID
            org_id: Organization ID

        Returns:
            Diff result

        Raises:
            DiffNotFoundError: If diff not found
        """
        result = await self._diff_repo.get_by_id(diff_id, org_id)
        if result is None:
            raise DiffNotFoundError(diff_id)
        return result

    async def clear_history(
        self,
        org_id: str,
        user_id: str,
    ) -> int:
        """
        Clear user's diff history.

        Args:
            org_id: Organization ID
            user_id: User ID

        Returns:
            Number of items deleted
        """
        deleted_count = await self._diff_repo.delete_history(org_id, user_id)

        await self._event_bus.publish_async(
            DiffHistoryCleared(
                org_id=org_id,
                user_id=user_id,
                deleted_count=deleted_count,
            )
        )

        logger.info(
            "diff_history_cleared",
            org_id=org_id,
            user_id=user_id,
            deleted_count=deleted_count,
        )

        return deleted_count
