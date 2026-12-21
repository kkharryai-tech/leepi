"""
FastAPI dependency injection for the Diff module.
"""

from typing import Optional
import os
import structlog

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database.connection import get_db
from app.platform.config import get_settings
from app.platform.events import event_bus
from app.features.diff.repository import (
    DiffResultRepository,
    DiffSessionRepository,
    DiffSnapshotRepository,
)
from app.features.diff.service import DiffService, IDiffService
from app.features.diff.engines import (
    TextDiffEngine,
    SemanticDiffEngine,
    StructuredDiffEngine,
)

logger = structlog.get_logger(__name__)


class DocumentContentProvider:
    """
    Adapter to provide document content for diff operations.

    This reads document content directly from database for comparison.
    Uses SQLAlchemy for database-agnostic access.
    """

    def __init__(self, db_session=None, uploads_base: str = "uploads"):
        self._db_session = db_session
        self._uploads_base = uploads_base

    def get_content(self, document_id: str, org_id: str) -> Optional[str]:
        """
        Get document text content by ID.

        Reads from the stored file or falls back to chunks.
        """
        from app.platform.database.connection import SessionLocal
        
        # Use provided session or create new one
        session = self._db_session
        should_close = False
        if session is None:
            session = SessionLocal()
            should_close = True
        
        try:
            # Query document from database
            from sqlalchemy import text
            
            result = session.execute(
                text("SELECT storage_path, mime_type FROM documents WHERE id = :id AND org_id = :org_id AND is_deleted = false"),
                {"id": document_id, "org_id": org_id}
            ).fetchone()
            
            if not result:
                return None

            storage_path, mime_type = result[0], result[1]

            # Build full file path
            full_path = os.path.join(self._uploads_base, storage_path) if storage_path else None

            # Read text content from file if exists
            if full_path and os.path.exists(full_path):
                # For text files, read directly
                if mime_type and mime_type.startswith('text/'):
                    with open(full_path, 'r', encoding='utf-8') as f:
                        return f.read()

                # For other files, try to read as text anyway
                try:
                    with open(full_path, 'r', encoding='utf-8') as f:
                        return f.read()
                except UnicodeDecodeError:
                    # Binary file - try to get chunks instead
                    pass

            # Fallback: get content from chunks table
            chunks_result = session.execute(
                text("SELECT content FROM document_chunks WHERE document_id = :id ORDER BY chunk_index"),
                {"id": document_id}
            ).fetchall()

            if chunks_result:
                return '\n\n'.join(row[0] for row in chunks_result if row[0])

            return None

        except Exception as e:
            logger.warning(f"diff_dependency_error error={e}")
            return None
        finally:
            if should_close:
                session.close()


def get_diff_result_repository(
    db: AsyncSession = Depends(get_db),
) -> DiffResultRepository:
    """Get DiffResultRepository instance."""
    return DiffResultRepository(db)


def get_diff_session_repository(
    db: AsyncSession = Depends(get_db),
) -> DiffSessionRepository:
    """Get DiffSessionRepository instance."""
    return DiffSessionRepository(db)


def get_diff_snapshot_repository(
    db: AsyncSession = Depends(get_db),
) -> DiffSnapshotRepository:
    """Get DiffSnapshotRepository instance."""
    return DiffSnapshotRepository(db)


def get_text_diff_engine() -> TextDiffEngine:
    """Get TextDiffEngine instance."""
    return TextDiffEngine()


def get_semantic_diff_engine() -> SemanticDiffEngine:
    """Get SemanticDiffEngine with default SimpleEmbeddingProvider (n-gram hash).

    FastFit removed from API workers — classification runs on celery-worker only.
    """
    return SemanticDiffEngine()


def get_structured_diff_engine() -> StructuredDiffEngine:
    """Get StructuredDiffEngine instance."""
    return StructuredDiffEngine()


def get_document_content_provider() -> DocumentContentProvider:
    """Get DocumentContentProvider instance with paths from settings."""
    settings = get_settings()

    # Get storage path from settings
    storage_path = settings.storage_path
    if storage_path.startswith("./"):
        storage_path = storage_path[2:]  # Remove "./" prefix

    return DocumentContentProvider(uploads_base=storage_path)


def get_diff_service(
    diff_repo: DiffResultRepository = Depends(get_diff_result_repository),
    session_repo: DiffSessionRepository = Depends(get_diff_session_repository),
    text_engine: TextDiffEngine = Depends(get_text_diff_engine),
    semantic_engine: SemanticDiffEngine = Depends(get_semantic_diff_engine),
    structured_engine: StructuredDiffEngine = Depends(get_structured_diff_engine),
    doc_content_provider: DocumentContentProvider = Depends(get_document_content_provider),
) -> IDiffService:
    """
    Get DiffService instance with all dependencies.

    This is the main entry point for the Diff service.
    """
    return DiffService(
        diff_repo=diff_repo,
        session_repo=session_repo,
        document_service=doc_content_provider,
        event_bus=event_bus,
        text_engine=text_engine,
        semantic_engine=semantic_engine,
        structured_engine=structured_engine,
    )


class DiffDependencyContainer:
    """
    Container for diff dependencies.

    Useful for testing and manual dependency injection.
    """

    def __init__(self, db: AsyncSession):
        """Initialize with database session."""
        self.db = db

        # Repositories
        self.diff_repo = DiffResultRepository(db)
        self.session_repo = DiffSessionRepository(db)
        self.snapshot_repo = DiffSnapshotRepository(db)

        # Engines
        self.text_engine = TextDiffEngine()
        self.semantic_engine = get_semantic_diff_engine()
        self.structured_engine = StructuredDiffEngine()

        # Service
        self.service = DiffService(
            diff_repo=self.diff_repo,
            session_repo=self.session_repo,
            event_bus=event_bus,
            text_engine=self.text_engine,
            semantic_engine=self.semantic_engine,
            structured_engine=self.structured_engine,
        )
