"""
Event handlers for the Timeline module.

Listens for document events and creates timeline entries automatically.
"""

from uuid import uuid4

from app.platform.logging import get_logger
from app.platform.events.handlers import handler_registry
from app.platform.database.connection import AsyncSessionLocal
from app.business.documents.events import (
    DocumentUploaded,
    DocumentProcessed,
    DocumentDeleted,
    DocumentReprocessed,
)
from app.features.timeline.models import TimelineEntry, TimelineEntryType

logger = get_logger(__name__)


async def handle_document_uploaded(event: DocumentUploaded) -> None:
    """Create timeline entry when a document is uploaded."""
    try:
        # Create a fresh database session for this handler
        async with AsyncSessionLocal() as db:
            entry = TimelineEntry(
                id=str(uuid4()),
                document_id=event.document_id,
                org_id=event.org_id,
                entry_type=TimelineEntryType.CREATED,
                description=f"Document uploaded: {event.filename or 'Unknown'}",
                created_by_id=event.user_id,
                user_name=event.user_id,  # Will be resolved to display name if available
                metadata_json={
                    "filename": event.filename,
                    "file_type": event.file_type,
                    "file_size": event.file_size,
                },
            )
            db.add(entry)
            await db.commit()
            logger.info(
                "timeline_entry_created",
                document_id=event.document_id,
                entry_type="created",
            )
    except Exception as e:
        logger.error(
            "timeline_entry_creation_failed",
            document_id=event.document_id,
            error=str(e),
        )


async def handle_document_processed(event: DocumentProcessed) -> None:
    """Create timeline entry when a document is processed."""
    try:
        async with AsyncSessionLocal() as db:
            entry = TimelineEntry(
                id=str(uuid4()),
                document_id=event.document_id,
                org_id=event.org_id,
                entry_type=TimelineEntryType.UPDATED,
                description=f"Document processed ({event.chunk_count or 0} chunks created)",
                created_by_id=event.user_id,
                user_name=event.user_id,
                metadata_json={
                    "chunk_count": event.chunk_count,
                    "processing_time_ms": event.processing_time_ms,
                },
            )
            db.add(entry)
            await db.commit()
            logger.info(
                "timeline_entry_created",
                document_id=event.document_id,
                entry_type="updated",
            )
    except Exception as e:
        logger.error(
            "timeline_entry_creation_failed",
            document_id=event.document_id,
            error=str(e),
        )


async def handle_document_deleted(event: DocumentDeleted) -> None:
    """Create timeline entry when a document is deleted."""
    try:
        async with AsyncSessionLocal() as db:
            entry = TimelineEntry(
                id=str(uuid4()),
                document_id=event.document_id,
                org_id=event.org_id,
                entry_type=TimelineEntryType.DELETED,
                description="Document deleted",
                created_by_id=event.user_id,
                user_name=event.user_id,
                metadata_json={},
            )
            db.add(entry)
            await db.commit()
            logger.info(
                "timeline_entry_created",
                document_id=event.document_id,
                entry_type="deleted",
            )
    except Exception as e:
        logger.error(
            "timeline_entry_creation_failed",
            document_id=event.document_id,
            error=str(e),
        )


async def handle_document_reprocessed(event: DocumentReprocessed) -> None:
    """Create timeline entry when a document is reprocessed."""
    try:
        async with AsyncSessionLocal() as db:
            entry = TimelineEntry(
                id=str(uuid4()),
                document_id=event.document_id,
                org_id=event.org_id,
                entry_type=TimelineEntryType.UPDATED,
                description=f"Document reprocessed ({event.new_chunk_count or 0} chunks)",
                created_by_id=event.user_id,
                user_name=event.user_id,
                metadata_json={
                    "previous_chunk_count": event.previous_chunk_count,
                    "new_chunk_count": event.new_chunk_count,
                    "reason": event.reason,
                },
            )
            db.add(entry)
            await db.commit()
            logger.info(
                "timeline_entry_created",
                document_id=event.document_id,
                entry_type="updated",
            )
    except Exception as e:
        logger.error(
            "timeline_entry_creation_failed",
            document_id=event.document_id,
            error=str(e),
        )


def register_timeline_handlers() -> None:
    """
    Register all timeline event handlers.

    Registers handlers with the global event bus to automatically
    create timeline entries when document events occur.
    """
    # Register handlers with the handler registry
    handler_registry.register(
        event_type=DocumentUploaded,
        handler=handle_document_uploaded,
        description="Create timeline entry for document upload",
        priority=5,
    )

    handler_registry.register(
        event_type=DocumentProcessed,
        handler=handle_document_processed,
        description="Create timeline entry for document processing",
        priority=5,
    )

    handler_registry.register(
        event_type=DocumentDeleted,
        handler=handle_document_deleted,
        description="Create timeline entry for document deletion",
        priority=5,
    )

    handler_registry.register(
        event_type=DocumentReprocessed,
        handler=handle_document_reprocessed,
        description="Create timeline entry for document reprocessing",
        priority=5,
    )

    logger.info("Timeline event handlers registered")
