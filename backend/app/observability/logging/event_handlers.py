"""
Event handlers for logging pipeline errors.

Subscribes to failure events and tracks them in the log system.
"""

import logging

from app.platform.events.bus import event_bus
from app.platform.events.handlers import register_handler
from app.platform.database.session import get_session
from app.observability.logging.service import LogTrackingService

# Import failure events
from app.business.rag.events import RAGQueryFailed, RAGGuardrailTriggered
from app.business.documents.events import DocumentProcessingFailed

logger = logging.getLogger(__name__)


@register_handler(RAGQueryFailed, priority=100, description="Track RAG query failures")
async def handle_rag_failure(event: RAGQueryFailed):
    """Track RAG query failures in log system."""
    try:
        async with get_session() as session:
            service = LogTrackingService(session)
            await service.track_backend_error(
                message=event.error or "RAG query failed",
                error_type="rag_failure",
                org_id=event.org_id,
                correlation_id=event.correlation_id,
                metadata={
                    "query_id": event.query_id,
                    "error_type": event.error_type,
                },
            )
            await session.commit()
    except Exception as e:
        logger.error(f"Failed to track RAG failure: {e}")


@register_handler(RAGGuardrailTriggered, priority=50, description="Track guardrail triggers")
async def handle_guardrail_triggered(event: RAGGuardrailTriggered):
    """Track guardrail triggers in log system."""
    try:
        async with get_session() as session:
            service = LogTrackingService(session)
            await service.track(
                source="backend",
                level="warning",
                message=f"Guardrail triggered: {event.guardrail_type}",
                org_id=event.org_id,
                log_type="guardrail_triggered",
                metadata={
                    "query_id": event.query_id,
                    "guardrail_type": event.guardrail_type,
                    "action": event.action,
                },
                correlation_id=event.correlation_id,
            )
            await session.commit()
    except Exception as e:
        logger.error(f"Failed to track guardrail trigger: {e}")


@register_handler(DocumentProcessingFailed, priority=100, description="Track document processing failures")
async def handle_document_failure(event: DocumentProcessingFailed):
    """Track document processing failures in log system."""
    try:
        async with get_session() as session:
            service = LogTrackingService(session)
            await service.track_backend_error(
                message=event.error or "Document processing failed",
                error_type="doc_processing_failure",
                org_id=event.org_id,
                metadata={
                    "document_id": event.document_id,
                    "error_code": event.error_code,
                    "stage": event.stage,
                },
            )
            await session.commit()
    except Exception as e:
        logger.error(f"Failed to track document failure: {e}")


def register_logging_handlers():
    """
    Register all logging event handlers.

    This function is called during app startup to ensure handlers are registered.
    The @register_handler decorator already registers them, but this function
    serves as a documentation point and can be used for manual registration.
    """
    logger.info("Logging event handlers registered")
