"""
Usage collector for analytics.

Tracks usage events like document uploads, queries, and chat messages.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from uuid import uuid4

from app.observability.analytics.models import UsageEvent, EventType
from app.observability.analytics.repository import IUsageEventRepository


class UsageCollector:
    """
    Collector for usage events.

    Provides methods to track various usage events and calculate summaries.
    """

    def __init__(self, event_repo: IUsageEventRepository):
        self.event_repo = event_repo

    async def track_event(
        self,
        org_id: str,
        user_id: Optional[str],
        event_type: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        tokens_used: int = 0,
        storage_bytes: int = 0,
        duration_ms: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> UsageEvent:
        """Track a generic usage event."""
        event = UsageEvent(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            event_type=event_type,
            resource_type=resource_type,
            resource_id=resource_id,
            tokens_used=tokens_used,
            storage_bytes=storage_bytes,
            duration_ms=duration_ms,
            estimated_cost_usd=0.0,
            metadata_json=metadata or {},
            event_timestamp=datetime.utcnow(),
        )
        return await self.event_repo.create(event)

    async def track_document_uploaded(
        self,
        org_id: str,
        user_id: str,
        document_id: str,
        filename: str,
        file_size: int,
        file_type: str,
    ) -> UsageEvent:
        """Track a document upload event."""
        return await self.track_event(
            org_id=org_id,
            user_id=user_id,
            event_type=EventType.DOCUMENT_UPLOADED,
            resource_type="document",
            resource_id=document_id,
            storage_bytes=file_size,
            metadata={
                "filename": filename,
                "file_type": file_type,
            },
        )

    async def track_document_processed(
        self,
        org_id: str,
        user_id: Optional[str],
        document_id: str,
        chunk_count: int,
        processing_time_ms: int,
    ) -> UsageEvent:
        """Track a document processing completion event."""
        return await self.track_event(
            org_id=org_id,
            user_id=user_id,
            event_type=EventType.DOCUMENT_PROCESSED,
            resource_type="document",
            resource_id=document_id,
            duration_ms=processing_time_ms,
            metadata={
                "chunk_count": chunk_count,
            },
        )

    async def track_query_executed(
        self,
        org_id: str,
        user_id: str,
        query_id: str,
        tokens_used: int,
        latency_ms: int,
        model: str,
        chunks_used: int,
        estimated_cost: float = 0.0,
    ) -> UsageEvent:
        """Track a query execution event."""
        event = UsageEvent(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.QUERY_EXECUTED,
            resource_type="query",
            resource_id=query_id,
            tokens_used=tokens_used,
            storage_bytes=0,
            duration_ms=latency_ms,
            estimated_cost_usd=estimated_cost,
            metadata_json={
                "model": model,
                "chunks_used": chunks_used,
            },
            event_timestamp=datetime.utcnow(),
        )
        return await self.event_repo.create(event)

    async def track_chat_message(
        self,
        org_id: str,
        user_id: str,
        session_id: str,
        role: str,
        tokens_used: int = 0,
        estimated_cost: float = 0.0,
    ) -> UsageEvent:
        """Track a chat message event."""
        event = UsageEvent(
            id=str(uuid4()),
            organization_id=org_id,
            user_id=user_id,
            event_type=EventType.CHAT_MESSAGE,
            resource_type="chat",
            resource_id=session_id,
            tokens_used=tokens_used,
            storage_bytes=0,
            duration_ms=None,
            estimated_cost_usd=estimated_cost,
            metadata_json={
                "role": role,
            },
            event_timestamp=datetime.utcnow(),
        )
        return await self.event_repo.create(event)

    async def track_search_executed(
        self,
        org_id: str,
        user_id: str,
        search_id: str,
        result_count: int,
        latency_ms: int,
        search_type: str,
    ) -> UsageEvent:
        """Track a search execution event."""
        return await self.track_event(
            org_id=org_id,
            user_id=user_id,
            event_type=EventType.SEARCH_EXECUTED,
            resource_type="search",
            resource_id=search_id,
            duration_ms=latency_ms,
            metadata={
                "result_count": result_count,
                "search_type": search_type,
            },
        )

    async def track_feedback_submitted(
        self,
        org_id: str,
        user_id: str,
        message_id: str,
        rating: int,
        has_comment: bool = False,
    ) -> UsageEvent:
        """Track a feedback submission event."""
        return await self.track_event(
            org_id=org_id,
            user_id=user_id,
            event_type=EventType.FEEDBACK_SUBMITTED,
            resource_type="feedback",
            resource_id=message_id,
            metadata={
                "rating": rating,
                "has_comment": has_comment,
            },
        )

    async def track_batch(
        self,
        org_id: str,
        user_id: Optional[str],
        events: List[Dict[str, Any]],
    ) -> List[UsageEvent]:
        """
        Track multiple usage events in batch.

        Args:
            org_id: Organization ID
            user_id: User ID (applied to all events)
            events: List of event data dictionaries

        Returns:
            List of created UsageEvent objects
        """
        usage_events = []
        for event_data in events:
            event = UsageEvent(
                id=str(uuid4()),
                organization_id=org_id,
                user_id=user_id,
                event_type=event_data.get("event_type", "unknown"),
                resource_type=event_data.get("resource_type"),
                resource_id=event_data.get("resource_id"),
                tokens_used=event_data.get("tokens_used", 0),
                storage_bytes=event_data.get("storage_bytes", 0),
                duration_ms=event_data.get("duration_ms"),
                estimated_cost_usd=event_data.get("estimated_cost_usd", 0.0),
                metadata_json=event_data.get("metadata", {}),
                event_timestamp=datetime.utcnow(),
            )
            usage_events.append(event)

        return await self.event_repo.create_many(usage_events)

    async def get_usage_summary(
        self,
        org_id: str,
        start: datetime,
        end: datetime,
    ) -> Dict[str, Any]:
        """Get usage summary for a time range."""
        events = await self.event_repo.get_events(
            org_id=org_id,
            start=start,
            end=end,
            limit=10000,
        )

        summary = {
            "document_uploads": 0,
            "documents_processed": 0,
            "queries_executed": 0,
            "chat_messages": 0,
            "searches_executed": 0,
            "feedback_submitted": 0,
            "total_storage_bytes": 0,
            "total_tokens_used": 0,
        }

        for event in events:
            if event.event_type == EventType.DOCUMENT_UPLOADED:
                summary["document_uploads"] += 1
                summary["total_storage_bytes"] += event.storage_bytes
            elif event.event_type == EventType.DOCUMENT_PROCESSED:
                summary["documents_processed"] += 1
            elif event.event_type == EventType.QUERY_EXECUTED:
                summary["queries_executed"] += 1
                summary["total_tokens_used"] += event.tokens_used
            elif event.event_type == EventType.CHAT_MESSAGE:
                summary["chat_messages"] += 1
                summary["total_tokens_used"] += event.tokens_used
            elif event.event_type == EventType.SEARCH_EXECUTED:
                summary["searches_executed"] += 1
            elif event.event_type == EventType.FEEDBACK_SUBMITTED:
                summary["feedback_submitted"] += 1

        return summary
