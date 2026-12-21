"""
Test fixtures for the analytics module.

Provides common fixtures for testing analytics functionality.
"""

import pytest
from unittest.mock import MagicMock
from datetime import datetime, date, timedelta
from uuid import uuid4
from typing import List, Dict, Any

from app.observability.analytics.models import (
    UsageEvent,
    UsageAggregate,
    CostBreakdown,
    UserEngagement,
    DashboardSnapshot,
    PeriodType,
    EventType,
)


@pytest.fixture
def org_id() -> str:
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id() -> str:
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def document_id() -> str:
    """Test document ID."""
    return str(uuid4())


@pytest.fixture
def session_id() -> str:
    """Test session ID."""
    return str(uuid4())


@pytest.fixture
def sample_usage_event(org_id: str, user_id: str) -> UsageEvent:
    """Create a sample usage event for testing."""
    return UsageEvent(
        id=str(uuid4()),
        organization_id=org_id,
        user_id=user_id,
        event_type=EventType.DOCUMENT_UPLOADED,
        resource_type="document",
        resource_id=str(uuid4()),
        tokens_used=0,
        storage_bytes=1024,
        duration_ms=None,
        estimated_cost_usd=0.0,
        metadata_json={"file_type": "pdf"},
        event_timestamp=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_query_event(org_id: str, user_id: str) -> UsageEvent:
    """Create a sample query event for testing."""
    return UsageEvent(
        id=str(uuid4()),
        organization_id=org_id,
        user_id=user_id,
        event_type=EventType.QUERY_EXECUTED,
        resource_type="query",
        resource_id=str(uuid4()),
        tokens_used=1000,
        storage_bytes=0,
        duration_ms=250,
        estimated_cost_usd=0.03,
        metadata_json={"model": "gpt-4", "chunks_used": 5},
        event_timestamp=datetime.utcnow(),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_usage_events(org_id: str, user_id: str) -> List[UsageEvent]:
    """Create a list of sample usage events for testing."""
    base_time = datetime.utcnow()
    events = []

    for i in range(10):
        events.append(
            UsageEvent(
                id=str(uuid4()),
                organization_id=org_id,
                user_id=user_id,
                event_type=EventType.DOCUMENT_UPLOADED if i < 5 else EventType.QUERY_EXECUTED,
                resource_type="document" if i < 5 else "query",
                resource_id=str(uuid4()),
                tokens_used=0 if i < 5 else 500,
                storage_bytes=1024 if i < 5 else 0,
                duration_ms=100 + i * 10,
                estimated_cost_usd=0.0 if i < 5 else 0.015,
                metadata_json={},
                event_timestamp=base_time - timedelta(hours=i),
                created_at=datetime.utcnow(),
            )
        )

    return events


@pytest.fixture
def sample_usage_aggregate(org_id: str) -> UsageAggregate:
    """Create a sample usage aggregate for testing."""
    today = date.today()
    return UsageAggregate(
        id=str(uuid4()),
        organization_id=org_id,
        period_type=PeriodType.DAILY,
        period_start=datetime.combine(today, datetime.min.time()),
        period_end=datetime.combine(today + timedelta(days=1), datetime.min.time()),
        document_uploads=5,
        documents_processed=5,
        queries_executed=10,
        chat_messages=20,
        searches_executed=15,
        total_tokens_used=5000,
        embedding_tokens=1000,
        completion_tokens=4000,
        storage_added_bytes=5120,
        storage_removed_bytes=0,
        avg_query_latency_ms=150.0,
        avg_search_latency_ms=80.0,
        p95_query_latency_ms=300.0,
        total_cost_usd=0.15,
        llm_cost_usd=0.12,
        embedding_cost_usd=0.01,
        storage_cost_usd=0.02,
        active_users=3,
        unique_users=[str(uuid4()), str(uuid4()), str(uuid4())],
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_cost_breakdown(org_id: str) -> CostBreakdown:
    """Create a sample cost breakdown for testing."""
    today = date.today()
    return CostBreakdown(
        id=str(uuid4()),
        organization_id=org_id,
        period_type=PeriodType.DAILY,
        period_start=datetime.combine(today, datetime.min.time()),
        costs_by_model={"gpt-4": 10.50, "gpt-3.5-turbo": 2.30},
        costs_by_feature={"rag": 8.00, "chat": 4.00, "search": 0.80},
        costs_by_user={str(uuid4()): 5.00, str(uuid4()): 7.80},
        tokens_by_model={"gpt-4": 50000, "gpt-3.5-turbo": 100000},
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_user_engagement(org_id: str, user_id: str) -> UserEngagement:
    """Create a sample user engagement for testing."""
    return UserEngagement(
        id=str(uuid4()),
        organization_id=org_id,
        user_id=user_id,
        date=date.today(),
        sessions=5,
        queries=20,
        documents_uploaded=3,
        chat_messages=50,
        time_spent_seconds=3600,
        engagement_score=75.5,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_dashboard_snapshot(org_id: str) -> DashboardSnapshot:
    """Create a sample dashboard snapshot for testing."""
    return DashboardSnapshot(
        id=str(uuid4()),
        organization_id=org_id,
        dashboard_type="overview",
        data={
            "summary": {
                "total_documents": 100,
                "total_queries": 500,
                "total_cost_usd": 50.00,
                "active_users": 10,
            },
            "time_series": [],
        },
        generated_at=datetime.utcnow(),
        valid_until=datetime.utcnow() + timedelta(hours=1),
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def mock_event_bus() -> MagicMock:
    """Create a mock event bus."""
    from app.platform.events import EventBus
    return MagicMock(spec=EventBus)
