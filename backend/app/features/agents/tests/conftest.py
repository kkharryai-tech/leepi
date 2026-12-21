"""Shared fixtures for Agent Orchestrator tests.

Follows existing codebase patterns:
- org_id/user_id via uuid4() (same as intelligence, KG, billing conftest files)
- AsyncMock for async services, MagicMock for sync objects
- Mock session uses AsyncMock for DB operations
- Mock event_bus uses AsyncMock with publish method
"""

import os
import pytest
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

# Provide dummy values for required Settings fields so app.platform
# imports don't fail during test collection (no real DB/Redis/Qdrant needed).
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://x:x@localhost/x")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

# Pre-load identity models so SQLAlchemy's mapper registry can resolve
# Membership → User string relationship when agent model tests trigger
# mapper finalization. Without this, tests that import WorkflowExecution
# without importing User will fail with InvalidRequestError.
from app.identity.tenants.models import Organization, Membership  # noqa: F401
from app.identity.users.models import User  # noqa: F401

from app.security.prompt_protection import InjectionDetectionResult, ThreatLevel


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
def mock_llm_provider():
    """Mock LLM provider — wraps existing ILLMProvider Protocol."""
    provider = AsyncMock()
    provider.generate = AsyncMock(return_value=MagicMock(content='{"result": "test"}'))
    provider.model_name = "test-model"
    return provider


@pytest.fixture
def mock_intelligence_service():
    """Mock IntelligenceService — agents wrap this, not rebuild it."""
    service = AsyncMock()
    service.classify_document = AsyncMock()
    service.extract_entities = AsyncMock()
    service.extract_form_fields = AsyncMock()
    return service


@pytest.fixture
def mock_template_renderer():
    """Mock ITemplateRenderer — wraps existing Jinja2 renderer."""
    renderer = MagicMock()
    renderer.render = MagicMock(return_value="Rendered template content")
    renderer.validate_syntax = MagicMock(return_value=True)
    renderer.extract_variables = MagicMock(return_value=["medications", "diagnoses"])
    return renderer


@pytest.fixture
def mock_event_bus():
    """Mock EventBus — same pattern as intelligence conftest."""
    event_bus = AsyncMock()
    event_bus.publish_async = AsyncMock()
    return event_bus


@pytest.fixture
def mock_prompt_guard():
    """Mock PromptInjectionDetector — from security/prompt_protection.py."""
    guard = MagicMock()
    guard.detect = MagicMock(return_value=InjectionDetectionResult(
        is_suspicious=False,
        threat_level=ThreatLevel.NONE,
        detected_patterns=[],
        sanitized_input="clean input",
        should_block=False,
    ))
    return guard


@pytest.fixture
def mock_quota_manager():
    """Mock QuotaManager — wraps existing identity/billing/quotas/manager.py."""
    manager = AsyncMock()
    manager.check_and_consume = AsyncMock(return_value=True)
    manager.get_quota = AsyncMock()
    return manager


@pytest.fixture
def mock_session():
    """Mock AsyncSession for repository tests."""
    session = AsyncMock()
    session.execute = AsyncMock()
    session.commit = AsyncMock()
    session.flush = AsyncMock()
    session.refresh = AsyncMock()
    session.add = MagicMock()
    return session


@pytest.fixture
def mock_circuit_breaker():
    """Mock LLM circuit breaker."""
    cb = MagicMock()
    cb.is_open = False
    cb.should_allow_request = MagicMock(return_value=True)
    cb.record_success = MagicMock()
    cb.record_failure = MagicMock()
    return cb
