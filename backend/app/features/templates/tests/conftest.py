"""
Test fixtures for the templates module.

Provides common fixtures for testing template functionality.
"""

import pytest
from unittest.mock import MagicMock, AsyncMock
from datetime import datetime
from uuid import uuid4

from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)
from app.features.templates.schemas import (
    TemplateCreateRequest,
    TemplateUpdateRequest,
    TemplateListRequest,
    TemplateRenderRequest,
    TemplateVariableSchema,
)
from app.features.templates.repository import (
    TemplateRepository,
    TemplateVersionRepository,
    TemplateCategoryRepository,
)
from app.features.templates.service import TemplateService
from app.features.templates.renderer import TemplateRenderer
from app.platform.events import EventBus


@pytest.fixture
def org_id():
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def other_org_id():
    """Different organization ID for isolation tests."""
    return str(uuid4())


@pytest.fixture
def user_id():
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def template_id():
    """Test template ID."""
    return str(uuid4())


@pytest.fixture
def category_id():
    """Test category ID."""
    return str(uuid4())


@pytest.fixture
def sample_template(org_id, user_id, category_id):
    """Create a sample template for testing."""
    return Template(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="Test Template",
        description="A test template for unit testing",
        content="Hello {{ name }}! Welcome to {{ company }}.",
        category_id=category_id,
        is_public=False,
        variables=[
            {"name": "name", "type": "string", "required": True, "default": None},
            {"name": "company", "type": "string", "required": True, "default": None},
        ],
        tags=["test", "greeting"],
        version=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def public_template(org_id, user_id):
    """Create a public template for testing."""
    return Template(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="Public Template",
        description="A publicly shared template",
        content="Public content: {{ message }}",
        category_id=None,
        is_public=True,
        variables=[
            {"name": "message", "type": "string", "required": True, "default": None},
        ],
        tags=["public", "shared"],
        version=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_category(org_id, user_id):
    """Create a sample category for testing."""
    return TemplateCategory(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="Email Templates",
        description="Templates for email communications",
        color="#4CAF50",
        icon="mail",
        sort_order=0,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_version(org_id, sample_template, user_id):
    """Create a sample template version for testing."""
    return TemplateVersion(
        id=str(uuid4()),
        org_id=org_id,
        template_id=sample_template.id,
        created_by_id=user_id,
        version_number=1,
        content="Hello {{ name }}! Welcome to {{ company }}.",
        variables=[
            {"name": "name", "type": "string", "required": True, "default": None},
            {"name": "company", "type": "string", "required": True, "default": None},
        ],
        change_summary="Initial version",
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def mock_template_repo():
    """Create a mock template repository."""
    repo = MagicMock(spec=TemplateRepository)
    return repo


@pytest.fixture
def mock_version_repo():
    """Create a mock version repository."""
    repo = MagicMock(spec=TemplateVersionRepository)
    return repo


@pytest.fixture
def mock_category_repo():
    """Create a mock category repository."""
    repo = MagicMock(spec=TemplateCategoryRepository)
    return repo


@pytest.fixture
def mock_event_bus():
    """Create a mock event bus."""
    bus = MagicMock(spec=EventBus)
    return bus


@pytest.fixture
def mock_renderer():
    """Create a mock template renderer."""
    renderer = MagicMock(spec=TemplateRenderer)
    return renderer


@pytest.fixture
def template_service(
    mock_template_repo,
    mock_version_repo,
    mock_category_repo,
    mock_renderer,
    mock_event_bus,
):
    """Create a template service with mocked dependencies."""
    return TemplateService(
        template_repo=mock_template_repo,
        version_repo=mock_version_repo,
        category_repo=mock_category_repo,
        renderer=mock_renderer,
        event_bus=mock_event_bus,
    )


@pytest.fixture
def create_request():
    """Create a sample create request."""
    return TemplateCreateRequest(
        name="New Template",
        description="A brand new template",
        content="Hello {{ name }}!",
        variables=[
            TemplateVariableSchema(
                name="name",
                type="string",
                required=True,
                default=None,
                description="The recipient's name",
            ),
        ],
        tags=["greeting"],
    )


@pytest.fixture
def update_request():
    """Create a sample update request."""
    return TemplateUpdateRequest(
        name="Updated Template",
        description="An updated template description",
    )


@pytest.fixture
def list_request():
    """Create a sample list request."""
    return TemplateListRequest(
        page=1,
        page_size=20,
    )


@pytest.fixture
def render_request():
    """Create a sample render request."""
    return TemplateRenderRequest(
        variables={
            "name": "John",
            "company": "Acme Corp",
        },
    )
