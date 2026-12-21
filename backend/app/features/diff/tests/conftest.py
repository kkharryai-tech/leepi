"""
Pytest fixtures for Diff module tests.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.features.diff.models import DiffResult, DiffSession
from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffRequest,
    SemanticDiffRequest,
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
def mock_session() -> AsyncMock:
    """Mock database session."""
    session = AsyncMock(spec=AsyncSession)
    session.add = MagicMock()
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.execute = AsyncMock()
    return session


@pytest.fixture
def mock_event_bus() -> AsyncMock:
    """Mock event bus."""
    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    return event_bus


@pytest.fixture
def sample_diff_result(org_id: str, user_id: str) -> DiffResult:
    """Sample DiffResult for testing."""
    return DiffResult(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        diff_type="text",
        source_type="raw",
        original_text="Hello World",
        modified_text="Hello Universe",
        original_document_id=None,
        modified_document_id=None,
        original_version=None,
        modified_version=None,
        diff_format="unified",
        diff_output='--- original\n+++ modified\n@@ -1 +1 @@\n-Hello World\n+Hello Universe',
        additions=1,
        deletions=1,
        modifications=1,
        similarity_score=0.8,
        options={"ignore_whitespace": False},
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def sample_diff_session(org_id: str, user_id: str) -> DiffSession:
    """Sample DiffSession for testing."""
    return DiffSession(
        id=str(uuid4()),
        org_id=org_id,
        created_by_id=user_id,
        name="Test Diff Session",
        description="Testing diff comparison",
        document_ids=[str(uuid4()), str(uuid4())],
        created_at=datetime.utcnow(),
    )


@pytest.fixture
def text_diff_request() -> TextDiffRequest:
    """Sample TextDiffRequest."""
    return TextDiffRequest(
        original="Hello World\nThis is a test",
        modified="Hello Universe\nThis is a test\nNew line",
        options=DiffOptions(
            ignore_whitespace=False,
            ignore_case=False,
            context_lines=3,
            output_format=DiffFormat.UNIFIED,
        ),
    )


@pytest.fixture
def semantic_diff_request() -> SemanticDiffRequest:
    """Sample SemanticDiffRequest."""
    return SemanticDiffRequest(
        original="The quick brown fox jumps over the lazy dog.",
        modified="A fast brown fox leaps over a sleepy dog.",
        similarity_threshold=0.7,
    )


@pytest.fixture
def sample_original_text() -> str:
    """Sample original text for diff testing."""
    return """def hello():
    print("Hello, World!")
    return True

def goodbye():
    print("Goodbye!")
    return False
"""


@pytest.fixture
def sample_modified_text() -> str:
    """Sample modified text for diff testing."""
    return """def hello():
    print("Hello, Universe!")
    return True

def farewell():
    print("Farewell!")
    return False

def new_function():
    pass
"""


@pytest.fixture
def large_original_text() -> str:
    """Large text for performance testing."""
    lines = [f"Line {i}: This is content for testing line number {i}" for i in range(1000)]
    return "\n".join(lines)


@pytest.fixture
def large_modified_text() -> str:
    """Large modified text for performance testing."""
    lines = []
    for i in range(1000):
        if i % 10 == 0:
            lines.append(f"Modified Line {i}: This is changed content for line {i}")
        elif i % 20 == 5:
            continue  # Skip some lines (deletions)
        else:
            lines.append(f"Line {i}: This is content for testing line number {i}")
    # Add some new lines
    lines.extend([f"New Line {i}: Additional content" for i in range(100)])
    return "\n".join(lines)


@pytest.fixture
def unicode_original_text() -> str:
    """Unicode text for testing internationalization."""
    return """Hello 世界
Привет мир
مرحبا بالعالم
🌍 🌎 🌏
"""


@pytest.fixture
def unicode_modified_text() -> str:
    """Modified unicode text."""
    return """Hello 宇宙
Привет вселенная
مرحبا بالكون
🌍 🌎 🌏 ✨
"""


@pytest.fixture
def json_original() -> str:
    """Sample JSON for structured diff testing."""
    return """{
    "name": "John",
    "age": 30,
    "city": "New York",
    "hobbies": ["reading", "swimming"]
}"""


@pytest.fixture
def json_modified() -> str:
    """Modified JSON for structured diff testing."""
    return """{
    "name": "John",
    "age": 31,
    "city": "Los Angeles",
    "hobbies": ["reading", "running"],
    "email": "john@example.com"
}"""
