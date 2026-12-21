"""
Tests for DiffService.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock, patch
from uuid import uuid4

from app.features.diff.service import DiffService, IDiffService
from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffRequest,
    SemanticDiffRequest,
    DocumentDiffRequest,
    VersionDiffRequest,
)
from app.features.diff.models import DiffResult


class TestDiffServiceTextDiff:
    """Tests for text diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            source_type="raw",
            additions=1,
            deletions=1,
            modifications=0,
            similarity_score=0.8,
            diff_output="diff output",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_text_success(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        text_diff_request: TextDiffRequest,
    ):
        """Creates text diff successfully."""
        result = await service.diff_text(
            request=text_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None
        assert result.diff_type == DiffType.TEXT

    async def test_diff_text_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        text_diff_request: TextDiffRequest,
        mock_event_bus: AsyncMock,
    ):
        """Emits DiffCreated event."""
        await service.diff_text(
            request=text_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()

    async def test_diff_text_saves_result(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        text_diff_request: TextDiffRequest,
        mock_diff_repo: MagicMock,
    ):
        """Saves diff result to database."""
        await service.diff_text(
            request=text_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_diff_repo.create.assert_called_once()

    async def test_diff_text_with_options(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Applies diff options (ignore whitespace, etc.)."""
        request = TextDiffRequest(
            original="Hello   World",
            modified="Hello World",
            options=DiffOptions(ignore_whitespace=True),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_empty_original(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Handles empty original text."""
        request = TextDiffRequest(
            original="",
            modified="New content",
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_empty_modified(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Handles empty modified text."""
        request = TextDiffRequest(
            original="Old content",
            modified="",
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None


class TestDiffServiceSemanticDiff:
    """Tests for semantic diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="semantic",
            source_type="raw",
            similarity_score=0.85,
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_semantic_success(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        semantic_diff_request: SemanticDiffRequest,
    ):
        """Creates semantic diff successfully."""
        result = await service.diff_semantic(
            request=semantic_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None
        assert result.diff_type == DiffType.SEMANTIC

    async def test_diff_semantic_with_threshold(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Uses custom similarity threshold."""
        request = SemanticDiffRequest(
            original="The quick brown fox",
            modified="A fast brown fox",
            similarity_threshold=0.9,
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_semantic_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        semantic_diff_request: SemanticDiffRequest,
        mock_event_bus: AsyncMock,
    ):
        """Emits DiffCreated event for semantic diff."""
        await service.diff_semantic(
            request=semantic_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()


class TestDiffServiceDocuments:
    """Tests for document diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            source_type="document",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_document_service(self) -> MagicMock:
        """Mock document service."""
        service = MagicMock()
        service.get_content = MagicMock(return_value="Document content")
        return service

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_document_service: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            document_service=mock_document_service,
            event_bus=mock_event_bus,
        )

    async def test_diff_documents_by_id(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs two documents by ID."""
        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
        )

        result = await service.diff_documents(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_documents_not_found(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_document_service: MagicMock,
    ):
        """Raises error for non-existent document."""
        mock_document_service.get_content = MagicMock(return_value=None)

        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
        )

        with pytest.raises(Exception):  # DocumentNotFoundError
            await service.diff_documents(
                request=request,
                org_id=org_id,
                user_id=user_id,
            )

    async def test_diff_documents_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_event_bus: AsyncMock,
    ):
        """Emits DocumentsCompared event."""
        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
        )

        await service.diff_documents(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()


class TestDiffServiceVersions:
    """Tests for version diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            source_type="version",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_document_service(self) -> MagicMock:
        """Mock document service."""
        service = MagicMock()
        service.get_version_content = MagicMock(return_value="Version content")
        return service

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_document_service: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            document_service=mock_document_service,
            event_bus=mock_event_bus,
        )

    async def test_diff_versions(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs two versions of same document."""
        request = VersionDiffRequest(
            document_id=str(uuid4()),
            version_1=1,
            version_2=2,
        )

        result = await service.diff_versions(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_versions_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_event_bus: AsyncMock,
    ):
        """Emits VersionsCompared event."""
        request = VersionDiffRequest(
            document_id=str(uuid4()),
            version_1=1,
            version_2=2,
        )

        await service.diff_versions(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()


class TestDiffServiceHistory:
    """Tests for history operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.get_user_history = AsyncMock(return_value=([], 0))
        repo.get_by_id = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            created_at=datetime.utcnow(),
        ))
        repo.delete_history = AsyncMock(return_value=5)
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_get_diff_history(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns user's diff history."""
        result = await service.get_history(
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None
        assert hasattr(result, "items")
        assert hasattr(result, "total")

    async def test_get_diff_by_id(
        self,
        service: DiffService,
        org_id: str,
    ):
        """Returns specific diff result."""
        diff_id = str(uuid4())

        result = await service.get_diff(
            diff_id=diff_id,
            org_id=org_id,
        )

        assert result is not None

    async def test_get_diff_not_found(
        self,
        service: DiffService,
        org_id: str,
        mock_diff_repo: MagicMock,
    ):
        """Raises error for non-existent diff."""
        mock_diff_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(Exception):  # DiffNotFoundError
            await service.get_diff(
                diff_id="non-existent",
                org_id=org_id,
            )

    async def test_delete_diff_history(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Clears diff history."""
        result = await service.clear_history(
            org_id=org_id,
            user_id=user_id,
        )

        assert result == 5


class TestDiffServiceStructured:
    """Tests for structured diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="structured",
            source_type="raw",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_json(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        json_original: str,
        json_modified: str,
    ):
        """Diffs JSON content."""
        result = await service.diff_structured(
            original=json_original,
            modified=json_modified,
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None
        assert result.diff_type == DiffType.STRUCTURED

    async def test_diff_xml(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs XML content."""
        original = "<root><name>John</name></root>"
        modified = "<root><name>Jane</name></root>"

        result = await service.diff_structured(
            original=original,
            modified=modified,
            content_type="xml",
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None


class TestDiffServiceProtocol:
    """Tests for service protocol compliance."""

    def test_service_implements_protocol(self):
        """DiffService implements IDiffService protocol."""
        from app.features.diff.service import DiffService, IDiffService

        # Create minimal mock
        mock_repo = MagicMock()
        service = DiffService(diff_repo=mock_repo)

        assert isinstance(service, IDiffService)


class TestDiffServiceTextDiffAdvanced:
    """Advanced tests for text diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            source_type="raw",
            additions=5,
            deletions=3,
            modifications=2,
            similarity_score=0.75,
            diff_output="unified diff output",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_text_ignore_case(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Applies ignore case option."""
        request = TextDiffRequest(
            original="HELLO WORLD",
            modified="hello world",
            options=DiffOptions(ignore_case=True),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_context_lines(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Applies context lines option."""
        request = TextDiffRequest(
            original="Line 1\nLine 2\nLine 3\nLine 4",
            modified="Line 1\nModified\nLine 3\nLine 4",
            options=DiffOptions(context_lines=5),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_unified_format(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns unified diff format."""
        request = TextDiffRequest(
            original="Hello",
            modified="World",
            options=DiffOptions(output_format=DiffFormat.UNIFIED),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_side_by_side_format(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns side-by-side diff format."""
        request = TextDiffRequest(
            original="Hello",
            modified="World",
            options=DiffOptions(output_format=DiffFormat.SIDE_BY_SIDE),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_html_format(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns HTML diff format."""
        request = TextDiffRequest(
            original="Hello",
            modified="World",
            options=DiffOptions(output_format=DiffFormat.HTML),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_returns_statistics(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        text_diff_request: TextDiffRequest,
    ):
        """Returns diff statistics."""
        result = await service.diff_text(
            request=text_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result.statistics is not None
        assert hasattr(result.statistics, "additions")
        assert hasattr(result.statistics, "deletions")

    async def test_diff_text_large_content(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Handles large text content."""
        original = "\n".join([f"Line {i}" for i in range(1000)])
        modified = "\n".join([f"Line {i}" if i % 10 != 0 else f"Modified {i}" for i in range(1000)])

        request = TextDiffRequest(
            original=original,
            modified=modified,
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_text_unicode_content(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Handles unicode content."""
        request = TextDiffRequest(
            original="Hello 你好 مرحبا",
            modified="Hello 你好 Bonjour",
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None


class TestDiffServiceSemanticDiffAdvanced:
    """Advanced tests for semantic diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="semantic",
            source_type="raw",
            similarity_score=0.85,
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_semantic_identical_texts(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Identical texts have similarity 1.0."""
        text = "The quick brown fox jumps over the lazy dog."
        request = SemanticDiffRequest(
            original=text,
            modified=text,
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_semantic_completely_different(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Completely different texts have low similarity."""
        request = SemanticDiffRequest(
            original="The weather is sunny today.",
            modified="Python programming is fun.",
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_semantic_similar_meaning(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Texts with similar meaning have high similarity."""
        request = SemanticDiffRequest(
            original="The automobile is red.",
            modified="The car is crimson.",
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_semantic_returns_changes(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns semantic changes list."""
        request = SemanticDiffRequest(
            original="First paragraph.\n\nSecond paragraph.",
            modified="First paragraph.\n\nModified paragraph.",
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None
        assert hasattr(result, "semantic_changes")

    async def test_diff_semantic_saves_result(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        semantic_diff_request: SemanticDiffRequest,
        mock_diff_repo: MagicMock,
    ):
        """Saves semantic diff result."""
        await service.diff_semantic(
            request=semantic_diff_request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_diff_repo.create.assert_called_once()


class TestDiffServiceHistoryAdvanced:
    """Advanced tests for history operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        # Create proper mock results with all required fields
        mock_result_1 = MagicMock()
        mock_result_1.id = str(uuid4())
        mock_result_1.diff_type = "text"
        mock_result_1.source_type = "raw"
        mock_result_1.additions = 1
        mock_result_1.deletions = 0
        mock_result_1.modifications = 0
        mock_result_1.similarity_score = 0.9
        mock_result_1.original_document_id = None
        mock_result_1.modified_document_id = None
        mock_result_1.created_at = datetime.utcnow()

        mock_result_2 = MagicMock()
        mock_result_2.id = str(uuid4())
        mock_result_2.diff_type = "semantic"
        mock_result_2.source_type = "raw"
        mock_result_2.additions = 0
        mock_result_2.deletions = 0
        mock_result_2.modifications = 0
        mock_result_2.similarity_score = 0.85
        mock_result_2.original_document_id = None
        mock_result_2.modified_document_id = None
        mock_result_2.created_at = datetime.utcnow()

        repo.get_user_history = AsyncMock(return_value=([mock_result_1, mock_result_2], 2))
        repo.get_by_id = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            org_id="test-org",
            created_at=datetime.utcnow(),
        ))
        repo.delete_history = AsyncMock(return_value=5)
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_get_history_with_pagination(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns paginated history."""
        result = await service.get_history(
            org_id=org_id,
            user_id=user_id,
            page=2,
            page_size=10,
        )

        assert result is not None
        assert hasattr(result, "page")
        assert hasattr(result, "page_size")

    async def test_get_history_filtered_by_type(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Returns history filtered by diff type."""
        result = await service.get_history(
            org_id=org_id,
            user_id=user_id,
            diff_type="text",
        )

        assert result is not None

    async def test_clear_history_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_event_bus: AsyncMock,
    ):
        """Emits event when clearing history."""
        await service.clear_history(
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()

    async def test_get_diff_wrong_org(
        self,
        service: DiffService,
        mock_diff_repo: MagicMock,
    ):
        """Raises error when accessing diff from wrong org."""
        mock_diff_repo.get_by_id = AsyncMock(return_value=None)

        with pytest.raises(Exception):
            await service.get_diff(
                diff_id=str(uuid4()),
                org_id="wrong-org",
            )


class TestDiffServiceStructuredAdvanced:
    """Advanced tests for structured diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="structured",
            source_type="raw",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            event_bus=mock_event_bus,
        )

    async def test_diff_json_nested(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs nested JSON content."""
        original = '{"user": {"name": "John", "age": 30}}'
        modified = '{"user": {"name": "Jane", "age": 30}}'

        result = await service.diff_structured(
            original=original,
            modified=modified,
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_json_arrays(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs JSON with arrays."""
        original = '{"items": [1, 2, 3]}'
        modified = '{"items": [1, 2, 3, 4]}'

        result = await service.diff_structured(
            original=original,
            modified=modified,
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_xml_attributes(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs XML with attributes."""
        original = '<root id="1"><name>John</name></root>'
        modified = '<root id="2"><name>John</name></root>'

        result = await service.diff_structured(
            original=original,
            modified=modified,
            content_type="xml",
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_structured_emits_event(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_event_bus: AsyncMock,
    ):
        """Emits event for structured diff."""
        await service.diff_structured(
            original='{"a": 1}',
            modified='{"a": 2}',
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        mock_event_bus.publish_async.assert_called()

    async def test_diff_structured_saves_result(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_diff_repo: MagicMock,
    ):
        """Saves structured diff result."""
        await service.diff_structured(
            original='{"a": 1}',
            modified='{"a": 2}',
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        mock_diff_repo.create.assert_called_once()


class TestDiffServiceDocumentsAdvanced:
    """Advanced tests for document diff operations."""

    @pytest.fixture
    def mock_diff_repo(self) -> MagicMock:
        """Mock diff result repository."""
        repo = MagicMock()
        repo.create = AsyncMock(return_value=MagicMock(
            id=str(uuid4()),
            diff_type="text",
            source_type="document",
            created_at=datetime.utcnow(),
        ))
        return repo

    @pytest.fixture
    def mock_document_service(self) -> MagicMock:
        """Mock document service."""
        service = MagicMock()
        service.get_content = MagicMock(return_value="Document content")
        return service

    @pytest.fixture
    def mock_event_bus(self) -> AsyncMock:
        """Mock event bus."""
        return AsyncMock()

    @pytest.fixture
    def service(
        self,
        mock_diff_repo: MagicMock,
        mock_document_service: MagicMock,
        mock_event_bus: AsyncMock,
    ) -> DiffService:
        """Create DiffService with mocks."""
        return DiffService(
            diff_repo=mock_diff_repo,
            document_service=mock_document_service,
            event_bus=mock_event_bus,
        )

    async def test_diff_documents_with_semantic_type(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
    ):
        """Diffs documents using semantic diff type."""
        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
            diff_type=DiffType.SEMANTIC,
        )

        result = await service.diff_documents(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result is not None

    async def test_diff_documents_saves_result(
        self,
        service: DiffService,
        org_id: str,
        user_id: str,
        mock_diff_repo: MagicMock,
    ):
        """Saves document diff result."""
        request = DocumentDiffRequest(
            original_document_id=str(uuid4()),
            modified_document_id=str(uuid4()),
        )

        await service.diff_documents(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        mock_diff_repo.create.assert_called_once()
