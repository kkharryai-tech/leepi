"""
Integration tests for the Diff module.

Tests the complete flow from API to database.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock, patch
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession

from app.features.diff.service import DiffService
from app.features.diff.repository import DiffResultRepository, DiffSessionRepository
from app.features.diff.engines import TextDiffEngine, SemanticDiffEngine, StructuredDiffEngine
from app.features.diff.schemas import (
    TextDiffRequest,
    SemanticDiffRequest,
    DiffOptions,
    DiffFormat,
)


class TestTextDiffIntegration:
    """Integration tests for text diff."""

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        """Create mock database session."""
        session = AsyncMock(spec=AsyncSession)
        session.add = MagicMock()
        session.commit = AsyncMock()
        session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, 'id', str(uuid4())))
        return session

    @pytest.fixture
    def service(self, mock_session: MagicMock) -> DiffService:
        """Create service with real engines."""
        repo = DiffResultRepository(mock_session)
        event_bus = AsyncMock()

        return DiffService(
            diff_repo=repo,
            event_bus=event_bus,
            text_engine=TextDiffEngine(),
            semantic_engine=SemanticDiffEngine(),
            structured_engine=StructuredDiffEngine(),
        )

    async def test_full_text_diff_flow(
        self,
        service: DiffService,
        sample_original_text: str,
        sample_modified_text: str,
    ):
        """Test complete text diff flow."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = TextDiffRequest(
            original=sample_original_text,
            modified=sample_modified_text,
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        # Verify result structure
        assert result.diff_id is not None
        assert result.diff_output is not None
        assert result.statistics is not None
        assert result.statistics.additions >= 0
        assert result.statistics.deletions >= 0

    async def test_text_diff_with_options(
        self,
        service: DiffService,
    ):
        """Test text diff with various options."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = TextDiffRequest(
            original="Hello   World",
            modified="Hello World",
            options=DiffOptions(
                ignore_whitespace=True,
                context_lines=5,
                output_format=DiffFormat.UNIFIED,
            ),
        )

        result = await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        # With ignore_whitespace, should be no changes
        assert result.statistics.total_changes == 0

    async def test_text_diff_emits_event(
        self,
        service: DiffService,
    ):
        """Test that event is emitted."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = TextDiffRequest(
            original="Hello",
            modified="World",
        )

        await service.diff_text(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        # Verify event was published
        service._event_bus.publish_async.assert_called_once()


class TestSemanticDiffIntegration:
    """Integration tests for semantic diff."""

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        """Create mock database session."""
        session = AsyncMock(spec=AsyncSession)
        session.add = MagicMock()
        session.commit = AsyncMock()
        session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, 'id', str(uuid4())))
        return session

    @pytest.fixture
    def service(self, mock_session: MagicMock) -> DiffService:
        """Create service with real engines."""
        repo = DiffResultRepository(mock_session)
        event_bus = AsyncMock()

        return DiffService(
            diff_repo=repo,
            event_bus=event_bus,
            text_engine=TextDiffEngine(),
            semantic_engine=SemanticDiffEngine(),
            structured_engine=StructuredDiffEngine(),
        )

    async def test_full_semantic_diff_flow(
        self,
        service: DiffService,
    ):
        """Test complete semantic diff flow."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        request = SemanticDiffRequest(
            original="The quick brown fox jumps over the lazy dog.",
            modified="A fast brown fox leaps over a sleepy dog.",
            similarity_threshold=0.7,
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        # Verify result structure
        assert result.diff_id is not None
        assert 0 <= result.similarity_score <= 1

    async def test_semantic_diff_identical_texts(
        self,
        service: DiffService,
    ):
        """Identical texts have similarity of 1.0."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        text = "The quick brown fox."
        request = SemanticDiffRequest(
            original=text,
            modified=text,
        )

        result = await service.diff_semantic(
            request=request,
            org_id=org_id,
            user_id=user_id,
        )

        assert result.similarity_score == 1.0


class TestStructuredDiffIntegration:
    """Integration tests for structured diff."""

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        """Create mock database session."""
        session = AsyncMock(spec=AsyncSession)
        session.add = MagicMock()
        session.commit = AsyncMock()
        session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, 'id', str(uuid4())))
        return session

    @pytest.fixture
    def service(self, mock_session: MagicMock) -> DiffService:
        """Create service with real engines."""
        repo = DiffResultRepository(mock_session)
        event_bus = AsyncMock()

        return DiffService(
            diff_repo=repo,
            event_bus=event_bus,
            text_engine=TextDiffEngine(),
            semantic_engine=SemanticDiffEngine(),
            structured_engine=StructuredDiffEngine(),
        )

    async def test_json_diff_flow(
        self,
        service: DiffService,
        json_original: str,
        json_modified: str,
    ):
        """Test complete JSON diff flow."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        result = await service.diff_structured(
            original=json_original,
            modified=json_modified,
            content_type="json",
            org_id=org_id,
            user_id=user_id,
        )

        # Verify result structure
        assert result.diff_id is not None
        assert result.statistics is not None
        assert len(result.changes) > 0

    async def test_xml_diff_flow(
        self,
        service: DiffService,
    ):
        """Test complete XML diff flow."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        original = "<root><name>John</name></root>"
        modified = "<root><name>Jane</name><age>30</age></root>"

        result = await service.diff_structured(
            original=original,
            modified=modified,
            content_type="xml",
            org_id=org_id,
            user_id=user_id,
        )

        # Verify result structure
        assert result.diff_id is not None
        assert result.statistics.total_changes > 0


class TestHistoryIntegration:
    """Integration tests for history operations."""

    @pytest.fixture
    def mock_session(self) -> AsyncMock:
        """Create mock database session."""
        session = AsyncMock(spec=AsyncSession)
        session.add = MagicMock()
        session.commit = AsyncMock()
        session.refresh = AsyncMock(side_effect=lambda obj: setattr(obj, 'id', str(uuid4())))

        # Mock for history queries - separate results for count and data queries
        mock_count_result = MagicMock()
        mock_count_result.scalar_one.return_value = 0
        mock_data_result = MagicMock()
        mock_data_result.scalars.return_value.all.return_value = []
        session.execute = AsyncMock(side_effect=[mock_count_result, mock_data_result])

        return session

    @pytest.fixture
    def service(self, mock_session: MagicMock) -> DiffService:
        """Create service with real engines."""
        repo = DiffResultRepository(mock_session)
        event_bus = AsyncMock()

        return DiffService(
            diff_repo=repo,
            event_bus=event_bus,
        )

    async def test_get_empty_history(
        self,
        service: DiffService,
    ):
        """Test getting empty history."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        result = await service.get_history(
            org_id=org_id,
            user_id=user_id,
        )

        assert result.items == []
        assert result.total == 0

    async def test_clear_history(
        self,
        service: DiffService,
        mock_session: AsyncMock,
    ):
        """Test clearing history."""
        org_id = str(uuid4())
        user_id = str(uuid4())

        # Mock delete result
        mock_result = MagicMock()
        mock_result.rowcount = 5
        mock_session.execute = AsyncMock(return_value=mock_result)

        deleted = await service.clear_history(
            org_id=org_id,
            user_id=user_id,
        )

        assert deleted == 5


class TestEnginePerformance:
    """Performance tests for diff engines."""

    def test_text_engine_large_file(
        self,
        large_original_text: str,
        large_modified_text: str,
    ):
        """Test text engine with large files."""
        import time

        engine = TextDiffEngine()

        start = time.time()
        result = engine.diff(large_original_text, large_modified_text)
        elapsed = time.time() - start

        # Should complete within 5 seconds
        assert elapsed < 5.0
        assert result["diff_output"] is not None

    def test_semantic_engine_performance(self):
        """Test semantic engine performance."""
        import time

        engine = SemanticDiffEngine()

        # Create moderate-sized text
        original = "\n\n".join([f"Paragraph {i} with content." for i in range(50)])
        modified = "\n\n".join([f"Paragraph {i} changed." if i % 5 == 0 else f"Paragraph {i} with content." for i in range(50)])

        start = time.time()
        result = engine.diff(original, modified)
        elapsed = time.time() - start

        # Should complete within 5 seconds
        assert elapsed < 5.0
        assert result["similarity_score"] is not None


class TestEdgeCases:
    """Edge case tests."""

    def test_empty_texts(self):
        """Test with empty texts."""
        engine = TextDiffEngine()

        result = engine.diff("", "")

        assert result["additions"] == 0
        assert result["deletions"] == 0
        assert result["similarity_score"] == 1.0

    def test_unicode_handling(
        self,
        unicode_original_text: str,
        unicode_modified_text: str,
    ):
        """Test unicode handling."""
        engine = TextDiffEngine()

        result = engine.diff(unicode_original_text, unicode_modified_text)

        # Should handle unicode without error
        assert result is not None
        assert result["diff_output"] is not None

    def test_large_json_structure(self):
        """Test with large JSON structure."""
        import json

        engine = StructuredDiffEngine()

        # Create large nested structure
        original = {"level1": {f"key{i}": {"nested": i} for i in range(100)}}
        modified = {"level1": {f"key{i}": {"nested": i + 1 if i % 10 == 0 else i} for i in range(100)}}

        result = engine.diff(
            json.dumps(original),
            json.dumps(modified),
            content_type="json",
        )

        assert result is not None
        assert result["statistics"]["total_changes"] > 0
