"""Tests for document intelligence wiring in DocumentService.

TDD RED phase: tests for _analyze_document_intelligence() and
_index_chunks() return value change.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch, PropertyMock

import pytest


@pytest.fixture
def mock_document():
    """Create a mock Document with writable attributes."""
    doc = MagicMock()
    doc.id = "doc-123"
    doc.org_id = "org-1"
    doc.created_by_id = "user-1"
    doc.auto_summary = None
    doc.detected_vertical = None
    doc.document_type = None
    return doc


@pytest.fixture
def mock_chunks():
    """Create mock DocumentChunks."""
    chunks = []
    for i in range(3):
        chunk = MagicMock()
        chunk.id = f"chunk-{i}"
        chunk.content = f"This is chunk {i} content about healthcare."
        chunk.is_parent = False
        chunks.append(chunk)
    return chunks


class TestAnalyzeDocumentIntelligence:
    """Test _analyze_document_intelligence() method."""

    @pytest.mark.asyncio
    async def test_analyze_document_intelligence_writes_to_document(
        self, mock_document, mock_chunks
    ):
        """Intelligence results should be written to the document model."""
        from app.features.intelligence.document_intelligence import DocumentIntelligenceResult

        mock_result = DocumentIntelligenceResult(
            summary="A healthcare document.",
            vertical="healthcare",
            document_type="medical_report",
        )

        with patch("app.business.documents.service.get_settings") as mock_settings, \
             patch("app.platform.llm.factory.get_llm_provider") as mock_get_llm, \
             patch("app.features.intelligence.document_intelligence.DocumentIntelligenceService") as MockSvc:

            mock_settings.return_value = MagicMock(
                enable_document_summarization=True,
                document_summary_model="llama-3.3-70b-versatile",
                document_summary_timeout_seconds=30,
                document_summary_max_input_chars=8000,
            )
            mock_svc_instance = AsyncMock()
            mock_svc_instance.analyze = AsyncMock(return_value=mock_result)
            MockSvc.return_value = mock_svc_instance

            # Import and call the method directly
            from app.business.documents.service import DocumentService
            service = MagicMock(spec=DocumentService)
            service._analyze_document_intelligence = DocumentService._analyze_document_intelligence.__get__(service)

            await service._analyze_document_intelligence(
                mock_document, mock_chunks, [{}] * 3
            )

            assert mock_document.auto_summary == "A healthcare document."
            assert mock_document.detected_vertical == "healthcare"
            assert mock_document.document_type == "medical_report"

    @pytest.mark.asyncio
    async def test_analyze_document_intelligence_flag_off_skips_llm(
        self, mock_document, mock_chunks
    ):
        """When feature flag is off, no LLM call should be made."""
        with patch("app.business.documents.service.get_settings") as mock_settings, \
             patch("app.platform.llm.factory.get_llm_provider") as mock_get_llm:

            mock_settings.return_value = MagicMock(
                enable_document_summarization=False,
            )

            from app.business.documents.service import DocumentService
            service = MagicMock(spec=DocumentService)
            service._analyze_document_intelligence = DocumentService._analyze_document_intelligence.__get__(service)

            await service._analyze_document_intelligence(
                mock_document, mock_chunks, [{}] * 3
            )

            mock_get_llm.assert_not_called()
            assert mock_document.auto_summary is None

    @pytest.mark.asyncio
    async def test_analyze_document_intelligence_timeout_logs_warning(
        self, mock_document, mock_chunks
    ):
        """Timeout should log warning but not crash pipeline."""
        with patch("app.business.documents.service.get_settings") as mock_settings, \
             patch("app.platform.llm.factory.get_llm_provider") as mock_get_llm, \
             patch("app.features.intelligence.document_intelligence.DocumentIntelligenceService") as MockSvc:

            mock_settings.return_value = MagicMock(
                enable_document_summarization=True,
                document_summary_model="test",
                document_summary_timeout_seconds=30,
                document_summary_max_input_chars=8000,
            )
            mock_svc_instance = AsyncMock()
            mock_svc_instance.analyze = AsyncMock(side_effect=asyncio.TimeoutError)
            MockSvc.return_value = mock_svc_instance

            from app.business.documents.service import DocumentService
            service = MagicMock(spec=DocumentService)
            service._analyze_document_intelligence = DocumentService._analyze_document_intelligence.__get__(service)

            # Should NOT raise
            await service._analyze_document_intelligence(
                mock_document, mock_chunks, [{}] * 3
            )

            # Document should remain unchanged
            assert mock_document.auto_summary is None

    @pytest.mark.asyncio
    async def test_analyze_document_intelligence_llm_error_logs_warning(
        self, mock_document, mock_chunks
    ):
        """LLM errors should log warning but not crash pipeline."""
        with patch("app.business.documents.service.get_settings") as mock_settings, \
             patch("app.platform.llm.factory.get_llm_provider") as mock_get_llm, \
             patch("app.features.intelligence.document_intelligence.DocumentIntelligenceService") as MockSvc:

            mock_settings.return_value = MagicMock(
                enable_document_summarization=True,
                document_summary_model="test",
                document_summary_timeout_seconds=30,
                document_summary_max_input_chars=8000,
            )
            mock_svc_instance = AsyncMock()
            mock_svc_instance.analyze = AsyncMock(side_effect=ValueError("LLM broke"))
            MockSvc.return_value = mock_svc_instance

            from app.business.documents.service import DocumentService
            service = MagicMock(spec=DocumentService)
            service._analyze_document_intelligence = DocumentService._analyze_document_intelligence.__get__(service)

            # Should NOT raise
            await service._analyze_document_intelligence(
                mock_document, mock_chunks, [{}] * 3
            )

            assert mock_document.auto_summary is None
