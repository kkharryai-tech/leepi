"""
Tests for PDF processing performance optimizations.

Covers:
- Per-step timing instrumentation in _process_document()
- Background document intelligence (non-blocking)
- DocLing threading configuration
- TableFormer fast mode setting
"""

import pytest
import time
from unittest.mock import AsyncMock, MagicMock, patch, call
from pathlib import Path
import tempfile

from app.business.documents.service import DocumentService
from app.business.documents.models import DocumentStatus
from app.business.documents.processors import ExtractedContent


class TestProcessingTimingInstrumentation:
    """Per-step timing should be logged for every document processing run."""

    @pytest.mark.asyncio
    async def test_timing_log_emitted_with_all_keys(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_storage_manager,
        mock_processor_factory,
        mock_event_bus,
        sample_document,
        sample_extracted_content,
        org_id,
    ):
        """_process_document should emit a structured timing log with per-step ms."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"Test content")
            temp_path = Path(f.name)

        mock_storage_manager.get_temp_path = AsyncMock(return_value=(temp_path, True))

        mock_processor = AsyncMock()
        mock_processor.extract = AsyncMock(return_value=sample_extracted_content)
        mock_processor_factory.get_processor = MagicMock(return_value=mock_processor)

        mock_chunk_repo.delete_by_document = AsyncMock(return_value=0)
        mock_chunk_repo.create_many = AsyncMock(return_value=[])

        with patch("app.business.documents.service.logger") as mock_logger:
            await document_service.process(
                document_id=sample_document.id,
                org_id=org_id,
            )

            # Find the timing log call
            timing_calls = [
                c for c in mock_logger.info.call_args_list
                if any("doc_processing_timing" in str(arg) for arg in c.args + tuple(c.kwargs.values()))
            ]
            assert len(timing_calls) >= 1, (
                f"Expected 'doc_processing_timing' log. Got calls: "
                f"{[str(c) for c in mock_logger.info.call_args_list]}"
            )

            # Verify all timing keys are present
            timing_call = timing_calls[0]
            kwargs = timing_call.kwargs
            expected_keys = [
                "extraction_ms",
                "chunking_ms",
                "indexing_ms",
                "intelligence_ms",
                "classification_ms",
                "total_ms",
            ]
            for key in expected_keys:
                assert key in kwargs, f"Missing timing key: {key}"
                assert isinstance(kwargs[key], int), f"{key} should be int, got {type(kwargs[key])}"
                assert kwargs[key] >= 0, f"{key} should be non-negative"

        if temp_path.exists():
            temp_path.unlink()

    @pytest.mark.asyncio
    async def test_timing_values_are_plausible(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_storage_manager,
        mock_processor_factory,
        mock_event_bus,
        sample_document,
        sample_extracted_content,
        org_id,
    ):
        """Total timing should be >= sum of individual steps (no negative values)."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"Test content")
            temp_path = Path(f.name)

        mock_storage_manager.get_temp_path = AsyncMock(return_value=(temp_path, True))

        mock_processor = AsyncMock()
        mock_processor.extract = AsyncMock(return_value=sample_extracted_content)
        mock_processor_factory.get_processor = MagicMock(return_value=mock_processor)

        mock_chunk_repo.delete_by_document = AsyncMock(return_value=0)
        mock_chunk_repo.create_many = AsyncMock(return_value=[])

        with patch("app.business.documents.service.logger") as mock_logger:
            await document_service.process(
                document_id=sample_document.id,
                org_id=org_id,
            )

            timing_calls = [
                c for c in mock_logger.info.call_args_list
                if any("doc_processing_timing" in str(arg) for arg in c.args + tuple(c.kwargs.values()))
            ]
            assert len(timing_calls) >= 1

            kwargs = timing_calls[0].kwargs
            step_sum = (
                kwargs.get("extraction_ms", 0)
                + kwargs.get("chunking_ms", 0)
                + kwargs.get("indexing_ms", 0)
                + kwargs.get("intelligence_ms", 0)
                + kwargs.get("classification_ms", 0)
            )
            assert kwargs["total_ms"] >= step_sum * 0.8, (
                f"Total {kwargs['total_ms']}ms should be >= ~sum of steps {step_sum}ms"
            )

        if temp_path.exists():
            temp_path.unlink()


class TestBackgroundDocumentIntelligence:
    """Document intelligence should run in background, not block processing."""

    @pytest.mark.asyncio
    async def test_intelligence_runs_in_background(
        self,
        document_service,
        mock_document_repo,
        mock_chunk_repo,
        mock_storage_manager,
        mock_processor_factory,
        mock_event_bus,
        sample_document,
        sample_extracted_content,
        org_id,
    ):
        """_process_document should NOT await _analyze_document_intelligence directly."""
        mock_document_repo.get_by_id = AsyncMock(return_value=sample_document)
        mock_document_repo.update = AsyncMock(return_value=sample_document)

        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
            f.write(b"Test content")
            temp_path = Path(f.name)

        mock_storage_manager.get_temp_path = AsyncMock(return_value=(temp_path, True))

        mock_processor = AsyncMock()
        mock_processor.extract = AsyncMock(return_value=sample_extracted_content)
        mock_processor_factory.get_processor = MagicMock(return_value=mock_processor)

        mock_chunk_repo.delete_by_document = AsyncMock(return_value=0)
        mock_chunk_repo.create_many = AsyncMock(return_value=[])

        with patch("app.business.documents.service.logger") as mock_logger:
            await document_service.process(
                document_id=sample_document.id,
                org_id=org_id,
            )

            # Check timing log — intelligence_ms should be 0 (background)
            timing_calls = [
                c for c in mock_logger.info.call_args_list
                if any("doc_processing_timing" in str(arg) for arg in c.args + tuple(c.kwargs.values()))
            ]
            if timing_calls:
                kwargs = timing_calls[0].kwargs
                # Background intelligence should report 0ms in the sync path
                assert kwargs.get("intelligence_ms", 0) == 0, (
                    f"Intelligence should be background (0ms), got {kwargs.get('intelligence_ms')}ms"
                )

        if temp_path.exists():
            temp_path.unlink()


class TestDocLingThreadingConfig:
    """DocLing should use ThreadedPdfPipelineOptions with configurable threads."""

    def test_settings_has_docling_num_threads(self):
        """Settings should expose DOCLING_NUM_THREADS."""
        from app.platform.config.settings import Settings
        settings = Settings()
        assert hasattr(settings, "DOCLING_NUM_THREADS")
        assert settings.DOCLING_NUM_THREADS == 4  # default

    def test_settings_has_docling_ocr_batch_size(self):
        """Settings should expose DOCLING_OCR_BATCH_SIZE."""
        from app.platform.config.settings import Settings
        settings = Settings()
        assert hasattr(settings, "DOCLING_OCR_BATCH_SIZE")
        assert settings.DOCLING_OCR_BATCH_SIZE == 4  # default

    def test_settings_table_mode_default_is_fast(self):
        """DOCLING_TABLE_MODE default should be 'fast' for performance."""
        from app.platform.config.settings import Settings
        settings = Settings()
        assert settings.DOCLING_TABLE_MODE == "fast"
