"""Tests for document readiness utility (Phase 1 — document processing wait)."""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.features.agents.utils.document_readiness import (
    DocumentReadinessResult,
    await_documents_ready,
)


def _make_doc(status: str, doc_id: str = "doc-1") -> MagicMock:
    """Create a mock Document with the given status."""
    doc = MagicMock()
    doc.id = doc_id
    doc.status = status
    return doc


def _make_db_context_factory(doc_map: dict):
    """Create a db_context_factory that returns a session with mocked repo.

    Args:
        doc_map: {doc_id: Document mock} mapping. Can be a callable(doc_id) for
                 dynamic status transitions.
    """
    @asynccontextmanager
    async def factory():
        session = AsyncMock()
        yield session

    # We patch DocumentRepository inside the function, so we need a different approach.
    # Instead, we'll patch the import inside await_documents_ready.
    return factory, doc_map


class TestDocumentReadiness:
    """Tests for await_documents_ready()."""

    @pytest.mark.asyncio
    async def test_empty_document_list_returns_immediately(self):
        """No documents → immediate return with empty result."""
        factory = AsyncMock()
        result = await await_documents_ready(
            document_ids=[],
            org_id="org-1",
            db_context_factory=factory,
        )
        assert result.ready_ids == []
        assert result.failed_ids == []
        assert result.pending_ids == []
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_zero_max_wait_returns_pending(self):
        """max_wait_seconds=0 skips wait and returns all as pending."""
        factory = AsyncMock()
        result = await await_documents_ready(
            document_ids=["doc-1", "doc-2"],
            org_id="org-1",
            db_context_factory=factory,
            max_wait_seconds=0,
        )
        assert set(result.pending_ids) == {"doc-1", "doc-2"}
        assert result.timed_out is False
        assert result.ready_ids == []

    @pytest.mark.asyncio
    async def test_all_documents_completed_returns_immediately(self):
        """All docs already COMPLETED → immediate return, no sleep."""
        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            side_effect=lambda doc_id, org_id: _make_doc("completed", doc_id)
        )

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1", "doc-2"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert set(result.ready_ids) == {"doc-1", "doc-2"}
        assert result.failed_ids == []
        assert result.pending_ids == []
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_documents_failed_returns_failed_ids(self):
        """FAILED docs are categorized in failed_ids."""
        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            side_effect=lambda doc_id, org_id: _make_doc("failed", doc_id)
        )

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert result.failed_ids == ["doc-1"]
        assert result.ready_ids == []
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_document_not_found_treated_as_failed(self):
        """Document not found in DB → treated as failed."""
        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(return_value=None)

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-missing"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert result.failed_ids == ["doc-missing"]
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_timeout_returns_pending_ids(self):
        """Docs still PROCESSING at timeout → timed_out=True + pending_ids."""
        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            side_effect=lambda doc_id, org_id: _make_doc("processing", doc_id)
        )

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=0.05,  # 50ms timeout
                poll_interval_seconds=0.01,
            )

        assert result.timed_out is True
        assert "doc-1" in result.pending_ids

    @pytest.mark.asyncio
    async def test_mixed_completed_and_failed(self):
        """Mix of COMPLETED and FAILED docs categorized correctly."""
        def make_doc_by_id(doc_id, org_id):
            if doc_id == "doc-ok":
                return _make_doc("completed", doc_id)
            return _make_doc("failed", doc_id)

        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(side_effect=make_doc_by_id)

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-ok", "doc-bad"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert result.ready_ids == ["doc-ok"]
        assert result.failed_ids == ["doc-bad"]
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_transition_to_completed_within_timeout(self):
        """Doc transitions from PROCESSING → COMPLETED during polling."""
        call_count = 0

        def make_doc_transitioning(doc_id, org_id):
            nonlocal call_count
            call_count += 1
            if call_count <= 2:
                return _make_doc("processing", doc_id)
            return _make_doc("completed", doc_id)

        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(side_effect=make_doc_transitioning)

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert result.ready_ids == ["doc-1"]
        assert result.timed_out is False
        assert call_count >= 3

    @pytest.mark.asyncio
    async def test_db_error_during_poll_is_graceful(self):
        """DB error during polling does not crash — retries on next cycle."""
        call_count = 0

        @asynccontextmanager
        async def factory():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise Exception("DB connection lost")
            session = AsyncMock()
            yield session

        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            side_effect=lambda doc_id, org_id: _make_doc("completed", doc_id)
        )

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=5,
                poll_interval_seconds=0.01,
            )

        assert result.ready_ids == ["doc-1"]
        assert result.timed_out is False

    @pytest.mark.asyncio
    async def test_wait_time_ms_tracked(self):
        """wait_time_ms reflects actual elapsed time."""
        mock_repo = AsyncMock()
        mock_repo.get_by_id = AsyncMock(
            side_effect=lambda doc_id, org_id: _make_doc("completed", doc_id)
        )

        @asynccontextmanager
        async def factory():
            yield AsyncMock()

        with patch(
            "app.business.documents.repository.DocumentRepository",
            return_value=mock_repo,
        ):
            result = await await_documents_ready(
                document_ids=["doc-1"],
                org_id="org-1",
                db_context_factory=factory,
                max_wait_seconds=10,
                poll_interval_seconds=0.01,
            )

        assert result.wait_time_ms >= 0
        assert result.wait_time_ms < 5000  # Should be very fast for completed docs
