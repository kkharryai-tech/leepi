"""
TDD tests for MetaQueryHandler.

Run these BEFORE implementing meta_query_handler.py — they should all fail (RED).
After implementation they should all pass (GREEN).

Tests cover:
  - LLM filter extraction (mock fast_llm)
  - Response formatters: count, list, stats, recent
  - Edge cases: 0 results → None (RAG fallback), others filter
"""
import os
# Set required env vars before any app imports trigger settings validation
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://test:test@localhost/test")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from datetime import datetime, timezone
from uuid import uuid4


# ── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def mock_fast_llm():
    """Mock LLM provider (8b-instant) for filter extraction."""
    llm = AsyncMock()
    llm.generate = AsyncMock()
    return llm


@pytest.fixture
def mock_doc_repo():
    """Mock document repository."""
    repo = AsyncMock()
    repo.get_stats = AsyncMock()
    repo.list = AsyncMock()
    return repo


def _make_doc(title: str, file_type: str = "pdf", status: str = "completed",
              created_by_id: str = None, created_at: datetime = None):
    """Helper to create a fake document dict (repo returns dicts or models)."""
    return MagicMock(
        title=title,
        file_type=file_type,
        status=status,
        created_by_id=created_by_id or str(uuid4()),
        created_at=created_at or datetime(2025, 1, 5, tzinfo=timezone.utc),
    )


def _make_stats(**kwargs):
    """Helper to build a stats response dict."""
    defaults = {
        "total_documents": 7,
        "total_chunks": 1842,
        "total_size_bytes": 47_400_000,
        "by_status": {"completed": 5, "processing": 2, "failed": 0},
        "by_file_type": {"pdf": 3, "docx": 4},
    }
    defaults.update(kwargs)
    return defaults


def _make_list_result(items, total=None):
    """Helper for (items, total) tuple returned by doc_repo.list."""
    return (items, total if total is not None else len(items))


# ── LLM extraction tests ─────────────────────────────────────────────────────


class TestLLMFilterExtraction:
    """Tests for the LLM-based filter extraction inside handle_meta_query."""

    async def _run_extraction(self, mock_fast_llm, query, llm_json):
        """Helper: configure LLM mock and call extract_filters (if exported)."""
        from app.business.chat.meta_query_handler import extract_filters

        response = MagicMock()
        response.content = llm_json
        mock_fast_llm.generate.return_value = response

        return await extract_filters(query, mock_fast_llm)

    @pytest.mark.asyncio
    async def test_count_action_extracted_for_how_many_query(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "how many docs do I have",
            '{"action": "count", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}',
        )
        assert result["action"] == "count"
        assert result["filters"]["file_type"] is None

    @pytest.mark.asyncio
    async def test_list_action_extracted_for_show_all_files(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "show me all my files",
            '{"action": "list", "filters": {"file_type": null, "status": null, "created_by": "self", "search_term": null}}',
        )
        assert result["action"] == "list"
        assert result["filters"]["created_by"] == "self"

    @pytest.mark.asyncio
    async def test_created_by_others_for_someone_else_query(self, mock_fast_llm):
        """The key edge case from the original bug report."""
        result = await self._run_extraction(
            mock_fast_llm,
            "what file did someone else add",
            '{"action": "list", "filters": {"file_type": null, "status": null, "created_by": "others", "search_term": null}}',
        )
        assert result["filters"]["created_by"] == "others"

    @pytest.mark.asyncio
    async def test_file_type_filter_extracted_for_pdf_count(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "how many PDFs do I have",
            '{"action": "count", "filters": {"file_type": "pdf", "status": null, "created_by": null, "search_term": null}}',
        )
        assert result["filters"]["file_type"] == "pdf"

    @pytest.mark.asyncio
    async def test_status_filter_extracted_for_failed_docs(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "show me documents that failed",
            '{"action": "list", "filters": {"file_type": null, "status": "failed", "created_by": null, "search_term": null}}',
        )
        assert result["filters"]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_recent_action_extracted_for_latest_query(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "what did I upload recently",
            '{"action": "recent", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}',
        )
        assert result["action"] == "recent"

    @pytest.mark.asyncio
    async def test_stats_action_extracted_for_storage_query(self, mock_fast_llm):
        result = await self._run_extraction(
            mock_fast_llm,
            "how much storage am I using",
            '{"action": "stats", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}',
        )
        assert result["action"] == "stats"

    @pytest.mark.asyncio
    async def test_extraction_failure_returns_none(self, mock_fast_llm):
        """LLM returning invalid JSON must not crash — returns None for RAG fallback."""
        from app.business.chat.meta_query_handler import extract_filters

        mock_fast_llm.generate.side_effect = RuntimeError("LLM timeout")
        result = await extract_filters("how many docs do I have", mock_fast_llm)
        assert result is None


# ── Count formatter tests ────────────────────────────────────────────────────


class TestCountFormatter:
    """Tests for the count response formatter."""

    @pytest.mark.asyncio
    async def test_count_returns_correct_total(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.get_stats.return_value = _make_stats(total_documents=7)
        response = MagicMock()
        response.content = '{"action": "count", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "how many docs do I have", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "7" in result

    @pytest.mark.asyncio
    async def test_count_zero_returns_none_for_rag_fallback(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        """0 total documents → return None so orchestrator can fall back to RAG."""
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.get_stats.return_value = _make_stats(
            total_documents=0,
            by_status={"completed": 0, "processing": 0, "failed": 0},
            by_file_type={},
        )
        response = MagicMock()
        response.content = '{"action": "count", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "how many docs do I have", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_count_with_pdf_filter_shows_pdf_count(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.get_stats.return_value = _make_stats(
            total_documents=7, by_file_type={"pdf": 3, "docx": 4}
        )
        response = MagicMock()
        response.content = '{"action": "count", "filters": {"file_type": "pdf", "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "how many PDFs do I have", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "3" in result

    @pytest.mark.asyncio
    async def test_count_with_failed_status_filter(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.get_stats.return_value = _make_stats(
            total_documents=7,
            by_status={"completed": 5, "processing": 2, "failed": 3},
        )
        response = MagicMock()
        response.content = '{"action": "count", "filters": {"file_type": null, "status": "failed", "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "how many documents failed to upload", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "3" in result


# ── List formatter tests ─────────────────────────────────────────────────────


class TestListFormatter:
    """Tests for the list response formatter."""

    @pytest.mark.asyncio
    async def test_list_includes_document_titles(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        docs = [_make_doc("RAG Research Paper"), _make_doc("Q4 Report")]
        mock_doc_repo.list.return_value = _make_list_result(docs, total=2)
        response = MagicMock()
        response.content = '{"action": "list", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "list my documents", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "RAG Research Paper" in result
        assert "Q4 Report" in result

    @pytest.mark.asyncio
    async def test_list_returns_none_when_filtered_results_empty(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        """Empty filtered list → None to allow RAG fallback."""
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.list.return_value = _make_list_result([], total=0)
        response = MagicMock()
        response.content = '{"action": "list", "filters": {"file_type": "pdf", "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "show me my PDF files", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is None

    @pytest.mark.asyncio
    async def test_list_truncates_at_20_with_more_suffix(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        docs = [_make_doc(f"Doc {i}") for i in range(20)]
        mock_doc_repo.list.return_value = _make_list_result(docs, total=35)
        response = MagicMock()
        response.content = '{"action": "list", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "list all my documents", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "more" in result.lower() or "15" in result  # 35 - 20 = 15 more

    @pytest.mark.asyncio
    async def test_list_others_passes_exclude_user_id_to_repo(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        """'others' filter must pass exclude_user_id to repo, not return self's docs."""
        from app.business.chat.meta_query_handler import handle_meta_query
        from app.business.documents.schemas import DocumentListRequest

        docs = [_make_doc("Team Report")]
        mock_doc_repo.list.return_value = _make_list_result(docs, total=1)
        response = MagicMock()
        response.content = f'{{"action": "list", "filters": {{"file_type": null, "status": null, "created_by": "others", "search_term": null}}}}'
        mock_fast_llm.generate.return_value = response

        await handle_meta_query(
            "what file did someone else add", org_id, user_id, mock_doc_repo, mock_fast_llm
        )

        # Verify exclude_user_id was passed in the DocumentListRequest to list()
        call_args = mock_doc_repo.list.call_args
        list_request = call_args[0][1] if call_args[0] else call_args[1].get("filters")
        if list_request is None:
            # Might be positional
            list_request = call_args[0][1]
        assert hasattr(list_request, "exclude_user_id")
        assert list_request.exclude_user_id == user_id


# ── Stats formatter tests ────────────────────────────────────────────────────


class TestStatsFormatter:
    """Tests for the stats response formatter."""

    @pytest.mark.asyncio
    async def test_stats_response_includes_human_readable_size(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.get_stats.return_value = _make_stats(
            total_documents=12, total_size_bytes=47_400_000  # ~47.4 MB
        )
        response = MagicMock()
        response.content = '{"action": "stats", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "document statistics", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        # Should contain a size with unit (MB/KB/GB)
        assert any(unit in result for unit in ("MB", "KB", "GB", "bytes"))
        # Should contain total count
        assert "12" in result

    @pytest.mark.asyncio
    async def test_stats_human_readable_size_formats_correctly(self):
        """Unit test for the size formatter utility directly (binary 1024-based units)."""
        from app.business.chat.meta_query_handler import _format_size

        # 47,400,000 / 1024 / 1024 = 45.2 MB (binary)
        assert "45.2 MB" == _format_size(47_400_000)
        assert "1.0 KB" == _format_size(1024)
        assert "1.0 GB" == _format_size(1_073_741_824)
        assert "512 B" == _format_size(512)


# ── Recent formatter tests ───────────────────────────────────────────────────


class TestRecentFormatter:
    """Tests for the recent uploads response formatter."""

    @pytest.mark.asyncio
    async def test_recent_shows_5_latest_documents(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        docs = [_make_doc(f"Recent Doc {i}", status="completed") for i in range(5)]
        mock_doc_repo.list.return_value = _make_list_result(docs, total=5)
        response = MagicMock()
        response.content = '{"action": "recent", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "what did I upload recently", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        assert "Recent Doc 0" in result

    @pytest.mark.asyncio
    async def test_recent_shows_processing_label_for_non_ready_docs(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        docs = [
            _make_doc("New Report", status="processing"),
            _make_doc("Old Report", status="completed"),
        ]
        mock_doc_repo.list.return_value = _make_list_result(docs, total=2)
        response = MagicMock()
        response.content = '{"action": "recent", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "my latest documents", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is not None
        # Non-completed docs should be labelled
        assert "processing" in result.lower() or "⏳" in result

    @pytest.mark.asyncio
    async def test_recent_returns_none_when_no_docs(
        self, mock_doc_repo, mock_fast_llm, org_id, user_id
    ):
        from app.business.chat.meta_query_handler import handle_meta_query

        mock_doc_repo.list.return_value = _make_list_result([], total=0)
        response = MagicMock()
        response.content = '{"action": "recent", "filters": {"file_type": null, "status": null, "created_by": null, "search_term": null}}'
        mock_fast_llm.generate.return_value = response

        result = await handle_meta_query(
            "newest documents", org_id, user_id, mock_doc_repo, mock_fast_llm
        )
        assert result is None
