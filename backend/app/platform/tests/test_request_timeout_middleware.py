"""Tests for RequestTimeoutMiddleware skip prefixes.

Verifies that long-running endpoints (chat REST, workflow generation) are
excluded from the 90s timeout, while normal endpoints remain protected.
"""

import pytest
from app.main import RequestTimeoutMiddleware


class TestRequestTimeoutSkipPrefixes:
    """Verify SKIP_PREFIXES includes all long-running endpoint paths."""

    def _is_skipped(self, path: str) -> bool:
        """Check if a path would be skipped by the middleware."""
        for prefix in RequestTimeoutMiddleware.SKIP_PREFIXES:
            if path.startswith(prefix):
                return True
        return False

    # ── Endpoints that SHOULD be skipped (long-running / streaming) ──

    def test_health_is_skipped(self) -> None:
        assert self._is_skipped("/health")

    def test_chat_ws_is_skipped(self) -> None:
        assert self._is_skipped("/api/v1/chat/ws/client-123")

    def test_rag_query_stream_is_skipped(self) -> None:
        assert self._is_skipped("/api/v1/rag/query_stream")

    def test_chat_sessions_messages_is_skipped(self) -> None:
        """Chat REST POST does inline RAG — can take 30s+."""
        assert self._is_skipped(
            "/api/v1/chat/sessions/abc-123/messages"
        )

    def test_chat_sessions_list_is_skipped(self) -> None:
        assert self._is_skipped("/api/v1/chat/sessions")

    def test_workflow_generate_is_skipped(self) -> None:
        """Workflow generation does sync LLM calls — can take 60s+."""
        assert self._is_skipped("/api/v1/workflows/generate")

    def test_workflow_generate_and_run_is_skipped(self) -> None:
        assert self._is_skipped("/api/v1/workflows/generate-and-run")

    # ── Endpoints that should NOT be skipped (normal timeout applies) ──

    def test_documents_not_skipped(self) -> None:
        assert not self._is_skipped("/api/v1/documents")

    def test_search_not_skipped(self) -> None:
        assert not self._is_skipped("/api/v1/search")

    def test_admin_not_skipped(self) -> None:
        assert not self._is_skipped("/api/v1/admin/orgs")

    def test_auth_not_skipped(self) -> None:
        assert not self._is_skipped("/api/v1/auth/login")

    # ── Configuration ──

    def test_timeout_is_90_seconds(self) -> None:
        assert RequestTimeoutMiddleware.TIMEOUT_SECONDS == 90
