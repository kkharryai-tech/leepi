"""
Tests verifying deprecated RAG feedback system is fully removed.

The RAG feedback path (POST /rag/feedback) was deprecated in favor of the
unified chat feedback endpoint (POST /chat/messages/{id}/feedback).
The RAGService.submit_feedback() method had known bugs:
- Missing await on get_by_id() (line 1442)
- Undefined feedback_type variable (line 1470)

These tests verify ALL RAG feedback artifacts are removed while
chat and search feedback systems remain intact.

TDD RED phase: These tests should FAIL before removal, PASS after.
"""

import inspect


class TestRAGFeedbackRemoval:
    """Verify all deprecated RAG feedback code is removed."""

    def test_no_submit_feedback_on_iragservice_protocol(self):
        """IRAGService protocol should not define submit_feedback."""
        from app.business.rag.service import IRAGService

        assert not hasattr(IRAGService, "submit_feedback"), (
            "IRAGService.submit_feedback is deprecated — remove from protocol"
        )

    def test_no_submit_feedback_on_ragservice(self):
        """RAGService should not have submit_feedback method."""
        from app.business.rag.service import RAGService

        assert not hasattr(RAGService, "submit_feedback"), (
            "RAGService.submit_feedback is deprecated and has known bugs — remove it"
        )

    def test_no_rag_feedback_request_in_schemas(self):
        """RAGFeedbackRequest should not exist in rag.schemas."""
        import app.business.rag.schemas as schemas

        assert not hasattr(schemas, "RAGFeedbackRequest"), (
            "RAGFeedbackRequest is dead code — remove from schemas"
        )

    def test_no_rag_feedback_received_in_events(self):
        """RAGFeedbackReceived should not exist in rag.events."""
        import app.business.rag.events as events

        assert not hasattr(events, "RAGFeedbackReceived"), (
            "RAGFeedbackReceived is dead code — remove from events"
        )

    def test_no_rag_feedback_repository_in_repository(self):
        """RAGFeedbackRepository should not exist in rag.repository."""
        import app.business.rag.repository as repository

        assert not hasattr(repository, "RAGFeedbackRepository"), (
            "RAGFeedbackRepository is dead code — remove from repository"
        )

    def test_no_feedback_endpoint_in_router_source(self):
        """Router source should not contain deprecated /feedback endpoint."""
        with open("app/business/rag/router.py", "r") as f:
            source = f.read()

        assert "RAGFeedbackRequest" not in source, (
            "RAGFeedbackRequest import should be removed from router"
        )
        assert 'deprecated=True' not in source or '/feedback' not in source, (
            "Deprecated /feedback endpoint should be removed from router"
        )

    def test_no_rag_feedback_received_in_analytics(self):
        """Analytics events should not reference RAGFeedbackReceived."""
        with open("app/observability/analytics/events.py", "r") as f:
            source = f.read()

        assert "RAGFeedbackReceived" not in source, (
            "RAGFeedbackReceived should be removed from analytics event handlers"
        )

    def test_chat_feedback_still_exists(self):
        """Chat feedback (active system) must NOT be affected."""
        from app.business.chat.service import ChatService

        assert hasattr(ChatService, "submit_feedback"), (
            "ChatService.submit_feedback is the ACTIVE feedback system — must NOT be removed"
        )

    def test_search_feedback_still_exists(self):
        """Search feedback must NOT be affected."""
        from app.business.search.service import SearchService

        assert hasattr(SearchService, "submit_feedback"), (
            "SearchService.submit_feedback is active — must NOT be removed"
        )
