"""Tests for ChatReportService — the adapter between Chat models and ReportGenerator.

Tests cover: generate_session_report, auto_generate_report,
_generate_report_queries, request_chart, get_report_limits.
Uses mocked repos and ReportGenerator to isolate service logic.
"""

import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4
from datetime import datetime
from pathlib import Path

from app.business.chat.reports.service import ChatReportService
from app.business.chat.reports.schemas import (
    ChatGenerateReportRequest,
    ChatAutoReportRequest,
    ChatChartRequest,
)


@pytest.fixture
def mock_db():
    """Mocked async DB session."""
    db = AsyncMock()
    db.flush = AsyncMock()
    return db


@pytest.fixture
def service():
    """ChatReportService instance with mocked internals."""
    svc = ChatReportService()
    return svc


@pytest.fixture
def mock_session():
    """Create a mock ChatSession with typical fields."""
    session = MagicMock()
    session.id = str(uuid4())
    session.title = "Test Chat Session"
    session.message_count = 4
    session.total_tokens_used = 500
    session.settings_json = {"web_search_enabled": True}
    session.is_deleted = False
    session.org_id = "org-1"
    return session


@pytest.fixture
def mock_messages():
    """Create mock user+assistant message pairs with citations."""
    user_msg = MagicMock()
    user_msg.role = "user"
    user_msg.content = "What are the key findings?"
    user_msg.citations = []

    asst_msg = MagicMock()
    asst_msg.role = "assistant"
    asst_msg.content = "The key findings are: revenue grew 15% year-over-year..."
    asst_msg.citations = [
        {
            "type": "document",
            "document_title": "Q4 Report",
            "page_number": 12,
        },
        {
            "type": "web",
            "title": "Market Analysis 2025",
            "url": "https://example.com/market-analysis-2025-report-long-url-here",
        },
    ]

    return [user_msg, asst_msg]


class TestGenerateSessionReport:
    """Tests for generate_session_report method."""

    @pytest.mark.asyncio
    async def test_returns_report_response(self, service, mock_db, mock_session, mock_messages):
        """Happy path: session with messages -> ChatReportResponse with PDF."""
        fake_pdf_path = Path("/tmp/research_reports/test_report.pdf")

        with (
            patch.object(
                service, "_report_generator"
            ) as mock_gen,
            patch(
                "app.business.chat.reports.service.ChatSessionRepository"
            ) as MockSessionRepo,
            patch(
                "app.business.chat.reports.service.ChatMessageRepository"
            ) as MockMessageRepo,
        ):
            MockSessionRepo.return_value.get_by_id = AsyncMock(return_value=mock_session)
            MockMessageRepo.return_value.list_by_session = AsyncMock(return_value=mock_messages)
            mock_gen.generate_pdf_from_context = AsyncMock(return_value=fake_pdf_path)

            # Mock Path.exists() and stat()
            with patch.object(Path, "exists", return_value=True), patch.object(
                Path, "stat", return_value=MagicMock(st_size=5000)
            ):
                request = ChatGenerateReportRequest(title="My Report")
                result = await service.generate_session_report(
                    session_id=mock_session.id,
                    org_id="org-1",
                    request=request,
                    db=mock_db,
                )

            assert result.session_id == mock_session.id
            assert result.title == "My Report"
            assert result.file_size_bytes == 5000
            assert result.generation_time_ms >= 0
            assert result.report_id  # UUID string present

    @pytest.mark.asyncio
    async def test_session_not_found_raises(self, service, mock_db):
        """ValueError when session doesn't exist."""
        with patch(
            "app.business.chat.reports.service.ChatSessionRepository"
        ) as MockSessionRepo:
            MockSessionRepo.return_value.get_by_id = AsyncMock(return_value=None)

            request = ChatGenerateReportRequest()
            with pytest.raises(ValueError, match="not found"):
                await service.generate_session_report(
                    session_id="nonexistent",
                    org_id="org-1",
                    request=request,
                    db=mock_db,
                )

    @pytest.mark.asyncio
    async def test_includes_qa_pairs(self, service, mock_session, mock_messages):
        """Verify Q&A pairs are extracted from user->assistant message pairs."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)

        assert len(context["qa_pairs"]) == 1
        assert context["qa_pairs"][0]["question"] == "What are the key findings?"
        assert "revenue grew" in context["qa_pairs"][0]["answer"]
        assert context["qa_pairs"][0]["index"] == 1

    @pytest.mark.asyncio
    async def test_includes_web_sources(self, service, mock_session, mock_messages):
        """Web citations are mapped correctly into web_sources."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)

        assert len(context["web_sources"]) == 1
        assert "Market Analysis" in context["web_sources"][0]["text"]
        assert context["web_sources"][0]["url"].startswith("https://")

    @pytest.mark.asyncio
    async def test_includes_doc_sources(self, service, mock_session, mock_messages):
        """Document citations are mapped correctly into doc_sources."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)

        assert len(context["doc_sources"]) == 1
        assert "Q4 Report" in context["doc_sources"][0]
        assert "Page 12" in context["doc_sources"][0]

    @pytest.mark.asyncio
    async def test_empty_session_produces_context(self, service, mock_session):
        """Session with 0 messages still produces valid context dict."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, [], request)

        assert context["qa_pairs"] == []
        assert context["doc_sources"] == []
        assert context["web_sources"] == []
        assert context["title"] == "Test Chat Session"

    @pytest.mark.asyncio
    async def test_web_search_enabled_from_settings(self, service, mock_session, mock_messages):
        """web_search_enabled is read from session.settings_json."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)
        assert context["web_search_enabled"] is True

        # Test with disabled
        mock_session.settings_json = {}
        context2 = service._build_report_context(mock_session, mock_messages, request)
        assert context2["web_search_enabled"] is False

    @pytest.mark.asyncio
    async def test_custom_title_overrides_session_title(self, service, mock_session, mock_messages):
        """Custom title in request overrides session.title."""
        request = ChatGenerateReportRequest(title="Override Title")
        context = service._build_report_context(mock_session, mock_messages, request)
        assert context["title"] == "Override Title"

    @pytest.mark.asyncio
    async def test_falls_back_to_session_title(self, service, mock_session, mock_messages):
        """If no custom title, use session.title."""
        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)
        assert context["title"] == "Test Chat Session"

    @pytest.mark.asyncio
    async def test_falls_back_to_default_title(self, service, mock_messages):
        """If no custom title and no session title, use 'Chat Report'."""
        mock_session = MagicMock()
        mock_session.id = str(uuid4())
        mock_session.title = None
        mock_session.message_count = 0
        mock_session.settings_json = {}

        request = ChatGenerateReportRequest()
        context = service._build_report_context(mock_session, mock_messages, request)
        assert context["title"] == "Chat Report"


class TestRequestChart:
    """Tests for request_chart method."""

    def test_bar_chart_returns_path(self, service):
        """Bar chart renders and returns path dict."""
        fake_path = Path("/tmp/research_charts/bar_test.png")
        service._chart_renderer.render_bar_chart = MagicMock(return_value=fake_path)

        request = ChatChartRequest(
            message_id="msg-1",
            chart_type="bar",
            title="Revenue",
            x_field="quarter",
            y_field="revenue",
            data=[{"quarter": "Q1", "revenue": 100}],
        )
        result = service.request_chart("org-1", request)

        assert result["chart_path"] == str(fake_path)
        assert result["chart_type"] == "bar"

    def test_pie_chart_returns_path(self, service):
        """Pie chart renders and returns path dict."""
        fake_path = Path("/tmp/research_charts/pie_test.png")
        service._chart_renderer.render_pie_chart = MagicMock(return_value=fake_path)

        request = ChatChartRequest(
            message_id="msg-1",
            chart_type="pie",
            title="Distribution",
            x_field="category",
            y_field="count",
            data=[{"category": "A", "count": 40}],
        )
        result = service.request_chart("org-1", request)

        assert result["chart_path"] == str(fake_path)
        assert result["chart_type"] == "pie"

    def test_line_chart_renders(self, service):
        """Line chart dispatches to render_line_chart."""
        fake_path = Path("/tmp/test_line.png")
        service._chart_renderer.render_line_chart = MagicMock(return_value=fake_path)

        request = ChatChartRequest(
            message_id="msg-1",
            chart_type="line",
            title="Trend",
            x_field="month",
            y_field="value",
            data=[{"month": "Jan", "value": 10}],
        )
        result = service.request_chart("org-1", request)
        assert result["chart_type"] == "line"

    def test_scatter_chart_renders(self, service):
        """Scatter chart dispatches to render_scatter_chart."""
        fake_path = Path("/tmp/test_scatter.png")
        service._chart_renderer.render_scatter_chart = MagicMock(return_value=fake_path)

        request = ChatChartRequest(
            message_id="msg-1",
            chart_type="scatter",
            title="Correlation",
            x_field="x",
            y_field="y",
            data=[{"x": 1, "y": 2}],
        )
        result = service.request_chart("org-1", request)
        assert result["chart_type"] == "scatter"


class TestGetReportLimits:
    """Tests for get_report_limits method."""

    @pytest.mark.asyncio
    async def test_free_tier_limits(self, service, mock_db):
        """Free tier: 2 template, 1 LLM, 1 custom, no web search."""
        mock_tier_ctx = MagicMock()
        mock_tier_ctx.tier_value = "free"

        with patch(
            "app.business.chat.reports.service.get_tier_context_async",
            return_value=mock_tier_ctx,
        ):
            result = await service.get_report_limits("org-1", mock_db)

        assert result.tier == "free"
        assert result.max_template_queries == 2
        assert result.max_llm_queries == 1
        assert result.max_custom_queries == 1
        assert result.web_search_allowed is False

    @pytest.mark.asyncio
    async def test_pro_tier_limits(self, service, mock_db):
        """Pro tier: 10/10/10, web search allowed."""
        mock_tier_ctx = MagicMock()
        mock_tier_ctx.tier_value = "pro"

        with patch(
            "app.business.chat.reports.service.get_tier_context_async",
            return_value=mock_tier_ctx,
        ):
            result = await service.get_report_limits("org-1", mock_db)

        assert result.tier == "pro"
        assert result.max_template_queries == 10
        assert result.max_llm_queries == 10
        assert result.max_custom_queries == 10
        assert result.web_search_allowed is True

    @pytest.mark.asyncio
    async def test_starter_tier_limits(self, service, mock_db):
        """Starter tier: 5/5/5, web search allowed."""
        mock_tier_ctx = MagicMock()
        mock_tier_ctx.tier_value = "starter"

        with patch(
            "app.business.chat.reports.service.get_tier_context_async",
            return_value=mock_tier_ctx,
        ):
            result = await service.get_report_limits("org-1", mock_db)

        assert result.tier == "starter"
        assert result.max_template_queries == 5
        assert result.web_search_allowed is True

    @pytest.mark.asyncio
    async def test_business_tier_limits(self, service, mock_db):
        """Business tier: 20/20/20, web search allowed."""
        mock_tier_ctx = MagicMock()
        mock_tier_ctx.tier_value = "business"

        with patch(
            "app.business.chat.reports.service.get_tier_context_async",
            return_value=mock_tier_ctx,
        ):
            result = await service.get_report_limits("org-1", mock_db)

        assert result.tier == "business"
        assert result.max_template_queries == 20
        assert result.web_search_allowed is True

    @pytest.mark.asyncio
    async def test_unknown_tier_falls_back_to_free(self, service, mock_db):
        """Unknown tier name falls back to free tier limits."""
        mock_tier_ctx = MagicMock()
        mock_tier_ctx.tier_value = "enterprise"

        with patch(
            "app.business.chat.reports.service.get_tier_context_async",
            return_value=mock_tier_ctx,
        ):
            result = await service.get_report_limits("org-1", mock_db)

        assert result.tier == "enterprise"
        assert result.max_template_queries == 2
        assert result.web_search_allowed is False


class TestGenerateReportQueries:
    """Tests for _generate_report_queries helper method."""

    @pytest.mark.asyncio
    async def test_template_queries_sampled(self, service):
        """Template queries are randomly sampled from the pool."""
        queries = await service._generate_report_queries(
            document_titles=["Doc A"],
            num_template=2,
            num_llm=0,
            include_closing=False,
        )
        assert len(queries) == 2
        # All should be from the template pool
        template_pool = [
            "Summarize the key points and main findings from these documents.",
            "What are the primary themes and topics covered across these documents?",
            "What notable data points, statistics, or metrics are presented?",
            "What methodology or approach is described in these documents?",
            "What are the limitations or gaps identified in these documents?",
        ]
        for q in queries:
            assert q in template_pool

    @pytest.mark.asyncio
    async def test_closing_query_appended(self, service):
        """Closing query is added when include_closing=True."""
        queries = await service._generate_report_queries(
            document_titles=["Doc A"],
            num_template=0,
            num_llm=0,
            include_closing=True,
        )
        assert len(queries) == 1
        assert "conclusions" in queries[0].lower()

    @pytest.mark.asyncio
    async def test_custom_queries_appended(self, service):
        """Custom user queries are appended at the end."""
        queries = await service._generate_report_queries(
            document_titles=["Doc A"],
            num_template=0,
            num_llm=0,
            include_closing=False,
            custom_queries=["My custom question?", "Another one?"],
        )
        assert len(queries) == 2
        assert queries[0] == "My custom question?"
        assert queries[1] == "Another one?"

    @pytest.mark.asyncio
    async def test_llm_queries_with_fallback(self, service):
        """LLM query generation falls back on error."""
        with patch(
            "app.business.chat.reports.service.get_llm_provider",
            side_effect=Exception("LLM unavailable"),
        ):
            queries = await service._generate_report_queries(
                document_titles=["Doc A"],
                num_template=0,
                num_llm=2,
                include_closing=False,
            )
        # Should get fallback queries
        assert len(queries) == 2
        assert "conclusions" in queries[0].lower() or "evidence" in queries[0].lower() or "relate" in queries[0].lower()

    @pytest.mark.asyncio
    async def test_llm_queries_generated(self, service):
        """LLM-generated queries are parsed from response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "What is the revenue trend?\nWhat risks are identified?\nHow do projections compare?"
        mock_llm.generate = AsyncMock(return_value=mock_response)

        with patch(
            "app.business.chat.reports.service.get_llm_provider",
            return_value=mock_llm,
        ):
            queries = await service._generate_report_queries(
                document_titles=["Financial Report"],
                num_template=0,
                num_llm=3,
                include_closing=False,
            )
        assert len(queries) == 3
        assert "revenue trend" in queries[0].lower()

    @pytest.mark.asyncio
    async def test_zero_everything(self, service):
        """No queries generated when all counts are 0."""
        queries = await service._generate_report_queries(
            document_titles=["Doc A"],
            num_template=0,
            num_llm=0,
            include_closing=False,
        )
        assert queries == []


class TestAutoGenerateReport:
    """Tests for auto_generate_report method."""

    @pytest.fixture
    def mock_chat_service(self):
        """Mocked ChatService for session creation and message sending."""
        svc = AsyncMock()
        mock_session = MagicMock()
        mock_session.id = "auto-session-123"
        svc.create_session = AsyncMock(return_value=mock_session)

        # send_message returns a mock with content
        mock_msg_response = MagicMock()
        mock_msg_response.content = "This is a comprehensive analysis of the document content with detailed findings and insights."
        svc.send_message = AsyncMock(return_value=mock_msg_response)
        return svc

    @pytest.fixture
    def mock_doc_repo(self):
        """Mocked DocumentRepository returning test documents."""
        mock_doc = MagicMock()
        mock_doc.title = "Test Document"
        mock_doc.filename = "test.pdf"

        repo = MagicMock()
        repo.get_by_id = AsyncMock(return_value=mock_doc)
        return repo

    @pytest.mark.asyncio
    async def test_auto_generate_creates_session_and_report(
        self, service, mock_db, mock_chat_service, mock_doc_repo
    ):
        """Full pipeline: creates session, sends queries, generates PDF."""
        request = ChatAutoReportRequest(
            document_ids=["doc-1", "doc-2"],
            title="Auto Test Report",
            num_template_queries=1,
            num_llm_queries=0,
            include_closing_query=False,
        )

        # Mock the assistant messages returned for summary generation
        mock_asst_msg = MagicMock()
        mock_asst_msg.role = "assistant"
        mock_asst_msg.content = "Detailed findings about the documents with important analysis results."

        # Mock the generate_session_report to avoid PDF generation
        mock_report_response = MagicMock()
        mock_report_response.report_id = "report-abc"
        mock_report_response.session_id = "auto-session-123"
        mock_report_response.title = "Auto Test Report"
        mock_report_response.file_size_bytes = 3000
        mock_report_response.generation_time_ms = 100

        with (
            patch(
                "app.business.chat.reports.service.DocumentRepository",
                return_value=mock_doc_repo,
            ),
            patch(
                "app.business.chat.reports.service.ChatMessageRepository"
            ) as MockMsgRepo,
            patch.object(
                service, "_generate_report_queries",
                new_callable=AsyncMock,
                return_value=["What are the key findings?"],
            ),
            patch.object(
                service, "generate_session_report",
                new_callable=AsyncMock,
                return_value=mock_report_response,
            ),
            patch(
                "app.business.chat.reports.service.get_llm_provider",
            ) as mock_llm_factory,
        ):
            MockMsgRepo.return_value.list_by_session = AsyncMock(
                return_value=[mock_asst_msg]
            )
            mock_llm = MagicMock()
            mock_summary_resp = MagicMock()
            mock_summary_resp.content = "Executive summary of findings."
            mock_llm.generate = AsyncMock(return_value=mock_summary_resp)
            mock_llm_factory.return_value = mock_llm

            result = await service.auto_generate_report(
                org_id="org-1",
                user_id="user-1",
                request=request,
                chat_service=mock_chat_service,
                db=mock_db,
            )

        assert result.report_id == "report-abc"
        assert result.session_id == "auto-session-123"
        mock_chat_service.create_session.assert_called_once()
        mock_chat_service.send_message.assert_called_once()

    @pytest.mark.asyncio
    async def test_auto_generate_no_docs_raises(
        self, service, mock_db, mock_chat_service
    ):
        """ValueError when no valid documents found."""
        request = ChatAutoReportRequest(
            document_ids=["nonexistent-doc"],
            num_template_queries=1,
            num_llm_queries=0,
        )

        mock_doc_repo = MagicMock()
        mock_doc_repo.get_by_id = AsyncMock(return_value=None)

        with patch(
            "app.business.chat.reports.service.DocumentRepository",
            return_value=mock_doc_repo,
        ):
            with pytest.raises(ValueError, match="No valid documents"):
                await service.auto_generate_report(
                    org_id="org-1",
                    user_id="user-1",
                    request=request,
                    chat_service=mock_chat_service,
                    db=mock_db,
                )

    @pytest.mark.asyncio
    async def test_auto_generate_all_queries_fail_raises(
        self, service, mock_db, mock_doc_repo
    ):
        """ReportGenerationError when all RAG queries fail."""
        request = ChatAutoReportRequest(
            document_ids=["doc-1"],
            num_template_queries=1,
            num_llm_queries=0,
            include_closing_query=False,
        )

        # Chat service that always fails on send_message
        mock_chat_service = AsyncMock()
        mock_session = MagicMock()
        mock_session.id = "fail-session"
        mock_chat_service.create_session = AsyncMock(return_value=mock_session)
        mock_chat_service.send_message = AsyncMock(side_effect=Exception("RAG failed"))

        from app.features.research.exceptions import ReportGenerationError

        with (
            patch(
                "app.business.chat.reports.service.DocumentRepository",
                return_value=mock_doc_repo,
            ),
            patch.object(
                service, "_generate_report_queries",
                new_callable=AsyncMock,
                return_value=["Test query?"],
            ),
        ):
            with pytest.raises(ReportGenerationError, match="No relevant content"):
                await service.auto_generate_report(
                    org_id="org-1",
                    user_id="user-1",
                    request=request,
                    chat_service=mock_chat_service,
                    db=mock_db,
                )

    @pytest.mark.asyncio
    async def test_auto_generate_continues_on_partial_failure(
        self, service, mock_db, mock_doc_repo
    ):
        """Continues generating report even if some queries fail."""
        request = ChatAutoReportRequest(
            document_ids=["doc-1"],
            num_template_queries=0,
            num_llm_queries=0,
            include_closing_query=False,
            custom_queries=["Good query?", "Bad query?"],
        )

        mock_chat_service = AsyncMock()
        mock_session = MagicMock()
        mock_session.id = "partial-session"
        mock_chat_service.create_session = AsyncMock(return_value=mock_session)

        # First call succeeds, second fails
        good_response = MagicMock()
        good_response.content = "Here are the detailed findings with comprehensive analysis of the data."
        mock_chat_service.send_message = AsyncMock(
            side_effect=[good_response, Exception("RAG error")]
        )

        mock_report_response = MagicMock()
        mock_report_response.report_id = "partial-report"
        mock_report_response.session_id = "partial-session"
        mock_report_response.title = "Partial Report"
        mock_report_response.file_size_bytes = 2000
        mock_report_response.generation_time_ms = 50

        mock_asst_msg = MagicMock()
        mock_asst_msg.role = "assistant"
        mock_asst_msg.content = "Findings."

        with (
            patch(
                "app.business.chat.reports.service.DocumentRepository",
                return_value=mock_doc_repo,
            ),
            patch(
                "app.business.chat.reports.service.ChatMessageRepository"
            ) as MockMsgRepo,
            patch.object(
                service, "generate_session_report",
                new_callable=AsyncMock,
                return_value=mock_report_response,
            ),
            patch(
                "app.business.chat.reports.service.get_llm_provider",
            ) as mock_llm_factory,
        ):
            MockMsgRepo.return_value.list_by_session = AsyncMock(
                return_value=[mock_asst_msg]
            )
            mock_llm = MagicMock()
            mock_llm.generate = AsyncMock(
                return_value=MagicMock(content="Summary")
            )
            mock_llm_factory.return_value = mock_llm

            result = await service.auto_generate_report(
                org_id="org-1",
                user_id="user-1",
                request=request,
                chat_service=mock_chat_service,
                db=mock_db,
            )

        # Should succeed — 1 of 2 queries worked
        assert result.report_id == "partial-report"
        assert mock_chat_service.send_message.call_count == 2

    @pytest.mark.asyncio
    async def test_auto_generate_summary_failure_continues(
        self, service, mock_db, mock_doc_repo, mock_chat_service
    ):
        """Report still generates even if executive summary LLM call fails."""
        request = ChatAutoReportRequest(
            document_ids=["doc-1"],
            num_template_queries=1,
            num_llm_queries=0,
            include_closing_query=False,
        )

        mock_report_response = MagicMock()
        mock_report_response.report_id = "no-summary-report"
        mock_report_response.session_id = "auto-session-123"
        mock_report_response.title = "Report"
        mock_report_response.file_size_bytes = 1000
        mock_report_response.generation_time_ms = 50

        with (
            patch(
                "app.business.chat.reports.service.DocumentRepository",
                return_value=mock_doc_repo,
            ),
            patch(
                "app.business.chat.reports.service.ChatMessageRepository"
            ) as MockMsgRepo,
            patch.object(
                service, "_generate_report_queries",
                new_callable=AsyncMock,
                return_value=["Test query?"],
            ),
            patch.object(
                service, "generate_session_report",
                new_callable=AsyncMock,
                return_value=mock_report_response,
            ),
            patch(
                "app.business.chat.reports.service.get_llm_provider",
                side_effect=Exception("LLM down"),
            ),
        ):
            MockMsgRepo.return_value.list_by_session = AsyncMock(return_value=[])

            result = await service.auto_generate_report(
                org_id="org-1",
                user_id="user-1",
                request=request,
                chat_service=mock_chat_service,
                db=mock_db,
            )

        # Still returns a report — summary is optional
        assert result.report_id == "no-summary-report"
