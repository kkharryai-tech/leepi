"""Tests for Chat report Pydantic schemas.

Validates request/response models for the report endpoints merged from Research.
Tests default values, field validation, and pattern matching.
"""

import pytest
from pydantic import ValidationError

from app.business.chat.reports.schemas import (
    ChatGenerateReportRequest,
    ChatAutoReportRequest,
    ChatChartRequest,
    ChatReportResponse,
    ChatReportLimitsResponse,
)


class TestChatGenerateReportRequest:
    """Tests for the session report generation request schema."""

    def test_defaults(self):
        """Verify default values: include_charts=True, others None."""
        req = ChatGenerateReportRequest()
        assert req.include_charts is True
        assert req.summary_prompt is None
        assert req.title is None

    def test_custom_title(self):
        """Title can be set up to 255 chars."""
        req = ChatGenerateReportRequest(title="My Custom Report")
        assert req.title == "My Custom Report"

    def test_title_max_length(self):
        """Title exceeding 255 chars should fail validation."""
        with pytest.raises(ValidationError):
            ChatGenerateReportRequest(title="x" * 256)


class TestChatAutoReportRequest:
    """Tests for the auto-report generation request schema."""

    def test_valid_request(self):
        """Happy path: all required fields provided."""
        req = ChatAutoReportRequest(document_ids=["doc-1", "doc-2"])
        assert len(req.document_ids) == 2
        assert req.num_template_queries == 2
        assert req.num_llm_queries == 3
        assert req.include_closing_query is True
        assert req.web_search_enabled is False

    def test_rejects_empty_docs(self):
        """document_ids=[] should fail validation (min_length=1)."""
        with pytest.raises(ValidationError):
            ChatAutoReportRequest(document_ids=[])

    def test_rejects_missing_docs(self):
        """document_ids is required — missing should fail."""
        with pytest.raises(ValidationError):
            ChatAutoReportRequest()

    def test_query_count_bounds(self):
        """num_template_queries and num_llm_queries have ge=0, le=20."""
        req = ChatAutoReportRequest(
            document_ids=["doc-1"],
            num_template_queries=0,
            num_llm_queries=20,
        )
        assert req.num_template_queries == 0
        assert req.num_llm_queries == 20

    def test_query_count_exceeds_max(self):
        """num_template_queries > 20 should fail."""
        with pytest.raises(ValidationError):
            ChatAutoReportRequest(
                document_ids=["doc-1"],
                num_template_queries=21,
            )

    def test_query_count_negative(self):
        """num_llm_queries < 0 should fail."""
        with pytest.raises(ValidationError):
            ChatAutoReportRequest(
                document_ids=["doc-1"],
                num_llm_queries=-1,
            )


class TestChatChartRequest:
    """Tests for the chart rendering request schema."""

    def test_valid_bar_chart(self):
        """bar is a valid chart type."""
        req = ChatChartRequest(
            message_id="msg-1",
            chart_type="bar",
            title="Revenue",
            x_field="quarter",
            y_field="revenue",
            data=[{"quarter": "Q1", "revenue": 100}],
        )
        assert req.chart_type == "bar"

    def test_valid_chart_types(self):
        """All 4 chart types should be accepted: bar, line, pie, scatter."""
        for ct in ["bar", "line", "pie", "scatter"]:
            req = ChatChartRequest(
                message_id="msg-1",
                chart_type=ct,
                title="Test",
                x_field="x",
                y_field="y",
                data=[{"x": 1, "y": 2}],
            )
            assert req.chart_type == ct

    def test_invalid_chart_type(self):
        """'histogram' is not in the pattern — should fail."""
        with pytest.raises(ValidationError):
            ChatChartRequest(
                message_id="msg-1",
                chart_type="histogram",
                title="Test",
                x_field="x",
                y_field="y",
                data=[{"x": 1, "y": 2}],
            )

    def test_empty_data_rejected(self):
        """data must have min_length=1 — empty list should fail."""
        with pytest.raises(ValidationError):
            ChatChartRequest(
                message_id="msg-1",
                chart_type="bar",
                title="Test",
                x_field="x",
                y_field="y",
                data=[],
            )


class TestChatReportResponse:
    """Tests for the report response schema."""

    def test_shape(self):
        """All fields present with correct types."""
        resp = ChatReportResponse(
            report_id="rpt-1",
            session_id="sess-1",
            title="My Report",
            file_size_bytes=12345,
            generation_time_ms=500,
        )
        assert resp.report_id == "rpt-1"
        assert resp.session_id == "sess-1"
        assert resp.title == "My Report"
        assert resp.file_size_bytes == 12345
        assert resp.generation_time_ms == 500

    def test_default_sizes(self):
        """file_size_bytes and generation_time_ms default to 0."""
        resp = ChatReportResponse(
            report_id="rpt-1",
            session_id="sess-1",
            title="Report",
        )
        assert resp.file_size_bytes == 0
        assert resp.generation_time_ms == 0


class TestChatReportLimitsResponse:
    """Tests for the tier-based report limits response schema."""

    def test_shape(self):
        """All fields present with correct types."""
        resp = ChatReportLimitsResponse(
            tier="pro",
            max_template_queries=10,
            max_llm_queries=10,
            max_custom_queries=10,
            web_search_allowed=True,
        )
        assert resp.tier == "pro"
        assert resp.max_template_queries == 10
        assert resp.max_llm_queries == 10
        assert resp.max_custom_queries == 10
        assert resp.web_search_allowed is True

    def test_free_tier(self):
        """Free tier shape: web_search_allowed=False."""
        resp = ChatReportLimitsResponse(
            tier="free",
            max_template_queries=2,
            max_llm_queries=1,
            max_custom_queries=1,
            web_search_allowed=False,
        )
        assert resp.web_search_allowed is False
