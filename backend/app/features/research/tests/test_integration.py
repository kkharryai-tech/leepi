"""
Integration tests for Research Agent feature.

Tests complete end-to-end flows including:
- Session creation → query execution → chart request → report generation
- Error handling and edge cases
"""

import pytest
from pathlib import Path
from fastapi import status
from httpx import AsyncClient

from app.main import app
from app.features.research.models import ResearchSession, ResearchMessage
from app.platform.database.connection import get_db


pytestmark = pytest.mark.asyncio


class TestResearchIntegration:
    """End-to-end integration tests for research workflows."""

    async def test_complete_research_flow_with_chart_and_report(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
        test_user_id: str,
    ):
        """
        Test complete research flow:
        1. Create session
        2. Execute query
        3. Request chart
        4. Generate report
        5. Download report
        """
        # 1. Create session
        session_data = {
            "title": "Integration Test Research",
            "description": "Testing complete flow",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_201_CREATED
        session = response.json()
        session_id = session["id"]

        # 2. Execute query
        query_data = {
            "query": "What are the key findings in the documents?",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/query",
            json=query_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        query_response = response.json()
        assert query_response["response"] is not None
        assert len(query_response["sources"]) > 0

        # Get messages to find message_id
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/messages",
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        messages = response.json()["messages"]
        assistant_message = [m for m in messages if m["role"] == "assistant"][0]
        message_id = assistant_message["id"]

        # 3. Request chart
        chart_data = {
            "message_id": message_id,
            "chart_type": "bar",
            "title": "Test Chart",
            "x_field": "category",
            "y_field": "count",
            "data": [
                {"category": "A", "count": 10},
                {"category": "B", "count": 20},
                {"category": "C", "count": 15},
            ],
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/charts/request",
            json=chart_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        chart_response = response.json()
        assert chart_response["chart_path"] is not None
        assert chart_response["chart_type"] == "bar"

        # Verify chart file was created
        chart_path = Path(chart_response["chart_path"])
        assert chart_path.exists()
        assert chart_path.suffix == ".png"

        # 4. Generate report
        report_data = {
            "include_charts": True,
            "summary_prompt": "Provide a brief summary of the research session",
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/report/generate",
            json=report_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        report_response = response.json()
        assert report_response["report_path"] is not None
        assert report_response["total_messages"] > 0
        assert report_response["total_charts"] == 1

        # Verify report file was created
        report_path = Path(report_response["report_path"])
        assert report_path.exists()
        assert report_path.suffix == ".pdf"

        # 5. Download report
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/report/download",
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        assert response.headers["content-type"] == "application/pdf"

        # Verify session metadata was updated
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}",
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        updated_session = response.json()
        assert updated_session["report_requested"] is True
        assert updated_session["report_generated_at"] is not None

    async def test_chart_request_with_invalid_message(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
    ):
        """Test chart request with non-existent message ID."""
        # Create session first
        session_data = {
            "title": "Test Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        # Try to request chart with invalid message ID
        chart_data = {
            "message_id": "non-existent-message-id",
            "chart_type": "bar",
            "title": "Test Chart",
            "x_field": "x",
            "y_field": "y",
            "data": [{"x": 1, "y": 2}],
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/charts/request",
            json=chart_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert "not found" in response.json()["detail"].lower()

    async def test_chart_request_with_invalid_chart_type(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
        test_user_id: str,
    ):
        """Test chart request with invalid chart type."""
        # Create session and execute query
        session_data = {
            "title": "Test Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        query_data = {
            "query": "Test query",
            "web_search_enabled": False,
        }

        await async_client.post(
            f"/api/v1/research/sessions/{session_id}/query",
            json=query_data,
            headers=test_user_headers,
        )

        # Get message ID
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/messages",
            headers=test_user_headers,
        )
        messages = response.json()["messages"]
        message_id = [m for m in messages if m["role"] == "assistant"][0]["id"]

        # Try to request chart with invalid type
        chart_data = {
            "message_id": message_id,
            "chart_type": "invalid_type",
            "title": "Test Chart",
            "x_field": "x",
            "y_field": "y",
            "data": [{"x": 1, "y": 2}],
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/charts/request",
            json=chart_data,
            headers=test_user_headers,
        )
        # Should fail validation at Pydantic level
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    async def test_report_generation_without_messages(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
    ):
        """Test report generation for session with no messages."""
        # Create empty session
        session_data = {
            "title": "Empty Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        # Try to generate report
        report_data = {
            "include_charts": False,
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/report/generate",
            json=report_data,
            headers=test_user_headers,
        )

        # Should succeed but with 0 messages
        assert response.status_code == status.HTTP_200_OK
        report_response = response.json()
        assert report_response["total_messages"] == 0
        assert report_response["total_charts"] == 0

    async def test_report_download_without_generation(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
    ):
        """Test report download before report has been generated."""
        # Create session without generating report
        session_data = {
            "title": "Test Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        # Try to download report
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/report/download",
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert "no report" in response.json()["detail"].lower()

    async def test_multiple_charts_in_report(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
        test_user_id: str,
    ):
        """Test report generation with multiple charts."""
        # Create session
        session_data = {
            "title": "Multi-Chart Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        # Execute two queries
        for i in range(2):
            query_data = {
                "query": f"Test query {i + 1}",
                "web_search_enabled": False,
            }

            await async_client.post(
                f"/api/v1/research/sessions/{session_id}/query",
                json=query_data,
                headers=test_user_headers,
            )

        # Get all messages
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/messages",
            headers=test_user_headers,
        )
        messages = response.json()["messages"]
        assistant_messages = [m for m in messages if m["role"] == "assistant"]

        # Request a chart for each assistant message
        chart_types = ["bar", "line"]
        for msg, chart_type in zip(assistant_messages, chart_types):
            chart_data = {
                "message_id": msg["id"],
                "chart_type": chart_type,
                "title": f"Test {chart_type.title()} Chart",
                "x_field": "x",
                "y_field": "y",
                "data": [{"x": "A", "y": 10}, {"x": "B", "y": 20}],
            }

            response = await async_client.post(
                f"/api/v1/research/sessions/{session_id}/charts/request",
                json=chart_data,
                headers=test_user_headers,
            )
            assert response.status_code == status.HTTP_200_OK

        # Generate report
        report_data = {
            "include_charts": True,
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/report/generate",
            json=report_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        report_response = response.json()
        assert report_response["total_charts"] == 2

        # Verify report file exists
        report_path = Path(report_response["report_path"])
        assert report_path.exists()
        # PDF should be larger due to embedded charts
        assert report_path.stat().st_size > 10000  # At least 10KB

    async def test_report_with_executive_summary(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
        test_user_id: str,
    ):
        """Test report generation with custom executive summary."""
        # Create session and execute query
        session_data = {
            "title": "Summary Test Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        query_data = {
            "query": "What are the key findings?",
            "web_search_enabled": False,
        }

        await async_client.post(
            f"/api/v1/research/sessions/{session_id}/query",
            json=query_data,
            headers=test_user_headers,
        )

        # Generate report with custom summary
        report_data = {
            "include_charts": False,
            "summary_prompt": "Provide a detailed executive summary",
        }

        response = await async_client.post(
            f"/api/v1/research/sessions/{session_id}/report/generate",
            json=report_data,
            headers=test_user_headers,
        )
        assert response.status_code == status.HTTP_200_OK
        report_response = response.json()

        # Summary should be generated
        assert report_response["summary"] is not None
        assert len(report_response["summary"]) > 0

    async def test_session_stats_after_chart_and_report(
        self,
        async_client: AsyncClient,
        test_user_headers: dict,
        test_org_id: str,
        test_user_id: str,
    ):
        """Test that session stats are updated correctly after charts and reports."""
        # Create session, query, chart, and report
        session_data = {
            "title": "Stats Test Session",
            "web_search_enabled": True,
        }

        response = await async_client.post(
            "/api/v1/research/sessions",
            json=session_data,
            headers=test_user_headers,
        )
        session_id = response.json()["id"]

        # Execute query
        query_data = {
            "query": "Test query",
            "web_search_enabled": False,
        }

        await async_client.post(
            f"/api/v1/research/sessions/{session_id}/query",
            json=query_data,
            headers=test_user_headers,
        )

        # Get stats before chart and report
        response = await async_client.get(
            "/api/v1/research/stats",
            headers=test_user_headers,
        )
        stats_before = response.json()

        # Request chart
        response = await async_client.get(
            f"/api/v1/research/sessions/{session_id}/messages",
            headers=test_user_headers,
        )
        message_id = [m for m in response.json()["messages"] if m["role"] == "assistant"][0]["id"]

        chart_data = {
            "message_id": message_id,
            "chart_type": "pie",
            "title": "Test Pie Chart",
            "label_field": "label",
            "value_field": "value",
            "data": [{"label": "A", "value": 30}, {"label": "B", "value": 70}],
        }

        await async_client.post(
            f"/api/v1/research/sessions/{session_id}/charts/request",
            json=chart_data,
            headers=test_user_headers,
        )

        # Generate report
        report_data = {
            "include_charts": True,
        }

        await async_client.post(
            f"/api/v1/research/sessions/{session_id}/report/generate",
            json=report_data,
            headers=test_user_headers,
        )

        # Get stats after
        response = await async_client.get(
            "/api/v1/research/stats",
            headers=test_user_headers,
        )
        stats_after = response.json()

        # Verify stats were updated
        assert stats_after["total_reports"] == stats_before["total_reports"] + 1
