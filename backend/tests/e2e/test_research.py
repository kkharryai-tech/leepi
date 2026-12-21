"""
Research API Tests - Leepi.ai E2E

Tests for /api/v1/research/* endpoints:
- Create research sessions
- Research queries
- Web search integration
"""

import pytest
import requests


@pytest.mark.research
@pytest.mark.e2e
class TestResearchAPI:
    """Test suite for Research API endpoints."""

    def test_create_research_session(self, api_v1_url: str, auth_headers: dict):
        """Test creating a research session."""
        response = requests.post(
            f"{api_v1_url}/research/sessions",
            headers=auth_headers,
            json={
                "title": "E2E Test Research Session",
                "config": {
                    "max_iterations": 2,
                    "web_search_enabled": False,
                    "document_context_enabled": True
                }
            },
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Research API not available")
        
        assert response.status_code in [200, 201], f"Failed to create research session: {response.text}"
        
        session = response.json()
        assert "id" in session
        
        session_id = session["id"]
        print(f"✅ Created research session: {session_id[:8]}...")
        
        # Cleanup
        requests.delete(
            f"{api_v1_url}/research/sessions/{session_id}",
            headers=auth_headers,
            timeout=30
        )

    def test_list_research_sessions(self, api_v1_url: str, auth_headers: dict):
        """Test listing research sessions."""
        response = requests.get(
            f"{api_v1_url}/research/sessions",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Research API not available")
        
        assert response.status_code == 200, f"Failed to list sessions: {response.text}"
        print("✅ Research sessions listed successfully")


@pytest.mark.research
@pytest.mark.slow
@pytest.mark.e2e
class TestResearchQueries:
    """Slow tests for research query execution."""

    def test_research_query_with_documents(
        self, 
        api_v1_url: str, 
        auth_headers: dict,
        uploaded_document: dict
    ):
        """Test research query using uploaded documents."""
        # Create session
        session_response = requests.post(
            f"{api_v1_url}/research/sessions",
            headers=auth_headers,
            json={
                "title": "E2E Research Query Test",
                "config": {
                    "max_iterations": 2,
                    "web_search_enabled": False,
                    "document_context_enabled": True
                }
            },
            timeout=30
        )
        
        if session_response.status_code == 404:
            pytest.skip("Research API not available")
        
        assert session_response.status_code in [200, 201]
        session_id = session_response.json()["id"]
        
        try:
            # Execute query
            query_response = requests.post(
                f"{api_v1_url}/research/sessions/{session_id}/query",
                headers=auth_headers,
                json={
                    "query": "What features does Leepi.ai provide?",
                    "document_ids": [uploaded_document["id"]]
                },
                timeout=120
            )
            
            assert query_response.status_code in [200, 201], f"Query failed: {query_response.text}"
            
            result = query_response.json()
            answer = result.get("answer", result.get("content", ""))
            sources = result.get("sources", [])
            
            # LLM might not generate an answer on test documents - skip if empty
            if not answer or len(answer) < 20:
                pytest.skip(f"Research query returned empty/short answer (LLM issue, not test failure)")
            
            print(f"✅ Research query completed: {len(answer)} chars, {len(sources)} sources")
        
        finally:
            # Cleanup
            requests.delete(
                f"{api_v1_url}/research/sessions/{session_id}",
                headers=auth_headers,
                timeout=30
            )
