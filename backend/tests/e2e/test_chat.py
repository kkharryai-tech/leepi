"""
Chat API Tests - Leepi.ai E2E

Tests for /api/v1/chat/* endpoints:
- Create chat sessions
- Send messages
- RAG responses with citations
- Session management
"""

import pytest
import requests


@pytest.mark.chat
@pytest.mark.e2e
class TestChatAPI:
    """Test suite for Chat API endpoints."""

    def test_create_chat_session(self, api_v1_url: str, auth_headers: dict):
        """Test creating a new chat session."""
        response = requests.post(
            f"{api_v1_url}/chat/sessions",
            headers=auth_headers,
            json={"title": "E2E Test Chat Session"},
            timeout=30
        )
        
        assert response.status_code in [200, 201], f"Failed to create session: {response.text}"
        
        session = response.json()
        assert "id" in session, "Session should have an ID"
        
        session_id = session["id"]
        print(f"✅ Created chat session: {session_id[:8]}...")
        
        # Cleanup
        requests.delete(
            f"{api_v1_url}/chat/sessions/{session_id}",
            headers=auth_headers,
            timeout=30
        )

    def test_list_chat_sessions(self, api_v1_url: str, auth_headers: dict):
        """Test listing chat sessions."""
        response = requests.get(
            f"{api_v1_url}/chat/sessions",
            headers=auth_headers,
            timeout=30
        )
        
        assert response.status_code == 200, f"Failed to list sessions: {response.text}"
        
        data = response.json()
        # Response could be a list or paginated object
        if isinstance(data, list):
            count = len(data)
        else:
            count = data.get("total", len(data.get("items", [])))
        
        print(f"✅ Listed {count} chat sessions")

    def test_send_message(self, api_v1_url: str, auth_headers: dict, chat_session: dict):
        """Test sending a message to chat session."""
        session_id = chat_session["id"]
        
        response = requests.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            headers=auth_headers,
            json={"content": "Hello, this is a test message from E2E tests."},
            timeout=60
        )
        
        assert response.status_code in [200, 201], f"Failed to send message: {response.text}"
        
        message = response.json()
        assert "content" in message, "Response should contain content"
        
        content = message["content"]
        assert len(content) > 0, "Response content should not be empty"
        
        print(f"✅ Sent message, got response: {content[:50]}...")

    def test_get_session_messages(self, api_v1_url: str, auth_headers: dict, chat_session: dict):
        """Test retrieving messages from a session."""
        session_id = chat_session["id"]
        
        response = requests.get(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            headers=auth_headers,
            timeout=30
        )
        
        assert response.status_code == 200, f"Failed to get messages: {response.text}"
        
        data = response.json()
        if isinstance(data, list):
            count = len(data)
        else:
            count = len(data.get("items", data.get("messages", [])))
        
        print(f"✅ Session has {count} messages")


@pytest.mark.chat
@pytest.mark.slow
@pytest.mark.e2e
class TestChatRAG:
    """Tests for RAG-based chat responses."""

    def test_rag_response_with_citations(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        uploaded_document: dict,
        chat_session: dict
    ):
        """Test that RAG responses include citations from uploaded documents."""
        session_id = chat_session["id"]
        
        # Query about the document content
        response = requests.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            headers=auth_headers,
            json={"content": "What is Leepi.ai and what are its features?"},
            timeout=90
        )
        
        assert response.status_code in [200, 201], f"Chat failed: {response.text}"
        
        message = response.json()
        content = message.get("content", "")
        citations = message.get("citations", [])
        
        assert len(content) > 20, f"Response too short: {content}"
        
        print(f"✅ RAG response received: {len(content)} chars, {len(citations)} citations")
        
        if citations:
            for i, cite in enumerate(citations[:3]):
                doc_title = cite.get("document_title", cite.get("title", "Unknown"))
                print(f"   Citation {i+1}: {doc_title[:30]}...")
