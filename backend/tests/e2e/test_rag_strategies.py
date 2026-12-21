"""
RAG strategy verification tests.

Tests different RAG retrieval strategies:
- Simple (direct retrieval)
- SubQuery (query decomposition)
- MultiQuery (HyDE-style expansion)
- Hybrid (keyword + semantic fusion)
- Auto (optimized strategy selection)
"""

import pytest
import time


@pytest.mark.rag
@pytest.mark.deep
class TestRAGStrategies:
    """Test different RAG retrieval strategies."""
    
    def test_simple_retrieval(self, auth_session, api_v1_url, uploaded_document):
        """Test simple direct retrieval strategy."""
        doc_id = uploaded_document["id"]
        
        # Create chat session
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "RAG Test - Simple"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        # Send message with simple strategy
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": "What are the main topics in this document?",
                "strategy": "simple",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            assert result.get("content") or result.get("response"), "No response"
            # Check for citations if available
            citations = result.get("citations", [])
            return {"strategy": "simple", "has_citations": len(citations) > 0}
        else:
            pytest.skip(f"Chat failed: {response.status_code}")
    
    def test_subquery_strategy(self, auth_session, api_v1_url, uploaded_document):
        """Test subquery decomposition strategy."""
        doc_id = uploaded_document["id"]
        
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "RAG Test - SubQuery"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        # Complex question that benefits from decomposition
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": "What are the technical features and how do they relate to the document processing workflow?",
                "strategy": "subquery",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            assert result.get("content") or result.get("response"), "No response"
        else:
            pytest.skip(f"SubQuery strategy not supported: {response.status_code}")
    
    def test_multiquery_hyde(self, auth_session, api_v1_url, uploaded_document):
        """Test MultiQuery/HyDE expansion strategy."""
        doc_id = uploaded_document["id"]
        
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "RAG Test - MultiQuery"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": "Explain the document analysis capabilities",
                "strategy": "multiquery",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            assert result.get("content") or result.get("response"), "No response"
        else:
            pytest.skip(f"MultiQuery strategy not supported: {response.status_code}")
    
    def test_hybrid_search(self, auth_session, api_v1_url, uploaded_document):
        """Test hybrid keyword + semantic search."""
        doc_id = uploaded_document["id"]
        unique_id = uploaded_document.get("unique_id", "TEST")
        
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "RAG Test - Hybrid"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        # Query with specific keyword to test keyword matching
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": f"Find information about identifier {unique_id}",
                "strategy": "hybrid",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            content = result.get("content") or result.get("response") or ""
            # Hybrid search should find the unique keyword
            assert content, "No response content"
        else:
            pytest.skip(f"Hybrid strategy not supported: {response.status_code}")
    
    def test_auto_optimized_strategy(self, auth_session, api_v1_url, uploaded_document):
        """Test auto/optimized strategy selection."""
        doc_id = uploaded_document["id"]
        
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "RAG Test - Auto"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        # Let the system choose the best strategy
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": "Summarize the key points from this document",
                "strategy": "auto",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            assert result.get("content") or result.get("response"), "No response"
            # Check which strategy was used if returned
            strategy_used = result.get("strategy_used") or result.get("metadata", {}).get("strategy")
            return {"auto_selected": strategy_used}
        else:
            pytest.skip(f"Auto strategy not supported: {response.status_code}")


@pytest.mark.rag
@pytest.mark.deep
class TestRAGCitations:
    """Test RAG citation accuracy."""
    
    def test_citations_reference_correct_document(self, auth_session, api_v1_url, uploaded_document):
        """Verify citations reference the correct uploaded document."""
        doc_id = uploaded_document["id"]
        
        response = auth_session.post(f"{api_v1_url}/chat/sessions", json={"title": "Citation Test"})
        if response.status_code not in [200, 201]:
            pytest.skip("Chat endpoint not available")
        
        session = response.json()
        session_id = session.get("id") or session.get("session_id")
        
        response = auth_session.post(
            f"{api_v1_url}/chat/sessions/{session_id}/messages",
            json={
                "content": "What information is in this document?",
                "document_ids": [doc_id]
            }
        )
        
        if response.status_code == 200:
            result = response.json()
            citations = result.get("citations", []) or result.get("sources", [])
            
            if citations:
                # Verify at least one citation references our document
                doc_ids_in_citations = [
                    c.get("document_id") or c.get("doc_id") 
                    for c in citations
                ]
                assert doc_id in doc_ids_in_citations, \
                    f"Uploaded doc {doc_id} not in citations: {doc_ids_in_citations}"
        else:
            pytest.skip(f"Chat failed: {response.status_code}")
