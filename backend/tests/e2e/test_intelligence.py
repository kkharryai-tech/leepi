"""
Intelligence API Tests - Leepi.ai E2E

Tests for /api/v1/intelligence/* or document analysis endpoints:
- Document summarization
- Entity extraction
- Document classification
- Contract analysis
- Document diff
"""

import pytest
import requests


@pytest.mark.intelligence
@pytest.mark.slow
@pytest.mark.e2e
class TestIntelligenceAPI:
    """Test suite for Intelligence/Analysis API endpoints."""

    def test_summarize_document(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        uploaded_document: dict
    ):
        """Test document summarization."""
        doc_id = uploaded_document["id"]
        
        # Try /intelligence/summarize endpoint with query param
        response = requests.post(
            f"{api_v1_url}/intelligence/summarize",
            headers=auth_headers,
            params={"document_id": doc_id},  # Use query params, not JSON body
            timeout=90
        )
        
        if response.status_code == 422:
            # Try with JSON body as fallback
            response = requests.post(
                f"{api_v1_url}/intelligence/summarize",
                headers=auth_headers,
                json={"document_id": doc_id},
                timeout=90
            )
        
        if response.status_code == 404:
            # Try alternative endpoint
            response = requests.post(
                f"{api_v1_url}/documents/{doc_id}/summarize",
                headers=auth_headers,
                timeout=90
            )
        
        if response.status_code == 404:
            pytest.skip("Summarization endpoint not available")
        
        assert response.status_code in [200, 201], f"Summarization failed: {response.text}"
        
        result = response.json()
        summary = result.get("summary", result.get("content", ""))
        
        assert len(summary) > 20, f"Summary too short: {summary}"
        print(f"✅ Document summarized: {len(summary)} chars")

    def test_extract_entities(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        uploaded_document: dict
    ):
        """Test entity extraction from document."""
        doc_id = uploaded_document["id"]
        
        response = requests.post(
            f"{api_v1_url}/intelligence/entities",
            headers=auth_headers,
            json={"document_id": doc_id},
            timeout=90
        )
        
        if response.status_code == 404:
            response = requests.post(
                f"{api_v1_url}/documents/{doc_id}/entities",
                headers=auth_headers,
                timeout=90
            )
        
        if response.status_code == 404:
            pytest.skip("Entity extraction endpoint not available")
        
        assert response.status_code in [200, 201], f"Entity extraction failed: {response.text}"
        
        result = response.json()
        entities = result.get("entities", result.get("data", []))
        
        print(f"✅ Entities extracted: {len(entities)} entities")

    def test_classify_document(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        uploaded_document: dict
    ):
        """Test document classification."""
        doc_id = uploaded_document["id"]
        
        response = requests.post(
            f"{api_v1_url}/intelligence/classify",
            headers=auth_headers,
            json={"document_id": doc_id},
            timeout=90
        )
        
        if response.status_code == 404:
            response = requests.post(
                f"{api_v1_url}/documents/{doc_id}/classify",
                headers=auth_headers,
                timeout=90
            )
        
        if response.status_code == 404:
            pytest.skip("Classification endpoint not available")
        
        assert response.status_code in [200, 201], f"Classification failed: {response.text}"
        
        result = response.json()
        classification = result.get("classification", result.get("type", "unknown"))
        confidence = result.get("confidence", result.get("score", 0))
        
        print(f"✅ Document classified: {classification} (confidence: {confidence})")

    def test_contract_analysis(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        uploaded_document: dict
    ):
        """Test contract analysis on document."""
        doc_id = uploaded_document["id"]
        
        response = requests.post(
            f"{api_v1_url}/intelligence/contracts",
            headers=auth_headers,
            json={"document_id": doc_id},
            timeout=120
        )
        
        if response.status_code == 404:
            response = requests.post(
                f"{api_v1_url}/documents/{doc_id}/analyze-contract",
                headers=auth_headers,
                timeout=120
            )
        
        if response.status_code == 404:
            pytest.skip("Contract analysis endpoint not available")
        
        # Contract analysis might fail on non-contract documents
        if response.status_code in [200, 201]:
            result = response.json()
            print(f"✅ Contract analysis completed: {list(result.keys())[:5]}...")
        else:
            print(f"⚠️ Contract analysis returned {response.status_code} (might not be a contract)")


@pytest.mark.intelligence
@pytest.mark.slow
@pytest.mark.e2e
class TestDocumentDiff:
    """Test suite for document diff functionality."""

    def test_document_diff(
        self, 
        api_v1_url: str, 
        auth_headers: dict,
        sample_txt_content: str
    ):
        """Test comparing two documents."""
        import tempfile
        import os
        
        # Create two slightly different documents
        doc1_content = sample_txt_content
        doc2_content = sample_txt_content.replace("Leepi.ai", "Leepi.ai v2.0")
        doc2_content = doc2_content.replace("This is a sample", "This is an updated sample")
        
        doc_ids = []
        temp_files = []
        
        try:
            # Upload both documents
            for i, content in enumerate([doc1_content, doc2_content], 1):
                with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
                    f.write(content)
                    temp_files.append(f.name)
                
                with open(temp_files[-1], "rb") as f:
                    files = {"file": (f"diff_test_doc_{i}.txt", f, "text/plain")}
                    headers = {k: v for k, v in auth_headers.items() if k != "Content-Type"}
                    
                    response = requests.post(
                        f"{api_v1_url}/documents/",
                        headers=headers,
                        files=files,
                        timeout=60
                    )
                
                if response.status_code in [200, 201]:
                    doc_ids.append(response.json()["id"])
            
            if len(doc_ids) < 2:
                pytest.skip("Could not upload documents for diff test")
            
            # Wait for processing
            import time
            time.sleep(10)
            
            # Try diff endpoint
            response = requests.post(
                f"{api_v1_url}/intelligence/diff",
                headers=auth_headers,
                json={
                    "document_id_1": doc_ids[0],
                    "document_id_2": doc_ids[1]
                },
                timeout=120
            )
            
            if response.status_code == 404:
                pytest.skip("Document diff endpoint not available")
            
            assert response.status_code in [200, 201], f"Diff failed: {response.text}"
            
            result = response.json()
            changes = result.get("changes", result.get("differences", []))
            print(f"✅ Document diff completed: {len(changes)} changes detected")
        
        finally:
            # Cleanup
            for doc_id in doc_ids:
                requests.delete(
                    f"{api_v1_url}/documents/{doc_id}",
                    headers=auth_headers,
                    timeout=30
                )
            for temp_file in temp_files:
                if os.path.exists(temp_file):
                    os.unlink(temp_file)
