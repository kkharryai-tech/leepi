"""
Admin API Tests - Leepi.ai E2E

Tests for /api/v1/admin/* endpoints:
- Health checks
- Metrics overview
- Debug endpoints (Qdrant, storage, documents)

Note: These tests require superuser privileges.
"""

import pytest
import requests


@pytest.mark.admin
@pytest.mark.e2e
class TestAdminAPI:
    """Test suite for Admin API endpoints (requires superuser)."""

    def test_admin_health(self, api_v1_url: str, auth_headers: dict, is_superuser: bool):
        """Test admin health endpoint."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        response = requests.get(
            f"{api_v1_url}/admin/health",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Admin API not available")
        
        assert response.status_code == 200, f"Admin health failed: {response.text}"
        
        data = response.json()
        status = data.get("status", "unknown")
        print(f"✅ Admin health: {status}")

    def test_metrics_overview(self, api_v1_url: str, auth_headers: dict, is_superuser: bool):
        """Test metrics overview endpoint."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        response = requests.get(
            f"{api_v1_url}/admin/metrics/overview",
            headers=auth_headers,
            params={"period": 7},
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Admin Metrics API not available")
        
        assert response.status_code == 200, f"Metrics failed: {response.text}"
        
        data = response.json()
        print(f"✅ Metrics overview retrieved: {list(data.keys())[:5]}...")

    def test_qdrant_config(self, api_v1_url: str, auth_headers: dict, is_superuser: bool):
        """Test Qdrant configuration debug endpoint."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/qdrant/config",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Qdrant debug endpoint not available")
        
        assert response.status_code == 200, f"Qdrant config failed: {response.text}"
        print("✅ Qdrant config retrieved")

    def test_storage_config(self, api_v1_url: str, auth_headers: dict, is_superuser: bool):
        """Test storage configuration debug endpoint."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/storage-config",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Storage debug endpoint not available")
        
        assert response.status_code == 200, f"Storage config failed: {response.text}"
        print("✅ Storage config retrieved")

    def test_documents_list_debug(self, api_v1_url: str, auth_headers: dict, is_superuser: bool):
        """Test admin documents list debug endpoint."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/documents/list",
            headers=auth_headers,
            params={"limit": 10},
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Documents debug endpoint not available")
        
        assert response.status_code == 200, f"Documents list failed: {response.text}"
        
        data = response.json()
        total = data.get("total_checked", 0)
        print(f"✅ Admin documents list: {total} documents checked")

    def test_debug_document(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        is_superuser: bool,
        uploaded_document: dict
    ):
        """Test debugging a specific document."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        doc_id = uploaded_document["id"]
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/document/{doc_id}",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Document debug endpoint not available")
        
        assert response.status_code == 200, f"Document debug failed: {response.text}"
        print(f"✅ Document debug retrieved for: {doc_id[:8]}...")

    def test_debug_chunks(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        is_superuser: bool,
        uploaded_document: dict
    ):
        """Test debugging chunks for a document."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        doc_id = uploaded_document["id"]
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/chunks/{doc_id}",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Chunks debug endpoint not available")
        
        assert response.status_code == 200, f"Chunks debug failed: {response.text}"
        print(f"✅ Chunks debug retrieved for: {doc_id[:8]}...")

    def test_debug_qdrant_org(
        self, 
        api_v1_url: str, 
        auth_headers: dict, 
        is_superuser: bool,
        user_context: dict
    ):
        """Test debugging Qdrant for an organization."""
        if not is_superuser:
            pytest.skip("Requires superuser privileges")
        
        org_id = user_context.get("org_id")
        if not org_id:
            pytest.skip("User has no org_id")
        
        response = requests.get(
            f"{api_v1_url}/admin/debug/qdrant/{org_id}",
            headers=auth_headers,
            params={"limit": 5},
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Qdrant org debug endpoint not available")
        
        assert response.status_code == 200, f"Qdrant org debug failed: {response.text}"
        print(f"✅ Qdrant debug for org: {org_id[:8]}...")
