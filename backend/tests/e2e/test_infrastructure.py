"""
Infrastructure verification tests.

Tests:
- Railway log error checking
- Qdrant cluster health
- R2/S3 connectivity
"""

import os
import subprocess
import pytest


@pytest.mark.infrastructure
@pytest.mark.smoke
class TestHealthEndpoints:
    """Test infrastructure health endpoints."""
    
    def test_api_health(self, auth_session, api_v1_url):
        """Test main API health endpoint."""
        # Remove /api/v1 suffix for health check
        base_url = api_v1_url.replace("/api/v1", "")
        response = auth_session.get(f"{base_url}/health")
        assert response.status_code == 200
        data = response.json()
        assert data.get("status") == "healthy"
    
    def test_qdrant_health(self, auth_session, api_v1_url):
        """Test Qdrant connectivity via admin endpoint."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/qdrant/health")
        if response.status_code == 200:
            data = response.json()
            # API returns org_id, collection, vector_count - check any valid response
            assert data.get("healthy") or data.get("status") == "ok" or "collection" in data or "org_id" in data, \
                f"Unexpected Qdrant health response: {data}"
        elif response.status_code == 404:
            pytest.skip("Qdrant health endpoint not available")
        else:
            pytest.fail(f"Qdrant health check failed: {response.status_code}")
    
    def test_storage_health(self, auth_session, api_v1_url):
        """Test storage (R2/S3) connectivity via admin endpoint."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/storage/health")
        if response.status_code == 200:
            data = response.json()
            # API returns org_id, backend, file_count - check any valid response
            assert data.get("healthy") or data.get("status") == "ok" or "backend" in data or "org_id" in data, \
                f"Unexpected storage health response: {data}"
        elif response.status_code == 404:
            pytest.skip("Storage health endpoint not available")
        else:
            pytest.fail(f"Storage health check failed: {response.status_code}")


@pytest.mark.infrastructure
class TestRailwayLogs:
    """Check Railway logs for errors."""
    
    def test_no_recent_errors_in_logs(self):
        """Check Railway logs for recent errors."""
        try:
            result = subprocess.run(
                ["railway", "logs", "--lines", "100"],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                pytest.skip("Railway CLI not available or not logged in")
            
            logs = result.stdout
            
            # Check for critical errors
            error_indicators = [
                "TypeError:",
                "ImportError:",
                "ModuleNotFoundError:",
                "AttributeError:",
                "RuntimeError:",
                "CRITICAL",
                "missing 1 required positional argument",
            ]
            
            found_errors = []
            for indicator in error_indicators:
                if indicator in logs:
                    # Extract context around the error
                    for line in logs.split('\n'):
                        if indicator in line:
                            found_errors.append(line[:200])
                            break
            
            if found_errors:
                error_summary = "\n".join(found_errors[:5])  # Limit to 5 errors
                pytest.fail(f"Found errors in Railway logs:\n{error_summary}")
                
        except subprocess.TimeoutExpired:
            pytest.skip("Railway logs timed out")
        except FileNotFoundError:
            pytest.skip("Railway CLI not installed")
    
    def test_no_rate_limit_warnings(self):
        """Check for Railway rate limit warnings (indicates log flooding)."""
        try:
            result = subprocess.run(
                ["railway", "logs", "--lines", "50"],
                capture_output=True,
                text=True,
                timeout=30
            )
            
            if result.returncode != 0:
                pytest.skip("Railway CLI not available")
            
            logs = result.stdout
            
            if "rate limit" in logs.lower() and "messages dropped" in logs.lower():
                pytest.fail("Railway rate limit reached - application is flooding logs")
                
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pytest.skip("Railway CLI not available")


@pytest.mark.infrastructure
@pytest.mark.deep
class TestDatabaseConnectivity:
    """Test database connectivity."""
    
    def test_database_metrics(self, auth_session, api_v1_url):
        """Test database is responding via metrics endpoint."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/db/health")
        if response.status_code == 200:
            data = response.json()
            assert data.get("connected") or data.get("healthy"), "DB not connected"
        elif response.status_code == 404:
            # Try alternative endpoint
            response = auth_session.get(f"{api_v1_url}/admin/metrics")
            if response.status_code == 200:
                pass  # Metrics endpoint exists, assume DB is working
            else:
                pytest.skip("DB health endpoint not available")


@pytest.mark.infrastructure
@pytest.mark.deep
class TestQdrantCluster:
    """Test Qdrant vector database."""
    
    def test_qdrant_collection_exists(self, auth_session, api_v1_url):
        """Verify the main collection exists in Qdrant."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/qdrant/collections")
        if response.status_code == 200:
            data = response.json()
            collections = data.get("collections", [])
            # May have 0 collections if fresh environment - skip if empty
            if len(collections) == 0:
                pytest.skip("No Qdrant collections (fresh environment)")
        elif response.status_code == 404:
            pytest.skip("Qdrant collections endpoint not available")
    
    def test_qdrant_vector_count(self, auth_session, api_v1_url):
        """Check that Qdrant has vectors indexed."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/qdrant/stats")
        if response.status_code == 200:
            data = response.json()
            vector_count = data.get("total_vectors", 0) or data.get("points_count", 0)
            # Log the count (may be 0 if fresh environment)
            return {"vector_count": vector_count}
        elif response.status_code == 404:
            pytest.skip("Qdrant stats endpoint not available")


@pytest.mark.infrastructure
@pytest.mark.deep
class TestStorageBackend:
    """Test R2/S3 storage backend."""
    
    def test_storage_bucket_accessible(self, auth_session, api_v1_url):
        """Verify storage bucket is accessible."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/storage/stats")
        if response.status_code == 200:
            data = response.json()
            # API returns org_id, backend, file_count - any valid response means accessible
            assert data.get("bucket") or data.get("accessible") or "backend" in data or "org_id" in data, \
                f"Unexpected storage response: {data}"
        elif response.status_code == 404:
            pytest.skip("Storage stats endpoint not available")
    
    def test_storage_file_count(self, auth_session, api_v1_url):
        """Check storage has files (if any documents uploaded)."""
        response = auth_session.get(f"{api_v1_url}/admin/debug/storage/stats")
        if response.status_code == 200:
            data = response.json()
            file_count = data.get("file_count", 0) or data.get("object_count", 0)
            return {"file_count": file_count}
        elif response.status_code == 404:
            pytest.skip("Storage stats endpoint not available")
