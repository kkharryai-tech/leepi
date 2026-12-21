"""
Bookkeeper API Tests - Leepi.ai E2E

Tests for /api/v1/bookkeeper/* endpoints:
- Vendors CRUD
- Categories CRUD
- Transactions
- AI vendor matching
- Analytics
"""

import pytest
import requests
from datetime import datetime, timedelta


@pytest.mark.bookkeeper
@pytest.mark.e2e
class TestBookkeeperVendors:
    """Test suite for Bookkeeper Vendor endpoints."""

    def test_create_vendor(self, api_v1_url: str, auth_headers: dict):
        """Test creating a vendor."""
        response = requests.post(
            f"{api_v1_url}/bookkeeper/vendors",
            headers=auth_headers,
            json={
                "name": "E2E Test Vendor",
                "email": "e2e-test-vendor@example.com"
            },
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code in [200, 201], f"Failed to create vendor: {response.text}"
        
        vendor = response.json()
        assert "id" in vendor
        
        vendor_id = vendor["id"]
        print(f"✅ Created vendor: {vendor['name']} ({vendor_id[:8]}...)")
        
        # Cleanup
        requests.delete(
            f"{api_v1_url}/bookkeeper/vendors/{vendor_id}",
            headers=auth_headers,
            timeout=30
        )

    def test_list_vendors(self, api_v1_url: str, auth_headers: dict):
        """Test listing vendors."""
        response = requests.get(
            f"{api_v1_url}/bookkeeper/vendors",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code == 200, f"Failed to list vendors: {response.text}"
        print("✅ Vendors listed successfully")


@pytest.mark.bookkeeper
@pytest.mark.e2e
class TestBookkeeperCategories:
    """Test suite for Bookkeeper Category endpoints."""

    def test_create_category(self, api_v1_url: str, auth_headers: dict):
        """Test creating a category."""
        response = requests.post(
            f"{api_v1_url}/bookkeeper/categories",
            headers=auth_headers,
            json={
                "name": "E2E Test Category",
                "type": "expense"
            },
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code in [200, 201], f"Failed to create category: {response.text}"
        
        category = response.json()
        assert "id" in category
        
        category_id = category["id"]
        print(f"✅ Created category: {category['name']}")
        
        # Cleanup
        requests.delete(
            f"{api_v1_url}/bookkeeper/categories/{category_id}",
            headers=auth_headers,
            timeout=30
        )

    def test_list_categories(self, api_v1_url: str, auth_headers: dict):
        """Test listing categories."""
        response = requests.get(
            f"{api_v1_url}/bookkeeper/categories",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code == 200, f"Failed to list categories: {response.text}"
        print("✅ Categories listed successfully")


@pytest.mark.bookkeeper
@pytest.mark.e2e
class TestBookkeeperTransactions:
    """Test suite for Bookkeeper Transaction endpoints."""

    def test_create_transaction(self, api_v1_url: str, auth_headers: dict):
        """Test creating a transaction."""
        yesterday = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
        
        response = requests.post(
            f"{api_v1_url}/bookkeeper/transactions",
            headers=auth_headers,
            json={
                "date": yesterday,
                "amount": -99.99,
                "description": "E2E Test Transaction"
            },
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code in [200, 201], f"Failed to create transaction: {response.text}"
        
        transaction = response.json()
        assert "id" in transaction
        
        trans_id = transaction["id"]
        print(f"✅ Created transaction: ${abs(transaction.get('amount', 99.99)):.2f}")
        
        # Cleanup
        requests.delete(
            f"{api_v1_url}/bookkeeper/transactions/{trans_id}",
            headers=auth_headers,
            timeout=30
        )

    def test_list_transactions(self, api_v1_url: str, auth_headers: dict):
        """Test listing transactions."""
        response = requests.get(
            f"{api_v1_url}/bookkeeper/transactions",
            headers=auth_headers,
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper API not available")
        
        assert response.status_code == 200, f"Failed to list transactions: {response.text}"
        print("✅ Transactions listed successfully")


@pytest.mark.bookkeeper
@pytest.mark.e2e
class TestBookkeeperIntelligence:
    """Test suite for Bookkeeper AI features."""

    def test_vendor_matching(self, api_v1_url: str, auth_headers: dict):
        """Test AI vendor matching."""
        response = requests.post(
            f"{api_v1_url}/bookkeeper/intelligence/match-vendor",
            headers=auth_headers,
            json={"vendor_name": "Amazon"},
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper Intelligence API not available")
        
        assert response.status_code in [200, 201], f"Vendor matching failed: {response.text}"
        
        result = response.json()
        print(f"✅ Vendor matching completed: {result}")

    def test_vendor_spending_analytics(self, api_v1_url: str, auth_headers: dict):
        """Test vendor spending analytics."""
        response = requests.get(
            f"{api_v1_url}/bookkeeper/analytics/vendor-spending",
            headers=auth_headers,
            params={"days": 90, "limit": 10},
            timeout=30
        )
        
        if response.status_code == 404:
            pytest.skip("Bookkeeper Analytics API not available")
        
        assert response.status_code == 200, f"Analytics failed: {response.text}"
        print("✅ Vendor spending analytics retrieved")
