"""
Tests for Classification Endpoints.
"""

import pytest
from uuid import uuid4
from httpx import AsyncClient

from app.features.intelligence.models import DocumentCategory
from app.features.intelligence.schemas import (
    ClassificationResponse,
    CategoryScore,
)

class TestClassifyDocumentEndpoint:
    """Tests for POST /intelligence/documents/{id}/classify endpoint."""

    @pytest.mark.asyncio
    async def test_classify_document_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test document classification."""
        document_id = str(uuid4())

        mock_intelligence_service.classify_document.return_value = ClassificationResponse(
            document_id=document_id,
            primary_category=DocumentCategory.INVOICE,
            confidence=0.95,
            all_categories=[
                CategoryScore(category=DocumentCategory.INVOICE, confidence=0.95),
                CategoryScore(category=DocumentCategory.RECEIPT, confidence=0.03),
            ],
            classifier_used="llm",
            reasoning="Contains invoice number and line items",
        )

        response = await test_client.post(
            f"/api/v1/intelligence/documents/{document_id}/classify",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["primary_category"] == "invoice"
        assert data["confidence"] == 0.95


class TestGetClassificationEndpoint:
    """Tests for GET /intelligence/documents/{id}/classification endpoint."""

    @pytest.mark.asyncio
    async def test_get_classification_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting document classification."""
        document_id = str(uuid4())

        mock_intelligence_service.get_classification.return_value = ClassificationResponse(
            document_id=document_id,
            primary_category=DocumentCategory.INVOICE,
            confidence=0.95,
            all_categories=[
                CategoryScore(category=DocumentCategory.INVOICE, confidence=0.95),
            ],
            classifier_used="llm",
        )

        response = await test_client.get(
            f"/api/v1/intelligence/documents/{document_id}/classification",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert data["primary_category"] == "invoice"

    @pytest.mark.asyncio
    async def test_get_classification_not_found(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting classification when not classified."""
        document_id = str(uuid4())

        mock_intelligence_service.get_classification.return_value = None

        response = await test_client.get(
            f"/api/v1/intelligence/documents/{document_id}/classification",
            headers=auth_headers,
        )

        assert response.status_code == 404
