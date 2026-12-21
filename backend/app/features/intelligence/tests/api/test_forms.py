"""
Tests for Form Recognition Endpoints.
"""

import pytest
from uuid import uuid4
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient

from app.features.intelligence.schemas import (
    FormExtractionResponse,
    FormFieldResponse,
)


class TestExtractFormFieldsEndpoint:
    """Tests for POST /intelligence/documents/{id}/forms/extract endpoint."""

    @pytest.mark.asyncio
    async def test_extract_form_fields_success(
        self,
        test_client: AsyncClient,
        auth_headers: dict,
    ):
        """Test form field extraction."""
        document_id = str(uuid4())

        # The endpoint creates its own FormExtractionService internally
        # with local imports, so we mock at the source module level
        mock_result = MagicMock()
        mock_result.document_id = document_id
        mock_field = MagicMock()
        mock_field.field_name = "First Name"
        mock_field.field_value = "John"
        mock_field.field_type = "text"
        mock_field.confidence = 0.98
        mock_result.fields = [mock_field]
        mock_result.extraction_time_ms = 200

        mock_service = AsyncMock()
        mock_service.extract = AsyncMock(return_value=mock_result)

        mock_db = MagicMock()
        mock_async_ctx = AsyncMock()
        mock_async_ctx.__aenter__ = AsyncMock(return_value=mock_db)
        mock_async_ctx.__aexit__ = AsyncMock(return_value=None)

        with patch(
            "app.platform.database.connection.get_async_db_context",
            return_value=mock_async_ctx,
        ), patch(
            "app.features.intelligence.forms.FormExtractionService",
            return_value=mock_service,
        ), patch(
            "app.platform.llm.factory.get_fast_llm_provider",
            return_value=MagicMock(),
        ), patch(
            "app.business.documents.repository.DocumentChunkRepository",
            return_value=MagicMock(),
        ):
            response = await test_client.post(
                f"/api/v1/intelligence/documents/{document_id}/forms/extract",
                headers=auth_headers,
            )

        assert response.status_code == 200
        data = response.json()
        assert len(data["fields"]) == 1
        assert data["fields"][0]["field_name"] == "First Name"


class TestGetFormFieldsEndpoint:
    """Tests for GET /intelligence/documents/{id}/forms/fields endpoint."""

    @pytest.mark.asyncio
    async def test_get_form_fields_success(
        self,
        test_client: AsyncClient,
        mock_intelligence_service,
        auth_headers: dict,
    ):
        """Test getting form fields for a document."""
        document_id = str(uuid4())

        mock_intelligence_service.get_form_fields.return_value = [
            FormFieldResponse(
                id=str(uuid4()),
                field_name="First Name",
                field_value="John",
                field_type="text",
                confidence=0.98,
                is_verified=False,
            ),
        ]

        response = await test_client.get(
            f"/api/v1/intelligence/documents/{document_id}/forms/fields",
            headers=auth_headers,
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data) == 1
