"""
Tests for Diff router.

Tests written BEFORE implementation following TDD.
"""

import pytest
from datetime import datetime
from unittest.mock import MagicMock, AsyncMock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.features.diff.router import router
from app.features.diff.dependencies import get_diff_service
from app.identity.auth.dependencies import get_current_user
from app.features.diff.schemas import (
    DiffType,
    DiffFormat,
    DiffOptions,
    TextDiffResponse,
    SemanticDiffResponse,
    StructuredDiffResponse,
    DocumentDiffResponse,
    DiffStatistics,
    DiffHistoryResponse,
    DiffHistoryItem,
    StructuredChange,
)


@pytest.fixture
def mock_diff_service() -> AsyncMock:
    """Mock diff service."""
    service = AsyncMock()

    # Default responses
    service.diff_text.return_value = TextDiffResponse(
        diff_id=str(uuid4()),
        diff_type=DiffType.TEXT,
        diff_output="--- original\n+++ modified\n",
        statistics=DiffStatistics(
            additions=1,
            deletions=1,
            modifications=0,
            total_changes=2,
        ),
        created_at=datetime.utcnow(),
    )

    service.diff_semantic.return_value = SemanticDiffResponse(
        diff_id=str(uuid4()),
        diff_type=DiffType.SEMANTIC,
        similarity_score=0.85,
        semantic_changes=[],
        created_at=datetime.utcnow(),
    )

    service.diff_structured.return_value = StructuredDiffResponse(
        diff_id=str(uuid4()),
        diff_type=DiffType.STRUCTURED,
        changes=[],
        statistics=DiffStatistics(
            additions=0,
            deletions=0,
            modifications=0,
            total_changes=0,
        ),
        created_at=datetime.utcnow(),
    )

    service.get_history.return_value = DiffHistoryResponse(
        items=[],
        total=0,
        page=1,
        page_size=20,
    )

    return service


@pytest.fixture
def app(mock_diff_service: AsyncMock) -> FastAPI:
    """Create test FastAPI app with dependency overrides."""
    app = FastAPI()
    # Router already has prefix="/diff", so use /api/v1 as the additional prefix
    app.include_router(router, prefix="/api/v1")

    # Override dependencies
    app.dependency_overrides[get_diff_service] = lambda: mock_diff_service
    mock_user = MagicMock()
    mock_user.org_id = str(uuid4())
    mock_user.id = str(uuid4())
    app.dependency_overrides[get_current_user] = lambda: mock_user

    return app


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """Create test client."""
    return TestClient(app)


class TestTextDiffEndpoint:
    """Tests for POST /text endpoint."""

    def test_post_text_diff_200(
        self,
        client: TestClient,
    ):
        """POST /diff/text returns diff result."""
        response = client.post(
            "/api/v1/diff/text",
            json={
                "original": "Hello World",
                "modified": "Hello Universe",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "diff_id" in data
        assert data["diff_type"] == "text"

    def test_post_text_diff_with_options(
        self,
        client: TestClient,
    ):
        """POST /diff/text with options."""
        response = client.post(
            "/api/v1/diff/text",
            json={
                "original": "Hello   World",
                "modified": "Hello World",
                "options": {
                    "ignore_whitespace": True,
                    "output_format": "unified",
                },
            },
        )

        assert response.status_code == 200

    def test_post_text_diff_422_invalid_input(
        self,
        client: TestClient,
    ):
        """Returns 422 for invalid input (missing required field)."""
        response = client.post(
            "/api/v1/diff/text",
            json={
                "original": "Hello",
                # missing 'modified'
            },
        )

        assert response.status_code == 422  # Validation error


class TestSemanticDiffEndpoint:
    """Tests for POST /semantic endpoint."""

    def test_post_semantic_diff_200(
        self,
        client: TestClient,
    ):
        """POST /diff/semantic returns semantic diff."""
        response = client.post(
            "/api/v1/diff/semantic",
            json={
                "original": "The quick brown fox.",
                "modified": "A fast brown fox.",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert "similarity_score" in data

    def test_post_semantic_diff_with_threshold(
        self,
        client: TestClient,
    ):
        """POST /diff/semantic with custom threshold."""
        response = client.post(
            "/api/v1/diff/semantic",
            json={
                "original": "Hello",
                "modified": "World",
                "similarity_threshold": 0.9,
            },
        )

        assert response.status_code == 200


class TestStructuredDiffEndpoint:
    """Tests for POST /structured endpoint."""

    def test_post_structured_diff_json(
        self,
        client: TestClient,
    ):
        """POST /diff/structured for JSON content."""
        response = client.post(
            "/api/v1/diff/structured",
            json={
                "original": '{"name": "John"}',
                "modified": '{"name": "Jane"}',
                "content_type": "json",
            },
        )

        assert response.status_code == 200


class TestDocumentDiffEndpoint:
    """Tests for GET /documents/{id1}/{id2} endpoint."""

    def test_get_document_diff_200(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """GET /diff/documents/{id1}/{id2} returns diff."""
        doc_id_1 = str(uuid4())
        doc_id_2 = str(uuid4())

        mock_diff_service.diff_documents.return_value = DocumentDiffResponse(
            diff_id=str(uuid4()),
            original_document_id=doc_id_1,
            modified_document_id=doc_id_2,
            diff_type=DiffType.TEXT,
            statistics=DiffStatistics(total_changes=5),
            created_at=datetime.utcnow(),
        )

        response = client.get(
            f"/api/v1/diff/documents/{doc_id_1}/{doc_id_2}",
        )

        assert response.status_code == 200

    def test_get_document_diff_404(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """Returns 404 for non-existent document."""
        from app.features.diff.exceptions import DocumentNotFoundError

        mock_diff_service.diff_documents.side_effect = DocumentNotFoundError("doc-id")

        response = client.get(
            f"/api/v1/diff/documents/{uuid4()}/{uuid4()}",
        )

        assert response.status_code == 404


class TestHistoryEndpoint:
    """Tests for GET /history endpoint."""

    def test_get_diff_history_200(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """GET /diff/history returns history."""
        mock_diff_service.get_history.return_value = DiffHistoryResponse(
            items=[
                DiffHistoryItem(
                    id=str(uuid4()),
                    diff_type=DiffType.TEXT,
                    source_type="raw",
                    additions=5,
                    deletions=3,
                    similarity_score=0.8,
                    created_at=datetime.utcnow(),
                )
            ],
            total=1,
            page=1,
            page_size=20,
        )

        response = client.get(
            "/api/v1/diff/history",
        )

        assert response.status_code == 200
        data = response.json()
        assert "items" in data
        assert "total" in data

    def test_get_diff_history_pagination(
        self,
        client: TestClient,
    ):
        """GET /diff/history with pagination."""
        response = client.get(
            "/api/v1/diff/history?page=2&page_size=10",
        )

        assert response.status_code == 200


class TestGetDiffEndpoint:
    """Tests for GET /{id} endpoint."""

    def test_get_diff_result_200(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """GET /diff/{id} returns specific result."""
        diff_id = str(uuid4())

        mock_diff_service.get_diff.return_value = MagicMock(
            id=diff_id,
            diff_type="text",
            source_type="raw",
            diff_output="diff content",
            additions=5,
            deletions=3,
            modifications=0,
            similarity_score=0.85,
            created_at=datetime.utcnow(),
        )

        response = client.get(
            f"/api/v1/diff/{diff_id}",
        )

        assert response.status_code == 200

    def test_get_diff_result_404(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """Returns 404 for non-existent diff."""
        from app.features.diff.exceptions import DiffNotFoundError

        mock_diff_service.get_diff.side_effect = DiffNotFoundError("diff-id")

        response = client.get(
            f"/api/v1/diff/{uuid4()}",
        )

        assert response.status_code == 404


class TestDeleteHistoryEndpoint:
    """Tests for DELETE /history endpoint."""

    def test_delete_history_200(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """DELETE /diff/history clears history."""
        mock_diff_service.clear_history.return_value = 5

        response = client.delete(
            "/api/v1/diff/history",
        )

        assert response.status_code == 200
        data = response.json()
        assert data["deleted_count"] == 5


class TestVersionDiffEndpoint:
    """Tests for GET /versions/{document_id}/{v1}/{v2} endpoint."""

    def test_get_version_diff_200(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """GET /diff/versions/{doc_id}/{v1}/{v2} returns diff."""
        from app.features.diff.schemas import VersionDiffResponse

        doc_id = str(uuid4())

        mock_diff_service.diff_versions.return_value = VersionDiffResponse(
            diff_id=str(uuid4()),
            document_id=doc_id,
            version_1=1,
            version_2=2,
            diff_type=DiffType.TEXT,
            statistics=DiffStatistics(total_changes=3),
            created_at=datetime.utcnow(),
        )

        response = client.get(
            f"/api/v1/diff/versions/{doc_id}/1/2",
        )

        assert response.status_code == 200

    def test_get_version_diff_404(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """Returns 404 for non-existent version."""
        from app.features.diff.exceptions import VersionNotFoundError

        mock_diff_service.diff_versions.side_effect = VersionNotFoundError(
            str(uuid4()), 99
        )

        response = client.get(
            f"/api/v1/diff/versions/{uuid4()}/1/99",
        )

        assert response.status_code == 404


class TestErrorHandling:
    """Tests for error handling in router."""

    def test_binary_content_error(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """Returns 400 for binary content."""
        from app.features.diff.exceptions import BinaryContentError

        mock_diff_service.diff_text.side_effect = BinaryContentError()

        response = client.post(
            "/api/v1/diff/text",
            json={
                "original": "binary content",
                "modified": "modified",
            },
        )

        assert response.status_code == 400

    def test_invalid_content_error(
        self,
        client: TestClient,
        mock_diff_service: AsyncMock,
    ):
        """Returns 400 for invalid structured content."""
        from app.features.diff.exceptions import InvalidContentError

        mock_diff_service.diff_structured.side_effect = InvalidContentError(
            "json", "Invalid JSON"
        )

        response = client.post(
            "/api/v1/diff/structured",
            json={
                "original": "not json",
                "modified": '{"valid": true}',
                "content_type": "json",
            },
        )

        assert response.status_code == 400
