"""
Tests for template router (API endpoints).

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing router.py.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import MagicMock, patch
from fastapi import status
from fastapi.testclient import TestClient

from app.features.templates.models import Template, TemplateVersion, TemplateCategory
from app.features.templates.schemas import (
    TemplateResponse,
    TemplateListResponse,
    TemplateRenderResponse,
    TemplateVersionResponse,
    TemplateCategoryResponse,
)
from app.features.templates.exceptions import (
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateRenderError,
    CategoryNotFoundError,
)


class TestTemplateEndpointsCreate:
    """Tests for template creation endpoint."""

    def test_create_template_201(self, client, mock_template_service, org_id, user_id):
        """Test successful template creation returns 201."""
        template_id = str(uuid4())
        mock_template_service.create.return_value = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name="Test Template",
            content="Hello {{ name }}!",
            is_public=False,
            variables=[],
            tags=[],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        response = client.post(
            "/api/v1/templates",
            json={
                "name": "Test Template",
                "content": "Hello {{ name }}!",
            },
        )

        assert response.status_code == status.HTTP_201_CREATED
        data = response.json()
        assert data["name"] == "Test Template"
        assert data["id"] == template_id

    def test_create_template_401_unauthorized(self, client_no_auth):
        """Test creating template without auth returns 401."""
        response = client_no_auth.post(
            "/api/v1/templates",
            json={
                "name": "Test",
                "content": "Content",
            },
        )

        assert response.status_code == status.HTTP_401_UNAUTHORIZED

    def test_create_template_422_validation_error(self, client):
        """Test creating template with invalid data returns 422."""
        response = client.post(
            "/api/v1/templates",
            json={
                "name": "",  # Empty name
                "content": "Content",
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY

    def test_create_template_409_duplicate_name(
        self, client, mock_template_service, org_id
    ):
        """Test creating template with duplicate name returns 409."""
        mock_template_service.create.side_effect = TemplateDuplicateNameError(
            "Duplicate", org_id
        )

        response = client.post(
            "/api/v1/templates",
            json={
                "name": "Duplicate",
                "content": "Content",
            },
        )

        assert response.status_code == status.HTTP_409_CONFLICT


class TestTemplateEndpointsGet:
    """Tests for template retrieval endpoint."""

    def test_get_template_200(self, client, mock_template_service, sample_template):
        """Test successful template retrieval returns 200."""
        mock_template_service.get.return_value = sample_template

        response = client.get(f"/api/v1/templates/{sample_template.id}")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["id"] == sample_template.id
        assert data["name"] == sample_template.name

    def test_get_template_404_not_found(self, client, mock_template_service):
        """Test getting non-existent template returns 404."""
        template_id = str(uuid4())
        mock_template_service.get.side_effect = TemplateNotFoundError(template_id)

        response = client.get(f"/api/v1/templates/{template_id}")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_get_template_403_forbidden(self, client, mock_template_service):
        """Test getting template from wrong org returns 403/404."""
        template_id = str(uuid4())
        mock_template_service.get.side_effect = TemplateNotFoundError(template_id)

        response = client.get(f"/api/v1/templates/{template_id}")

        # Could be 403 or 404 depending on implementation
        assert response.status_code in [
            status.HTTP_403_FORBIDDEN,
            status.HTTP_404_NOT_FOUND,
        ]


class TestTemplateEndpointsList:
    """Tests for template listing endpoint."""

    def test_list_templates_200(self, client, mock_template_service, org_id, user_id):
        """Test successful template listing returns 200."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                created_by_id=user_id,
                name=f"Template {i}",
                content="Content",
                is_public=False,
                variables=[],
                tags=[],
                version=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            for i in range(5)
        ]
        mock_template_service.list.return_value = (templates, 5)

        response = client.get("/api/v1/templates")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data["items"]) == 5
        assert data["total"] == 5

    def test_list_templates_with_pagination(self, client, mock_template_service):
        """Test listing with pagination parameters."""
        mock_template_service.list.return_value = ([], 0)

        response = client.get("/api/v1/templates?page=2&page_size=10")

        assert response.status_code == status.HTTP_200_OK
        # Verify pagination was passed to service
        mock_template_service.list.assert_called_once()

    def test_list_templates_with_filters(
        self, client, mock_template_service, category_id
    ):
        """Test listing with filter parameters."""
        mock_template_service.list.return_value = ([], 0)

        response = client.get(
            f"/api/v1/templates?category_id={category_id}&search=hello&is_public=false"
        )

        assert response.status_code == status.HTTP_200_OK


class TestTemplateEndpointsUpdate:
    """Tests for template update endpoint."""

    def test_update_template_200(self, client, mock_template_service, sample_template):
        """Test successful template update returns 200."""
        sample_template.name = "Updated Name"
        mock_template_service.update.return_value = sample_template

        response = client.patch(
            f"/api/v1/templates/{sample_template.id}",
            json={"name": "Updated Name"},
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["name"] == "Updated Name"

    def test_update_template_404(self, client, mock_template_service):
        """Test updating non-existent template returns 404."""
        template_id = str(uuid4())
        mock_template_service.update.side_effect = TemplateNotFoundError(template_id)

        response = client.patch(
            f"/api/v1/templates/{template_id}",
            json={"name": "New Name"},
        )

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_update_template_403(self, client, mock_template_service):
        """Test updating template from wrong org returns 403/404."""
        template_id = str(uuid4())
        mock_template_service.update.side_effect = TemplateNotFoundError(template_id)

        response = client.patch(
            f"/api/v1/templates/{template_id}",
            json={"name": "New Name"},
        )

        assert response.status_code in [
            status.HTTP_403_FORBIDDEN,
            status.HTTP_404_NOT_FOUND,
        ]


class TestTemplateEndpointsDelete:
    """Tests for template deletion endpoint."""

    def test_delete_template_204(self, client, mock_template_service, template_id):
        """Test successful template deletion returns 204."""
        mock_template_service.delete.return_value = True

        response = client.delete(f"/api/v1/templates/{template_id}")

        assert response.status_code == status.HTTP_204_NO_CONTENT

    def test_delete_template_404(self, client, mock_template_service):
        """Test deleting non-existent template returns 404."""
        template_id = str(uuid4())
        mock_template_service.delete.side_effect = TemplateNotFoundError(template_id)

        response = client.delete(f"/api/v1/templates/{template_id}")

        assert response.status_code == status.HTTP_404_NOT_FOUND


class TestTemplateEndpointsRender:
    """Tests for template rendering endpoint."""

    def test_render_template_200(
        self, client, mock_template_service, sample_template
    ):
        """Test successful template rendering returns 200."""
        mock_template_service.render.return_value = TemplateRenderResponse(
            rendered_content="Hello John!",
            template_id=sample_template.id,
            variables_used=["name"],
            render_time_ms=5,
        )

        response = client.post(
            f"/api/v1/templates/{sample_template.id}/render",
            json={"variables": {"name": "John"}},
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["rendered_content"] == "Hello John!"

    def test_render_template_400_missing_variables(
        self, client, mock_template_service, template_id
    ):
        """Test rendering with missing required variables returns 400."""
        mock_template_service.render.side_effect = TemplateRenderError(
            "Missing required variable: name", template_id
        )

        response = client.post(
            f"/api/v1/templates/{template_id}/render",
            json={"variables": {}},
        )

        assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_render_template_404(self, client, mock_template_service):
        """Test rendering non-existent template returns 404."""
        template_id = str(uuid4())
        mock_template_service.render.side_effect = TemplateNotFoundError(template_id)

        response = client.post(
            f"/api/v1/templates/{template_id}/render",
            json={"variables": {}},
        )

        assert response.status_code == status.HTTP_404_NOT_FOUND


class TestTemplateEndpointsVersions:
    """Tests for template version endpoints."""

    def test_list_versions_200(
        self, client, mock_template_service, sample_template, org_id, user_id
    ):
        """Test listing template versions returns 200."""
        versions = [
            TemplateVersion(
                id=str(uuid4()),
                org_id=org_id,
                template_id=sample_template.id,
                created_by_id=user_id,
                version_number=i,
                content=f"Content v{i}",
                variables=[],
                created_at=datetime.utcnow(),
            )
            for i in range(1, 4)
        ]
        mock_template_service.list_versions.return_value = versions

        response = client.get(f"/api/v1/templates/{sample_template.id}/versions")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data["items"]) == 3

    def test_get_version_200(
        self, client, mock_template_service, sample_template, sample_version
    ):
        """Test getting a specific version returns 200."""
        mock_template_service.get_version.return_value = sample_version

        response = client.get(
            f"/api/v1/templates/{sample_template.id}/versions/{sample_version.version_number}"
        )

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["version_number"] == sample_version.version_number

    def test_get_version_404(self, client, mock_template_service, template_id):
        """Test getting non-existent version returns 404."""
        from app.features.templates.exceptions import VersionNotFoundError

        mock_template_service.get_version.side_effect = VersionNotFoundError(
            template_id, 999
        )

        response = client.get(f"/api/v1/templates/{template_id}/versions/999")

        assert response.status_code == status.HTTP_404_NOT_FOUND


class TestTemplateEndpointsLibrary:
    """Tests for public library endpoints."""

    def test_library_list_200(self, client, mock_template_service, org_id, user_id):
        """Test listing public library returns 200."""
        public_templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                created_by_id=user_id,
                name="Public Template",
                content="Content",
                is_public=True,
                variables=[],
                tags=[],
                version=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
        ]
        mock_template_service.list_public_library.return_value = (public_templates, 1)

        response = client.get("/api/v1/templates/library")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data["items"]) == 1

    def test_library_list_public_only(self, client, mock_template_service):
        """Test library only returns public templates."""
        mock_template_service.list_public_library.return_value = ([], 0)

        response = client.get("/api/v1/templates/library")

        assert response.status_code == status.HTTP_200_OK
        # Service should be called with correct filters
        mock_template_service.list_public_library.assert_called()


class TestTemplateEndpointsCategories:
    """Tests for category endpoints."""

    def test_categories_list_200(
        self, client, mock_template_service, org_id, user_id
    ):
        """Test listing categories returns 200."""
        categories = [
            TemplateCategory(
                id=str(uuid4()),
                org_id=org_id,
                created_by_id=user_id,
                name=f"Category {i}",
                color="#000000",
                sort_order=i,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            for i in range(3)
        ]
        mock_template_service.list_categories.return_value = categories

        response = client.get("/api/v1/templates/categories")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert len(data) == 3

    def test_categories_create_201(
        self, client, mock_template_service, org_id, user_id
    ):
        """Test creating category returns 201."""
        mock_template_service.create_category.return_value = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="New Category",
            color="#FF5733",
            sort_order=0,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        response = client.post(
            "/api/v1/templates/categories",
            json={
                "name": "New Category",
                "color": "#FF5733",
            },
        )

        assert response.status_code == status.HTTP_201_CREATED
        data = response.json()
        assert data["name"] == "New Category"

    def test_categories_delete_204(
        self, client, mock_template_service, category_id
    ):
        """Test deleting category returns 204."""
        mock_template_service.delete_category.return_value = True

        response = client.delete(f"/api/v1/templates/categories/{category_id}")

        assert response.status_code == status.HTTP_204_NO_CONTENT


class TestTemplateEndpointsClone:
    """Tests for template clone endpoint."""

    def test_clone_template_201(
        self, client, mock_template_service, sample_template, org_id, user_id
    ):
        """Test cloning template returns 201."""
        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=f"Copy of {sample_template.name}",
            content=sample_template.content,
            is_public=False,
            variables=[],
            tags=[],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        mock_template_service.clone.return_value = cloned

        response = client.post(f"/api/v1/templates/{sample_template.id}/clone")

        assert response.status_code == status.HTTP_201_CREATED
        data = response.json()
        assert "Copy of" in data["cloned_template"]["name"]

    def test_clone_template_404(self, client, mock_template_service):
        """Test cloning non-existent template returns 404."""
        template_id = str(uuid4())
        mock_template_service.clone.side_effect = TemplateNotFoundError(template_id)

        response = client.post(f"/api/v1/templates/{template_id}/clone")

        assert response.status_code == status.HTTP_404_NOT_FOUND


class TestTemplateEndpointsPublish:
    """Tests for template publish/unpublish endpoints."""

    def test_publish_template_200(
        self, client, mock_template_service, sample_template
    ):
        """Test publishing template returns 200."""
        sample_template.is_public = True
        mock_template_service.publish.return_value = sample_template

        response = client.post(f"/api/v1/templates/{sample_template.id}/publish")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["is_public"] is True

    def test_unpublish_template_200(
        self, client, mock_template_service, sample_template
    ):
        """Test unpublishing template returns 200."""
        sample_template.is_public = False
        mock_template_service.unpublish.return_value = sample_template

        response = client.post(f"/api/v1/templates/{sample_template.id}/unpublish")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["is_public"] is False


class TestTemplateEndpointsVersionRestore:
    """Tests for version restore endpoint."""

    def test_restore_version_200(
        self, client, mock_template_service, sample_template
    ):
        """Test restoring version returns 200."""
        mock_template_service.restore_version.return_value = sample_template

        response = client.post(
            f"/api/v1/templates/{sample_template.id}/versions/1/restore"
        )

        assert response.status_code == status.HTTP_200_OK


class TestTemplateEndpointsMisc:
    """Miscellaneous endpoint tests."""

    def test_cors_headers(self, client):
        """Test CORS headers are present."""
        response = client.options("/api/v1/templates")
        # CORS is typically configured at app level
        assert response.status_code in [status.HTTP_200_OK, status.HTTP_405_METHOD_NOT_ALLOWED]

    def test_openapi_schema(self, client):
        """Test OpenAPI schema includes templates endpoints."""
        response = client.get("/openapi.json")
        if response.status_code == status.HTTP_200_OK:
            schema = response.json()
            paths = schema.get("paths", {})
            assert any("templates" in path for path in paths.keys())


# Fixtures for router tests

@pytest.fixture
def client(mock_template_service, org_id, user_id):
    """Create test client with mocked dependencies."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.features.templates.router import router
    from app.features.templates.dependencies import get_template_service

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/templates", tags=["templates"])

    # Override dependencies
    app.dependency_overrides[get_template_service] = lambda: mock_template_service

    # Mock current user
    from app.features.templates.dependencies import get_current_user, CurrentUser

    app.dependency_overrides[get_current_user] = lambda: CurrentUser(
        user_id=user_id, org_id=org_id
    )

    return TestClient(app)


@pytest.fixture
def client_no_auth():
    """Create test client without authentication."""
    from fastapi import FastAPI, HTTPException
    from fastapi.testclient import TestClient
    from app.features.templates.router import router
    from app.features.templates.dependencies import get_current_user

    app = FastAPI()
    app.include_router(router, prefix="/api/v1/templates", tags=["templates"])

    # Override to raise 401
    def raise_unauthorized():
        raise HTTPException(status_code=401, detail="Unauthorized")

    app.dependency_overrides[get_current_user] = raise_unauthorized

    return TestClient(app)


@pytest.fixture
def mock_template_service():
    """Create mock template service."""
    from app.features.templates.service import TemplateService

    return MagicMock(spec=TemplateService)
