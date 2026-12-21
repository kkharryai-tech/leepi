"""
Tests for template schemas.

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing schemas.py.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from pydantic import ValidationError

from app.features.templates.schemas import (
    TemplateCreateRequest,
    TemplateUpdateRequest,
    TemplateResponse,
    TemplateListRequest,
    TemplateListResponse,
    TemplateRenderRequest,
    TemplateRenderResponse,
    TemplateVariableSchema,
    TemplateCategoryCreateRequest,
    TemplateCategoryResponse,
    TemplateVersionResponse,
    TemplateFilterSchema,
    SortByEnum,
    SortOrderEnum,
    VariableTypeEnum,
)


class TestTemplateVariableSchema:
    """Tests for TemplateVariableSchema."""

    def test_variable_schema_valid(self):
        """Test valid variable schema."""
        variable = TemplateVariableSchema(
            name="username",
            type="string",
            required=True,
            default=None,
            description="The user's name",
        )

        assert variable.name == "username"
        assert variable.type == "string"
        assert variable.required is True
        assert variable.default is None
        assert variable.description == "The user's name"

    def test_variable_schema_with_default(self):
        """Test variable schema with default value."""
        variable = TemplateVariableSchema(
            name="count",
            type="number",
            required=False,
            default=10,
        )

        assert variable.name == "count"
        assert variable.default == 10
        assert variable.required is False

    def test_variable_schema_types(self):
        """Test different variable types."""
        string_var = TemplateVariableSchema(name="str_var", type="string")
        number_var = TemplateVariableSchema(name="num_var", type="number")
        boolean_var = TemplateVariableSchema(name="bool_var", type="boolean")
        list_var = TemplateVariableSchema(name="list_var", type="list")

        assert string_var.type == "string"
        assert number_var.type == "number"
        assert boolean_var.type == "boolean"
        assert list_var.type == "list"


class TestTemplateCreateRequest:
    """Tests for TemplateCreateRequest schema."""

    def test_create_schema_validation_success(self):
        """Test creating a valid template request."""
        request = TemplateCreateRequest(
            name="Test Template",
            content="Hello {{ name }}!",
            description="A test template",
        )

        assert request.name == "Test Template"
        assert request.content == "Hello {{ name }}!"
        assert request.description == "A test template"

    def test_create_required_fields(self):
        """Test that name and content are required."""
        # Should fail without name
        with pytest.raises(ValidationError):
            TemplateCreateRequest(content="Hello")

        # Should fail without content
        with pytest.raises(ValidationError):
            TemplateCreateRequest(name="Test")

    def test_create_optional_fields(self):
        """Test optional fields have correct defaults."""
        request = TemplateCreateRequest(
            name="Test",
            content="Content",
        )

        assert request.description is None
        assert request.category_id is None
        assert request.is_public is False
        assert request.variables == []
        assert request.tags == []

    def test_create_with_variables(self):
        """Test creating request with variables."""
        request = TemplateCreateRequest(
            name="Test",
            content="Hello {{ name }}!",
            variables=[
                TemplateVariableSchema(name="name", type="string", required=True),
            ],
        )

        assert len(request.variables) == 1
        assert request.variables[0].name == "name"

    def test_create_name_min_length(self):
        """Test name minimum length validation."""
        with pytest.raises(ValidationError) as exc_info:
            TemplateCreateRequest(
                name="",  # Empty name
                content="Content",
            )
        assert "name" in str(exc_info.value).lower()

    def test_create_name_max_length(self):
        """Test name maximum length validation."""
        with pytest.raises(ValidationError) as exc_info:
            TemplateCreateRequest(
                name="A" * 256,  # Exceeds 255 chars
                content="Content",
            )
        assert "name" in str(exc_info.value).lower()

    def test_create_content_max_length(self):
        """Test content maximum length validation."""
        # Content should have a reasonable max length
        large_content = "A" * 100001  # Over 100KB
        with pytest.raises(ValidationError):
            TemplateCreateRequest(
                name="Test",
                content=large_content,
            )

    def test_create_tags_validation(self):
        """Test tags list validation."""
        request = TemplateCreateRequest(
            name="Test",
            content="Content",
            tags=["tag1", "tag2", "tag3"],
        )

        assert request.tags == ["tag1", "tag2", "tag3"]

    def test_create_tags_max_count(self):
        """Test maximum number of tags."""
        with pytest.raises(ValidationError):
            TemplateCreateRequest(
                name="Test",
                content="Content",
                tags=["tag" + str(i) for i in range(21)],  # Over 20 tags
            )


class TestTemplateUpdateRequest:
    """Tests for TemplateUpdateRequest schema."""

    def test_update_schema_partial(self):
        """Test partial update with only some fields."""
        request = TemplateUpdateRequest(name="New Name")

        assert request.name == "New Name"
        assert request.content is None
        assert request.description is None

    def test_update_all_fields(self):
        """Test update with all fields."""
        request = TemplateUpdateRequest(
            name="Updated Name",
            description="Updated description",
            content="Updated content",
            category_id=str(uuid4()),
            is_public=True,
            tags=["updated"],
        )

        assert request.name == "Updated Name"
        assert request.description == "Updated description"
        assert request.content == "Updated content"
        assert request.is_public is True

    def test_update_empty_is_valid(self):
        """Test that empty update is valid (no-op)."""
        request = TemplateUpdateRequest()
        assert request.name is None
        assert request.content is None


class TestTemplateResponse:
    """Tests for TemplateResponse schema."""

    def test_response_serialization(self):
        """Test response schema serialization."""
        now = datetime.utcnow()
        response = TemplateResponse(
            id=str(uuid4()),
            name="Test",
            content="Content",
            description="Description",
            org_id=str(uuid4()),
            created_by_id=str(uuid4()),
            category_id=None,
            is_public=False,
            variables=[],
            tags=[],
            version=1,
            created_at=now,
            updated_at=now,
        )

        assert response.name == "Test"
        assert response.created_at == now

    def test_response_with_versions(self):
        """Test response includes version count."""
        response = TemplateResponse(
            id=str(uuid4()),
            name="Test",
            content="Content",
            org_id=str(uuid4()),
            created_by_id=str(uuid4()),
            is_public=False,
            variables=[],
            tags=[],
            version=3,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        assert response.version == 3

    def test_response_from_attributes(self):
        """Test from_attributes config for ORM mapping."""
        # This tests that the schema can be constructed from ORM objects
        # The actual ORM mapping is tested in integration tests
        assert hasattr(TemplateResponse, "model_config")


class TestTemplateListRequest:
    """Tests for TemplateListRequest schema."""

    def test_list_request_defaults(self):
        """Test default pagination values."""
        request = TemplateListRequest()

        assert request.page == 1
        assert request.page_size == 20

    def test_list_request_pagination(self):
        """Test custom pagination."""
        request = TemplateListRequest(page=3, page_size=50)

        assert request.page == 3
        assert request.page_size == 50

    def test_list_request_page_min(self):
        """Test page minimum value."""
        with pytest.raises(ValidationError):
            TemplateListRequest(page=0)

    def test_list_request_page_size_min(self):
        """Test page_size minimum value."""
        with pytest.raises(ValidationError):
            TemplateListRequest(page_size=0)

    def test_list_request_page_size_max(self):
        """Test page_size maximum value."""
        with pytest.raises(ValidationError):
            TemplateListRequest(page_size=101)

    def test_list_request_with_filters(self):
        """Test list request with filters."""
        request = TemplateListRequest(
            page=1,
            page_size=20,
            category_id=str(uuid4()),
            search="greeting",
            tags=["email"],
            is_public=True,
            sort_by=SortByEnum.NAME,
            sort_order=SortOrderEnum.ASC,
        )

        assert request.search == "greeting"
        assert request.sort_by == SortByEnum.NAME
        assert request.sort_order == SortOrderEnum.ASC


class TestTemplateListResponse:
    """Tests for TemplateListResponse schema."""

    def test_list_response_pagination(self):
        """Test paginated response structure."""
        now = datetime.utcnow()
        template_resp = TemplateResponse(
            id=str(uuid4()),
            name="Test",
            content="Content",
            org_id=str(uuid4()),
            created_by_id=str(uuid4()),
            is_public=False,
            variables=[],
            tags=[],
            version=1,
            created_at=now,
            updated_at=now,
        )

        response = TemplateListResponse(
            items=[template_resp],
            total=100,
            page=2,
            page_size=20,
            total_pages=5,
            has_next=True,
            has_prev=True,
        )

        assert len(response.items) == 1
        assert response.total == 100
        assert response.has_next is True
        assert response.has_prev is True


class TestTemplateRenderRequest:
    """Tests for TemplateRenderRequest schema."""

    def test_render_request_with_variables(self):
        """Test render request with variables."""
        request = TemplateRenderRequest(
            variables={
                "name": "John",
                "company": "Acme",
            }
        )

        assert request.variables["name"] == "John"
        assert request.variables["company"] == "Acme"

    def test_render_request_empty_variables(self):
        """Test render request with no variables."""
        request = TemplateRenderRequest()

        assert request.variables == {}


class TestTemplateRenderResponse:
    """Tests for TemplateRenderResponse schema."""

    def test_render_response(self):
        """Test render response structure."""
        response = TemplateRenderResponse(
            rendered_content="Hello John! Welcome to Acme.",
            template_id=str(uuid4()),
            variables_used=["name", "company"],
            render_time_ms=15,
        )

        assert response.rendered_content == "Hello John! Welcome to Acme."
        assert len(response.variables_used) == 2
        assert response.render_time_ms == 15


class TestTemplateCategorySchemas:
    """Tests for TemplateCategory schemas."""

    def test_category_create_request(self):
        """Test category create request."""
        request = TemplateCategoryCreateRequest(
            name="Marketing",
            description="Marketing templates",
            color="#FF5733",
            icon="megaphone",
        )

        assert request.name == "Marketing"
        assert request.color == "#FF5733"

    def test_category_response(self):
        """Test category response."""
        response = TemplateCategoryResponse(
            id=str(uuid4()),
            name="Marketing",
            description="Marketing templates",
            color="#FF5733",
            icon="megaphone",
            sort_order=0,
            org_id=str(uuid4()),
            template_count=5,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        assert response.name == "Marketing"
        assert response.template_count == 5


class TestTemplateVersionResponse:
    """Tests for TemplateVersionResponse schema."""

    def test_version_response(self):
        """Test version response structure."""
        response = TemplateVersionResponse(
            id=str(uuid4()),
            template_id=str(uuid4()),
            version_number=2,
            content="Version 2 content",
            variables=[],
            change_summary="Updated greeting",
            created_by_id=str(uuid4()),
            created_at=datetime.utcnow(),
        )

        assert response.version_number == 2
        assert response.change_summary == "Updated greeting"


class TestTemplateFilterSchema:
    """Tests for TemplateFilterSchema."""

    def test_filter_schema(self):
        """Test filter schema options."""
        filter_schema = TemplateFilterSchema(
            category_id=str(uuid4()),
            tags=["email", "marketing"],
            is_public=True,
            search="welcome",
            created_by_id=str(uuid4()),
        )

        assert len(filter_schema.tags) == 2
        assert filter_schema.is_public is True


class TestEnumSchemas:
    """Tests for enum schemas."""

    def test_sort_by_enum(self):
        """Test sort by options."""
        assert SortByEnum.NAME == "name"
        assert SortByEnum.CREATED_AT == "created_at"
        assert SortByEnum.UPDATED_AT == "updated_at"

    def test_sort_order_enum(self):
        """Test sort order options."""
        assert SortOrderEnum.ASC == "asc"
        assert SortOrderEnum.DESC == "desc"

    def test_variable_type_enum(self):
        """Test variable type options."""
        assert VariableTypeEnum.STRING == "string"
        assert VariableTypeEnum.NUMBER == "number"
        assert VariableTypeEnum.BOOLEAN == "boolean"
        assert VariableTypeEnum.LIST == "list"


class TestSchemaDatetimeSerialization:
    """Tests for datetime serialization in schemas."""

    def test_datetime_serialization(self):
        """Test datetime fields serialize correctly."""
        now = datetime.utcnow()
        response = TemplateResponse(
            id=str(uuid4()),
            name="Test",
            content="Content",
            org_id=str(uuid4()),
            created_by_id=str(uuid4()),
            is_public=False,
            variables=[],
            tags=[],
            version=1,
            created_at=now,
            updated_at=now,
        )

        # Ensure datetime is serializable
        data = response.model_dump()
        assert "created_at" in data
        assert "updated_at" in data


class TestSchemaJsonVariablesValidation:
    """Tests for JSON variables validation."""

    def test_variables_validation(self):
        """Test variables list validation."""
        request = TemplateCreateRequest(
            name="Test",
            content="Hello {{ name }}!",
            variables=[
                TemplateVariableSchema(
                    name="name",
                    type="string",
                    required=True,
                ),
            ],
        )

        assert len(request.variables) == 1
        assert request.variables[0].name == "name"

    def test_duplicate_variable_names(self):
        """Test that duplicate variable names are handled."""
        # Could be caught by validation or allowed (implementation choice)
        request = TemplateCreateRequest(
            name="Test",
            content="Hello {{ name }}!",
            variables=[
                TemplateVariableSchema(name="name", type="string"),
                TemplateVariableSchema(name="name", type="string"),  # Duplicate
            ],
        )
        # Just verify it doesn't crash - behavior depends on implementation
        assert len(request.variables) == 2
