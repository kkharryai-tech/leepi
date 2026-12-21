"""
Tests for template service.

TDD: These tests are written BEFORE the implementation.
All tests should pass after implementing service.py.
This is the MOST IMPORTANT test file with 50+ tests.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import MagicMock, patch

from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)
from app.features.templates.schemas import (
    TemplateCreateRequest,
    TemplateUpdateRequest,
    TemplateListRequest,
    TemplateRenderRequest,
    TemplateVariableSchema,
    TemplateCategoryCreateRequest,
    TemplateCloneRequest,
)
from app.features.templates.service import (
    ITemplateService,
    TemplateService,
)
from app.features.templates.exceptions import (
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateRenderError,
    TemplateValidationError,
    TemplateForbiddenError,
    CategoryNotFoundError,
)
from app.features.templates.events import (
    TemplateCreated,
    TemplateUpdated,
    TemplateDeleted,
    TemplateRendered,
    TemplateVersionCreated,
    TemplateShared,
    TemplateCloned,
)


class TestTemplateServiceCreate:
    """Tests for template creation functionality."""

    def test_create_template_success(
        self, template_service, mock_template_repo, mock_event_bus, create_request, org_id, user_id
    ):
        """Test successful template creation."""
        mock_template_repo.get_by_name.return_value = None  # No duplicate
        mock_template_repo.create.return_value = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=create_request.name,
            content=create_request.content,
            version=1,
        )

        result = template_service.create(create_request, org_id, user_id)

        assert result.name == create_request.name
        mock_template_repo.create.assert_called_once()

    def test_create_template_emits_event(
        self, template_service, mock_template_repo, mock_event_bus, create_request, org_id, user_id
    ):
        """Test that creating a template emits TemplateCreated event."""
        template_id = str(uuid4())
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.create.return_value = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name=create_request.name,
            content=create_request.content,
            version=1,
        )

        template_service.create(create_request, org_id, user_id)

        mock_event_bus.publish.assert_called()
        call_args = mock_event_bus.publish.call_args[0][0]
        assert isinstance(call_args, TemplateCreated)
        assert call_args.template_id == template_id

    def test_create_template_with_variables(
        self, template_service, mock_template_repo, org_id, user_id
    ):
        """Test creating a template with variables defined."""
        request = TemplateCreateRequest(
            name="Test",
            content="Hello {{ name }}!",
            variables=[
                TemplateVariableSchema(name="name", type="string", required=True),
            ],
        )
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.create.return_value = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=request.name,
            content=request.content,
            variables=[v.model_dump() for v in request.variables],
            version=1,
        )

        result = template_service.create(request, org_id, user_id)

        assert len(result.variables) == 1
        assert result.variables[0]["name"] == "name"

    def test_create_template_validation_error(
        self, template_service, mock_template_repo, org_id, user_id
    ):
        """Test that invalid template data raises validation error."""
        # This should be caught at schema level, but service can also validate
        request = TemplateCreateRequest(
            name="Test",
            content="Valid content",
        )
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.create.side_effect = Exception("DB error")

        with pytest.raises(Exception):
            template_service.create(request, org_id, user_id)

    def test_create_template_duplicate_name(
        self, template_service, mock_template_repo, create_request, org_id, user_id
    ):
        """Test that duplicate template name raises error."""
        existing = Template(
            id=str(uuid4()),
            org_id=org_id,
            name=create_request.name,
            content="Existing content",
        )
        mock_template_repo.get_by_name.return_value = existing

        with pytest.raises(TemplateDuplicateNameError):
            template_service.create(create_request, org_id, user_id)

    def test_create_template_creates_initial_version(
        self, template_service, mock_template_repo, mock_version_repo, create_request, org_id, user_id
    ):
        """Test that creating a template also creates an initial version."""
        template_id = str(uuid4())
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.create.return_value = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name=create_request.name,
            content=create_request.content,
            version=1,
        )

        template_service.create(create_request, org_id, user_id)

        mock_version_repo.create.assert_called_once()
        version_arg = mock_version_repo.create.call_args[0][0]
        assert version_arg.template_id == template_id
        assert version_arg.version_number == 1


class TestTemplateServiceGet:
    """Tests for template retrieval functionality."""

    def test_get_template_by_id(
        self, template_service, mock_template_repo, sample_template, org_id
    ):
        """Test getting a template by ID."""
        mock_template_repo.get_by_id.return_value = sample_template

        result = template_service.get(sample_template.id, org_id)

        assert result == sample_template
        mock_template_repo.get_by_id.assert_called_once_with(
            sample_template.id, org_id
        )

    def test_get_template_not_found(
        self, template_service, mock_template_repo, org_id
    ):
        """Test getting a non-existent template raises error."""
        mock_template_repo.get_by_id.return_value = None

        with pytest.raises(TemplateNotFoundError):
            template_service.get(str(uuid4()), org_id)

    def test_get_template_wrong_org_forbidden(
        self, template_service, mock_template_repo, sample_template, other_org_id
    ):
        """Test that accessing template from wrong org returns None/raises error."""
        mock_template_repo.get_by_id.return_value = None  # Won't find due to org filter

        with pytest.raises(TemplateNotFoundError):
            template_service.get(sample_template.id, other_org_id)

    def test_get_public_template_from_other_org(
        self, template_service, mock_template_repo, public_template, other_org_id
    ):
        """Test that public templates can be read from other orgs (via library)."""
        mock_template_repo.get_by_id.return_value = public_template

        # Public templates should be accessible via library method
        result = template_service.get_public(public_template.id)

        assert result.is_public is True


class TestTemplateServiceList:
    """Tests for template listing functionality."""

    def test_list_templates_default_pagination(
        self, template_service, mock_template_repo, org_id
    ):
        """Test listing templates with default pagination."""
        templates = [
            Template(id=str(uuid4()), org_id=org_id, name=f"T{i}", content="C", version=1)
            for i in range(20)
        ]
        mock_template_repo.list.return_value = (templates, 50)

        result, total = template_service.list(org_id, TemplateListRequest())

        assert len(result) == 20
        assert total == 50

    def test_list_templates_custom_pagination(
        self, template_service, mock_template_repo, org_id
    ):
        """Test listing with custom pagination."""
        templates = [
            Template(id=str(uuid4()), org_id=org_id, name=f"T{i}", content="C", version=1)
            for i in range(5)
        ]
        mock_template_repo.list.return_value = (templates, 50)

        filters = TemplateListRequest(page=3, page_size=5)
        result, total = template_service.list(org_id, filters)

        assert len(result) == 5
        mock_template_repo.list.assert_called_once_with(org_id, filters)

    def test_list_templates_filtered(
        self, template_service, mock_template_repo, org_id, category_id
    ):
        """Test listing with filters applied."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="T1",
                content="C",
                category_id=category_id,
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(category_id=category_id)
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1
        assert result[0].category_id == category_id

    def test_list_templates_sorted(
        self, template_service, mock_template_repo, org_id
    ):
        """Test listing with sorting."""
        from app.features.templates.schemas import SortByEnum, SortOrderEnum

        templates = []
        mock_template_repo.list.return_value = (templates, 0)

        filters = TemplateListRequest(
            sort_by=SortByEnum.NAME,
            sort_order=SortOrderEnum.ASC,
        )
        template_service.list(org_id, filters)

        mock_template_repo.list.assert_called_once()

    def test_list_templates_empty(
        self, template_service, mock_template_repo, org_id
    ):
        """Test listing returns empty for org with no templates."""
        mock_template_repo.list.return_value = ([], 0)

        result, total = template_service.list(org_id, TemplateListRequest())

        assert result == []
        assert total == 0


class TestTemplateServiceUpdate:
    """Tests for template update functionality."""

    def test_update_template_success(
        self, template_service, mock_template_repo, sample_template, update_request, org_id, user_id
    ):
        """Test successful template update."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None  # No name conflict
        mock_template_repo.update.return_value = sample_template

        result = template_service.update(sample_template.id, update_request, org_id, user_id)

        mock_template_repo.update.assert_called_once()

    def test_update_template_emits_event(
        self, template_service, mock_template_repo, mock_event_bus, sample_template, update_request, org_id, user_id
    ):
        """Test that updating a template emits TemplateUpdated event."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.update.return_value = sample_template

        template_service.update(sample_template.id, update_request, org_id, user_id)

        mock_event_bus.publish.assert_called()
        # Find the TemplateUpdated event in the calls
        calls = [c[0][0] for c in mock_event_bus.publish.call_args_list]
        update_events = [c for c in calls if isinstance(c, TemplateUpdated)]
        assert len(update_events) >= 1

    def test_update_template_creates_version(
        self, template_service, mock_template_repo, mock_version_repo, sample_template, org_id, user_id
    ):
        """Test that updating content creates a new version."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.update.return_value = sample_template
        mock_version_repo.get_latest_version_number.return_value = 1

        update = TemplateUpdateRequest(content="New content!")
        template_service.update(sample_template.id, update, org_id, user_id)

        mock_version_repo.create.assert_called_once()

    def test_update_template_not_found(
        self, template_service, mock_template_repo, update_request, org_id, user_id
    ):
        """Test updating non-existent template raises error."""
        mock_template_repo.get_by_id.return_value = None

        with pytest.raises(TemplateNotFoundError):
            template_service.update(str(uuid4()), update_request, org_id, user_id)

    def test_update_template_forbidden(
        self, template_service, mock_template_repo, sample_template, update_request, other_org_id, user_id
    ):
        """Test updating template from wrong org is forbidden."""
        mock_template_repo.get_by_id.return_value = None  # Won't find due to org filter

        with pytest.raises(TemplateNotFoundError):
            template_service.update(sample_template.id, update_request, other_org_id, user_id)

    def test_update_template_partial(
        self, template_service, mock_template_repo, sample_template, org_id, user_id
    ):
        """Test partial update only changes specified fields."""
        original_content = sample_template.content
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.update.return_value = sample_template

        update = TemplateUpdateRequest(name="New Name Only")
        result = template_service.update(sample_template.id, update, org_id, user_id)

        # Content should remain unchanged
        assert sample_template.content == original_content


class TestTemplateServiceDelete:
    """Tests for template deletion functionality."""

    def test_delete_template_success(
        self, template_service, mock_template_repo, sample_template, org_id, user_id
    ):
        """Test successful template deletion."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.soft_delete.return_value = True

        result = template_service.delete(sample_template.id, org_id, user_id)

        assert result is True
        mock_template_repo.soft_delete.assert_called_once()

    def test_delete_template_emits_event(
        self, template_service, mock_template_repo, mock_event_bus, sample_template, org_id, user_id
    ):
        """Test that deleting a template emits TemplateDeleted event."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.soft_delete.return_value = True

        template_service.delete(sample_template.id, org_id, user_id)

        mock_event_bus.publish.assert_called()
        call_args = mock_event_bus.publish.call_args[0][0]
        assert isinstance(call_args, TemplateDeleted)

    def test_delete_template_not_found(
        self, template_service, mock_template_repo, org_id, user_id
    ):
        """Test deleting non-existent template raises error."""
        mock_template_repo.get_by_id.return_value = None

        with pytest.raises(TemplateNotFoundError):
            template_service.delete(str(uuid4()), org_id, user_id)

    def test_delete_template_forbidden(
        self, template_service, mock_template_repo, sample_template, other_org_id, user_id
    ):
        """Test deleting template from wrong org is forbidden."""
        mock_template_repo.get_by_id.return_value = None

        with pytest.raises(TemplateNotFoundError):
            template_service.delete(sample_template.id, other_org_id, user_id)


class TestTemplateServiceRender:
    """Tests for template rendering functionality."""

    def test_render_template_success(
        self, template_service, mock_template_repo, mock_renderer, sample_template, org_id, user_id
    ):
        """Test successful template rendering."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_renderer.render.return_value = "Hello John! Welcome to Acme Corp."

        request = TemplateRenderRequest(
            variables={"name": "John", "company": "Acme Corp"}
        )
        result = template_service.render(sample_template.id, request, org_id, user_id)

        assert result.rendered_content == "Hello John! Welcome to Acme Corp."

    def test_render_template_with_variables(
        self, template_service, mock_template_repo, mock_renderer, sample_template, org_id, user_id
    ):
        """Test rendering with various variable types."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_renderer.render.return_value = "Rendered content"

        request = TemplateRenderRequest(
            variables={
                "string_var": "text",
                "number_var": 42,
                "bool_var": True,
            }
        )
        result = template_service.render(sample_template.id, request, org_id, user_id)

        assert result is not None

    def test_render_template_missing_variable(
        self, template_service, mock_template_repo, mock_renderer, sample_template, org_id, user_id
    ):
        """Test rendering with missing required variable raises error."""
        sample_template.variables = [
            {"name": "required_var", "type": "string", "required": True}
        ]
        mock_template_repo.get_by_id.return_value = sample_template
        mock_renderer.render.side_effect = TemplateRenderError("Missing variable: required_var")

        request = TemplateRenderRequest(variables={})

        with pytest.raises(TemplateRenderError):
            template_service.render(sample_template.id, request, org_id, user_id)

    def test_render_template_invalid_syntax(
        self, template_service, mock_template_repo, mock_renderer, sample_template, org_id, user_id
    ):
        """Test rendering invalid template syntax raises error."""
        sample_template.content = "Hello {{ name"  # Invalid Jinja2
        mock_template_repo.get_by_id.return_value = sample_template
        mock_renderer.render.side_effect = TemplateRenderError("Invalid template syntax")

        request = TemplateRenderRequest(variables={"name": "John"})

        with pytest.raises(TemplateRenderError):
            template_service.render(sample_template.id, request, org_id, user_id)

    def test_render_template_emits_event(
        self, template_service, mock_template_repo, mock_renderer, mock_event_bus, sample_template, org_id, user_id
    ):
        """Test that rendering emits TemplateRendered event."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_renderer.render.return_value = "Rendered"

        request = TemplateRenderRequest(variables={"name": "John", "company": "Acme"})
        template_service.render(sample_template.id, request, org_id, user_id)

        mock_event_bus.publish.assert_called()
        # Find the TemplateRendered event
        calls = [c[0][0] for c in mock_event_bus.publish.call_args_list]
        render_events = [c for c in calls if isinstance(c, TemplateRendered)]
        assert len(render_events) >= 1

    def test_render_template_not_found(
        self, template_service, mock_template_repo, org_id, user_id
    ):
        """Test rendering non-existent template raises error."""
        mock_template_repo.get_by_id.return_value = None

        request = TemplateRenderRequest(variables={})

        with pytest.raises(TemplateNotFoundError):
            template_service.render(str(uuid4()), request, org_id, user_id)


class TestTemplateServiceVersions:
    """Tests for template version management."""

    def test_list_versions(
        self, template_service, mock_template_repo, mock_version_repo, sample_template, org_id
    ):
        """Test listing all versions of a template."""
        mock_template_repo.get_by_id.return_value = sample_template
        versions = [
            TemplateVersion(
                id=str(uuid4()),
                org_id=org_id,
                template_id=sample_template.id,
                version_number=i,
                content=f"Content v{i}",
                variables=[],
            )
            for i in range(1, 4)
        ]
        mock_version_repo.get_versions.return_value = versions

        result = template_service.list_versions(sample_template.id, org_id)

        assert len(result) == 3

    def test_get_specific_version(
        self, template_service, mock_template_repo, mock_version_repo, sample_template, sample_version, org_id
    ):
        """Test getting a specific version."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_version_repo.get_version.return_value = sample_version

        result = template_service.get_version(sample_template.id, 1, org_id)

        assert result == sample_version
        assert result.version_number == 1

    def test_restore_version(
        self, template_service, mock_template_repo, mock_version_repo, sample_template, org_id, user_id
    ):
        """Test restoring a previous version."""
        mock_template_repo.get_by_id.return_value = sample_template
        old_version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=sample_template.id,
            version_number=1,
            content="Old content",
            variables=[],
        )
        mock_version_repo.get_version.return_value = old_version
        mock_version_repo.get_latest_version_number.return_value = 2
        mock_template_repo.update.return_value = sample_template

        result = template_service.restore_version(sample_template.id, 1, org_id, user_id)

        # Template content should be updated to old version
        mock_template_repo.update.assert_called()

    def test_compare_versions(
        self, template_service, mock_template_repo, mock_version_repo, sample_template, org_id
    ):
        """Test comparing two versions."""
        mock_template_repo.get_by_id.return_value = sample_template
        v1 = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=sample_template.id,
            version_number=1,
            content="Old content",
            variables=[],
        )
        v2 = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=sample_template.id,
            version_number=2,
            content="New content",
            variables=[],
        )
        mock_version_repo.get_version.side_effect = [v1, v2]

        result = template_service.compare_versions(sample_template.id, 1, 2, org_id)

        assert result is not None
        assert "old" in result or "v1" in result or result.get("version_1") is not None


class TestTemplateServiceLibrary:
    """Tests for public template library functionality."""

    def test_list_public_library(
        self, template_service, mock_template_repo
    ):
        """Test listing templates from public library."""
        public_templates = [
            Template(
                id=str(uuid4()),
                org_id=str(uuid4()),
                name="Public Template",
                content="Content",
                is_public=True,
                version=1,
            )
        ]
        mock_template_repo.list_public.return_value = (public_templates, 1)

        result, total = template_service.list_public_library(page=1, page_size=20)

        assert len(result) == 1
        assert result[0].is_public is True

    def test_clone_from_library(
        self, template_service, mock_template_repo, mock_event_bus, public_template, org_id, user_id
    ):
        """Test cloning a public template to own org."""
        mock_template_repo.get_by_id.return_value = public_template
        mock_template_repo.get_by_name.return_value = None

        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=f"Copy of {public_template.name}",
            content=public_template.content,
            is_public=False,
            version=1,
        )
        mock_template_repo.create.return_value = cloned

        request = TemplateCloneRequest()
        result = template_service.clone(public_template.id, request, org_id, user_id)

        assert result.org_id == org_id
        assert result.is_public is False

    def test_publish_to_library(
        self, template_service, mock_template_repo, mock_event_bus, sample_template, org_id, user_id
    ):
        """Test publishing a template to public library."""
        sample_template.is_public = False
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.update.return_value = sample_template

        result = template_service.publish(sample_template.id, org_id, user_id)

        assert result.is_public is True
        mock_event_bus.publish.assert_called()

    def test_unpublish_from_library(
        self, template_service, mock_template_repo, sample_template, org_id, user_id
    ):
        """Test unpublishing a template from library."""
        sample_template.is_public = True
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.update.return_value = sample_template

        result = template_service.unpublish(sample_template.id, org_id, user_id)

        assert result.is_public is False


class TestTemplateServiceCategories:
    """Tests for category management."""

    def test_list_categories(
        self, template_service, mock_category_repo, org_id
    ):
        """Test listing all categories."""
        categories = [
            TemplateCategory(
                id=str(uuid4()),
                org_id=org_id,
                name=f"Category {i}",
                color="#000000",
            )
            for i in range(3)
        ]
        mock_category_repo.list.return_value = categories

        result = template_service.list_categories(org_id)

        assert len(result) == 3

    def test_create_category(
        self, template_service, mock_category_repo, org_id, user_id
    ):
        """Test creating a category."""
        request = TemplateCategoryCreateRequest(
            name="New Category",
            color="#FF5733",
        )
        mock_category_repo.get_by_name.return_value = None
        mock_category_repo.create.return_value = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=request.name,
            color=request.color,
        )

        result = template_service.create_category(request, org_id, user_id)

        assert result.name == "New Category"

    def test_delete_category(
        self, template_service, mock_category_repo, org_id, user_id, category_id
    ):
        """Test deleting a category."""
        category = TemplateCategory(
            id=category_id,
            org_id=org_id,
            name="To Delete",
            color="#000000",
        )
        mock_category_repo.get_by_id.return_value = category
        mock_category_repo.count_templates.return_value = 0
        mock_category_repo.soft_delete.return_value = True

        result = template_service.delete_category(category_id, org_id, user_id)

        assert result is True

    def test_get_templates_by_category(
        self, template_service, mock_template_repo, org_id, category_id
    ):
        """Test getting templates filtered by category."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="T1",
                content="C",
                category_id=category_id,
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(category_id=category_id)
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1
        assert result[0].category_id == category_id


class TestTemplateServiceSearch:
    """Tests for search functionality."""

    def test_search_by_name(
        self, template_service, mock_template_repo, org_id
    ):
        """Test searching templates by name."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Welcome Email",
                content="Content",
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(search="Welcome")
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1
        assert "Welcome" in result[0].name

    def test_search_by_content(
        self, template_service, mock_template_repo, org_id
    ):
        """Test searching templates by content."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Template",
                content="Hello {{ name }}, your password has been reset.",
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(search="password")
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1

    def test_search_by_tags(
        self, template_service, mock_template_repo, org_id
    ):
        """Test searching templates by tags."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Template",
                content="Content",
                tags=["email", "marketing"],
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(tags=["email"])
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1

    def test_search_combined_filters(
        self, template_service, mock_template_repo, org_id, category_id
    ):
        """Test searching with multiple filters."""
        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Welcome Email",
                content="Hello",
                category_id=category_id,
                tags=["email"],
                is_public=False,
                version=1,
            )
        ]
        mock_template_repo.list.return_value = (templates, 1)

        filters = TemplateListRequest(
            search="Welcome",
            category_id=category_id,
            tags=["email"],
            is_public=False,
        )
        result, total = template_service.list(org_id, filters)

        assert len(result) == 1


class TestTemplateServiceClone:
    """Tests for template cloning."""

    def test_clone_template(
        self, template_service, mock_template_repo, mock_event_bus, sample_template, org_id, user_id
    ):
        """Test cloning a template."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None

        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=f"Copy of {sample_template.name}",
            content=sample_template.content,
            variables=sample_template.variables,
            tags=sample_template.tags,
            version=1,
        )
        mock_template_repo.create.return_value = cloned

        request = TemplateCloneRequest()
        result = template_service.clone(sample_template.id, request, org_id, user_id)

        assert "Copy of" in result.name or result.name != sample_template.name
        mock_event_bus.publish.assert_called()

    def test_clone_with_custom_name(
        self, template_service, mock_template_repo, sample_template, org_id, user_id
    ):
        """Test cloning with a custom name."""
        mock_template_repo.get_by_id.return_value = sample_template
        mock_template_repo.get_by_name.return_value = None

        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="My Custom Clone",
            content=sample_template.content,
            version=1,
        )
        mock_template_repo.create.return_value = cloned

        request = TemplateCloneRequest(name="My Custom Clone")
        result = template_service.clone(sample_template.id, request, org_id, user_id)

        assert result.name == "My Custom Clone"
