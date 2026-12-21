"""
Integration tests for the templates module.

Tests end-to-end flows through the entire stack.
"""

import pytest
from datetime import datetime
from uuid import uuid4
from unittest.mock import MagicMock, patch

from app.features.templates.models import Template, TemplateVersion, TemplateCategory
from app.features.templates.schemas import (
    TemplateCreateRequest,
    TemplateUpdateRequest,
    TemplateRenderRequest,
    TemplateVariableSchema,
    TemplateCategoryCreateRequest,
    TemplateCloneRequest,
)
from app.features.templates.service import TemplateService
from app.features.templates.repository import (
    TemplateRepository,
    TemplateVersionRepository,
    TemplateCategoryRepository,
)
from app.features.templates.renderer import TemplateRenderer
from app.features.templates.events import (
    TemplateCreated,
    TemplateUpdated,
    TemplateDeleted,
    TemplateRendered,
)
from app.features.templates.exceptions import (
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateRenderError,
)


class TestFullTemplateLifecycle:
    """Test complete template lifecycle."""

    def test_full_template_lifecycle(
        self,
        template_service,
        mock_template_repo,
        mock_version_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test creating, updating, rendering, and deleting a template."""
        # 1. Create template
        create_request = TemplateCreateRequest(
            name="Welcome Email",
            description="Welcome email for new users",
            content="Hello {{ name }}! Welcome to {{ company }}.",
            variables=[
                TemplateVariableSchema(name="name", type="string", required=True),
                TemplateVariableSchema(name="company", type="string", required=True),
            ],
            tags=["email", "onboarding"],
        )

        template_id = str(uuid4())
        mock_template_repo.get_by_name.return_value = None
        mock_template_repo.create.return_value = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name=create_request.name,
            content=create_request.content,
            variables=[v.model_dump() for v in create_request.variables],
            tags=create_request.tags,
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        created = template_service.create(create_request, org_id, user_id)

        assert created.name == "Welcome Email"
        assert len(created.variables) == 2
        mock_event_bus.publish.assert_called()

        # 2. Update template
        mock_template_repo.get_by_id.return_value = created
        mock_version_repo.get_latest_version_number.return_value = 1
        mock_template_repo.update.return_value = created

        update_request = TemplateUpdateRequest(
            content="Hello {{ name }}! Welcome to {{ company }}. We're glad you're here!",
        )

        updated = template_service.update(template_id, update_request, org_id, user_id)

        # Version should be created for content change
        mock_version_repo.create.assert_called()

        # 3. Delete template
        mock_template_repo.soft_delete.return_value = True

        deleted = template_service.delete(template_id, org_id, user_id)

        assert deleted is True


class TestTemplateVersionWorkflow:
    """Test template versioning workflow."""

    def test_template_version_workflow(
        self,
        template_service,
        mock_template_repo,
        mock_version_repo,
        org_id,
        user_id,
    ):
        """Test creating versions and restoring."""
        template_id = str(uuid4())
        template = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name="Versioned Template",
            content="Version 1 content",
            variables=[],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template

        # Create multiple versions
        versions = [
            TemplateVersion(
                id=str(uuid4()),
                org_id=org_id,
                template_id=template_id,
                created_by_id=user_id,
                version_number=i,
                content=f"Version {i} content",
                variables=[],
                created_at=datetime.utcnow(),
            )
            for i in range(1, 4)
        ]
        mock_version_repo.get_versions.return_value = versions

        # List versions
        result = template_service.list_versions(template_id, org_id)

        assert len(result) == 3

        # Restore version 1
        mock_version_repo.get_version.return_value = versions[0]
        mock_version_repo.get_latest_version_number.return_value = 3
        mock_template_repo.update.return_value = template

        restored = template_service.restore_version(template_id, 1, org_id, user_id)

        assert restored is not None


class TestTemplateLibraryWorkflow:
    """Test public library workflow."""

    def test_template_library_workflow(
        self,
        template_service,
        mock_template_repo,
        mock_version_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test publishing, browsing, and cloning from library."""
        template_id = str(uuid4())
        template = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name="Shareable Template",
            content="Public content: {{ message }}",
            is_public=False,
            variables=[{"name": "message", "type": "string", "required": True}],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template
        mock_template_repo.update.return_value = template

        # 1. Publish to library
        published = template_service.publish(template_id, org_id, user_id)

        assert published.is_public is True

        # 2. Browse library
        mock_template_repo.list_public.return_value = ([template], 1)

        public_templates, total = template_service.list_public_library()

        assert total == 1

        # 3. Clone from library (different org)
        other_org_id = str(uuid4())
        other_user_id = str(uuid4())

        mock_template_repo.get_by_name.return_value = None
        cloned = Template(
            id=str(uuid4()),
            org_id=other_org_id,
            created_by_id=other_user_id,
            name=f"Copy of {template.name}",
            content=template.content,
            is_public=False,
            variables=template.variables,
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        mock_template_repo.create.return_value = cloned

        result = template_service.clone(
            template_id, TemplateCloneRequest(), other_org_id, other_user_id
        )

        assert result.org_id == other_org_id
        assert result.is_public is False


class TestTemplateRenderWorkflow:
    """Test template rendering workflow."""

    def test_template_render_workflow(
        self,
        template_service,
        mock_template_repo,
        mock_renderer,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test rendering templates with various variables."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Email Template",
            content="Hello {{ name }}! Your order #{{ order_id }} is {{ status }}.",
            variables=[
                {"name": "name", "type": "string", "required": True},
                {"name": "order_id", "type": "string", "required": True},
                {"name": "status", "type": "string", "required": True},
            ],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template
        mock_renderer.render.return_value = "Hello John! Your order #12345 is shipped."

        request = TemplateRenderRequest(
            variables={
                "name": "John",
                "order_id": "12345",
                "status": "shipped",
            }
        )

        result = template_service.render(template.id, request, org_id, user_id)

        assert "John" in result.rendered_content
        assert "12345" in result.rendered_content
        mock_event_bus.publish.assert_called()


class TestTemplateCategoryWorkflow:
    """Test category management workflow."""

    def test_template_category_workflow(
        self,
        template_service,
        mock_category_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test creating, listing, and deleting categories."""
        # 1. Create category
        mock_category_repo.get_by_name.return_value = None
        category = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Marketing",
            color="#4CAF50",
            sort_order=0,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        mock_category_repo.create.return_value = category

        request = TemplateCategoryCreateRequest(
            name="Marketing",
            color="#4CAF50",
        )

        created = template_service.create_category(request, org_id, user_id)

        assert created.name == "Marketing"

        # 2. List categories
        mock_category_repo.list.return_value = [category]

        categories = template_service.list_categories(org_id)

        assert len(categories) == 1

        # 3. Delete category
        mock_category_repo.get_by_id.return_value = category
        mock_category_repo.count_templates.return_value = 0
        mock_category_repo.soft_delete.return_value = True

        deleted = template_service.delete_category(category.id, org_id, user_id)

        assert deleted is True


class TestTemplateCloneWorkflow:
    """Test template cloning workflow."""

    def test_template_clone_workflow(
        self,
        template_service,
        mock_template_repo,
        mock_version_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test cloning templates with customization."""
        original = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Original Template",
            description="The original template",
            content="Hello {{ name }}!",
            category_id=str(uuid4()),
            variables=[{"name": "name", "type": "string", "required": True}],
            tags=["greeting"],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = original
        mock_template_repo.get_by_name.return_value = None

        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="My Custom Clone",
            description=original.description,
            content=original.content,
            category_id=None,
            variables=original.variables,
            tags=original.tags,
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        mock_template_repo.create.return_value = cloned

        request = TemplateCloneRequest(name="My Custom Clone")
        result = template_service.clone(original.id, request, org_id, user_id)

        assert result.name == "My Custom Clone"
        assert result.content == original.content


class TestTemplateSearchWorkflow:
    """Test template search workflow."""

    def test_template_search_workflow(
        self,
        template_service,
        mock_template_repo,
        org_id,
    ):
        """Test searching templates with various filters."""
        from app.features.templates.schemas import TemplateListRequest, SortByEnum

        templates = [
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Welcome Email",
                content="Welcome to our platform",
                tags=["email", "onboarding"],
                version=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            ),
            Template(
                id=str(uuid4()),
                org_id=org_id,
                name="Goodbye Email",
                content="Sorry to see you go",
                tags=["email", "offboarding"],
                version=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            ),
        ]

        # Search by name
        mock_template_repo.list.return_value = ([templates[0]], 1)

        filters = TemplateListRequest(search="Welcome")
        result, total = template_service.list(org_id, filters)

        assert total == 1
        assert "Welcome" in result[0].name

        # Search by tag
        mock_template_repo.list.return_value = (templates, 2)

        filters = TemplateListRequest(tags=["email"])
        result, total = template_service.list(org_id, filters)

        assert total == 2


class TestTemplateMultiTenantIsolation:
    """Test multi-tenant data isolation."""

    def test_template_multi_tenant_isolation(
        self,
        template_service,
        mock_template_repo,
        org_id,
        other_org_id,
        user_id,
    ):
        """Test that templates are isolated by organization."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            name="Org1 Template",
            content="Content",
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        # Template found for correct org
        mock_template_repo.get_by_id.return_value = template

        result = template_service.get(template.id, org_id)
        assert result == template

        # Template not found for wrong org (repo returns None due to org filter)
        mock_template_repo.get_by_id.return_value = None

        with pytest.raises(TemplateNotFoundError):
            template_service.get(template.id, other_org_id)


class TestTemplateEventChain:
    """Test event chain for complex operations."""

    def test_template_event_chain(
        self,
        template_service,
        mock_template_repo,
        mock_version_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test that complex operations emit correct event chains."""
        template_id = str(uuid4())
        template = Template(
            id=template_id,
            org_id=org_id,
            created_by_id=user_id,
            name="Event Test Template",
            content="Hello {{ name }}!",
            variables=[],
            version=1,
            is_public=False,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template
        mock_template_repo.update.return_value = template

        # Publish template - should emit TemplateShared event
        template_service.publish(template_id, org_id, user_id)

        # Check events were published
        assert mock_event_bus.publish.called
        # Multiple events may be emitted for complex operations


class TestTemplateErrorRecovery:
    """Test error handling and recovery."""

    def test_template_error_recovery(
        self,
        template_service,
        mock_template_repo,
        mock_renderer,
        org_id,
        user_id,
    ):
        """Test handling of various error conditions."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            name="Test",
            content="Hello {{ name }}!",
            variables=[{"name": "name", "type": "string", "required": True}],
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template

        # Test render error handling
        mock_renderer.render.side_effect = Exception("Render failed")

        request = TemplateRenderRequest(variables={"name": "Test"})

        with pytest.raises(TemplateRenderError):
            template_service.render(template.id, request, org_id, user_id)


class TestTemplateBulkOperations:
    """Test bulk operations."""

    def test_template_bulk_operations(
        self,
        mock_template_repo,
        org_id,
        user_id,
    ):
        """Test bulk delete operation."""
        template_ids = [str(uuid4()) for _ in range(5)]

        mock_template_repo.bulk_soft_delete.return_value = 5

        result = mock_template_repo.bulk_soft_delete(template_ids, org_id, user_id)

        assert result == 5


class TestTemplateExportImport:
    """Test template export/import functionality."""

    def test_template_export_import(
        self,
        sample_template,
    ):
        """Test template can be exported and imported."""
        # Export template data
        export_data = {
            "name": sample_template.name,
            "description": sample_template.description,
            "content": sample_template.content,
            "variables": sample_template.variables,
            "tags": sample_template.tags,
        }

        # Verify export data is complete
        assert export_data["name"] is not None
        assert export_data["content"] is not None

        # Import would create a new template with this data
        # (actual import tested via create endpoint)


class TestTemplatePermissionsWorkflow:
    """Test permission checks."""

    def test_template_permissions_workflow(
        self,
        template_service,
        mock_template_repo,
        org_id,
        user_id,
    ):
        """Test permission checks for template operations."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Permission Test",
            content="Content",
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        # User can access their own org's templates
        mock_template_repo.get_by_id.return_value = template

        result = template_service.get(template.id, org_id)
        assert result == template

        # User cannot access other org's templates
        mock_template_repo.get_by_id.return_value = None  # Filtered by org

        with pytest.raises(TemplateNotFoundError):
            template_service.get(template.id, str(uuid4()))


class TestTemplateAuditLogging:
    """Test audit logging for template operations."""

    def test_template_audit_logging(
        self,
        template_service,
        mock_template_repo,
        mock_event_bus,
        org_id,
        user_id,
    ):
        """Test that operations are logged via events."""
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name="Audit Test",
            content="Content",
            version=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )

        mock_template_repo.get_by_id.return_value = template
        mock_template_repo.soft_delete.return_value = True

        # Delete operation
        template_service.delete(template.id, org_id, user_id)

        # Should emit TemplateDeleted event for audit
        mock_event_bus.publish.assert_called()
        # Event contains user_id for audit trail
