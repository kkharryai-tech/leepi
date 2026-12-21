"""
Service layer for the templates module.

Provides business logic for template operations.
"""

import time
from datetime import datetime
from typing import List, Optional, Tuple, Protocol, Dict, Any
from uuid import uuid4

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
    TemplateRenderResponse,
    TemplateCategoryCreateRequest,
    TemplateCategoryUpdateRequest,
    TemplateCloneRequest,
)
from app.features.templates.repository import (
    ITemplateRepository,
    ITemplateVersionRepository,
    ITemplateCategoryRepository,
)
from app.features.templates.exceptions import (
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateRenderError,
    CategoryNotFoundError,
    CategoryDuplicateNameError,
    CategoryNotEmptyError,
    VersionNotFoundError,
)
from app.features.templates.events import (
    TemplateCreated,
    TemplateUpdated,
    TemplateDeleted,
    TemplateRendered,
    TemplateVersionCreated,
    TemplateShared,
    TemplateCloned,
    TemplateVersionRestored,
    CategoryCreated,
    CategoryDeleted,
)


class ITemplateRenderer(Protocol):
    """Protocol for template renderer."""

    def render(self, content: str, variables: Dict[str, Any], strict: bool = True) -> str:
        """Render template content with variables."""
        ...

    def validate_syntax(self, content: str) -> bool:
        """Validate template syntax."""
        ...

    def extract_variables(self, content: str) -> List[str]:
        """Extract variable names from template content."""
        ...


class ITemplateService(Protocol):
    """Protocol for template service."""

    async def create(
        self, request: TemplateCreateRequest, org_id: str, user_id: str
    ) -> Template:
        """Create a new template."""
        ...

    async def get(self, template_id: str, org_id: str) -> Template:
        """Get a template by ID."""
        ...

    async def list(
        self, org_id: str, filters: TemplateListRequest
    ) -> Tuple[List[Template], int]:
        """List templates with pagination and filtering."""
        ...

    async def update(
        self, template_id: str, request: TemplateUpdateRequest, org_id: str, user_id: str
    ) -> Template:
        """Update a template."""
        ...

    async def delete(self, template_id: str, org_id: str, user_id: str) -> bool:
        """Delete a template."""
        ...

    async def render(
        self, template_id: str, request: TemplateRenderRequest, org_id: str, user_id: str
    ) -> TemplateRenderResponse:
        """Render a template with variables."""
        ...


class TemplateService:
    """Service for template business logic."""

    def __init__(
        self,
        template_repo: ITemplateRepository,
        version_repo: ITemplateVersionRepository,
        category_repo: ITemplateCategoryRepository,
        renderer: ITemplateRenderer,
        event_bus: Any,
    ):
        self.template_repo = template_repo
        self.version_repo = version_repo
        self.category_repo = category_repo
        self.renderer = renderer
        self.event_bus = event_bus

    # Template CRUD Operations

    async def create(
        self, request: TemplateCreateRequest, org_id: str, user_id: str
    ) -> Template:
        """Create a new template."""
        # Check for duplicate name
        existing = await self.template_repo.get_by_name(request.name, org_id)
        if existing:
            raise TemplateDuplicateNameError(request.name, org_id)

        # Create template
        template = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=request.name,
            description=request.description,
            content=request.content,
            category_id=request.category_id,
            is_public=request.is_public,
            variables=[v.model_dump() for v in request.variables] if request.variables else [],
            tags=request.tags or [],
            version=1,
        )

        created = await self.template_repo.create(template)

        # Create initial version
        version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=created.id,
            created_by_id=user_id,
            version_number=1,
            content=request.content,
            variables=created.variables,
            change_summary="Initial version",
        )
        await self.version_repo.create(version)

        # Emit event
        variables = created.variables or []
        self.event_bus.publish(
            TemplateCreated(
                template_id=created.id,
                org_id=org_id,
                user_id=user_id,
                name=created.name,
                category_id=created.category_id,
                has_variables=len(variables) > 0,
                variable_count=len(variables),
            )
        )

        return created

    async def get(self, template_id: str, org_id: str) -> Template:
        """Get a template by ID."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)
        return template

    async def get_public(self, template_id: str) -> Template:
        """Get a public template (for library access)."""
        # Query without org filter, but must be public
        template = await self.template_repo.get_by_id(template_id, "", include_deleted=False)
        if not template:
            # Try to find it as a public template
            templates, _ = await self.template_repo.list_public(page=1, page_size=1)
            for t in templates:
                if t.id == template_id:
                    return t
            raise TemplateNotFoundError(template_id)
        if not template.is_public:
            raise TemplateNotFoundError(template_id)
        return template

    async def list(
        self, org_id: str, filters: TemplateListRequest
    ) -> Tuple[List[Template], int]:
        """List templates with pagination and filtering."""
        return await self.template_repo.list(org_id, filters)

    async def update(
        self, template_id: str, request: TemplateUpdateRequest, org_id: str, user_id: str
    ) -> Template:
        """Update a template."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        # Check for name conflict if name is being changed
        if request.name and request.name != template.name:
            existing = await self.template_repo.get_by_name(request.name, org_id)
            if existing and existing.id != template_id:
                raise TemplateDuplicateNameError(request.name, org_id)

        # Track changes
        changes = {}
        content_changed = False

        # Apply updates
        if request.name is not None:
            changes["name"] = {"old": template.name, "new": request.name}
            template.name = request.name

        if request.description is not None:
            changes["description"] = {"old": template.description, "new": request.description}
            template.description = request.description

        if request.content is not None and request.content != template.content:
            changes["content"] = {"old": "...", "new": "..."}  # Don't log full content
            template.content = request.content
            content_changed = True

        if request.category_id is not None:
            changes["category_id"] = {"old": template.category_id, "new": request.category_id}
            template.category_id = request.category_id

        if request.is_public is not None:
            changes["is_public"] = {"old": template.is_public, "new": request.is_public}
            template.is_public = request.is_public

        if request.variables is not None:
            template.variables = [v.model_dump() for v in request.variables]
            content_changed = True  # Variables change counts as content change

        if request.tags is not None:
            template.tags = request.tags

        # Increment version
        template.increment_version(user_id)

        # Create new version if content changed
        if content_changed:
            latest_version = await self.version_repo.get_latest_version_number(template_id, org_id)
            version = TemplateVersion(
                id=str(uuid4()),
                org_id=org_id,
                template_id=template_id,
                created_by_id=user_id,
                version_number=latest_version + 1,
                content=template.content,
                variables=template.variables,
                change_summary=f"Updated: {', '.join(changes.keys())}",
            )
            await self.version_repo.create(version)

            self.event_bus.publish(
                TemplateVersionCreated(
                    template_id=template_id,
                    org_id=org_id,
                    user_id=user_id,
                    version_number=version.version_number,
                    change_summary=version.change_summary,
                )
            )

        updated = await self.template_repo.update(template)

        # Emit update event
        self.event_bus.publish(
            TemplateUpdated(
                template_id=template_id,
                org_id=org_id,
                user_id=user_id,
                changes=changes,
                new_version=template.version,
                content_changed=content_changed,
            )
        )

        return updated

    async def delete(self, template_id: str, org_id: str, user_id: str) -> bool:
        """Delete a template (soft delete)."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        name = template.name
        result = await self.template_repo.soft_delete(template_id, org_id, user_id)

        if result:
            self.event_bus.publish(
                TemplateDeleted(
                    template_id=template_id,
                    org_id=org_id,
                    user_id=user_id,
                    name=name,
                )
            )

        return result

    # Render Operations

    async def render(
        self, template_id: str, request: TemplateRenderRequest, org_id: str, user_id: str
    ) -> TemplateRenderResponse:
        """Render a template with variables."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        start_time = time.time()
        error_message = None
        success = True

        try:
            rendered_content = self.renderer.render(
                template.content,
                request.variables,
                strict=request.strict,
            )
        except Exception as e:
            success = False
            error_message = str(e)
            raise TemplateRenderError(str(e), template_id)
        finally:
            render_time_ms = int((time.time() - start_time) * 1000)

            # Emit render event
            self.event_bus.publish(
                TemplateRendered(
                    template_id=template_id,
                    org_id=org_id,
                    user_id=user_id,
                    variables_used=list(request.variables.keys()),
                    render_time_ms=render_time_ms,
                    success=success,
                    error_message=error_message,
                )
            )

        return TemplateRenderResponse(
            rendered_content=rendered_content,
            template_id=template_id,
            variables_used=list(request.variables.keys()),
            render_time_ms=render_time_ms,
        )

    # Version Operations

    async def list_versions(self, template_id: str, org_id: str) -> List[TemplateVersion]:
        """List all versions of a template."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        return await self.version_repo.get_versions(template_id, org_id)

    async def get_version(
        self, template_id: str, version_number: int, org_id: str
    ) -> TemplateVersion:
        """Get a specific version of a template."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        version = await self.version_repo.get_version(template_id, version_number, org_id)
        if not version:
            raise VersionNotFoundError(template_id, version_number)

        return version

    async def restore_version(
        self, template_id: str, version_number: int, org_id: str, user_id: str
    ) -> Template:
        """Restore a template to a previous version."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        version = await self.version_repo.get_version(template_id, version_number, org_id)
        if not version:
            raise VersionNotFoundError(template_id, version_number)

        # Update template with version content
        template.content = version.content
        template.variables = version.variables
        template.increment_version(user_id)

        # Create a new version for the restore
        latest_version = await self.version_repo.get_latest_version_number(template_id, org_id)
        new_version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=template_id,
            created_by_id=user_id,
            version_number=latest_version + 1,
            content=template.content,
            variables=template.variables,
            change_summary=f"Restored from version {version_number}",
        )
        await self.version_repo.create(new_version)

        updated = await self.template_repo.update(template)

        self.event_bus.publish(
            TemplateVersionRestored(
                template_id=template_id,
                org_id=org_id,
                user_id=user_id,
                restored_version=version_number,
                new_version=new_version.version_number,
            )
        )

        return updated

    async def compare_versions(
        self, template_id: str, version1: int, version2: int, org_id: str
    ) -> Dict[str, Any]:
        """Compare two versions of a template."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        v1 = await self.version_repo.get_version(template_id, version1, org_id)
        v2 = await self.version_repo.get_version(template_id, version2, org_id)

        if not v1:
            raise VersionNotFoundError(template_id, version1)
        if not v2:
            raise VersionNotFoundError(template_id, version2)

        return {
            "version_1": {
                "version_number": v1.version_number,
                "content": v1.content,
                "variables": v1.variables,
                "created_at": v1.created_at,
            },
            "version_2": {
                "version_number": v2.version_number,
                "content": v2.content,
                "variables": v2.variables,
                "created_at": v2.created_at,
            },
            "content_diff": v1.content != v2.content,
            "variables_diff": v1.variables != v2.variables,
        }

    # Library Operations

    async def list_public_library(
        self,
        page: int = 1,
        page_size: int = 20,
        search: Optional[str] = None,
        category_id: Optional[str] = None,
    ) -> Tuple[List[Template], int]:
        """List templates from public library."""
        return await self.template_repo.list_public(
            page=page,
            page_size=page_size,
            search=search,
            category_id=category_id,
        )

    async def clone(
        self, template_id: str, request: TemplateCloneRequest, org_id: str, user_id: str
    ) -> Template:
        """Clone a template."""
        # Get source template (could be from same org or public)
        source = await self.template_repo.get_by_id(template_id, org_id)
        if not source:
            # Try public templates
            try:
                source = await self.get_public(template_id)
            except TemplateNotFoundError:
                raise TemplateNotFoundError(template_id)

        # Determine name
        clone_name = request.name or f"Copy of {source.name}"

        # Check for duplicate name
        existing = await self.template_repo.get_by_name(clone_name, org_id)
        if existing:
            # Add suffix
            clone_name = f"{clone_name} ({datetime.utcnow().strftime('%Y%m%d%H%M%S')})"

        # Create clone
        cloned = Template(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=clone_name,
            description=source.description,
            content=source.content,
            category_id=request.category_id or source.category_id,
            is_public=False,  # Clones are private by default
            variables=source.variables.copy() if source.variables else [],
            tags=source.tags.copy() if source.tags else [],
            version=1,
        )

        created = await self.template_repo.create(cloned)

        # Create initial version
        version = TemplateVersion(
            id=str(uuid4()),
            org_id=org_id,
            template_id=created.id,
            created_by_id=user_id,
            version_number=1,
            content=source.content,
            variables=created.variables,
            change_summary=f"Cloned from template {source.id}",
        )
        await self.version_repo.create(version)

        # Emit events
        self.event_bus.publish(
            TemplateCloned(
                source_template_id=template_id,
                new_template_id=created.id,
                org_id=org_id,
                user_id=user_id,
                source_org_id=source.org_id,
            )
        )

        clone_variables = created.variables or []
        self.event_bus.publish(
            TemplateCreated(
                template_id=created.id,
                org_id=org_id,
                user_id=user_id,
                name=created.name,
                category_id=created.category_id,
                has_variables=len(clone_variables) > 0,
                variable_count=len(clone_variables),
            )
        )

        return created

    async def publish(self, template_id: str, org_id: str, user_id: str) -> Template:
        """Publish a template to public library."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        template.is_public = True
        template.increment_version(user_id)
        updated = await self.template_repo.update(template)

        self.event_bus.publish(
            TemplateShared(
                template_id=template_id,
                org_id=org_id,
                user_id=user_id,
                is_public=True,
            )
        )

        return updated

    async def unpublish(self, template_id: str, org_id: str, user_id: str) -> Template:
        """Remove a template from public library."""
        template = await self.template_repo.get_by_id(template_id, org_id)
        if not template:
            raise TemplateNotFoundError(template_id)

        template.is_public = False
        template.increment_version(user_id)
        updated = await self.template_repo.update(template)

        self.event_bus.publish(
            TemplateShared(
                template_id=template_id,
                org_id=org_id,
                user_id=user_id,
                is_public=False,
            )
        )

        return updated

    # Category Operations

    async def list_categories(self, org_id: str) -> List[TemplateCategory]:
        """List all categories for an organization."""
        return await self.category_repo.list(org_id)

    async def get_category(self, category_id: str, org_id: str) -> TemplateCategory:
        """Get a category by ID."""
        category = await self.category_repo.get_by_id(category_id, org_id)
        if not category:
            raise CategoryNotFoundError(category_id)
        return category

    async def create_category(
        self, request: TemplateCategoryCreateRequest, org_id: str, user_id: str
    ) -> TemplateCategory:
        """Create a new category."""
        existing = await self.category_repo.get_by_name(request.name, org_id)
        if existing:
            raise CategoryDuplicateNameError(request.name, org_id)

        category = TemplateCategory(
            id=str(uuid4()),
            org_id=org_id,
            created_by_id=user_id,
            name=request.name,
            description=request.description,
            color=request.color,
            icon=request.icon,
            sort_order=request.sort_order,
        )

        created = await self.category_repo.create(category)

        self.event_bus.publish(
            CategoryCreated(
                category_id=created.id,
                org_id=org_id,
                user_id=user_id,
                name=created.name,
            )
        )

        return created

    async def update_category(
        self, category_id: str, request: TemplateCategoryUpdateRequest, org_id: str, user_id: str
    ) -> TemplateCategory:
        """Update a category."""
        category = await self.category_repo.get_by_id(category_id, org_id)
        if not category:
            raise CategoryNotFoundError(category_id)

        # Check for name conflict
        if request.name and request.name != category.name:
            existing = await self.category_repo.get_by_name(request.name, org_id)
            if existing and existing.id != category_id:
                raise CategoryDuplicateNameError(request.name, org_id)

        if request.name is not None:
            category.name = request.name
        if request.description is not None:
            category.description = request.description
        if request.color is not None:
            category.color = request.color
        if request.icon is not None:
            category.icon = request.icon
        if request.sort_order is not None:
            category.sort_order = request.sort_order

        return await self.category_repo.update(category)

    async def delete_category(
        self, category_id: str, org_id: str, user_id: str, force: bool = False
    ) -> bool:
        """Delete a category."""
        category = await self.category_repo.get_by_id(category_id, org_id)
        if not category:
            raise CategoryNotFoundError(category_id)

        # Check if category has templates
        template_count = await self.category_repo.count_templates(category_id, org_id)
        if template_count > 0 and not force:
            raise CategoryNotEmptyError(category_id, template_count)

        name = category.name
        result = await self.category_repo.soft_delete(category_id, org_id, user_id)

        if result:
            self.event_bus.publish(
                CategoryDeleted(
                    category_id=category_id,
                    org_id=org_id,
                    user_id=user_id,
                    name=name,
                )
            )

        return result
