"""
Templates module for Leepi.ai.

Provides template management with Jinja2 rendering, versioning,
categories, and public library sharing.

Usage:
    from app.features.templates import (
        TemplateService,
        Template,
        TemplateResponse,
        router,
    )

    # Create a template
    service = get_template_service()
    template = service.create(
        TemplateCreateRequest(
            name="Welcome Email",
            content="Hello {{ name }}!",
        ),
        org_id=org_id,
        user_id=user_id,
    )

    # Render a template
    result = service.render(
        template.id,
        TemplateRenderRequest(variables={"name": "John"}),
        org_id=org_id,
        user_id=user_id,
    )
"""

# Models
from app.features.templates.models import (
    Template,
    TemplateVersion,
    TemplateCategory,
)

# Schemas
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
    TemplateCategoryUpdateRequest,
    TemplateCategoryResponse,
    TemplateVersionResponse,
    TemplateVersionListResponse,
    TemplateCloneRequest,
    TemplateCloneResponse,
    TemplateFilterSchema,
    SortByEnum,
    SortOrderEnum,
    VariableTypeEnum,
)

# Repository
from app.features.templates.repository import (
    ITemplateRepository,
    TemplateRepository,
    ITemplateVersionRepository,
    TemplateVersionRepository,
    ITemplateCategoryRepository,
    TemplateCategoryRepository,
)

# Service
from app.features.templates.service import (
    ITemplateService,
    TemplateService,
    ITemplateRenderer,
)

# Router
from app.features.templates.router import router

# Dependencies
from app.features.templates.dependencies import (
    get_template_service,
    get_template_repository,
    get_version_repository,
    get_category_repository,
    get_renderer,
    get_current_user,
    CurrentUser,
)

# Renderer
from app.features.templates.renderer import TemplateRenderer

# Events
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

# Exceptions
from app.features.templates.exceptions import (
    TemplateError,
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateValidationError,
    TemplateRenderError,
    TemplateForbiddenError,
    CategoryNotFoundError,
    CategoryDuplicateNameError,
    CategoryNotEmptyError,
    VersionNotFoundError,
)

__all__ = [
    # Models
    "Template",
    "TemplateVersion",
    "TemplateCategory",
    # Schemas
    "TemplateCreateRequest",
    "TemplateUpdateRequest",
    "TemplateResponse",
    "TemplateListRequest",
    "TemplateListResponse",
    "TemplateRenderRequest",
    "TemplateRenderResponse",
    "TemplateVariableSchema",
    "TemplateCategoryCreateRequest",
    "TemplateCategoryUpdateRequest",
    "TemplateCategoryResponse",
    "TemplateVersionResponse",
    "TemplateVersionListResponse",
    "TemplateCloneRequest",
    "TemplateCloneResponse",
    "TemplateFilterSchema",
    "SortByEnum",
    "SortOrderEnum",
    "VariableTypeEnum",
    # Repository
    "ITemplateRepository",
    "TemplateRepository",
    "ITemplateVersionRepository",
    "TemplateVersionRepository",
    "ITemplateCategoryRepository",
    "TemplateCategoryRepository",
    # Service
    "ITemplateService",
    "TemplateService",
    "ITemplateRenderer",
    # Router
    "router",
    # Dependencies
    "get_template_service",
    "get_template_repository",
    "get_version_repository",
    "get_category_repository",
    "get_renderer",
    "get_current_user",
    "CurrentUser",
    # Renderer
    "TemplateRenderer",
    # Events
    "TemplateCreated",
    "TemplateUpdated",
    "TemplateDeleted",
    "TemplateRendered",
    "TemplateVersionCreated",
    "TemplateShared",
    "TemplateCloned",
    "TemplateVersionRestored",
    "CategoryCreated",
    "CategoryDeleted",
    # Exceptions
    "TemplateError",
    "TemplateNotFoundError",
    "TemplateDuplicateNameError",
    "TemplateValidationError",
    "TemplateRenderError",
    "TemplateForbiddenError",
    "CategoryNotFoundError",
    "CategoryDuplicateNameError",
    "CategoryNotEmptyError",
    "VersionNotFoundError",
]
