"""
API router for the templates module.

Provides REST endpoints for template operations.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.features.templates.schemas import (
    TemplateCreateRequest,
    TemplateUpdateRequest,
    TemplateResponse,
    TemplateListRequest,
    TemplateListResponse,
    TemplateRenderRequest,
    TemplateRenderResponse,
    TemplateVersionResponse,
    TemplateVersionListResponse,
    TemplateCategoryCreateRequest,
    TemplateCategoryUpdateRequest,
    TemplateCategoryResponse,
    TemplateCloneRequest,
    TemplateCloneResponse,
    SortByEnum,
    SortOrderEnum,
)
from app.features.templates.service import TemplateService
from app.features.templates.dependencies import (
    get_template_service,
    get_current_user,
    require_admin,
    CurrentUser,
)
from app.features.templates.exceptions import (
    TemplateNotFoundError,
    TemplateDuplicateNameError,
    TemplateRenderError,
    TemplateValidationError,
    CategoryNotFoundError,
    CategoryDuplicateNameError,
    CategoryNotEmptyError,
    VersionNotFoundError,
)

router = APIRouter()


# Helper function to convert exceptions to HTTP exceptions
def handle_template_error(e: Exception) -> None:
    """Convert template exceptions to HTTP exceptions."""
    if isinstance(e, TemplateNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    elif isinstance(e, TemplateDuplicateNameError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )
    elif isinstance(e, TemplateRenderError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )
    elif isinstance(e, TemplateValidationError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.message,
        )
    elif isinstance(e, CategoryNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    elif isinstance(e, CategoryDuplicateNameError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )
    elif isinstance(e, CategoryNotEmptyError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )
    elif isinstance(e, VersionNotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred",
        )


# Template CRUD endpoints


@router.post(
    "",
    response_model=TemplateResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a new template",
    description="Create a new template with Jinja2 content and variable definitions.",
)
async def create_template(
    request: TemplateCreateRequest,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Create a new template."""
    try:
        template = await service.create(request, current_user.org_id, current_user.user_id)
        return TemplateResponse.model_validate(template)
    except (TemplateDuplicateNameError, TemplateValidationError) as e:
        handle_template_error(e)


@router.get(
    "",
    response_model=TemplateListResponse,
    summary="List templates",
    description="List templates with pagination, filtering, and sorting.",
)
async def list_templates(
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    category_id: Optional[str] = Query(None, description="Filter by category"),
    search: Optional[str] = Query(None, max_length=100, description="Search term"),
    tags: Optional[List[str]] = Query(None, description="Filter by tags"),
    is_public: Optional[bool] = Query(None, description="Filter by public status"),
    created_by_id: Optional[str] = Query(None, description="Filter by creator"),
    sort_by: SortByEnum = Query(SortByEnum.CREATED_AT, description="Sort field"),
    sort_order: SortOrderEnum = Query(SortOrderEnum.DESC, description="Sort direction"),
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List templates with pagination and filtering."""
    filters = TemplateListRequest(
        page=page,
        page_size=page_size,
        category_id=category_id,
        search=search,
        tags=tags,
        is_public=is_public,
        created_by_id=created_by_id,
        sort_by=sort_by,
        sort_order=sort_order,
    )

    templates, total = await service.list(current_user.org_id, filters)

    total_pages = (total + page_size - 1) // page_size if total > 0 else 0

    return TemplateListResponse(
        items=[TemplateResponse.model_validate(t) for t in templates],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        has_next=page < total_pages,
        has_prev=page > 1,
    )


@router.get(
    "/library",
    response_model=TemplateListResponse,
    summary="Browse public template library",
    description="Browse templates shared in the public library.",
)
async def list_library(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    search: Optional[str] = Query(None, max_length=100),
    category_id: Optional[str] = Query(None),
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List public templates from library."""
    templates, total = await service.list_public_library(
        page=page,
        page_size=page_size,
        search=search,
        category_id=category_id,
    )

    total_pages = (total + page_size - 1) // page_size if total > 0 else 0

    return TemplateListResponse(
        items=[TemplateResponse.model_validate(t) for t in templates],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        has_next=page < total_pages,
        has_prev=page > 1,
    )


@router.get(
    "/categories",
    response_model=List[TemplateCategoryResponse],
    summary="List template categories",
    description="List all template categories for the organization.",
)
async def list_categories(
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List template categories."""
    categories = await service.list_categories(current_user.org_id)
    return [TemplateCategoryResponse.model_validate(c) for c in categories]


@router.post(
    "/categories",
    response_model=TemplateCategoryResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a category",
    description="Create a new template category.",
)
async def create_category(
    request: TemplateCategoryCreateRequest,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(require_admin),
):
    """Create a new category."""
    try:
        category = await service.create_category(
            request, current_user.org_id, current_user.user_id
        )
        return TemplateCategoryResponse.model_validate(category)
    except CategoryDuplicateNameError as e:
        handle_template_error(e)


@router.delete(
    "/categories/{category_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a category",
    description="Delete a template category.",
)
async def delete_category(
    category_id: str,
    force: bool = Query(False, description="Force delete even if category has templates"),
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(require_admin),
):
    """Delete a category."""
    try:
        await service.delete_category(
            category_id, current_user.org_id, current_user.user_id, force=force
        )
    except (CategoryNotFoundError, CategoryNotEmptyError) as e:
        handle_template_error(e)


@router.get(
    "/{template_id}",
    response_model=TemplateResponse,
    summary="Get a template",
    description="Get a template by ID.",
)
async def get_template(
    template_id: str,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get a template by ID."""
    try:
        template = await service.get(template_id, current_user.org_id)
        return TemplateResponse.model_validate(template)
    except TemplateNotFoundError as e:
        handle_template_error(e)


@router.patch(
    "/{template_id}",
    response_model=TemplateResponse,
    summary="Update a template",
    description="Update a template's properties.",
)
async def update_template(
    template_id: str,
    request: TemplateUpdateRequest,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Update a template."""
    try:
        template = await service.update(
            template_id, request, current_user.org_id, current_user.user_id
        )
        return TemplateResponse.model_validate(template)
    except (TemplateNotFoundError, TemplateDuplicateNameError) as e:
        handle_template_error(e)


@router.delete(
    "/{template_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a template",
    description="Delete a template (soft delete).",
)
async def delete_template(
    template_id: str,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Delete a template."""
    try:
        await service.delete(template_id, current_user.org_id, current_user.user_id)
    except TemplateNotFoundError as e:
        handle_template_error(e)


@router.post(
    "/{template_id}/render",
    response_model=TemplateRenderResponse,
    summary="Render a template",
    description="Render a template with provided variables.",
)
async def render_template(
    template_id: str,
    request: TemplateRenderRequest,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Render a template with variables."""
    try:
        result = await service.render(
            template_id, request, current_user.org_id, current_user.user_id
        )
        return result
    except (TemplateNotFoundError, TemplateRenderError) as e:
        handle_template_error(e)


@router.post(
    "/{template_id}/clone",
    response_model=TemplateCloneResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Clone a template",
    description="Create a copy of a template.",
)
async def clone_template(
    template_id: str,
    request: TemplateCloneRequest = None,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Clone a template."""
    try:
        if request is None:
            request = TemplateCloneRequest()

        cloned = await service.clone(
            template_id, request, current_user.org_id, current_user.user_id
        )
        return TemplateCloneResponse(
            original_id=template_id,
            cloned_id=cloned.id,
            cloned_template=TemplateResponse.model_validate(cloned),
        )
    except TemplateNotFoundError as e:
        handle_template_error(e)


@router.post(
    "/{template_id}/publish",
    response_model=TemplateResponse,
    summary="Publish to library",
    description="Publish a template to the public library.",
)
async def publish_template(
    template_id: str,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Publish a template to public library."""
    try:
        template = await service.publish(
            template_id, current_user.org_id, current_user.user_id
        )
        return TemplateResponse.model_validate(template)
    except TemplateNotFoundError as e:
        handle_template_error(e)


@router.post(
    "/{template_id}/unpublish",
    response_model=TemplateResponse,
    summary="Unpublish from library",
    description="Remove a template from the public library.",
)
async def unpublish_template(
    template_id: str,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Remove a template from public library."""
    try:
        template = await service.unpublish(
            template_id, current_user.org_id, current_user.user_id
        )
        return TemplateResponse.model_validate(template)
    except TemplateNotFoundError as e:
        handle_template_error(e)


# Version endpoints


@router.get(
    "/{template_id}/versions",
    response_model=TemplateVersionListResponse,
    summary="List template versions",
    description="List all versions of a template.",
)
async def list_versions(
    template_id: str,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """List all versions of a template."""
    try:
        versions = await service.list_versions(template_id, current_user.org_id)
        return TemplateVersionListResponse(
            items=[TemplateVersionResponse.model_validate(v) for v in versions],
            total=len(versions),
        )
    except TemplateNotFoundError as e:
        handle_template_error(e)


@router.get(
    "/{template_id}/versions/{version_number}",
    response_model=TemplateVersionResponse,
    summary="Get a specific version",
    description="Get a specific version of a template.",
)
async def get_version(
    template_id: str,
    version_number: int,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Get a specific template version."""
    try:
        version = await service.get_version(template_id, version_number, current_user.org_id)
        return TemplateVersionResponse.model_validate(version)
    except (TemplateNotFoundError, VersionNotFoundError) as e:
        handle_template_error(e)


@router.post(
    "/{template_id}/versions/{version_number}/restore",
    response_model=TemplateResponse,
    summary="Restore a version",
    description="Restore a template to a previous version.",
)
async def restore_version(
    template_id: str,
    version_number: int,
    service: TemplateService = Depends(get_template_service),
    current_user: CurrentUser = Depends(get_current_user),
):
    """Restore a template to a previous version."""
    try:
        template = await service.restore_version(
            template_id, version_number, current_user.org_id, current_user.user_id
        )
        return TemplateResponse.model_validate(template)
    except (TemplateNotFoundError, VersionNotFoundError) as e:
        handle_template_error(e)
