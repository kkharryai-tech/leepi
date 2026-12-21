"""
Pydantic schemas for the templates module.

Defines request/response schemas for API endpoints.
"""

from datetime import datetime
from enum import Enum
from typing import Optional, List, Dict, Any
from uuid import UUID

from pydantic import BaseModel, Field, ConfigDict, field_validator


class VariableTypeEnum(str, Enum):
    """Supported variable types for template variables."""

    STRING = "string"
    NUMBER = "number"
    BOOLEAN = "boolean"
    LIST = "list"
    OBJECT = "object"


class SortByEnum(str, Enum):
    """Sort options for template listing."""

    NAME = "name"
    CREATED_AT = "created_at"
    UPDATED_AT = "updated_at"


class SortOrderEnum(str, Enum):
    """Sort order options."""

    ASC = "asc"
    DESC = "desc"


class TemplateVariableSchema(BaseModel):
    """Schema for template variables."""

    name: str = Field(..., min_length=1, max_length=100, description="Variable name")
    type: str = Field(
        default="string",
        description="Variable type (string, number, boolean, list, object)",
    )
    required: bool = Field(default=False, description="Whether the variable is required")
    default: Optional[Any] = Field(
        default=None, description="Default value if not provided"
    )
    description: Optional[str] = Field(
        default=None, max_length=500, description="Description of the variable"
    )

    @field_validator("type")
    @classmethod
    def validate_type(cls, v: str) -> str:
        """Validate variable type."""
        allowed_types = {"string", "number", "boolean", "list", "object"}
        if v not in allowed_types:
            raise ValueError(f"Type must be one of: {allowed_types}")
        return v


class TemplateCreateRequest(BaseModel):
    """Request schema for creating a template."""

    name: str = Field(
        ..., min_length=1, max_length=255, description="Template name (unique per org)"
    )
    description: Optional[str] = Field(
        default=None, max_length=2000, description="Template description"
    )
    content: str = Field(
        ..., min_length=1, max_length=100000, description="Template content (Jinja2 syntax)"
    )
    category_id: Optional[str] = Field(
        default=None, description="Category ID for organization"
    )
    is_public: bool = Field(
        default=False, description="Whether to share in public library"
    )
    variables: List[TemplateVariableSchema] = Field(
        default_factory=list, description="Template variables definition"
    )
    tags: List[str] = Field(
        default_factory=list, max_length=20, description="Tags for organization"
    )

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: List[str]) -> List[str]:
        """Validate tags."""
        if len(v) > 20:
            raise ValueError("Maximum 20 tags allowed")
        for tag in v:
            if not tag or len(tag) > 50:
                raise ValueError("Each tag must be 1-50 characters")
        return v


class TemplateUpdateRequest(BaseModel):
    """Request schema for updating a template."""

    name: Optional[str] = Field(
        default=None, min_length=1, max_length=255, description="Template name"
    )
    description: Optional[str] = Field(
        default=None, max_length=2000, description="Template description"
    )
    content: Optional[str] = Field(
        default=None, min_length=1, max_length=100000, description="Template content"
    )
    category_id: Optional[str] = Field(default=None, description="Category ID")
    is_public: Optional[bool] = Field(default=None, description="Public visibility")
    variables: Optional[List[TemplateVariableSchema]] = Field(
        default=None, description="Template variables"
    )
    tags: Optional[List[str]] = Field(default=None, description="Tags")

    @field_validator("tags")
    @classmethod
    def validate_tags(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Validate tags if provided."""
        if v is None:
            return v
        if len(v) > 20:
            raise ValueError("Maximum 20 tags allowed")
        for tag in v:
            if not tag or len(tag) > 50:
                raise ValueError("Each tag must be 1-50 characters")
        return v


class TemplateResponse(BaseModel):
    """Response schema for a template."""

    id: str
    name: str
    description: Optional[str] = None
    content: str
    org_id: str
    created_by_id: Optional[str] = None
    category_id: Optional[str] = None
    is_public: bool
    variables: List[Dict[str, Any]] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    version: int
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


class TemplateListRequest(BaseModel):
    """Request schema for listing templates."""

    page: int = Field(default=1, ge=1, description="Page number")
    page_size: int = Field(default=20, ge=1, le=100, description="Items per page")
    category_id: Optional[str] = Field(default=None, description="Filter by category")
    search: Optional[str] = Field(
        default=None, max_length=100, description="Search in name/content"
    )
    tags: Optional[List[str]] = Field(default=None, description="Filter by tags")
    is_public: Optional[bool] = Field(default=None, description="Filter by public status")
    created_by_id: Optional[str] = Field(default=None, description="Filter by creator")
    sort_by: SortByEnum = Field(
        default=SortByEnum.CREATED_AT, description="Sort field"
    )
    sort_order: SortOrderEnum = Field(
        default=SortOrderEnum.DESC, description="Sort direction"
    )


class TemplateListResponse(BaseModel):
    """Response schema for template listing."""

    items: List[TemplateResponse]
    total: int
    page: int
    page_size: int
    total_pages: int
    has_next: bool
    has_prev: bool


class TemplateRenderRequest(BaseModel):
    """Request schema for rendering a template."""

    variables: Dict[str, Any] = Field(
        default_factory=dict, description="Variables to substitute"
    )
    strict: bool = Field(
        default=True, description="Fail on missing required variables"
    )


class TemplateRenderResponse(BaseModel):
    """Response schema for rendered template."""

    rendered_content: str
    template_id: str
    variables_used: List[str]
    render_time_ms: int


class TemplateFilterSchema(BaseModel):
    """Schema for template filters."""

    category_id: Optional[str] = None
    tags: Optional[List[str]] = None
    is_public: Optional[bool] = None
    search: Optional[str] = None
    created_by_id: Optional[str] = None


# Category schemas


class TemplateCategoryCreateRequest(BaseModel):
    """Request schema for creating a category."""

    name: str = Field(..., min_length=1, max_length=100, description="Category name")
    description: Optional[str] = Field(
        default=None, max_length=500, description="Category description"
    )
    color: str = Field(
        default="#6B7280", pattern=r"^#[0-9A-Fa-f]{6}$", description="Hex color"
    )
    icon: Optional[str] = Field(
        default=None, max_length=50, description="Icon name/identifier"
    )
    sort_order: int = Field(default=0, ge=0, description="Display order")


class TemplateCategoryUpdateRequest(BaseModel):
    """Request schema for updating a category."""

    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    description: Optional[str] = Field(default=None, max_length=500)
    color: Optional[str] = Field(default=None, pattern=r"^#[0-9A-Fa-f]{6}$")
    icon: Optional[str] = Field(default=None, max_length=50)
    sort_order: Optional[int] = Field(default=None, ge=0)


class TemplateCategoryResponse(BaseModel):
    """Response schema for a category."""

    id: str
    name: str
    description: Optional[str] = None
    color: str
    icon: Optional[str] = None
    sort_order: int
    org_id: str
    template_count: int = 0
    created_at: datetime
    updated_at: Optional[datetime] = None

    model_config = ConfigDict(from_attributes=True)


# Version schemas


class TemplateVersionResponse(BaseModel):
    """Response schema for a template version."""

    id: str
    template_id: str
    version_number: int
    content: str
    variables: List[Dict[str, Any]]
    change_summary: Optional[str] = None
    created_by_id: Optional[str] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TemplateVersionListResponse(BaseModel):
    """Response schema for version listing."""

    items: List[TemplateVersionResponse]
    total: int


class TemplateCloneRequest(BaseModel):
    """Request schema for cloning a template."""

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=255,
        description="Name for cloned template (defaults to 'Copy of X')",
    )
    category_id: Optional[str] = Field(
        default=None, description="Category for cloned template"
    )


class TemplateCloneResponse(BaseModel):
    """Response schema for cloned template."""

    original_id: str
    cloned_id: str
    cloned_template: TemplateResponse
