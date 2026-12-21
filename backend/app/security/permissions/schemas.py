"""
Pydantic schemas for the permissions module.

Provides request/response validation for RBAC operations.
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, Field, field_validator

from app.security.permissions.constants import (
    is_valid_permission,
    SYSTEM_ROLE_NAMES,
)


class PermissionResponse(BaseModel):
    """Response schema for a permission."""

    id: str
    resource: str
    action: str
    description: Optional[str] = None
    permission_string: str
    created_at: datetime

    class Config:
        from_attributes = True


class PermissionListResponse(BaseModel):
    """Response schema for listing all permissions grouped by resource."""

    resources: dict[str, List[str]] = Field(
        description="Permissions grouped by resource"
    )

    class Config:
        from_attributes = True


# ============== Role Schemas ==============


class RoleBase(BaseModel):
    """Base schema for role data."""

    name: str = Field(
        min_length=1,
        max_length=64,
        description="Role name",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Role description",
    )


class RoleCreate(RoleBase):
    """Schema for creating a new role."""

    permissions: List[str] = Field(
        default_factory=list,
        description="List of permission strings (resource:action)",
    )

    @field_validator("name")
    @classmethod
    def validate_not_system_role(cls, v: str) -> str:
        """Ensure name is not a system role name."""
        if v.lower() in SYSTEM_ROLE_NAMES:
            raise ValueError(
                f"Cannot create role with system role name: {v}. "
                f"System roles are: {', '.join(SYSTEM_ROLE_NAMES)}"
            )
        return v

    @field_validator("permissions")
    @classmethod
    def validate_permissions(cls, v: List[str]) -> List[str]:
        """Validate all permission strings."""
        invalid = []
        for perm in v:
            if not is_valid_permission(perm):
                invalid.append(perm)

        if invalid:
            raise ValueError(
                f"Invalid permissions: {', '.join(invalid)}. "
                "Format should be 'resource:action' or 'resource:*'"
            )

        return v


class RoleUpdate(BaseModel):
    """Schema for updating a role."""

    name: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="New role name",
    )
    description: Optional[str] = Field(
        default=None,
        max_length=500,
        description="New role description",
    )
    permissions: Optional[List[str]] = Field(
        default=None,
        description="New list of permission strings",
    )

    class Config:
        extra = "forbid"

    @field_validator("name")
    @classmethod
    def validate_not_system_role(cls, v: Optional[str]) -> Optional[str]:
        """Ensure name is not a system role name."""
        if v and v.lower() in SYSTEM_ROLE_NAMES:
            raise ValueError(
                f"Cannot use system role name: {v}. "
                f"System roles are: {', '.join(SYSTEM_ROLE_NAMES)}"
            )
        return v

    @field_validator("permissions")
    @classmethod
    def validate_permissions(cls, v: Optional[List[str]]) -> Optional[List[str]]:
        """Validate all permission strings."""
        if v is None:
            return v

        invalid = []
        for perm in v:
            if not is_valid_permission(perm):
                invalid.append(perm)

        if invalid:
            raise ValueError(
                f"Invalid permissions: {', '.join(invalid)}. "
                "Format should be 'resource:action' or 'resource:*'"
            )

        return v


class RoleResponse(BaseModel):
    """Response schema for a role."""

    id: str
    org_id: str
    name: str
    description: Optional[str] = None
    is_system: bool
    permissions: List[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: Optional[datetime] = None
    created_by_id: Optional[str] = None

    class Config:
        from_attributes = True


class RoleListResponse(BaseModel):
    """Response schema for a role in list view."""

    id: str
    name: str
    description: Optional[str] = None
    is_system: bool
    permissions_count: int
    members_count: int = 0

    class Config:
        from_attributes = True


class RoleDetailResponse(RoleResponse):
    """Detailed response schema for a role with expanded permissions."""

    expanded_permissions: List[str] = Field(
        default_factory=list,
        description="All permissions expanded from wildcards",
    )


# ============== Role Assignment Schemas ==============


class RoleAssignmentCreate(BaseModel):
    """Schema for assigning a role to a user."""

    user_id: str = Field(description="User to assign the role to")
    role_id: str = Field(description="Role to assign")


class RoleAssignmentResponse(BaseModel):
    """Response schema for a role assignment."""

    id: str
    user_id: str
    role_id: str
    org_id: str
    assigned_by_id: Optional[str] = None
    assigned_at: datetime
    is_active: bool
    role_name: Optional[str] = None

    class Config:
        from_attributes = True


# ============== User Permissions Schemas ==============


class UserPermissionsResponse(BaseModel):
    """Response schema for a user's permissions in an organization."""

    user_id: str
    org_id: str
    role: Optional[RoleResponse] = None
    permissions: List[str] = Field(
        default_factory=list,
        description="All permissions the user has (expanded)",
    )
    has_any_permission: bool = Field(
        default=False,
        description="Whether the user has any permissions",
    )


class PermissionCheckResponse(BaseModel):
    """Response schema for permission check."""

    allowed: bool
    permission: str
    user_id: str
    org_id: str
    role_name: Optional[str] = None
