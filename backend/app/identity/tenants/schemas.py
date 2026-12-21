"""
Pydantic schemas for the tenants module.

These schemas define request/response models for organization, team,
membership, and invitation API endpoints.
"""

from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum
import re

from pydantic import BaseModel, Field, EmailStr, field_validator, model_validator


class MembershipRole(str, Enum):
    """Membership role enumeration."""
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"


class SubscriptionTier(str, Enum):
    """Subscription tier enumeration."""
    FREE = "free"
    STARTER = "starter"
    PRO = "pro"
    BUSINESS = "business"


# ============== Organization Schemas ==============


class OrganizationBase(BaseModel):
    """Base schema for organization data."""
    name: str = Field(..., min_length=1, max_length=100, description="Organization name")


class OrganizationCreate(OrganizationBase):
    """Schema for creating a new organization."""
    name: str = Field(..., min_length=1, max_length=100, description="Organization name")
    slug: Optional[str] = Field(
        default=None,
        max_length=50,
        description="URL-safe slug (auto-generated from name if not provided)"
    )
    logo_url: Optional[str] = Field(default=None, max_length=500, description="Logo URL")
    subscription_tier: SubscriptionTier = Field(
        default=SubscriptionTier.FREE,
        description="Subscription tier"
    )
    is_personal: bool = Field(default=False, description="Personal organization flag")

    @field_validator("slug")
    @classmethod
    def validate_slug(cls, v: Optional[str]) -> Optional[str]:
        """Validate slug format."""
        if v is None:
            return v

        # Ensure lowercase
        v = v.lower()

        # Check alphanumeric and hyphens only
        if not re.match(r'^[a-z0-9-]+$', v):
            raise ValueError("Slug must contain only lowercase letters, numbers, and hyphens")

        # Check no consecutive hyphens
        if '--' in v:
            raise ValueError("Slug cannot contain consecutive hyphens")

        # Check no leading/trailing hyphens
        if v.startswith('-') or v.endswith('-'):
            raise ValueError("Slug cannot start or end with a hyphen")

        return v

    @field_validator("logo_url")
    @classmethod
    def validate_logo_url(cls, v: Optional[str]) -> Optional[str]:
        """Validate logo URL format."""
        if v is None:
            return v

        # Basic URL validation
        if not v.startswith(('http://', 'https://')):
            raise ValueError("Logo URL must be a valid HTTP/HTTPS URL")

        return v

    class Config:
        extra = "forbid"


class OrganizationUpdate(BaseModel):
    """Schema for updating an organization."""
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    logo_url: Optional[str] = Field(None, max_length=500)
    settings: Optional[Dict[str, Any]] = None

    @field_validator("logo_url")
    @classmethod
    def validate_logo_url(cls, v: Optional[str]) -> Optional[str]:
        """Validate logo URL format."""
        if v is None:
            return v

        if not v.startswith(('http://', 'https://')):
            raise ValueError("Logo URL must be a valid HTTP/HTTPS URL")

        return v

    class Config:
        extra = "forbid"


class OrganizationResponse(BaseModel):
    """Schema for organization response."""
    id: str
    name: str
    slug: str
    logo_url: Optional[str] = None
    settings: Dict[str, Any] = Field(default_factory=dict)
    subscription_tier: str
    is_personal: bool
    owner_id: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None
    member_count: Optional[int] = None

    class Config:
        from_attributes = True


class OrganizationListResponse(BaseModel):
    """Schema for listing organizations (minimal data)."""
    id: str
    name: str
    slug: str
    logo_url: Optional[str] = None
    subscription_tier: str
    is_personal: bool
    created_at: datetime

    class Config:
        from_attributes = True


class OrganizationWithMembershipResponse(OrganizationResponse):
    """Organization response with the current user's membership info."""
    membership: Optional["MembershipResponse"] = None


# ============== Team Schemas ==============


class TeamBase(BaseModel):
    """Base schema for team data."""
    name: str = Field(..., min_length=1, max_length=100, description="Team name")


class TeamCreate(TeamBase):
    """Schema for creating a new team."""
    name: str = Field(..., min_length=1, max_length=100, description="Team name")
    description: Optional[str] = Field(None, max_length=500, description="Team description")

    class Config:
        extra = "forbid"


class TeamUpdate(BaseModel):
    """Schema for updating a team."""
    name: Optional[str] = Field(None, min_length=1, max_length=100)
    description: Optional[str] = Field(None, max_length=500)

    class Config:
        extra = "forbid"


class TeamResponse(BaseModel):
    """Schema for team response."""
    id: str
    org_id: str
    name: str
    description: Optional[str] = None
    is_default: bool
    created_at: datetime
    updated_at: Optional[datetime] = None
    member_count: Optional[int] = None

    class Config:
        from_attributes = True


# ============== Membership Schemas ==============


class MembershipBase(BaseModel):
    """Base schema for membership data."""
    role: MembershipRole = Field(default=MembershipRole.MEMBER, description="Membership role")


class MembershipCreate(MembershipBase):
    """Schema for creating a membership (adding a member directly)."""
    user_id: str = Field(..., description="User ID to add")
    role: MembershipRole = Field(default=MembershipRole.MEMBER, description="Role to assign")
    team_id: Optional[str] = Field(None, description="Optional team assignment")

    @field_validator("role")
    @classmethod
    def validate_role_not_owner(cls, v: MembershipRole) -> MembershipRole:
        """Cannot directly add a member as owner - must transfer ownership."""
        if v == MembershipRole.OWNER:
            raise ValueError("Cannot directly add a member as owner. Use ownership transfer instead.")
        return v

    class Config:
        extra = "forbid"


class MembershipUpdate(BaseModel):
    """Schema for updating a membership."""
    role: Optional[MembershipRole] = None
    team_id: Optional[str] = None

    class Config:
        extra = "forbid"


class MembershipResponse(BaseModel):
    """Schema for membership response."""
    id: str
    user_id: str
    org_id: str
    team_id: Optional[str] = None
    role: str
    invited_by_id: Optional[str] = None
    joined_at: datetime
    created_at: datetime
    updated_at: Optional[datetime] = None
    # User info (populated when needed)
    user_email: Optional[str] = None
    user_display_name: Optional[str] = None

    class Config:
        from_attributes = True


class MembershipWithUserResponse(MembershipResponse):
    """Membership response with full user info."""
    user: Optional["UserInfo"] = None


class UserInfo(BaseModel):
    """Minimal user info for membership responses."""
    id: str
    email: str
    display_name: Optional[str] = None

    class Config:
        from_attributes = True


# ============== Invitation Schemas ==============


class InvitationBase(BaseModel):
    """Base schema for invitation data."""
    email: EmailStr = Field(..., description="Invitee email address")
    role: MembershipRole = Field(default=MembershipRole.MEMBER, description="Role to assign")


class InvitationCreate(InvitationBase):
    """Schema for creating an invitation."""
    email: EmailStr = Field(..., description="Invitee email address")
    role: MembershipRole = Field(default=MembershipRole.MEMBER, description="Role to assign")

    @field_validator("role")
    @classmethod
    def validate_role_not_owner(cls, v: MembershipRole) -> MembershipRole:
        """Cannot invite as owner - must transfer ownership."""
        if v == MembershipRole.OWNER:
            raise ValueError("Cannot invite as owner. Use ownership transfer instead.")
        return v

    class Config:
        extra = "forbid"


class InvitationResponse(BaseModel):
    """Schema for invitation response."""
    id: str
    org_id: str
    email: str
    role: str
    token: str
    expires_at: datetime
    invited_by_id: Optional[str] = None
    accepted_at: Optional[datetime] = None
    created_at: datetime
    is_expired: bool
    is_accepted: bool
    is_pending: bool
    # Organization info (populated when needed)
    organization_name: Optional[str] = None
    organization_slug: Optional[str] = None

    class Config:
        from_attributes = True


class InvitationPublicResponse(BaseModel):
    """Public invitation response (for unauthenticated users viewing an invite)."""
    id: str
    email: str
    role: str
    expires_at: datetime
    is_expired: bool
    is_accepted: bool
    organization_name: Optional[str] = None
    organization_slug: Optional[str] = None

    class Config:
        from_attributes = True


class InvitationAcceptRequest(BaseModel):
    """Schema for accepting an invitation."""
    # No additional fields required - token is in URL path

    class Config:
        extra = "forbid"


# ============== Ownership Transfer Schema ==============


class OwnershipTransferRequest(BaseModel):
    """Schema for transferring organization ownership."""
    new_owner_id: str = Field(..., description="User ID of the new owner")

    class Config:
        extra = "forbid"


# Update forward references
OrganizationWithMembershipResponse.model_rebuild()
MembershipWithUserResponse.model_rebuild()
