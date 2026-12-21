"""
Pydantic schemas for the users module.

These schemas define request/response models for the user API endpoints.
"""

from datetime import datetime
from typing import Optional, List
from enum import Enum

from pydantic import BaseModel, Field, EmailStr, field_validator


class ThemePreference(str, Enum):
    """Theme preference options."""
    LIGHT = "light"
    DARK = "dark"
    SYSTEM = "system"


# ============== User Schemas ==============


class UserBase(BaseModel):
    """Base schema for user data."""
    email: EmailStr


class UserCreate(UserBase):
    """Schema for creating a new user."""
    email: EmailStr
    password: Optional[str] = Field(
        None,
        min_length=8,
        description="Password (required for email auth, null for OAuth)"
    )
    display_name: Optional[str] = Field(None, max_length=100)
    auth_provider: str = Field(default="email", description="Authentication provider")

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: Optional[str], info) -> Optional[str]:
        """Validate password strength."""
        if v is None:
            return v
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.islower() for c in v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit")
        return v


class UserUpdate(BaseModel):
    """Schema for updating a user."""
    email: Optional[EmailStr] = None
    is_active: Optional[bool] = None
    is_verified: Optional[bool] = None

    class Config:
        extra = "forbid"


class AdminUserUpdate(UserUpdate):
    """Schema for admin-level user updates."""
    is_superuser: Optional[bool] = None


class UserResponse(BaseModel):
    """Schema for user response (excludes sensitive data)."""
    id: str
    email: EmailStr
    is_active: bool
    is_verified: bool
    is_superuser: bool
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class UserListResponse(BaseModel):
    """Schema for listing users (minimal data)."""
    id: str
    email: EmailStr
    is_active: bool
    is_verified: bool
    created_at: datetime

    class Config:
        from_attributes = True


class CurrentUserResponse(UserResponse):
    """Extended response for current user with profile and preferences."""
    profile: Optional["UserProfileResponse"] = None
    preferences: Optional["UserPreferencesResponse"] = None


# ============== Profile Schemas ==============


class UserProfileBase(BaseModel):
    """Base schema for user profile data."""
    display_name: Optional[str] = Field(None, max_length=100)
    avatar_url: Optional[str] = Field(None, max_length=500)
    bio: Optional[str] = Field(None, max_length=500)
    timezone: str = Field(default="UTC", max_length=50)
    language: str = Field(default="en", max_length=10)


class UserProfileCreate(UserProfileBase):
    """Schema for creating a user profile."""
    user_id: str


class UserProfileUpdate(BaseModel):
    """Schema for updating a user profile."""
    display_name: Optional[str] = Field(None, max_length=100)
    avatar_url: Optional[str] = Field(None, max_length=500)
    bio: Optional[str] = Field(None, max_length=500)
    timezone: Optional[str] = Field(None, max_length=50)
    language: Optional[str] = Field(None, max_length=10)

    @field_validator("display_name")
    @classmethod
    def validate_display_name(cls, v: Optional[str]) -> Optional[str]:
        """Validate display name."""
        if v is not None and len(v) > 100:
            raise ValueError("Display name cannot exceed 100 characters")
        return v

    @field_validator("bio")
    @classmethod
    def validate_bio(cls, v: Optional[str]) -> Optional[str]:
        """Validate bio."""
        if v is not None and len(v) > 500:
            raise ValueError("Bio cannot exceed 500 characters")
        return v

    class Config:
        extra = "forbid"


class UserProfileResponse(UserProfileBase):
    """Schema for user profile response."""
    id: str
    user_id: str
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ============== Preferences Schemas ==============


class UserPreferencesBase(BaseModel):
    """Base schema for user preferences data."""
    theme: ThemePreference = Field(default=ThemePreference.SYSTEM)
    email_notifications: bool = Field(default=True)
    keyboard_shortcuts_enabled: bool = Field(default=True)
    default_llm_provider: Optional[str] = Field(None, max_length=50)
    sidebar_collapsed: bool = Field(default=False)


class UserPreferencesCreate(UserPreferencesBase):
    """Schema for creating user preferences."""
    user_id: str


class UserPreferencesUpdate(BaseModel):
    """Schema for updating user preferences."""
    theme: Optional[ThemePreference] = None
    email_notifications: Optional[bool] = None
    keyboard_shortcuts_enabled: Optional[bool] = None
    default_llm_provider: Optional[str] = Field(None, max_length=50)
    sidebar_collapsed: Optional[bool] = None

    @field_validator("theme")
    @classmethod
    def validate_theme(cls, v: Optional[ThemePreference]) -> Optional[ThemePreference]:
        """Validate theme value."""
        if v is not None and v not in ThemePreference:
            raise ValueError(f"Invalid theme. Must be one of: {[t.value for t in ThemePreference]}")
        return v

    class Config:
        extra = "forbid"


class UserPreferencesResponse(UserPreferencesBase):
    """Schema for user preferences response."""
    id: str
    user_id: str
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ============== Password Schemas ==============


class PasswordChange(BaseModel):
    """Schema for changing password."""
    current_password: str = Field(..., min_length=1)
    new_password: str = Field(..., min_length=8)

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        """Validate new password strength."""
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long")
        if not any(c.isupper() for c in v):
            raise ValueError("Password must contain at least one uppercase letter")
        if not any(c.islower() for c in v):
            raise ValueError("Password must contain at least one lowercase letter")
        if not any(c.isdigit() for c in v):
            raise ValueError("Password must contain at least one digit")
        return v


# Update forward references
CurrentUserResponse.model_rebuild()
