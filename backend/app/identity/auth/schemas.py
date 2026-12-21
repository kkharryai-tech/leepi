"""
Pydantic schemas for authentication module.

Request/response validation for auth endpoints.
"""

from datetime import datetime
from typing import Optional, List
from pydantic import BaseModel, EmailStr, Field, field_validator
import re


# Password validation regex patterns
PASSWORD_MIN_LENGTH = 8
PASSWORD_PATTERN = re.compile(
    r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\d)(?=.*[@$!%*?&])[A-Za-z\d@$!%*?&]'
)


def validate_password_strength(password: str) -> str:
    """
    Validate password meets security requirements.

    Requirements:
    - Minimum 8 characters
    - At least one lowercase letter
    - At least one uppercase letter
    - At least one digit
    - At least one special character (@$!%*?&)
    """
    if len(password) < PASSWORD_MIN_LENGTH:
        raise ValueError(f"Password must be at least {PASSWORD_MIN_LENGTH} characters")
    if not re.search(r'[a-z]', password):
        raise ValueError("Password must contain at least one lowercase letter")
    if not re.search(r'[A-Z]', password):
        raise ValueError("Password must contain at least one uppercase letter")
    if not re.search(r'\d', password):
        raise ValueError("Password must contain at least one digit")
    if not re.search(r'[@$!%*?&]', password):
        raise ValueError("Password must contain at least one special character (@$!%*?&)")
    return password


# ============================================================================
# Registration Schemas
# ============================================================================


class RegisterRequest(BaseModel):
    """Request schema for user registration."""
    email: EmailStr = Field(..., description="User's email address")
    password: str = Field(..., min_length=8, description="User's password")
    full_name: Optional[str] = Field(None, max_length=255, description="User's full name")

    @field_validator("password")
    @classmethod
    def validate_password(cls, v: str) -> str:
        return validate_password_strength(v)


class RegisterResponse(BaseModel):
    """Response schema for successful registration."""
    id: str = Field(..., description="User's unique ID")
    email: str = Field(..., description="User's email address")
    full_name: Optional[str] = Field(None, description="User's full name")
    is_verified: bool = Field(False, description="Email verification status")
    created_at: datetime = Field(..., description="Account creation timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Login Schemas
# ============================================================================


class LoginRequest(BaseModel):
    """Request schema for user login."""
    email: EmailStr = Field(..., description="User's email address")
    password: str = Field(..., description="User's password")


class TokenResponse(BaseModel):
    """Response schema containing authentication tokens."""
    access_token: str = Field(..., description="JWT access token")
    refresh_token: str = Field(..., description="JWT refresh token")
    token_type: str = Field("bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiration in seconds")


class RefreshTokenRequest(BaseModel):
    """Request schema for token refresh."""
    refresh_token: str = Field(..., description="Current refresh token")


class RefreshTokenResponse(BaseModel):
    """Response schema for token refresh."""
    access_token: str = Field(..., description="New JWT access token")
    token_type: str = Field("bearer", description="Token type")
    expires_in: int = Field(..., description="Access token expiration in seconds")


# ============================================================================
# Magic Link Schemas
# ============================================================================


class MagicLinkRequest(BaseModel):
    """Request schema for magic link."""
    email: EmailStr = Field(..., description="Email to send magic link to")


class MagicLinkResponse(BaseModel):
    """Response schema for magic link request."""
    message: str = Field(
        "If an account exists with this email, a magic link has been sent",
        description="Status message"
    )


class MagicLinkVerifyRequest(BaseModel):
    """Request schema for verifying magic link."""
    token: str = Field(..., description="Magic link token from email")


# ============================================================================
# Password Management Schemas
# ============================================================================


class PasswordChangeRequest(BaseModel):
    """Request schema for password change."""
    current_password: str = Field(..., description="Current password")
    new_password: str = Field(..., min_length=8, description="New password")

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        return validate_password_strength(v)


class PasswordChangeResponse(BaseModel):
    """Response schema for password change."""
    message: str = Field("Password changed successfully", description="Status message")


class PasswordResetRequest(BaseModel):
    """Request schema for password reset request."""
    email: EmailStr = Field(..., description="Email address for password reset")


class PasswordResetResponse(BaseModel):
    """Response schema for password reset request."""
    message: str = Field(
        "If an account exists with this email, a password reset link has been sent",
        description="Status message"
    )


class PasswordResetVerifyRequest(BaseModel):
    """Request schema for verifying password reset token and setting new password."""
    token: str = Field(..., description="Password reset token")
    new_password: str = Field(..., min_length=8, description="New password")

    @field_validator("new_password")
    @classmethod
    def validate_new_password(cls, v: str) -> str:
        return validate_password_strength(v)


class PasswordResetVerifyResponse(BaseModel):
    """Response schema for password reset verification."""
    message: str = Field("Password has been reset successfully", description="Status message")


# ============================================================================
# OAuth Schemas
# ============================================================================


class OAuthAuthorizeResponse(BaseModel):
    """Response schema for OAuth authorization redirect."""
    authorization_url: str = Field(..., description="URL to redirect user for OAuth")


class OAuthCallbackRequest(BaseModel):
    """Request schema for OAuth callback."""
    code: str = Field(..., description="Authorization code from OAuth provider")
    state: str = Field(..., description="State parameter for CSRF protection")


# ============================================================================
# User Info Schemas
# ============================================================================


class CurrentUserResponse(BaseModel):
    """Response schema for current user info."""
    id: str = Field(..., description="User's unique ID")
    email: str = Field(..., description="User's email address")
    full_name: Optional[str] = Field(None, description="User's full name")
    avatar_url: Optional[str] = Field(None, description="User's avatar URL")
    is_verified: bool = Field(..., description="Email verification status")
    is_active: bool = Field(..., description="Account active status")
    is_superuser: bool = Field(False, description="Superuser status")
    auth_provider: str = Field(..., description="Authentication provider")
    org_id: Optional[str] = Field(None, description="Current organization ID")
    created_at: datetime = Field(..., description="Account creation timestamp")
    last_login_at: Optional[datetime] = Field(None, description="Last login timestamp")

    model_config = {"from_attributes": True}


# ============================================================================
# Logout Schemas
# ============================================================================


class LogoutRequest(BaseModel):
    """Request schema for logout (optional, can use cookie)."""
    refresh_token: Optional[str] = Field(None, description="Refresh token to revoke")


class LogoutResponse(BaseModel):
    """Response schema for logout."""
    message: str = Field("Logged out successfully", description="Status message")


# ============================================================================
# JWT Payload Schemas (Internal use)
# ============================================================================


class AccessTokenPayload(BaseModel):
    """Schema for JWT access token payload."""
    sub: str = Field(..., description="Subject (user ID)")
    email: str = Field(..., description="User's email")
    org_id: Optional[str] = Field(None, description="Current organization ID")
    exp: datetime = Field(..., description="Expiration timestamp")
    iat: datetime = Field(..., description="Issued at timestamp")
    jti: str = Field(..., description="JWT ID for token tracking")
    type: str = Field("access", description="Token type")


class RefreshTokenPayload(BaseModel):
    """Schema for JWT refresh token payload."""
    sub: str = Field(..., description="Subject (user ID)")
    exp: datetime = Field(..., description="Expiration timestamp")
    iat: datetime = Field(..., description="Issued at timestamp")
    jti: str = Field(..., description="JWT ID for token tracking")
    type: str = Field("refresh", description="Token type")


# ============================================================================
# Error Schemas
# ============================================================================


class AuthErrorResponse(BaseModel):
    """Response schema for authentication errors."""
    error: str = Field(..., description="Error code")
    message: str = Field(..., description="Human-readable error message")
    details: Optional[dict] = Field(None, description="Additional error details")


# ============================================================================
# Session Schemas
# ============================================================================


class SessionInfo(BaseModel):
    """Schema for user session information."""
    id: str = Field(..., description="Session/token ID")
    user_agent: Optional[str] = Field(None, description="Browser/client user agent")
    ip_address: Optional[str] = Field(None, description="Client IP address")
    created_at: datetime = Field(..., description="Session creation time")
    expires_at: datetime = Field(..., description="Session expiration time")
    is_current: bool = Field(False, description="Whether this is the current session")


class SessionListResponse(BaseModel):
    """Response schema for listing active sessions."""
    sessions: List[SessionInfo] = Field(default_factory=list, description="Active sessions")
    total: int = Field(0, description="Total number of active sessions")
