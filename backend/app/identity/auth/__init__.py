"""
Authentication module for Leepi.ai.

This module provides:
- User registration and login
- JWT token management
- Magic link (passwordless) authentication
- OAuth provider integration
- Password reset functionality

Exports:
- Router: FastAPI router for auth endpoints
- Service: AuthService for business logic
- Models: SQLAlchemy models (User, RefreshToken, etc.)
- Schemas: Pydantic request/response schemas
- Dependencies: FastAPI dependencies for auth
- Events: Domain events for auth actions
"""

from app.identity.auth.router import router
from app.identity.auth.service import AuthService, IAuthService
# User is imported from users module via auth/models.py
from app.identity.auth.models import (
    User,  # Re-exported from app.identity.users.models
    RefreshToken,
    MagicLink,
    OAuthConnection,
    PasswordResetToken,
)
from app.identity.auth.schemas import (
    RegisterRequest,
    RegisterResponse,
    LoginRequest,
    TokenResponse,
    RefreshTokenRequest,
    RefreshTokenResponse,
    MagicLinkRequest,
    MagicLinkResponse,
    MagicLinkVerifyRequest,
    PasswordChangeRequest,
    PasswordChangeResponse,
    PasswordResetRequest,
    PasswordResetResponse,
    PasswordResetVerifyRequest,
    PasswordResetVerifyResponse,
    CurrentUserResponse,
    LogoutRequest,
    LogoutResponse,
)
from app.identity.auth.dependencies import (
    get_auth_service,
    get_current_user,
    get_current_active_user,
    get_current_verified_user,
    get_current_user_optional,
    require_auth,
    CurrentUser,
    CurrentActiveUser,
    CurrentVerifiedUser,
    OptionalUser,
)
from app.identity.auth.events import (
    UserRegistered,
    UserLoggedIn,
    UserLoggedOut,
    TokenRefreshed,
    MagicLinkSent,
    MagicLinkVerified,
    PasswordChanged,
    PasswordResetRequested,
    PasswordResetCompleted,
    OAuthConnected,
    OAuthDisconnected,
    LoginFailed,
    AllSessionsRevoked,
)
from app.identity.auth.utils import (
    hash_password,
    verify_password,
    create_access_token,
    create_refresh_token,
    decode_access_token,
    decode_refresh_token,
)

__all__ = [
    # Router
    "router",
    # Service
    "AuthService",
    "IAuthService",
    # Models
    "User",
    "RefreshToken",
    "MagicLink",
    "OAuthConnection",
    "PasswordResetToken",
    # Schemas
    "RegisterRequest",
    "RegisterResponse",
    "LoginRequest",
    "TokenResponse",
    "RefreshTokenRequest",
    "RefreshTokenResponse",
    "MagicLinkRequest",
    "MagicLinkResponse",
    "MagicLinkVerifyRequest",
    "PasswordChangeRequest",
    "PasswordChangeResponse",
    "PasswordResetRequest",
    "PasswordResetResponse",
    "PasswordResetVerifyRequest",
    "PasswordResetVerifyResponse",
    "CurrentUserResponse",
    "LogoutRequest",
    "LogoutResponse",
    # Dependencies
    "get_auth_service",
    "get_current_user",
    "get_current_active_user",
    "get_current_verified_user",
    "get_current_user_optional",
    "require_auth",
    "CurrentUser",
    "CurrentActiveUser",
    "CurrentVerifiedUser",
    "OptionalUser",
    # Events
    "UserRegistered",
    "UserLoggedIn",
    "UserLoggedOut",
    "TokenRefreshed",
    "MagicLinkSent",
    "MagicLinkVerified",
    "PasswordChanged",
    "PasswordResetRequested",
    "PasswordResetCompleted",
    "OAuthConnected",
    "OAuthDisconnected",
    "LoginFailed",
    "AllSessionsRevoked",
    # Utils
    "hash_password",
    "verify_password",
    "create_access_token",
    "create_refresh_token",
    "decode_access_token",
    "decode_refresh_token",
]
