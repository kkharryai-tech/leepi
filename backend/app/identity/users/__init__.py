"""
Users module for Leepi.ai.

This module handles user management including:
- User CRUD operations
- User profiles
- User preferences
- Password management

Key components:
- models: SQLAlchemy models (User, UserProfile, UserPreferences)
- schemas: Pydantic request/response schemas
- repository: Data access layer
- service: Business logic layer
- router: FastAPI endpoints
- events: Domain events for cross-module communication
"""

from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.schemas import (
    UserCreate,
    UserUpdate,
    AdminUserUpdate,
    UserResponse,
    UserListResponse,
    CurrentUserResponse,
    UserProfileUpdate,
    UserProfileResponse,
    UserPreferencesUpdate,
    UserPreferencesResponse,
    ThemePreference,
)
from app.identity.users.service import IUserService, UserService
from app.identity.users.repository import (
    IUserRepository,
    UserRepository,
    IUserProfileRepository,
    UserProfileRepository,
    IUserPreferencesRepository,
    UserPreferencesRepository,
)
from app.identity.users.router import router
from app.identity.users.events import (
    UserCreated,
    UserUpdated,
    UserDeleted,
    ProfileUpdated,
    PreferencesUpdated,
    UserVerified,
    UserActivated,
    UserDeactivated,
    UserPasswordChanged,
    UserRoleChanged,
)

__all__ = [
    # Models
    "User",
    "UserProfile",
    "UserPreferences",
    # Schemas
    "UserCreate",
    "UserUpdate",
    "AdminUserUpdate",
    "UserResponse",
    "UserListResponse",
    "CurrentUserResponse",
    "UserProfileUpdate",
    "UserProfileResponse",
    "UserPreferencesUpdate",
    "UserPreferencesResponse",
    "ThemePreference",
    # Service
    "IUserService",
    "UserService",
    # Repository
    "IUserRepository",
    "UserRepository",
    "IUserProfileRepository",
    "UserProfileRepository",
    "IUserPreferencesRepository",
    "UserPreferencesRepository",
    # Router
    "router",
    # Events
    "UserCreated",
    "UserUpdated",
    "UserDeleted",
    "ProfileUpdated",
    "PreferencesUpdated",
    "UserVerified",
    "UserActivated",
    "UserDeactivated",
    "UserPasswordChanged",
    "UserRoleChanged",
]
