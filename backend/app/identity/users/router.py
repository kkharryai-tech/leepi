"""
FastAPI router for the users module.

Defines all user-related API endpoints.
"""

from typing import Optional, Any, NoReturn
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.utils import PaginationParams, PaginatedResponse
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.identity.users.schemas import (
    UserCreate,
    UserUpdate,
    AdminUserUpdate,
    UserResponse,
    UserListResponse,
    CurrentUserResponse,
    UserProfileResponse,
    UserProfileUpdate,
    UserPreferencesResponse,
    UserPreferencesUpdate,
    PasswordChange,
)
from app.identity.auth.dependencies import (
    get_current_user,
    get_current_active_user,
    get_current_user_id,
    CurrentUser,
    CurrentSuperuser,
)
from app.identity.users.service import UserService
from app.identity.users.repository import (
    UserRepository,
    UserProfileRepository,
    UserPreferencesRepository,
)


router = APIRouter(prefix="/api/v1/users", tags=["users"])


# ============== Dependency Injection ==============


async def get_user_service(db: AsyncSession = Depends(get_db)) -> UserService:
    """Create user service with async database session."""
    return UserService(
        user_repo=UserRepository(db),
        profile_repo=UserProfileRepository(db),
        preferences_repo=UserPreferencesRepository(db),
    )


# Auth dependencies are now imported from app.identity.auth.dependencies


def handle_service_exception(e: Exception) -> NoReturn:
    """Convert service exceptions to HTTP exceptions."""
    if isinstance(e, NotFoundError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=e.message,
        )
    elif isinstance(e, ValidationError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": e.message, "field": e.details.get("field")},
        )
    elif isinstance(e, ConflictError):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )
    elif isinstance(e, AuthorizationError):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=e.message,
        )
    else:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error",
        )


# ============== Current User Endpoints ==============


@router.get(
    "/me",
    response_model=CurrentUserResponse,
    summary="Get current user",
    description="Get the currently authenticated user's information.",
)
async def get_me(
    current_user: CurrentUser,
    service: UserService = Depends(get_user_service),
) -> CurrentUserResponse:
    """Get the current authenticated user."""
    user = current_user

    try:
        profile = await service.get_profile(current_user.id)
        profile_resp = UserProfileResponse.model_validate(profile)
    except NotFoundError:
        profile_resp = None

    try:
        preferences = await service.get_preferences(current_user.id)
        preferences_resp = UserPreferencesResponse.model_validate(preferences)
    except NotFoundError:
        preferences_resp = None

    return CurrentUserResponse(
        id=user.id,
        email=user.email,
        is_active=user.is_active,
        is_verified=user.is_verified,
        is_superuser=user.is_superuser,
        created_at=user.created_at,
        updated_at=user.updated_at,
        profile=profile_resp,
        preferences=preferences_resp,
    )


@router.patch(
    "/me",
    response_model=UserResponse,
    summary="Update current user",
    description="Update the currently authenticated user's information.",
)
async def update_current_user(
    user_data: UserUpdate,
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> UserResponse:
    """Update the current authenticated user."""
    try:
        user = await service.update_user(user_id, user_data, user_id)
        return UserResponse.model_validate(user)
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/me",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete current user",
    description="Soft delete the currently authenticated user's account.",
)
async def delete_current_user(
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> None:
    """Delete the current authenticated user's account."""
    try:
        await service.delete_user(user_id, user_id, reason="self_deletion")
    except Exception as e:
        handle_service_exception(e)


# ============== Profile Endpoints ==============


@router.get(
    "/me/profile",
    response_model=UserProfileResponse,
    summary="Get current user's profile",
    description="Get the currently authenticated user's profile information.",
)
async def get_current_user_profile(
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> UserProfileResponse:
    """Get the current user's profile."""
    try:
        profile = await service.get_profile(user_id)
        return UserProfileResponse.model_validate(profile)
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/me/profile",
    response_model=UserProfileResponse,
    summary="Update current user's profile",
    description="Update the currently authenticated user's profile information.",
)
async def update_current_user_profile(
    profile_data: UserProfileUpdate,
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> UserProfileResponse:
    """Update the current user's profile."""
    try:
        profile = await service.update_profile(user_id, profile_data)
        return UserProfileResponse.model_validate(profile)
    except Exception as e:
        handle_service_exception(e)


# ============== Preferences Endpoints ==============


@router.get(
    "/me/preferences",
    response_model=UserPreferencesResponse,
    summary="Get current user's preferences",
    description="Get the currently authenticated user's preferences.",
)
async def get_current_user_preferences(
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> UserPreferencesResponse:
    """Get the current user's preferences."""
    try:
        preferences = await service.get_preferences(user_id)
        return UserPreferencesResponse.model_validate(preferences)
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/me/preferences",
    response_model=UserPreferencesResponse,
    summary="Update current user's preferences",
    description="Update the currently authenticated user's preferences.",
)
async def update_current_user_preferences(
    preferences_data: UserPreferencesUpdate,
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> UserPreferencesResponse:
    """Update the current user's preferences."""
    try:
        preferences = await service.update_preferences(user_id, preferences_data)
        return UserPreferencesResponse.model_validate(preferences)
    except Exception as e:
        handle_service_exception(e)


# ============== Password Endpoints ==============


@router.post(
    "/me/password",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Change password",
    description="Change the currently authenticated user's password.",
)
async def change_password(
    password_data: PasswordChange,
    user_id: str = Depends(get_current_user_id),
    service: UserService = Depends(get_user_service),
) -> None:
    """Change the current user's password."""
    try:
        await service.change_password(
            user_id,
            password_data.current_password,
            password_data.new_password,
        )
    except Exception as e:
        handle_service_exception(e)


# ============== Admin Endpoints ==============


@router.get(
    "",
    response_model=PaginatedResponse,
    summary="List users (Admin)",
    description="List all users with pagination. Admin only.",
)
async def list_users(
    admin_user: CurrentSuperuser,
    service: UserService = Depends(get_user_service),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None, description="Search by email"),
) -> PaginatedResponse:
    """List all users (admin only)."""
    try:
        pagination = PaginationParams(page=page, per_page=per_page)
        users, total = await service.list_users(pagination, search=search)

        return PaginatedResponse.create(
            items=[UserListResponse.model_validate(u) for u in users],
            total=total,
            pagination=pagination,
        )
    except Exception as e:
        handle_service_exception(e)


@router.get(
    "/{user_id}",
    response_model=UserResponse,
    summary="Get user by ID (Admin)",
    description="Get a specific user by their ID. Admin only.",
)
async def get_user_by_id(
    user_id: str,
    admin_user: CurrentSuperuser,
    service: UserService = Depends(get_user_service),
) -> UserResponse:
    """Get a user by ID (admin only)."""
    try:
        user = await service.get_user_by_id(user_id)
        return UserResponse.model_validate(user)
    except Exception as e:
        handle_service_exception(e)


@router.patch(
    "/{user_id}",
    response_model=UserResponse,
    summary="Update user (Admin)",
    description="Update a user's information. Admin only.",
)
async def admin_update_user(
    user_id: str,
    user_data: AdminUserUpdate,
    admin_user: CurrentSuperuser,
    service: UserService = Depends(get_user_service),
) -> UserResponse:
    """Update a user (admin only)."""
    try:
        user = await service.admin_update_user(user_id, user_data, admin_user.id)
        return UserResponse.model_validate(user)
    except Exception as e:
        handle_service_exception(e)


@router.delete(
    "/{user_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete user (Admin)",
    description="Soft delete a user. Admin only.",
)
async def admin_delete_user(
    user_id: str,
    admin_user: CurrentSuperuser,
    service: UserService = Depends(get_user_service),
) -> None:
    """Delete a user (admin only)."""
    try:
        await service.delete_user(user_id, admin_user.id, reason="admin_deletion")
    except Exception as e:
        handle_service_exception(e)
