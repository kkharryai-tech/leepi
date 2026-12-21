"""
Repository layer for the users module.

Provides async data access for User, UserProfile, and UserPreferences models.

History:
    - Feb 2026: Migrated from sync .query() to async select() pattern.
                Fixed type annotations (Session → AsyncSession).
"""

from typing import Optional, List, Tuple, Protocol
from datetime import datetime

from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.identity.users.models import User, UserProfile, UserPreferences
from app.platform.utils.pagination import PaginationParams


# =============================================================================
# Protocol Interfaces (for dependency injection)
# =============================================================================

class IUserRepository(Protocol):
    """Protocol defining the user repository interface."""

    async def create(self, user: User) -> User: ...
    async def get_by_id(self, user_id: str, include_deleted: bool = False) -> Optional[User]: ...
    async def get_by_email(self, email: str, include_deleted: bool = False) -> Optional[User]: ...
    async def update(self, user: User) -> User: ...
    async def soft_delete(self, user: User, deleted_by_id: Optional[str] = None) -> User: ...
    async def list_users(self, pagination: PaginationParams, org_id: Optional[str] = None, include_deleted: bool = False, search: Optional[str] = None) -> Tuple[List[User], int]: ...
    async def exists_by_email(self, email: str) -> bool: ...


class IUserProfileRepository(Protocol):
    """Protocol defining the user profile repository interface."""

    async def create(self, profile: UserProfile) -> UserProfile: ...
    async def get_by_user_id(self, user_id: str) -> Optional[UserProfile]: ...
    async def update(self, profile: UserProfile) -> UserProfile: ...


class IUserPreferencesRepository(Protocol):
    """Protocol defining the user preferences repository interface."""

    async def create(self, preferences: UserPreferences) -> UserPreferences: ...
    async def get_by_user_id(self, user_id: str) -> Optional[UserPreferences]: ...
    async def update(self, preferences: UserPreferences) -> UserPreferences: ...


# =============================================================================
# User Repository
# =============================================================================

class UserRepository:
    """Repository for User model operations using async patterns."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository with async database session."""
        self.db = db

    async def create(self, user: User) -> User:
        """Create a new user."""
        self.db.add(user)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def get_by_id(
        self,
        user_id: str,
        include_deleted: bool = False,
    ) -> Optional[User]:
        """Get user by ID."""
        stmt = select(User).where(User.id == user_id)
        if not include_deleted:
            stmt = stmt.where(User.is_deleted == False)  # noqa: E712
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_email(
        self,
        email: str,
        include_deleted: bool = False,
    ) -> Optional[User]:
        """Get user by email (case-insensitive)."""
        stmt = select(User).where(User.email.ilike(email))
        if not include_deleted:
            stmt = stmt.where(User.is_deleted == False)  # noqa: E712
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, user: User) -> User:
        """Update an existing user."""
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def soft_delete(
        self,
        user: User,
        deleted_by_id: Optional[str] = None,
    ) -> User:
        """Soft delete a user."""
        user.soft_delete(deleted_by_id)
        await self.db.flush()
        await self.db.refresh(user)
        return user

    async def list_users(
        self,
        pagination: PaginationParams,
        org_id: Optional[str] = None,
        include_deleted: bool = False,
        search: Optional[str] = None,
    ) -> Tuple[List[User], int]:
        """List users with pagination and optional filtering."""
        filters = []
        
        if not include_deleted:
            filters.append(User.is_deleted == False)  # noqa: E712

        if search:
            filters.append(User.email.ilike(f"%{search}%"))

        # Count
        count_stmt = select(func.count()).select_from(User)
        if filters:
            count_stmt = count_stmt.where(*filters)
        count_result = await self.db.execute(count_stmt)
        total = count_result.scalar() or 0

        # Data
        stmt = select(User)
        if filters:
            stmt = stmt.where(*filters)
        stmt = (
            stmt
            .order_by(User.created_at.desc())
            .offset(pagination.offset)
            .limit(pagination.limit)
        )
        result = await self.db.execute(stmt)
        users = list(result.scalars().all())

        return users, total

    async def exists_by_email(self, email: str) -> bool:
        """Check if a user exists with the given email."""
        stmt = (
            select(func.count())
            .select_from(User)
            .where(User.email.ilike(email))
            .where(User.is_deleted == False)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        count = result.scalar() or 0
        return count > 0

    async def count_active_users(self) -> int:
        """Count active (non-deleted) users."""
        stmt = (
            select(func.count())
            .select_from(User)
            .where(User.is_deleted == False)  # noqa: E712
            .where(User.is_active == True)  # noqa: E712
        )
        result = await self.db.execute(stmt)
        return result.scalar() or 0


# =============================================================================
# User Profile Repository
# =============================================================================

class UserProfileRepository:
    """Repository for UserProfile model operations using async patterns."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository with async database session."""
        self.db = db

    async def create(self, profile: UserProfile) -> UserProfile:
        """Create a new user profile."""
        self.db.add(profile)
        await self.db.flush()
        await self.db.refresh(profile)
        return profile

    async def get_by_user_id(self, user_id: str) -> Optional[UserProfile]:
        """Get profile by user ID."""
        stmt = select(UserProfile).where(UserProfile.user_id == user_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, profile: UserProfile) -> UserProfile:
        """Update an existing profile."""
        await self.db.flush()
        await self.db.refresh(profile)
        return profile

    async def delete_by_user_id(self, user_id: str) -> bool:
        """Delete profile by user ID."""
        from sqlalchemy import delete as sql_delete
        stmt = sql_delete(UserProfile).where(UserProfile.user_id == user_id)
        result = await self.db.execute(stmt)
        await self.db.flush()
        return result.rowcount > 0


# =============================================================================
# User Preferences Repository
# =============================================================================

class UserPreferencesRepository:
    """Repository for UserPreferences model operations using async patterns."""

    def __init__(self, db: AsyncSession):
        """Initialize the repository with async database session."""
        self.db = db

    async def create(self, preferences: UserPreferences) -> UserPreferences:
        """Create new user preferences."""
        self.db.add(preferences)
        await self.db.flush()
        await self.db.refresh(preferences)
        return preferences

    async def get_by_user_id(self, user_id: str) -> Optional[UserPreferences]:
        """Get preferences by user ID."""
        stmt = select(UserPreferences).where(UserPreferences.user_id == user_id)
        result = await self.db.execute(stmt)
        return result.scalar_one_or_none()

    async def update(self, preferences: UserPreferences) -> UserPreferences:
        """Update existing preferences."""
        await self.db.flush()
        await self.db.refresh(preferences)
        return preferences

    async def delete_by_user_id(self, user_id: str) -> bool:
        """Delete preferences by user ID."""
        from sqlalchemy import delete as sql_delete
        stmt = sql_delete(UserPreferences).where(UserPreferences.user_id == user_id)
        result = await self.db.execute(stmt)
        await self.db.flush()
        return result.rowcount > 0
