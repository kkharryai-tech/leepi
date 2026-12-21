"""
Service layer for the users module.

Contains business logic for user management operations.
All cross-cutting concerns (events, validation) are handled here.
"""

from typing import Optional, List, Tuple, Protocol, Dict, Any
from uuid import uuid4
import hashlib
import secrets

from app.identity.users.models import User, UserProfile, UserPreferences
from app.identity.users.schemas import (
    UserCreate,
    UserUpdate,
    AdminUserUpdate,
    UserProfileUpdate,
    UserPreferencesUpdate,
    ThemePreference,
)
from app.identity.users.repository import (
    UserRepository,
    UserProfileRepository,
    UserPreferencesRepository,
    IUserRepository,
    IUserProfileRepository,
    IUserPreferencesRepository,
)
from app.identity.users.events import (
    UserCreated,
    UserUpdated,
    UserDeleted,
    ProfileUpdated,
    PreferencesUpdated,
    UserVerified,
    UserActivated,
    UserDeactivated,
    UserRoleChanged,
    UserPasswordChanged,
)
from app.platform.events import EventBus, publish_event
from app.platform.exceptions import (
    NotFoundError,
    ValidationError,
    ConflictError,
    AuthorizationError,
)
from app.platform.utils.pagination import PaginationParams


class IUserService(Protocol):
    """Protocol defining the user service interface."""

    async def create_user(
        self,
        user_data: UserCreate,
        org_id: Optional[str] = None,
    ) -> User:
        """Create a new user with profile and preferences."""
        ...

    async def get_user_by_id(self, user_id: str) -> User:
        """Get user by ID."""
        ...

    async def get_user_by_email(self, email: str) -> Optional[User]:
        """Get user by email."""
        ...

    async def update_user(
        self,
        user_id: str,
        user_data: UserUpdate,
        updated_by_id: Optional[str] = None,
    ) -> User:
        """Update user information."""
        ...

    async def delete_user(
        self,
        user_id: str,
        deleted_by_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> User:
        """Soft delete a user."""
        ...

    async def get_profile(self, user_id: str) -> UserProfile:
        """Get user profile."""
        ...

    async def update_profile(
        self,
        user_id: str,
        profile_data: UserProfileUpdate,
    ) -> UserProfile:
        """Update user profile."""
        ...

    async def get_preferences(self, user_id: str) -> UserPreferences:
        """Get user preferences."""
        ...

    async def update_preferences(
        self,
        user_id: str,
        preferences_data: UserPreferencesUpdate,
    ) -> UserPreferences:
        """Update user preferences."""
        ...

    async def list_users(
        self,
        pagination: PaginationParams,
        org_id: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[User], int]:
        """List users with pagination."""
        ...


def hash_password(password: str) -> str:
    """
    Hash a password using a secure algorithm.

    In production, use bcrypt or argon2. This is a placeholder.
    """
    salt = secrets.token_hex(16)
    hash_obj = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        100000,
    )
    return f"{salt}${hash_obj.hex()}"


def verify_password(password: str, hashed: str) -> bool:
    """
    Verify a password against its hash.
    """
    try:
        salt, hash_value = hashed.split("$")
        hash_obj = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode(),
            salt.encode(),
            100000,
        )
        return hash_obj.hex() == hash_value
    except (ValueError, AttributeError):
        return False


class UserService:
    """
    Service for user management operations.

    Handles business logic, validation, and event emission
    for user-related operations.
    """

    def __init__(
        self,
        user_repo: IUserRepository,
        profile_repo: IUserProfileRepository,
        preferences_repo: IUserPreferencesRepository,
        event_bus: Optional[EventBus] = None,
    ):
        """
        Initialize the service with dependencies.

        Args:
            user_repo: User repository instance
            profile_repo: Profile repository instance
            preferences_repo: Preferences repository instance
            event_bus: Event bus for publishing domain events
        """
        self.user_repo = user_repo
        self.profile_repo = profile_repo
        self.preferences_repo = preferences_repo
        self.event_bus = event_bus

    def _publish_event(self, event: Any) -> None:
        """Publish an event to the event bus."""
        if self.event_bus:
            self.event_bus.publish(event)
        else:
            publish_event(event)

    async def create_user(
        self,
        user_data: UserCreate,
        org_id: Optional[str] = None,
    ) -> User:
        """
        Create a new user with profile and preferences.

        Args:
            user_data: User creation data
            org_id: Optional organization ID for context

        Returns:
            Created user

        Raises:
            ConflictError: If email already exists
            ValidationError: If data is invalid
        """
        # Check if email already exists
        if await self.user_repo.exists_by_email(user_data.email):
            raise ConflictError(
                message=f"User with email '{user_data.email}' already exists",
                resource="User",
                conflict_field="email",
            )

        # Hash password if provided
        hashed_password = None
        if user_data.password:
            hashed_password = hash_password(user_data.password)

        # Create user model
        user = User(
            id=str(uuid4()),
            email=user_data.email.lower(),
            hashed_password=hashed_password,
            auth_provider=user_data.auth_provider,
            is_active=True,
            is_verified=False,
            is_superuser=False,
        )

        # Save user
        user = await self.user_repo.create(user)

        # Create default profile
        profile = UserProfile(
            id=str(uuid4()),
            user_id=user.id,
            display_name=user_data.display_name,
            timezone="UTC",
            language="en",
        )
        await self.profile_repo.create(profile)

        # Create default preferences
        preferences = UserPreferences(
            id=str(uuid4()),
            user_id=user.id,
            theme="system",
            email_notifications=True,
            keyboard_shortcuts_enabled=True,
            sidebar_collapsed=False,
        )
        await self.preferences_repo.create(preferences)

        # Emit event
        self._publish_event(
            UserCreated(
                user_id=user.id,
                org_id=org_id,
                email=user.email,
                display_name=user_data.display_name,
                auth_provider=user_data.auth_provider,
            )
        )

        return user

    async def get_user_by_id(self, user_id: str) -> User:
        """
        Get user by ID.

        Args:
            user_id: User's ID

        Returns:
            User instance

        Raises:
            NotFoundError: If user not found
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)
        return user

    async def get_user_by_email(self, email: str) -> Optional[User]:
        """
        Get user by email.

        Args:
            email: User's email

        Returns:
            User if found, None otherwise
        """
        return await self.user_repo.get_by_email(email)

    async def update_user(
        self,
        user_id: str,
        user_data: UserUpdate,
        updated_by_id: Optional[str] = None,
    ) -> User:
        """
        Update user information.

        Args:
            user_id: User's ID
            user_data: Update data
            updated_by_id: ID of user performing the update

        Returns:
            Updated user

        Raises:
            NotFoundError: If user not found
            ConflictError: If email already exists
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        # Track changes for event
        changed_fields = []
        old_values = {}
        new_values = {}

        # Update email if provided
        if user_data.email is not None and user_data.email.lower() != user.email:
            # Check if new email already exists
            existing = await self.user_repo.get_by_email(user_data.email)
            if existing and existing.id != user_id:
                raise ConflictError(
                    message=f"User with email '{user_data.email}' already exists",
                    resource="User",
                    conflict_field="email",
                )
            old_values["email"] = user.email
            user.email = user_data.email.lower()
            new_values["email"] = user.email
            changed_fields.append("email")

        # Update is_active if provided
        if user_data.is_active is not None and user_data.is_active != user.is_active:
            old_values["is_active"] = user.is_active
            user.is_active = user_data.is_active
            new_values["is_active"] = user.is_active
            changed_fields.append("is_active")

            # Emit activation/deactivation event
            if user.is_active:
                self._publish_event(
                    UserActivated(user_id=user.id, org_id=None)
                )
            else:
                self._publish_event(
                    UserDeactivated(user_id=user.id, org_id=None, reason="admin_action")
                )

        # Update is_verified if provided
        if user_data.is_verified is not None and user_data.is_verified != user.is_verified:
            old_values["is_verified"] = user.is_verified
            user.is_verified = user_data.is_verified
            new_values["is_verified"] = user.is_verified
            changed_fields.append("is_verified")

            if user.is_verified:
                self._publish_event(
                    UserVerified(user_id=user.id, org_id=None, email=user.email)
                )

        if changed_fields:
            user = await self.user_repo.update(user)

            # Emit update event
            self._publish_event(
                UserUpdated(
                    user_id=user.id,
                    org_id=None,
                    changed_fields=changed_fields,
                    old_values=old_values,
                    new_values=new_values,
                )
            )

        return user

    async def admin_update_user(
        self,
        user_id: str,
        user_data: AdminUserUpdate,
        admin_id: str,
    ) -> User:
        """
        Admin-level user update with additional fields.

        Args:
            user_id: User's ID
            user_data: Admin update data
            admin_id: ID of admin performing the update

        Returns:
            Updated user

        Raises:
            NotFoundError: If user not found
            AuthorizationError: If admin is trying to modify themselves incorrectly
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        # Track changes
        changed_fields = []
        old_values = {}
        new_values = {}

        # First apply regular updates
        updated_user = await self.update_user(user_id, user_data, admin_id)

        # Handle superuser status separately
        if user_data.is_superuser is not None and user_data.is_superuser != user.is_superuser:
            # Prevent admin from removing their own superuser status
            if user_id == admin_id and not user_data.is_superuser:
                raise AuthorizationError(
                    message="Cannot remove your own superuser status",
                    required_permission="superuser",
                )

            old_is_superuser = user.is_superuser
            user.is_superuser = user_data.is_superuser
            user = await self.user_repo.update(user)

            self._publish_event(
                UserRoleChanged(
                    user_id=user.id,
                    org_id=None,
                    old_is_superuser=old_is_superuser,
                    new_is_superuser=user.is_superuser,
                )
            )

        return user

    async def delete_user(
        self,
        user_id: str,
        deleted_by_id: Optional[str] = None,
        reason: Optional[str] = None,
    ) -> User:
        """
        Soft delete a user.

        Args:
            user_id: User's ID
            deleted_by_id: ID of user performing the deletion
            reason: Reason for deletion

        Returns:
            Deleted user

        Raises:
            NotFoundError: If user not found
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        user = await self.user_repo.soft_delete(user, deleted_by_id)

        # Emit event
        self._publish_event(
            UserDeleted(
                user_id=user.id,
                org_id=None,
                email=user.email,
                deletion_reason=reason,
            )
        )

        return user

    async def get_profile(self, user_id: str) -> UserProfile:
        """
        Get user profile.

        Args:
            user_id: User's ID

        Returns:
            User profile

        Raises:
            NotFoundError: If user or profile not found
        """
        # First verify user exists
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        profile = await self.profile_repo.get_by_user_id(user_id)
        if not profile:
            raise NotFoundError("UserProfile", user_id)

        return profile

    async def update_profile(
        self,
        user_id: str,
        profile_data: UserProfileUpdate,
    ) -> UserProfile:
        """
        Update user profile.

        Args:
            user_id: User's ID
            profile_data: Profile update data

        Returns:
            Updated profile

        Raises:
            NotFoundError: If user or profile not found
            ValidationError: If data is invalid
        """
        # Verify user exists
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        profile = await self.profile_repo.get_by_user_id(user_id)
        if not profile:
            # Auto-create profile if it doesn't exist yet
            update_data_init = profile_data.model_dump(exclude_unset=True)
            profile = UserProfile(user_id=user_id, **update_data_init)
            profile = await self.profile_repo.create(profile)
            return profile

        # Track changes
        changed_fields = []
        old_values = {}
        new_values = {}

        # Update fields
        update_data = profile_data.model_dump(exclude_unset=True)
        for field, value in update_data.items():
            current_value = getattr(profile, field, None)
            if current_value != value:
                old_values[field] = current_value
                setattr(profile, field, value)
                new_values[field] = value
                changed_fields.append(field)

        if changed_fields:
            profile = await self.profile_repo.update(profile)

            # Emit event
            self._publish_event(
                ProfileUpdated(
                    user_id=user_id,
                    org_id=None,
                    changed_fields=changed_fields,
                    old_values=old_values,
                    new_values=new_values,
                )
            )

        return profile

    async def get_preferences(self, user_id: str) -> UserPreferences:
        """
        Get user preferences.

        Args:
            user_id: User's ID

        Returns:
            User preferences

        Raises:
            NotFoundError: If user or preferences not found
        """
        # First verify user exists
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        preferences = await self.preferences_repo.get_by_user_id(user_id)
        if not preferences:
            raise NotFoundError("UserPreferences", user_id)

        return preferences

    async def update_preferences(
        self,
        user_id: str,
        preferences_data: UserPreferencesUpdate,
    ) -> UserPreferences:
        """
        Update user preferences.

        Args:
            user_id: User's ID
            preferences_data: Preferences update data

        Returns:
            Updated preferences

        Raises:
            NotFoundError: If user or preferences not found
            ValidationError: If theme is invalid
        """
        # Verify user exists
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        preferences = await self.preferences_repo.get_by_user_id(user_id)
        if not preferences:
            raise NotFoundError("UserPreferences", user_id)

        # Track changes
        changed_fields = []
        old_values = {}
        new_values = {}

        # Validate and update fields
        update_data = preferences_data.model_dump(exclude_unset=True)

        # Validate theme if provided
        if "theme" in update_data:
            theme_value = update_data["theme"]
            if isinstance(theme_value, ThemePreference):
                theme_value = theme_value.value
            if theme_value not in UserPreferences.VALID_THEMES:
                raise ValidationError(
                    message=f"Invalid theme '{theme_value}'",
                    field="theme",
                    errors=[f"Must be one of: {', '.join(UserPreferences.VALID_THEMES)}"],
                )
            update_data["theme"] = theme_value

        for field, value in update_data.items():
            current_value = getattr(preferences, field, None)
            # Handle enum conversion
            if isinstance(value, ThemePreference):
                value = value.value
            if current_value != value:
                old_values[field] = current_value
                setattr(preferences, field, value)
                new_values[field] = value
                changed_fields.append(field)

        if changed_fields:
            preferences = await self.preferences_repo.update(preferences)

            # Emit event
            self._publish_event(
                PreferencesUpdated(
                    user_id=user_id,
                    org_id=None,
                    changed_fields=changed_fields,
                    old_values=old_values,
                    new_values=new_values,
                )
            )

        return preferences

    async def list_users(
        self,
        pagination: PaginationParams,
        org_id: Optional[str] = None,
        search: Optional[str] = None,
    ) -> Tuple[List[User], int]:
        """
        List users with pagination.

        Args:
            pagination: Pagination parameters
            org_id: Filter by organization
            search: Search term

        Returns:
            Tuple of (users list, total count)
        """
        return await self.user_repo.list_users(
            pagination=pagination,
            org_id=org_id,
            search=search,
        )

    async def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
    ) -> User:
        """
        Change user's password.

        Args:
            user_id: User's ID
            current_password: Current password for verification
            new_password: New password to set

        Returns:
            Updated user

        Raises:
            NotFoundError: If user not found
            ValidationError: If current password is incorrect
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError("User", user_id)

        # Verify current password
        if not user.hashed_password or not verify_password(
            current_password, user.hashed_password
        ):
            raise ValidationError(
                message="Current password is incorrect",
                field="current_password",
            )

        # Update password
        user.hashed_password = hash_password(new_password)
        user = await self.user_repo.update(user)

        # Emit event
        self._publish_event(
            UserPasswordChanged(user_id=user.id, org_id=None)
        )

        return user
