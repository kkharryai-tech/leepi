"""
Authentication service implementation.

Handles all authentication business logic including:
- User registration
- Login/logout
- Token management
- Magic link authentication
- Password management
- OAuth connections
"""

from typing import Optional, Dict, Any, Protocol

from app.platform.config import get_settings
from app.platform.cache import get_cache
from app.platform.events import EventBus
from app.platform.exceptions import (
    AuthenticationError,
    ValidationError,
    ConflictError,
    NotFoundError,
)
from app.platform.logging import get_logger

from app.identity.auth.models import (
    User,
    RefreshToken,
    MagicLink,
    OAuthConnection,
    PasswordResetToken,
)
from app.identity.auth.repository import (
    IUserRepository,
    IRefreshTokenRepository,
    IMagicLinkRepository,
    IPasswordResetTokenRepository,
    IOAuthConnectionRepository,
)
from app.identity.auth.utils import (
    hash_password,
    verify_password,
    hash_token,
    generate_secure_token,
    create_access_token,
    create_refresh_token,
    decode_access_token,
    decode_refresh_token,
    generate_magic_link_token,
    generate_password_reset_token,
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
    LoginFailed,
    AllSessionsRevoked,
    OAuthConnected,
)
from app.identity.auth.oauth import OAuthUserInfo

logger = get_logger(__name__)


class IAuthService(Protocol):
    """Protocol for authentication service."""

    async def register(
        self,
        email: str,
        password: str,
        full_name: Optional[str] = None,
    ) -> User:
        """Register a new user."""
        ...

    async def login(
        self,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Authenticate user and return tokens."""
        ...

    async def logout(self, refresh_token: str) -> None:
        """Logout user by revoking refresh token."""
        ...

    async def refresh_token(self, refresh_token: str) -> Dict[str, Any]:
        """Refresh access token using refresh token."""
        ...

    async def request_magic_link(self, email: str) -> Optional[str]:
        """Request magic link for passwordless login."""
        ...

    async def verify_magic_link(self, token: str) -> Dict[str, Any]:
        """Verify magic link and return tokens."""
        ...

    async def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
    ) -> None:
        """Change user password."""
        ...

    async def request_password_reset(self, email: str) -> Optional[str]:
        """Request password reset."""
        ...

    async def verify_password_reset(
        self,
        token: str,
        new_password: str,
    ) -> None:
        """Verify reset token and set new password."""
        ...

    async def get_current_user(self, user_id: str) -> User:
        """Get current user by ID."""
        ...


class AuthService:
    """
    Authentication service implementation.

    Handles all authentication operations with proper event emission
    and security best practices.
    """

    def __init__(
        self,
        user_repo: IUserRepository,
        refresh_token_repo: IRefreshTokenRepository,
        magic_link_repo: IMagicLinkRepository,
        password_reset_repo: IPasswordResetTokenRepository,
        oauth_repo: IOAuthConnectionRepository,
        event_bus: EventBus,
    ):
        self.user_repo = user_repo
        self.refresh_token_repo = refresh_token_repo
        self.magic_link_repo = magic_link_repo
        self.password_reset_repo = password_reset_repo
        self.oauth_repo = oauth_repo
        self.event_bus = event_bus
        self.settings = get_settings()

    async def register(
        self,
        email: str,
        password: str,
        full_name: Optional[str] = None,
    ) -> User:
        """
        Register a new user.

        Args:
            email: User's email address
            password: User's password (will be hashed)
            full_name: Optional full name

        Returns:
            Created User object

        Raises:
            ConflictError: If email already registered
            ValidationError: If password doesn't meet requirements
        """
        # Normalize email to lowercase
        email = email.lower().strip()

        logger.info("Registering new user", email=email)

        # Check for existing user
        existing_user = await self.user_repo.get_by_email(email)
        if existing_user:
            logger.warning("Registration failed: email already exists", email=email)
            raise ConflictError(
                message="An account is already registered with this email",
                resource="User",
                conflict_field="email",
            )

        # Create user
        user = User(
            email=email,
            hashed_password=hash_password(password),
            full_name=full_name,
            auth_provider="email",
            is_active=True,
            is_verified=False,
        )

        created_user = await self.user_repo.create(user)

        # Create a personal organization for the user
        try:
            from app.identity.tenants.models import Organization, Membership, MembershipRole
            from uuid import uuid4
            import re
            
            # Generate a URL-safe slug from email
            slug_base = email.split('@')[0]
            slug = re.sub(r'[^a-z0-9-]', '-', slug_base.lower())[:40]
            slug = f"{slug}-{str(uuid4())[:8]}"  # Add uniqueness
            
            personal_org = Organization(
                id=str(uuid4()),
                name=f"{full_name or email.split('@')[0]}'s Workspace",
                slug=slug,
                is_personal=True,
                owner_id=created_user.id,
                settings={},
            )
            
            # Create the org via direct session access
            # Create the org via direct session access
            # Use the async session from the repository, not object_session (which returns sync session)
            session = self.user_repo.session
            if session:
                session.add(personal_org)
                await session.flush()
                
                # Create owner membership
                membership = Membership(
                    id=str(uuid4()),
                    user_id=created_user.id,
                    org_id=personal_org.id,
                    role=MembershipRole.OWNER.value,
                )
                session.add(membership)
                await session.flush()
                
                # Set user's current org
                created_user.current_org_id = personal_org.id
                await session.flush()
                
                logger.info(
                    "Created personal organization for user",
                    user_id=created_user.id,
                    org_id=personal_org.id,
                )
        except Exception as org_error:
            logger.warning(
                "Failed to create personal organization",
                user_id=created_user.id,
                error=str(org_error),
            )
            # Continue without org - user can create one later

        # Emit registration event
        self.event_bus.publish(
            UserRegistered(
                user_id=created_user.id,
                email=created_user.email,
                auth_provider="email",
            )
        )

        logger.info("User registered successfully", user_id=created_user.id)

        return created_user

    async def login(
        self,
        email: str,
        password: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Authenticate user with email and password.

        Args:
            email: User's email address
            password: User's password
            ip_address: Client IP address for logging
            user_agent: Client user agent for logging

        Returns:
            Dictionary with access_token, refresh_token, token_type, expires_in

        Raises:
            AuthenticationError: If credentials are invalid or user is inactive
        """
        email = email.lower().strip()

        logger.info("Login attempt", email=email, ip_address=ip_address)

        # Per-account brute force protection (5 failures → 15 min lockout)
        cache = get_cache()
        lockout_key = f"login_lockout:{email}"
        fail_count_key = f"login_failures:{email}"
        lockout = await cache.get(lockout_key)
        if lockout:
            logger.warning(f"login_blocked_lockout email={email}")
            raise AuthenticationError(
                message="Too many failed attempts. Please try again in 15 minutes.",
                reason="account_locked",
            )

        # Get user by email
        user = await self.user_repo.get_by_email(email)
        if not user:
            logger.warning("Login failed: user not found", email=email)
            self.event_bus.publish(
                LoginFailed(
                    email=email,
                    reason="user_not_found",
                    ip_address=ip_address,
                )
            )
            raise AuthenticationError(
                message="Invalid email or password",
                reason="invalid_credentials",
            )

        # Check if user is active
        if not user.is_active:
            logger.warning("Login failed: user inactive", user_id=user.id)
            self.event_bus.publish(
                LoginFailed(
                    user_id=user.id,
                    email=email,
                    reason="inactive_user",
                    ip_address=ip_address,
                )
            )
            raise AuthenticationError(
                message="Account is inactive or deactivated",
                reason="account_inactive",
            )

        # Verify password
        if not verify_password(password, user.hashed_password):
            logger.warning("Login failed: invalid password", user_id=user.id)
            # Track per-account failed attempts
            try:
                fail_count_raw = await cache.get(fail_count_key)
                fail_count = int(fail_count_raw) + 1 if fail_count_raw else 1
                await cache.set(fail_count_key, str(fail_count), ttl=900)  # 15 min window
                if fail_count >= 5:
                    await cache.set(lockout_key, "1", ttl=900)  # Lock for 15 min
                    logger.warning(f"account_locked_brute_force email={email} attempts={fail_count}")
            except Exception as e:
                logger.warning(f"brute_force_tracking_failed error={e}")
            self.event_bus.publish(
                LoginFailed(
                    user_id=user.id,
                    email=email,
                    reason="invalid_password",
                    ip_address=ip_address,
                )
            )
            raise AuthenticationError(
                message="Invalid email or password",
                reason="invalid_credentials",
            )

        # Clear brute force counters on successful login
        try:
            await cache.delete(fail_count_key)
            await cache.delete(lockout_key)
        except Exception:
            pass

        # Create tokens
        tokens = await self._create_user_tokens(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        # Update last login
        await self.user_repo.update_last_login(user.id, ip_address)

        # Emit login event
        self.event_bus.publish(
            UserLoggedIn(
                user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                auth_method="password",
            )
        )

        logger.info("User logged in successfully", user_id=user.id)

        return tokens

    async def logout(self, refresh_token: str) -> None:
        """
        Logout user by revoking their refresh token.

        Args:
            refresh_token: The refresh token to revoke

        Raises:
            AuthenticationError: If token is invalid
        """
        token_hash = hash_token(refresh_token)

        token = await self.refresh_token_repo.get_by_token_hash(token_hash)
        if not token:
            logger.warning("Logout failed: token not found")
            # Don't raise error - logout should be idempotent
            return

        await self.refresh_token_repo.revoke(token.id)

        # Emit logout event
        self.event_bus.publish(
            UserLoggedOut(user_id=token.user_id)
        )

        logger.info("User logged out", user_id=token.user_id)

    async def refresh_token(self, refresh_token: str) -> Dict[str, Any]:
        """
        Refresh access token using a valid refresh token.

        Args:
            refresh_token: The refresh token

        Returns:
            Dictionary with new access_token, token_type, expires_in

        Raises:
            AuthenticationError: If refresh token is invalid, expired, or revoked
        """
        token_hash = hash_token(refresh_token)

        # Get stored token
        stored_token = await self.refresh_token_repo.get_by_token_hash(token_hash)
        if not stored_token:
            logger.warning("Token refresh failed: token not found")
            raise AuthenticationError(
                message="Invalid refresh token",
                reason="invalid_token",
            )

        # Check if revoked
        if stored_token.is_revoked:
            logger.warning("Token refresh failed: token revoked", token_id=stored_token.id)
            raise AuthenticationError(
                message="Refresh token has been revoked",
                reason="token_revoked",
            )

        # Check if expired
        if stored_token.is_expired:
            logger.warning("Token refresh failed: token expired", token_id=stored_token.id)
            raise AuthenticationError(
                message="Refresh token has expired",
                reason="token_expired",
            )

        # Get user
        user = await self.user_repo.get_by_id(stored_token.user_id)
        if not user or not user.is_active:
            logger.warning("Token refresh failed: user not found or inactive")
            raise AuthenticationError(
                message="User not found or inactive",
                reason="user_inactive",
            )

        # Create new access token
        access_token, jti, expires = create_access_token(
            user_id=user.id,
            email=user.email,
            org_id=user.current_org_id,
        )

        # Emit refresh event
        self.event_bus.publish(
            TokenRefreshed(
                user_id=user.id,
                old_token_id=stored_token.id,
                new_token_id=jti,
            )
        )

        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": self.settings.access_token_expire_minutes * 60,
        }

    async def request_magic_link(self, email: str) -> Optional[str]:
        """
        Request a magic link for passwordless login.

        Args:
            email: Email address to send magic link to

        Returns:
            The plain token (for sending via email) or None if user not found
        """
        email = email.lower().strip()

        logger.info("Magic link requested", email=email)

        # Check if user exists
        user = await self.user_repo.get_by_email(email)
        if not user:
            logger.info("Magic link request for non-existent user", email=email)
            # Return None but don't raise - prevents email enumeration
            return None

        # Generate magic link token
        plain_token, hashed_token, expires = generate_magic_link_token()

        # Store magic link
        magic_link = MagicLink(
            email=email,
            token_hash=hashed_token,
            expires_at=expires,
            user_id=user.id,
        )
        await self.magic_link_repo.create(magic_link)

        # Emit event
        self.event_bus.publish(
            MagicLinkSent(
                user_id=user.id,
                email=email,
                expires_at=expires,
            )
        )

        logger.info("Magic link created", user_id=user.id)

        return plain_token

    async def verify_magic_link(self, token: str) -> Dict[str, Any]:
        """
        Verify a magic link and log the user in.

        Args:
            token: The magic link token

        Returns:
            Dictionary with access_token, refresh_token, token_type, expires_in

        Raises:
            AuthenticationError: If token is invalid, expired, or already used
        """
        token_hash = hash_token(token)

        # Get magic link
        magic_link = await self.magic_link_repo.get_by_token_hash(token_hash)
        if not magic_link:
            logger.warning("Magic link verification failed: token not found")
            raise AuthenticationError(
                message="Invalid magic link",
                reason="invalid_token",
            )

        # Check if already used
        if magic_link.is_used:
            logger.warning("Magic link verification failed: already used")
            raise AuthenticationError(
                message="Magic link has already been used",
                reason="token_used",
            )

        # Check if expired
        if magic_link.is_expired:
            logger.warning("Magic link verification failed: expired")
            raise AuthenticationError(
                message="Magic link has expired",
                reason="token_expired",
            )

        # Get user
        user = await self.user_repo.get_by_email(magic_link.email)
        if not user:
            logger.warning("Magic link verification failed: user not found")
            raise AuthenticationError(
                message="User not found",
                reason="user_not_found",
            )

        # Mark magic link as used
        await self.magic_link_repo.mark_as_used(magic_link.id)

        # Create tokens
        tokens = await self._create_user_tokens(user=user)

        # Emit event
        self.event_bus.publish(
            MagicLinkVerified(user_id=user.id, email=user.email)
        )
        self.event_bus.publish(
            UserLoggedIn(
                user_id=user.id,
                auth_method="magic_link",
            )
        )

        logger.info("Magic link verified successfully", user_id=user.id)

        return tokens

    async def change_password(
        self,
        user_id: str,
        current_password: str,
        new_password: str,
    ) -> None:
        """
        Change user's password.

        Args:
            user_id: User's ID
            current_password: Current password for verification
            new_password: New password

        Raises:
            AuthenticationError: If current password is incorrect
            NotFoundError: If user not found
        """
        logger.info("Password change requested", user_id=user_id)

        # Get user
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError(resource="User", id=user_id)

        # Verify current password
        if not verify_password(current_password, user.hashed_password):
            logger.warning("Password change failed: incorrect current password", user_id=user_id)
            raise AuthenticationError(
                message="Current password is incorrect",
                reason="invalid_password",
            )

        # Update password
        user.hashed_password = hash_password(new_password)
        await self.user_repo.update(user)

        # Revoke all refresh tokens (force re-login on all devices)
        revoked_count = await self.refresh_token_repo.revoke_all_for_user(user_id)

        # Emit events
        self.event_bus.publish(
            PasswordChanged(user_id=user_id, triggered_by="user")
        )
        if revoked_count > 0:
            self.event_bus.publish(
                AllSessionsRevoked(user_id=user_id, reason="password_change")
            )

        logger.info(
            "Password changed successfully",
            user_id=user_id,
            sessions_revoked=revoked_count,
        )

    async def request_password_reset(self, email: str) -> Optional[str]:
        """
        Request a password reset.

        Args:
            email: User's email address

        Returns:
            The plain token (for sending via email) or None if user not found
        """
        email = email.lower().strip()

        logger.info("Password reset requested", email=email)

        # Check if user exists
        user = await self.user_repo.get_by_email(email)
        if not user:
            logger.info("Password reset request for non-existent user", email=email)
            # Return None but don't raise - prevents email enumeration
            return None

        # Invalidate any existing reset tokens
        await self.password_reset_repo.invalidate_all_for_user(user.id)

        # Generate reset token
        plain_token, hashed_token, expires = generate_password_reset_token()

        # Store reset token
        reset_token = PasswordResetToken(
            user_id=user.id,
            token_hash=hashed_token,
            expires_at=expires,
        )
        await self.password_reset_repo.create(reset_token)

        # Emit event
        self.event_bus.publish(
            PasswordResetRequested(
                user_id=user.id,
                email=email,
                expires_at=expires,
            )
        )

        logger.info("Password reset token created", user_id=user.id)

        return plain_token

    async def verify_password_reset(
        self,
        token: str,
        new_password: str,
    ) -> None:
        """
        Verify a password reset token and set new password.

        Args:
            token: The reset token
            new_password: New password to set

        Raises:
            AuthenticationError: If token is invalid, expired, or already used
        """
        token_hash = hash_token(token)

        # Get reset token
        reset_token = await self.password_reset_repo.get_by_token_hash(token_hash)
        if not reset_token:
            logger.warning("Password reset verification failed: token not found")
            raise AuthenticationError(
                message="Invalid reset token",
                reason="invalid_token",
            )

        # Check if already used
        if reset_token.is_used:
            logger.warning("Password reset verification failed: already used")
            raise AuthenticationError(
                message="Reset token has already been used",
                reason="token_used",
            )

        # Check if expired
        if reset_token.is_expired:
            logger.warning("Password reset verification failed: expired")
            raise AuthenticationError(
                message="Reset token has expired",
                reason="token_expired",
            )

        # Get user
        user = await self.user_repo.get_by_id(reset_token.user_id)
        if not user:
            raise NotFoundError(resource="User", id=reset_token.user_id)

        # Update password
        user.hashed_password = hash_password(new_password)
        await self.user_repo.update(user)

        # Mark token as used
        await self.password_reset_repo.mark_as_used(reset_token.id)

        # Revoke all refresh tokens
        await self.refresh_token_repo.revoke_all_for_user(user.id)

        # Emit event
        self.event_bus.publish(
            PasswordResetCompleted(user_id=user.id)
        )
        self.event_bus.publish(
            AllSessionsRevoked(user_id=user.id, reason="password_reset")
        )

        logger.info("Password reset completed", user_id=user.id)

    async def get_current_user(self, user_id: str) -> User:
        """
        Get current user by ID.

        Args:
            user_id: User's ID

        Returns:
            User object

        Raises:
            NotFoundError: If user not found
            AuthenticationError: If user is inactive
        """
        user = await self.user_repo.get_by_id(user_id)
        if not user:
            raise NotFoundError(resource="User", id=user_id)

        if not user.is_active:
            raise AuthenticationError(
                message="User account is inactive",
                reason="account_inactive",
            )

        return user

    async def get_active_sessions(self, user_id: str) -> list:
        """
        Get all active sessions for a user.

        Args:
            user_id: User's ID

        Returns:
            List of active RefreshToken objects
        """
        return await self.refresh_token_repo.get_active_sessions(user_id)

    async def revoke_all_sessions(self, user_id: str, reason: str = "manual") -> int:
        """
        Revoke all sessions for a user.

        Args:
            user_id: User's ID
            reason: Reason for revocation

        Returns:
            Number of sessions revoked
        """
        revoked_count = await self.refresh_token_repo.revoke_all_for_user(user_id)

        if revoked_count > 0:
            self.event_bus.publish(
                AllSessionsRevoked(user_id=user_id, reason=reason)
            )

        logger.info(
            "All sessions revoked",
            user_id=user_id,
            reason=reason,
            count=revoked_count,
        )

        return revoked_count

    # =========================================================================
    # Private Helper Methods
    # =========================================================================

    async def _create_user_tokens(
        self,
        user: User,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Create access and refresh tokens for a user.

        Args:
            user: User object
            ip_address: Client IP address
            user_agent: Client user agent

        Returns:
            Dictionary with tokens
        """
        # Create access token
        access_token, access_jti, access_expires = create_access_token(
            user_id=user.id,
            email=user.email,
            org_id=user.current_org_id,
        )

        # Create refresh token
        refresh_token_str, refresh_jti, refresh_expires = create_refresh_token(
            user_id=user.id
        )

        # Store refresh token (hashed)
        refresh_token = RefreshToken(
            user_id=user.id,
            token_hash=hash_token(refresh_token_str),
            expires_at=refresh_expires,
            ip_address=ip_address,
            user_agent=user_agent,
        )
        await self.refresh_token_repo.create(refresh_token)

        return {
            "access_token": access_token,
            "refresh_token": refresh_token_str,
            "token_type": "bearer",
            "expires_in": self.settings.access_token_expire_minutes * 60,
        }

    # =========================================================================
    # OAuth Authentication
    # =========================================================================

    async def oauth_authenticate(
        self,
        oauth_user_info: "OAuthUserInfo",
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Authenticate or create a user via OAuth.

        This method handles both:
        1. Existing users logging in via OAuth
        2. New users signing up via OAuth

        Args:
            oauth_user_info: User info from OAuth provider
            ip_address: Client IP address
            user_agent: Client user agent

        Returns:
            Dictionary with access_token, refresh_token, token_type, expires_in
        """
        logger.info(
            "OAuth authentication",
            provider=oauth_user_info.provider,
            email=oauth_user_info.email,
        )

        # Check if OAuth connection already exists
        existing_connection = await self.oauth_repo.get_by_provider_user_id(
            provider=oauth_user_info.provider,
            provider_user_id=oauth_user_info.provider_user_id,
        )

        if existing_connection:
            # Existing OAuth connection - get the user
            user = await self.user_repo.get_by_id(existing_connection.user_id)
            if not user:
                logger.error(
                    "OAuth connection exists but user not found",
                    connection_id=existing_connection.id,
                )
                raise AuthenticationError(
                    message="User account not found",
                    reason="user_not_found",
                )

            if not user.is_active:
                raise AuthenticationError(
                    message="Account is inactive or deactivated",
                    reason="account_inactive",
                )

            # Update OAuth tokens
            existing_connection.access_token = oauth_user_info.access_token
            if oauth_user_info.refresh_token:
                existing_connection.refresh_token = oauth_user_info.refresh_token
            await self.oauth_repo.update(existing_connection)

            logger.info("OAuth login for existing user", user_id=user.id)

        else:
            # Check if user with this email already exists
            user = await self.user_repo.get_by_email(oauth_user_info.email)

            if user:
                # User exists but hasn't connected this OAuth provider
                # Link the OAuth account to existing user
                if not user.is_active:
                    raise AuthenticationError(
                        message="Account is inactive or deactivated",
                        reason="account_inactive",
                    )

                logger.info(
                    "Linking OAuth to existing user",
                    user_id=user.id,
                    provider=oauth_user_info.provider,
                )
            else:
                # Create new user from OAuth
                user = User(
                    email=oauth_user_info.email.lower(),
                    full_name=oauth_user_info.name,
                    auth_provider=oauth_user_info.provider,
                    is_active=True,
                    is_verified=True,  # OAuth emails are pre-verified
                )
                user = await self.user_repo.create(user)

                # Set avatar on profile (avatar_url lives on UserProfile, not User)
                if oauth_user_info.avatar_url:
                    from app.identity.users.models import UserProfile

                    profile = UserProfile(
                        user_id=str(user.id),
                        avatar_url=oauth_user_info.avatar_url,
                        display_name=oauth_user_info.name,
                    )
                    db = self.user_repo.db
                    db.add(profile)
                    await db.commit()
                    await db.refresh(user)

                # Emit registration event
                self.event_bus.publish(
                    UserRegistered(
                        user_id=user.id,
                        email=user.email,
                        auth_provider=oauth_user_info.provider,
                    )
                )

                logger.info(
                    "New user created via OAuth",
                    user_id=user.id,
                    provider=oauth_user_info.provider,
                )

            # Create OAuth connection
            import json
            oauth_connection = OAuthConnection(
                user_id=user.id,
                provider=oauth_user_info.provider,
                provider_user_id=oauth_user_info.provider_user_id,
                provider_email=oauth_user_info.email,
                access_token=oauth_user_info.access_token,
                refresh_token=oauth_user_info.refresh_token,
                provider_data_json=json.dumps(oauth_user_info.raw_data or {}),
            )
            await self.oauth_repo.create(oauth_connection)

            # Emit OAuth connected event
            self.event_bus.publish(
                OAuthConnected(
                    user_id=user.id,
                    provider=oauth_user_info.provider,
                    provider_user_id=oauth_user_info.provider_user_id,
                )
            )

        # Create tokens
        tokens = await self._create_user_tokens(
            user=user,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        # Update last login
        await self.user_repo.update_last_login(user.id, ip_address)

        # Emit login event
        self.event_bus.publish(
            UserLoggedIn(
                user_id=user.id,
                ip_address=ip_address,
                user_agent=user_agent,
                auth_method="oauth",
            )
        )

        return tokens
