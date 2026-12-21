"""
Repository layer for authentication module.

Provides data access methods for auth-related models.
All database operations are isolated here for testability.
"""

from datetime import datetime
from typing import Optional, List, Protocol
from sqlalchemy import select, update, and_, or_
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.ext.asyncio import AsyncSession

from app.identity.auth.models import (
    User,
    RefreshToken,
    MagicLink,
    OAuthConnection,
    PasswordResetToken,
)


# ============================================================================
# Repository Protocols (Interfaces)
# ============================================================================


class IUserRepository(Protocol):
    """Protocol for user repository operations."""

    async def create(self, user: User) -> User: ...
    async def get_by_id(self, user_id: str) -> Optional[User]: ...
    async def get_by_email(self, email: str) -> Optional[User]: ...
    async def get_by_username(self, username: str) -> Optional[User]: ...
    async def update(self, user: User) -> User: ...
    async def update_last_login(
        self, user_id: str, ip_address: Optional[str] = None
    ) -> None: ...


class IRefreshTokenRepository(Protocol):
    """Protocol for refresh token repository operations."""

    async def create(self, token: RefreshToken) -> RefreshToken: ...
    async def get_by_token_hash(self, token_hash: str) -> Optional[RefreshToken]: ...
    async def get_by_id(self, token_id: str) -> Optional[RefreshToken]: ...
    async def revoke(self, token_id: str) -> None: ...
    async def revoke_all_for_user(self, user_id: str) -> int: ...
    async def get_active_sessions(self, user_id: str) -> List[RefreshToken]: ...
    async def cleanup_expired(self) -> int: ...


class IMagicLinkRepository(Protocol):
    """Protocol for magic link repository operations."""

    async def create(self, magic_link: MagicLink) -> MagicLink: ...
    async def get_by_token_hash(self, token_hash: str) -> Optional[MagicLink]: ...
    async def mark_as_used(self, magic_link_id: str) -> None: ...
    async def cleanup_expired(self) -> int: ...


class IPasswordResetTokenRepository(Protocol):
    """Protocol for password reset token repository operations."""

    async def create(self, token: PasswordResetToken) -> PasswordResetToken: ...
    async def get_by_token_hash(self, token_hash: str) -> Optional[PasswordResetToken]: ...
    async def mark_as_used(self, token_id: str) -> None: ...
    async def invalidate_all_for_user(self, user_id: str) -> int: ...
    async def cleanup_expired(self) -> int: ...


class IOAuthConnectionRepository(Protocol):
    """Protocol for OAuth connection repository operations."""

    async def create(self, connection: OAuthConnection) -> OAuthConnection: ...
    async def get_by_provider_user_id(
        self, provider: str, provider_user_id: str
    ) -> Optional[OAuthConnection]: ...
    async def get_by_user_and_provider(
        self, user_id: str, provider: str
    ) -> Optional[OAuthConnection]: ...
    async def get_all_for_user(self, user_id: str) -> List[OAuthConnection]: ...
    async def update(self, connection: OAuthConnection) -> OAuthConnection: ...
    async def delete(self, connection_id: str) -> None: ...


# ============================================================================
# Repository Implementations
# ============================================================================


class UserRepository:
    """SQLAlchemy implementation of user repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, user: User) -> User:
        """Create a new user."""
        self.session.add(user)
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def get_by_id(self, user_id: str) -> Optional[User]:
        """Get user by ID."""
        result = await self.session.execute(
            select(User)
            .options(selectinload(User.profile))
            .where(
                and_(
                    User.id == user_id,
                    User.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_by_email(self, email: str) -> Optional[User]:
        """Get user by email (case-insensitive)."""
        result = await self.session.execute(
            select(User)
            .options(selectinload(User.profile))
            .where(
                and_(
                    User.email == email.lower(),
                    User.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_by_username(self, username: str) -> Optional[User]:
        """Get user by username."""
        result = await self.session.execute(
            select(User)
            .options(selectinload(User.profile))
            .where(
                and_(
                    User.username == username,
                    User.is_deleted == False,
                )
            )
        )
        return result.scalar_one_or_none()

    async def update(self, user: User) -> User:
        """Update user."""
        await self.session.flush()
        await self.session.refresh(user)
        return user

    async def update_last_login(
        self, user_id: str, ip_address: Optional[str] = None
    ) -> None:
        """Update user's last login timestamp and IP."""
        await self.session.execute(
            update(User)
            .where(User.id == user_id)
            .values(
                last_login_at=datetime.utcnow(),
                last_login_ip=ip_address,
            )
        )


class RefreshTokenRepository:
    """SQLAlchemy implementation of refresh token repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, token: RefreshToken) -> RefreshToken:
        """Create a new refresh token."""
        self.session.add(token)
        await self.session.flush()
        await self.session.refresh(token)
        return token

    async def get_by_token_hash(self, token_hash: str) -> Optional[RefreshToken]:
        """Get refresh token by its hash."""
        result = await self.session.execute(
            select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        )
        return result.scalar_one_or_none()

    async def get_by_id(self, token_id: str) -> Optional[RefreshToken]:
        """Get refresh token by ID."""
        result = await self.session.execute(
            select(RefreshToken).where(RefreshToken.id == token_id)
        )
        return result.scalar_one_or_none()

    async def revoke(self, token_id: str) -> None:
        """Revoke a refresh token."""
        await self.session.execute(
            update(RefreshToken)
            .where(RefreshToken.id == token_id)
            .values(revoked_at=datetime.utcnow())
        )

    async def revoke_all_for_user(self, user_id: str) -> int:
        """Revoke all refresh tokens for a user. Returns count of revoked tokens."""
        result = await self.session.execute(
            update(RefreshToken)
            .where(
                and_(
                    RefreshToken.user_id == user_id,
                    RefreshToken.revoked_at.is_(None),
                )
            )
            .values(revoked_at=datetime.utcnow())
        )
        return result.rowcount  # type: ignore[attr-defined]

    async def get_active_sessions(self, user_id: str) -> List[RefreshToken]:
        """Get all active (non-revoked, non-expired) sessions for a user."""
        now = datetime.utcnow()
        result = await self.session.execute(
            select(RefreshToken)
            .where(
                and_(
                    RefreshToken.user_id == user_id,
                    RefreshToken.revoked_at.is_(None),
                    RefreshToken.expires_at > now,
                )
            )
            .order_by(RefreshToken.created_at.desc())
        )
        return list(result.scalars().all())

    async def cleanup_expired(self) -> int:
        """Delete expired refresh tokens. Returns count of deleted tokens."""
        now = datetime.utcnow()
        # For cleanup, we hard delete since these are just tokens, not user data
        result = await self.session.execute(
            RefreshToken.__table__.delete().where(RefreshToken.expires_at < now)
        )
        return result.rowcount  # type: ignore[attr-defined]


class MagicLinkRepository:
    """SQLAlchemy implementation of magic link repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, magic_link: MagicLink) -> MagicLink:
        """Create a new magic link."""
        self.session.add(magic_link)
        await self.session.flush()
        await self.session.refresh(magic_link)
        return magic_link

    async def get_by_token_hash(self, token_hash: str) -> Optional[MagicLink]:
        """Get magic link by its token hash."""
        result = await self.session.execute(
            select(MagicLink).where(MagicLink.token_hash == token_hash)
        )
        return result.scalar_one_or_none()

    async def mark_as_used(self, magic_link_id: str) -> None:
        """Mark a magic link as used."""
        await self.session.execute(
            update(MagicLink)
            .where(MagicLink.id == magic_link_id)
            .values(used_at=datetime.utcnow())
        )

    async def cleanup_expired(self) -> int:
        """Delete expired magic links. Returns count of deleted links."""
        now = datetime.utcnow()
        result = await self.session.execute(
            MagicLink.__table__.delete().where(MagicLink.expires_at < now)
        )
        return result.rowcount  # type: ignore[attr-defined]


class PasswordResetTokenRepository:
    """SQLAlchemy implementation of password reset token repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, token: PasswordResetToken) -> PasswordResetToken:
        """Create a new password reset token."""
        self.session.add(token)
        await self.session.flush()
        await self.session.refresh(token)
        return token

    async def get_by_token_hash(
        self, token_hash: str
    ) -> Optional[PasswordResetToken]:
        """Get password reset token by its hash."""
        result = await self.session.execute(
            select(PasswordResetToken).where(
                PasswordResetToken.token_hash == token_hash
            )
        )
        return result.scalar_one_or_none()

    async def mark_as_used(self, token_id: str) -> None:
        """Mark a password reset token as used."""
        await self.session.execute(
            update(PasswordResetToken)
            .where(PasswordResetToken.id == token_id)
            .values(used_at=datetime.utcnow())
        )

    async def invalidate_all_for_user(self, user_id: str) -> int:
        """Invalidate all password reset tokens for a user."""
        result = await self.session.execute(
            update(PasswordResetToken)
            .where(
                and_(
                    PasswordResetToken.user_id == user_id,
                    PasswordResetToken.used_at.is_(None),
                )
            )
            .values(used_at=datetime.utcnow())
        )
        return result.rowcount  # type: ignore[attr-defined]

    async def cleanup_expired(self) -> int:
        """Delete expired password reset tokens. Returns count of deleted tokens."""
        now = datetime.utcnow()
        result = await self.session.execute(
            PasswordResetToken.__table__.delete().where(
                PasswordResetToken.expires_at < now
            )
        )
        return result.rowcount  # type: ignore[attr-defined]


class OAuthConnectionRepository:
    """SQLAlchemy implementation of OAuth connection repository."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, connection: OAuthConnection) -> OAuthConnection:
        """Create a new OAuth connection."""
        self.session.add(connection)
        await self.session.flush()
        await self.session.refresh(connection)
        return connection

    async def get_by_provider_user_id(
        self, provider: str, provider_user_id: str
    ) -> Optional[OAuthConnection]:
        """Get OAuth connection by provider and provider user ID."""
        result = await self.session.execute(
            select(OAuthConnection).where(
                and_(
                    OAuthConnection.provider == provider,
                    OAuthConnection.provider_user_id == provider_user_id,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_by_user_and_provider(
        self, user_id: str, provider: str
    ) -> Optional[OAuthConnection]:
        """Get OAuth connection for a specific user and provider."""
        result = await self.session.execute(
            select(OAuthConnection).where(
                and_(
                    OAuthConnection.user_id == user_id,
                    OAuthConnection.provider == provider,
                )
            )
        )
        return result.scalar_one_or_none()

    async def get_all_for_user(self, user_id: str) -> List[OAuthConnection]:
        """Get all OAuth connections for a user."""
        result = await self.session.execute(
            select(OAuthConnection)
            .where(OAuthConnection.user_id == user_id)
            .order_by(OAuthConnection.created_at.desc())
        )
        return list(result.scalars().all())

    async def update(self, connection: OAuthConnection) -> OAuthConnection:
        """Update an OAuth connection."""
        await self.session.flush()
        await self.session.refresh(connection)
        return connection

    async def delete(self, connection_id: str) -> None:
        """Delete an OAuth connection."""
        result = await self.session.execute(
            select(OAuthConnection).where(OAuthConnection.id == connection_id)
        )
        connection = result.scalar_one_or_none()
        if connection:
            await self.session.delete(connection)
            await self.session.flush()
