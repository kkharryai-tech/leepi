"""
SQLAlchemy models for authentication module.

Models:
- RefreshToken: JWT refresh tokens for session management
- MagicLink: Passwordless authentication tokens
- OAuthConnection: Third-party OAuth provider connections
- PasswordResetToken: Password reset tokens

Note: The User model is defined in app.identity.users.models to avoid
duplicate table definitions. Import it from there.
"""

from datetime import datetime
from typing import Optional
from uuid import uuid4

from sqlalchemy import String, DateTime, ForeignKey, Index, Text, UniqueConstraint
from sqlalchemy.orm import relationship, Mapped, mapped_column

from app.platform.database import Base, BaseModel, TimestampMixin, SoftDeleteMixin

# Import User from users module - this is the canonical User model
from app.identity.users.models import User


class RefreshToken(BaseModel):
    """
    JWT refresh token storage.

    Refresh tokens are stored hashed for security.
    Each token is associated with device/session info for security tracking.
    """
    __tablename__ = "refresh_tokens"

    # Foreign keys
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Token (hashed)
    token_hash: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)

    # Lifecycle
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    revoked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Session metadata
    user_agent: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    ip_address: Mapped[Optional[str]] = mapped_column(String(45), nullable=True)
    device_info: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Relationships
    user = relationship("User", back_populates="refresh_tokens")

    __table_args__ = (
        Index("ix_refresh_tokens_user_active", "user_id", "revoked_at"),
    )

    @property
    def is_revoked(self) -> bool:
        """Check if token has been revoked."""
        return self.revoked_at is not None

    @property
    def is_expired(self) -> bool:
        """Check if token has expired."""
        if self.expires_at.tzinfo:
            return datetime.utcnow() > self.expires_at.replace(tzinfo=None)
        return datetime.utcnow() > self.expires_at

    def revoke(self) -> None:
        """Revoke this refresh token."""
        self.revoked_at = datetime.utcnow()

    def __repr__(self) -> str:
        return f"<RefreshToken(id={self.id}, user_id={self.user_id}, revoked={self.is_revoked})>"


class MagicLink(BaseModel):
    """
    Magic link token for passwordless authentication.

    Tokens are single-use and time-limited.
    """
    __tablename__ = "magic_links"

    # Target email (not necessarily an existing user)
    email: Mapped[str] = mapped_column(String(255), nullable=False)

    # Token (hashed)
    token_hash: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)

    # Lifecycle
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Optional: link to user if exists
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    __table_args__ = (
        Index("ix_magic_links_email_unused", "email", "used_at"),
    )

    @property
    def is_used(self) -> bool:
        """Check if magic link has been used."""
        return self.used_at is not None

    @property
    def is_expired(self) -> bool:
        """Check if magic link has expired."""
        if self.expires_at.tzinfo:
            return datetime.utcnow() > self.expires_at.replace(tzinfo=None)
        return datetime.utcnow() > self.expires_at

    @property
    def is_valid(self) -> bool:
        """Check if magic link is valid (not used and not expired)."""
        return not self.is_used and not self.is_expired

    def mark_used(self) -> None:
        """Mark this magic link as used."""
        self.used_at = datetime.utcnow()

    def __repr__(self) -> str:
        return f"<MagicLink(id={self.id}, email={self.email}, used={self.is_used})>"


class OAuthConnection(BaseModel):
    """
    OAuth provider connection for a user.

    Stores tokens and provider-specific user IDs.
    A user can have multiple OAuth connections (e.g., both Google and GitHub).
    """
    __tablename__ = "oauth_connections"

    # Foreign keys
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )

    # Provider info
    provider: Mapped[str] = mapped_column(String(50), nullable=False)  # "google", "github"
    provider_user_id: Mapped[str] = mapped_column(String(255), nullable=False)
    provider_email: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # Tokens (encrypted in production)
    access_token: Mapped[str] = mapped_column(Text, nullable=False)
    refresh_token: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    token_expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    # Profile data from provider
    provider_data_json: Mapped[str] = mapped_column(Text, default="{}", nullable=False)

    # Relationships
    user = relationship("User", back_populates="oauth_connections")

    __table_args__ = (
        UniqueConstraint("provider", "provider_user_id", name="uq_oauth_provider_user"),
    )

    @property
    def is_token_expired(self) -> bool:
        """Check if OAuth token has expired."""
        if not self.token_expires_at:
            return False
        if self.token_expires_at.tzinfo:
            return datetime.utcnow() > self.token_expires_at.replace(tzinfo=None)
        return datetime.utcnow() > self.token_expires_at

    def __repr__(self) -> str:
        return f"<OAuthConnection(id={self.id}, provider={self.provider}, user_id={self.user_id})>"


class PasswordResetToken(BaseModel):
    """
    Password reset token for account recovery.

    Tokens are single-use and time-limited.
    """
    __tablename__ = "password_reset_tokens"

    # Foreign keys
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Token (hashed)
    token_hash: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)

    # Lifecycle
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_password_reset_user_unused", "user_id", "used_at"),
    )

    @property
    def is_used(self) -> bool:
        """Check if token has been used."""
        return self.used_at is not None

    @property
    def is_expired(self) -> bool:
        """Check if token has expired."""
        if self.expires_at.tzinfo:
            return datetime.utcnow() > self.expires_at.replace(tzinfo=None)
        return datetime.utcnow() > self.expires_at

    @property
    def is_valid(self) -> bool:
        """Check if token is valid (not used and not expired)."""
        return not self.is_used and not self.is_expired

    def mark_used(self) -> None:
        """Mark this token as used."""
        self.used_at = datetime.utcnow()

    def __repr__(self) -> str:
        return f"<PasswordResetToken(id={self.id}, user_id={self.user_id}, used={self.is_used})>"
