"""
SQLAlchemy models for the tenants module.

Defines Organization, Team, Membership, and Invitation models for
multi-tenant support with proper isolation and access control.
"""

from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
from uuid import uuid4
from enum import Enum

from sqlalchemy import (
    String,
    Boolean,
    DateTime,
    Text,
    ForeignKey,
    Index,
    JSON,
    UniqueConstraint,
)
from sqlalchemy.orm import relationship, Mapped, mapped_column
from sqlalchemy.sql import func

from app.platform.database.connection import Base


class MembershipRole(str, Enum):
    """Membership role enumeration."""
    OWNER = "owner"
    ADMIN = "admin"
    MEMBER = "member"
    VIEWER = "viewer"

    @classmethod
    def hierarchy(cls) -> Dict[str, int]:
        """Return role hierarchy (higher number = more permissions)."""
        return {
            cls.VIEWER.value: 1,
            cls.MEMBER.value: 2,
            cls.ADMIN.value: 3,
            cls.OWNER.value: 4,
        }

    def can_manage(self, other: "MembershipRole") -> bool:
        """Check if this role can manage another role."""
        hierarchy = self.hierarchy()
        return hierarchy.get(self.value, 0) > hierarchy.get(other.value, 0)

    def is_at_least(self, required: "MembershipRole") -> bool:
        """Check if this role meets or exceeds the required level."""
        hierarchy = self.hierarchy()
        return hierarchy.get(self.value, 0) >= hierarchy.get(required.value, 0)


class SubscriptionTier(str, Enum):
    """Subscription tier enumeration."""
    FREE = "free"
    STARTER = "starter"
    PRO = "pro"
    BUSINESS = "business"


class Organization(Base):
    """
    Organization model - top-level tenant entity.

    Organizations are the primary unit of multi-tenancy. All business
    data is scoped to an organization via org_id foreign keys.

    Note: Organizations don't inherit TenantAwareMixin because they ARE
    the tenant root. Their own org_id would reference themselves.
    """
    __tablename__ = "organizations"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization name
    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # URL-safe slug (unique identifier)
    slug: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
    )

    # Optional logo URL
    logo_url: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # JSON settings for organization-level configuration
    settings: Mapped[Dict[str, Any]] = mapped_column(
        JSON,
        default=dict,
        nullable=False,
    )

    # Subscription tier
    subscription_tier: Mapped[str] = mapped_column(
        String(20),
        default=SubscriptionTier.FREE.value,
        nullable=False,
    )

    # Personal organization flag (one per user, no additional members)
    is_personal: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    # Owner user ID (creator and primary owner)
    owner_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # Soft delete support
    is_deleted: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )
    deleted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
    deleted_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    teams = relationship(
        "Team",
        back_populates="organization",
        cascade="all, delete-orphan",
    )
    memberships = relationship(
        "Membership",
        back_populates="organization",
        cascade="all, delete-orphan",
    )
    invitations = relationship(
        "Invitation",
        back_populates="organization",
        cascade="all, delete-orphan",
    )

    # Indexes (owner_id and created_at already have index=True on their columns)
    __table_args__ = ()

    def soft_delete(self, user_id: Optional[str] = None) -> None:
        """Mark this organization as deleted."""
        self.is_deleted = True
        self.deleted_at = datetime.utcnow()
        if user_id:
            self.deleted_by_id = user_id

    def restore(self) -> None:
        """Restore a soft-deleted organization."""
        self.is_deleted = False
        self.deleted_at = None
        self.deleted_by_id = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert organization to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "slug": self.slug,
            "logo_url": self.logo_url,
            "settings": self.settings,
            "subscription_tier": self.subscription_tier,
            "is_personal": self.is_personal,
            "owner_id": self.owner_id,
            "is_deleted": self.is_deleted,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Organization(id={self.id}, name={self.name}, slug={self.slug})>"


class Team(Base):
    """
    Team model - sub-group within an organization.

    Teams allow organizing members into logical groups.
    Each organization has a default team created automatically.
    """
    __tablename__ = "teams"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization reference
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Team name
    name: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Optional description
    description: Mapped[Optional[str]] = mapped_column(
        String(500),
        nullable=True,
    )

    # Default team flag (cannot be deleted)
    is_default: Mapped[bool] = mapped_column(
        Boolean,
        default=False,
        nullable=False,
    )

    # Created by
    created_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    organization = relationship("Organization", back_populates="teams")
    memberships = relationship(
        "Membership",
        back_populates="team",
        cascade="all, delete-orphan",
    )

    # Constraints
    __table_args__ = (
        UniqueConstraint("org_id", "name", name="uq_team_org_name"),
        Index("ix_teams_org_created", "org_id", "created_at"),
    )

    def to_dict(self) -> Dict[str, Any]:
        """Convert team to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "name": self.name,
            "description": self.description,
            "is_default": self.is_default,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Team(id={self.id}, name={self.name}, org_id={self.org_id})>"


class Membership(Base):
    """
    Membership model - user's role in an organization.

    Links users to organizations with a specific role.
    A user can have only one membership per organization.
    """
    __tablename__ = "memberships"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # User reference
    user_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Organization reference
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Optional team reference (members can be in a specific team)
    team_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("teams.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    # Membership role
    role: Mapped[str] = mapped_column(
        String(20),
        default=MembershipRole.MEMBER.value,
        nullable=False,
    )

    # Who invited this member
    invited_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # When the user joined
    joined_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )
    updated_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=True,
    )

    # Relationships
    organization = relationship("Organization", back_populates="memberships")
    team = relationship("Team", back_populates="memberships")
    user = relationship("User", foreign_keys=[user_id])

    # Constraints - unique user-org combination
    __table_args__ = (
        UniqueConstraint("user_id", "org_id", name="uq_membership_user_org"),
        Index("ix_memberships_org_role", "org_id", "role"),
        Index("ix_memberships_user_created", "user_id", "created_at"),
    )

    @property
    def role_enum(self) -> MembershipRole:
        """Get role as enum."""
        return MembershipRole(self.role)

    def is_owner(self) -> bool:
        """Check if this membership is an owner."""
        return self.role == MembershipRole.OWNER.value

    def is_admin(self) -> bool:
        """Check if this membership is an admin or higher."""
        return self.role in [MembershipRole.OWNER.value, MembershipRole.ADMIN.value]

    def can_manage(self, other_role: str) -> bool:
        """Check if this membership can manage another role."""
        return self.role_enum.can_manage(MembershipRole(other_role))

    def to_dict(self) -> Dict[str, Any]:
        """Convert membership to dictionary."""
        return {
            "id": self.id,
            "user_id": self.user_id,
            "org_id": self.org_id,
            "team_id": self.team_id,
            "role": self.role,
            "invited_by_id": self.invited_by_id,
            "joined_at": self.joined_at.isoformat() if self.joined_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }

    def __repr__(self) -> str:
        return f"<Membership(id={self.id}, user_id={self.user_id}, org_id={self.org_id}, role={self.role})>"


class Invitation(Base):
    """
    Invitation model - pending organization invite.

    Invitations allow existing members to invite new users
    to join an organization with a specific role.
    """
    __tablename__ = "invitations"

    # Primary key
    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid4()),
    )

    # Organization reference
    org_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("organizations.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Invitee email
    email: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
        index=True,
    )

    # Role to assign on acceptance
    role: Mapped[str] = mapped_column(
        String(20),
        default=MembershipRole.MEMBER.value,
        nullable=False,
    )

    # Unique invitation token
    token: Mapped[str] = mapped_column(
        String(64),
        unique=True,
        nullable=False,
    )

    # Expiration timestamp (default: 7 days)
    expires_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    # Who sent the invitation
    invited_by_id: Mapped[Optional[str]] = mapped_column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )

    # When the invitation was accepted (null if pending)
    accepted_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    # Timestamps
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    organization = relationship("Organization", back_populates="invitations")

    # Constraints (email already has index=True on the column)
    __table_args__ = (
        UniqueConstraint("org_id", "email", name="uq_invitation_org_email"),
        Index("ix_invitations_org_expires", "org_id", "expires_at"),
    )

    @staticmethod
    def default_expiry() -> datetime:
        """Get default expiry time (7 days from now)."""
        return datetime.utcnow() + timedelta(days=7)

    @property
    def is_expired(self) -> bool:
        """Check if the invitation has expired."""
        return datetime.utcnow() > self.expires_at

    @property
    def is_accepted(self) -> bool:
        """Check if the invitation has been accepted."""
        return self.accepted_at is not None

    @property
    def is_pending(self) -> bool:
        """Check if the invitation is still pending."""
        return not self.is_expired and not self.is_accepted

    def mark_accepted(self) -> None:
        """Mark this invitation as accepted."""
        self.accepted_at = datetime.utcnow()

    def to_dict(self) -> Dict[str, Any]:
        """Convert invitation to dictionary."""
        return {
            "id": self.id,
            "org_id": self.org_id,
            "email": self.email,
            "role": self.role,
            "token": self.token,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "invited_by_id": self.invited_by_id,
            "accepted_at": self.accepted_at.isoformat() if self.accepted_at else None,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "is_expired": self.is_expired,
            "is_accepted": self.is_accepted,
            "is_pending": self.is_pending,
        }

    def __repr__(self) -> str:
        return f"<Invitation(id={self.id}, email={self.email}, org_id={self.org_id})>"
