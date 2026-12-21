"""
Pydantic schemas for the notifications module.

Defines request/response DTOs for notification operations.
"""

from datetime import datetime
from typing import Optional, Dict, Any, List
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class NotificationType(str, Enum):
    """Types of notifications."""

    # Invitation notifications
    INVITATION_SENT = "invitation_sent"
    INVITATION_RECEIVED = "invitation_received"
    INVITATION_ACCEPTED = "invitation_accepted"
    INVITATION_EXPIRED = "invitation_expired"

    # Member notifications
    MEMBER_ADDED = "member_added"
    MEMBER_REMOVED = "member_removed"
    MEMBER_ROLE_CHANGED = "role_changed"

    # Ownership notifications
    OWNERSHIP_TRANSFERRED = "ownership_transferred"
    OWNERSHIP_RECEIVED = "ownership_received"

    # Team notifications
    TEAM_CREATED = "team_created"
    TEAM_DELETED = "team_deleted"

    # Organization notifications
    ORGANIZATION_DELETED = "organization_deleted"

    # Nudge notifications
    NUDGE_INVITE_TEAM = "nudge_invite_team"
    NUDGE_COMPLETE_PROFILE = "nudge_complete_profile"
    NUDGE_PENDING_INVITES = "nudge_pending_invites"
    NUDGE_UPGRADE_PLAN = "nudge_upgrade_plan"

    # System notifications
    WELCOME = "welcome"
    SYSTEM = "system"


class NotificationPriority(str, Enum):
    """Priority levels for notifications."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    URGENT = "urgent"


# ============== Request Schemas ==============


class NotificationCreate(BaseModel):
    """Schema for creating a notification."""

    user_id: str = Field(..., description="User ID to send notification to")
    type: NotificationType = Field(..., description="Type of notification")
    title: str = Field(..., min_length=1, max_length=255, description="Notification title")
    message: str = Field(..., min_length=1, description="Notification message")
    data: Dict[str, Any] = Field(default_factory=dict, description="Additional data payload")
    priority: NotificationPriority = Field(
        default=NotificationPriority.NORMAL,
        description="Notification priority",
    )
    action_url: Optional[str] = Field(None, max_length=500, description="Action URL")
    group_key: Optional[str] = Field(None, max_length=100, description="Grouping key")
    expires_at: Optional[datetime] = Field(None, description="Expiration time")

    model_config = ConfigDict(extra="forbid")


class MarkReadRequest(BaseModel):
    """Schema for marking notifications as read."""

    notification_ids: List[str] = Field(
        ...,
        min_length=1,
        description="List of notification IDs to mark as read",
    )

    model_config = ConfigDict(extra="forbid")


class NotificationFilter(BaseModel):
    """Schema for filtering notifications."""

    type: Optional[NotificationType] = Field(None, description="Filter by type")
    is_read: Optional[bool] = Field(None, description="Filter by read status")
    priority: Optional[NotificationPriority] = Field(None, description="Filter by priority")
    from_date: Optional[datetime] = Field(None, description="Filter from date")
    to_date: Optional[datetime] = Field(None, description="Filter to date")

    model_config = ConfigDict(extra="forbid")


# ============== Response Schemas ==============


class NotificationResponse(BaseModel):
    """Response schema for a single notification."""

    id: str = Field(..., description="Notification ID")
    type: str = Field(..., description="Notification type")
    title: str = Field(..., description="Notification title")
    message: str = Field(..., description="Notification message")
    data: Dict[str, Any] = Field(default_factory=dict, description="Additional data")
    is_read: bool = Field(..., description="Read status")
    read_at: Optional[datetime] = Field(None, description="When notification was read")
    priority: str = Field(..., description="Priority level")
    action_url: Optional[str] = Field(None, description="Action URL")
    created_at: datetime = Field(..., description="Creation timestamp")
    expires_at: Optional[datetime] = Field(None, description="Expiration timestamp")

    model_config = ConfigDict(from_attributes=True)


class NotificationListResponse(BaseModel):
    """Response schema for a list of notifications."""

    notifications: List[NotificationResponse] = Field(
        ...,
        description="List of notifications",
    )
    total: int = Field(..., description="Total number of notifications")
    unread_count: int = Field(..., description="Number of unread notifications")
    page: int = Field(..., description="Current page")
    per_page: int = Field(..., description="Items per page")
    has_more: bool = Field(..., description="Whether there are more notifications")

    model_config = ConfigDict(extra="forbid")


class UnreadCountResponse(BaseModel):
    """Response schema for unread count."""

    unread_count: int = Field(..., description="Number of unread notifications")
    by_type: Dict[str, int] = Field(
        default_factory=dict,
        description="Unread count by notification type",
    )

    model_config = ConfigDict(extra="forbid")


class MarkReadResponse(BaseModel):
    """Response schema for mark read operation."""

    marked_count: int = Field(..., description="Number of notifications marked as read")
    notification_ids: List[str] = Field(..., description="IDs of marked notifications")

    model_config = ConfigDict(extra="forbid")


class NotificationPreferences(BaseModel):
    """User notification preferences."""

    email_enabled: bool = Field(True, description="Enable email notifications")
    push_enabled: bool = Field(True, description="Enable push notifications")
    in_app_enabled: bool = Field(True, description="Enable in-app notifications")

    # Per-type preferences
    invitation_notifications: bool = Field(True, description="Invitation notifications")
    member_notifications: bool = Field(True, description="Member change notifications")
    team_notifications: bool = Field(True, description="Team notifications")
    nudge_notifications: bool = Field(True, description="Nudge notifications")

    # Quiet hours
    quiet_hours_enabled: bool = Field(False, description="Enable quiet hours")
    quiet_hours_start: Optional[str] = Field(None, description="Quiet hours start (HH:MM)")
    quiet_hours_end: Optional[str] = Field(None, description="Quiet hours end (HH:MM)")

    model_config = ConfigDict(extra="forbid")


# ============== Event Data Schemas ==============


class InvitationNotificationData(BaseModel):
    """Data payload for invitation notifications."""

    org_id: str
    org_name: str
    org_slug: Optional[str] = None
    invitation_id: str
    inviter_id: Optional[str] = None
    inviter_name: Optional[str] = None
    inviter_email: Optional[str] = None
    invitee_email: str
    role: str
    expires_at: Optional[str] = None
    accept_url: Optional[str] = None


class MemberNotificationData(BaseModel):
    """Data payload for member notifications."""

    org_id: str
    org_name: str
    member_user_id: str
    member_name: Optional[str] = None
    member_email: Optional[str] = None
    role: Optional[str] = None
    old_role: Optional[str] = None
    new_role: Optional[str] = None
    actor_id: Optional[str] = None
    actor_name: Optional[str] = None


class OwnershipNotificationData(BaseModel):
    """Data payload for ownership transfer notifications."""

    org_id: str
    org_name: str
    old_owner_id: str
    old_owner_name: Optional[str] = None
    new_owner_id: str
    new_owner_name: Optional[str] = None
    transferred_by_id: Optional[str] = None


class TeamNotificationData(BaseModel):
    """Data payload for team notifications."""

    org_id: str
    org_name: str
    team_id: str
    team_name: str
    created_by_id: Optional[str] = None
    created_by_name: Optional[str] = None


class NudgeNotificationData(BaseModel):
    """Data payload for nudge notifications."""

    nudge_type: str
    org_id: Optional[str] = None
    org_name: Optional[str] = None
    action_url: Optional[str] = None
    days_since_trigger: Optional[int] = None
    current_count: Optional[int] = None
    limit: Optional[int] = None
