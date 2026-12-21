"""
Domain events for the audit module.

Events emitted by the audit system.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any

from app.platform.events.base import DomainEvent


@dataclass
class AuditLogCreated(DomainEvent):
    """
    Emitted when an audit log entry is created.

    This event can be used for:
    - Real-time monitoring dashboards
    - Security alerting
    - External audit system integration
    """

    audit_log_id: str = ""
    action: str = ""
    resource_type: str = ""
    resource_id: Optional[str] = None
    ip_address: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "audit_log.created"


@dataclass
class SuspiciousActivityDetected(DomainEvent):
    """
    Emitted when suspicious activity is detected in audit logs.

    This could be triggered by:
    - Multiple failed login attempts
    - Unusual access patterns
    - Rate limit violations
    - Permission denied events
    """

    activity_type: str = ""  # "brute_force", "unusual_access", etc.
    affected_user_id: Optional[str] = None
    affected_resource: Optional[str] = None
    ip_address: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    severity: str = "medium"  # "low", "medium", "high", "critical"

    @property
    def event_type(self) -> str:
        return "security.suspicious_activity"


@dataclass
class AuditExportRequested(DomainEvent):
    """
    Emitted when an audit log export is requested.

    Track export requests for compliance purposes.
    """

    export_format: str = ""
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    total_records: int = 0
    requested_by: Optional[str] = None

    @property
    def event_type(self) -> str:
        return "audit_log.export_requested"
