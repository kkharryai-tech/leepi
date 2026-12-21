"""
Audit module for logging and tracking all significant actions.

Provides comprehensive audit trail functionality for compliance and security.

Key components:
- AuditLog: Captures who did what, when, and where
- AuditMiddleware: Auto-captures audit events from requests
- Export functionality: CSV/JSON export for compliance

Usage:
    from app.security.audit import (
        IAuditService,
        AuditService,
        AuditMiddleware,
    )

    # Log an action manually
    await audit_service.log(
        org_id="org-123",
        user_id="user-123",
        action="document.created",
        resource_type="document",
        resource_id="doc-123",
        new_values={"title": "New Document"},
    )
"""

from app.security.audit.models import AuditLog
from app.security.audit.schemas import (
    AuditLogResponse,
    AuditLogListResponse,
    AuditLogFilters,
    AuditLogStats,
    AuditLogCreate,
    AuditLogExport,
)
from app.security.audit.service import IAuditService, AuditService
from app.security.audit.repository import IAuditLogRepository, AuditLogRepository
from app.security.audit.middleware import AuditMiddleware, setup_audit_middleware
from app.security.audit.router import router
from app.security.audit.events import AuditLogCreated

__all__ = [
    # Models
    "AuditLog",
    # Schemas
    "AuditLogResponse",
    "AuditLogListResponse",
    "AuditLogFilters",
    "AuditLogStats",
    "AuditLogCreate",
    "AuditLogExport",
    # Services
    "IAuditService",
    "AuditService",
    # Repositories
    "IAuditLogRepository",
    "AuditLogRepository",
    # Middleware
    "AuditMiddleware",
    "setup_audit_middleware",
    # Router
    "router",
    # Events
    "AuditLogCreated",
]
