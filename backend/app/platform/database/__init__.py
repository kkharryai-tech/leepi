"""Database module for Leepi.ai."""

from app.platform.database.connection import (
    engine,
    SessionLocal,
    get_db,
    Base,
    init_db,
)
from app.platform.database.base_model import (
    TenantAwareMixin,
    SoftDeleteMixin,
    AuditMixin,
    TimestampMixin,
    BaseModel,
)

__all__ = [
    # Connection
    "engine",
    "SessionLocal",
    "get_db",
    "Base",
    "init_db",
    # Mixins
    "TenantAwareMixin",
    "SoftDeleteMixin",
    "AuditMixin",
    "TimestampMixin",
    "BaseModel",
]
