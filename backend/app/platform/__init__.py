"""
Leepi.ai Platform Layer

The foundational layer providing:
- Configuration management
- Database connection & base models
- Caching abstraction
- Task queue abstraction
- Domain event bus
- LLM provider abstraction
- Vector store abstraction
- File storage abstraction
- Health check endpoints
- Structured logging
- Exception hierarchy
- Shared utilities
"""

from app.platform.config import get_settings, Settings
from app.platform.database import get_db, Base
from app.platform.events import event_bus, DomainEvent, publish_event, subscribe_to
from app.platform.exceptions import (
    LeepiException,
    NotFoundError,
    ValidationError,
    AuthenticationError,
    AuthorizationError,
    RateLimitError,
    QuotaExceededError,
    ExternalServiceError,
)

__all__ = [
    # Config
    "get_settings",
    "Settings",
    # Database
    "get_db",
    "Base",
    # Events
    "event_bus",
    "DomainEvent",
    "publish_event",
    "subscribe_to",
    # Exceptions
    "LeepiException",
    "NotFoundError",
    "ValidationError",
    "AuthenticationError",
    "AuthorizationError",
    "RateLimitError",
    "QuotaExceededError",
    "ExternalServiceError",
]
