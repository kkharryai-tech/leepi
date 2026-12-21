"""
Email service module for notifications.

Provides email sending capabilities with template support.
"""

from app.integrations.notifications.email.service import (
    EmailService,
    IEmailService,
    EmailConfig,
)

__all__ = [
    "EmailService",
    "IEmailService",
    "EmailConfig",
]
