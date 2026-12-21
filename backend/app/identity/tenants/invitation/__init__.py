"""
Invitation submodule for tenants.

Provides invitation management, token generation, and email templates.
"""

from app.identity.tenants.invitation.manager import (
    IInvitationManager,
    InvitationManager,
)
from app.identity.tenants.invitation.token import (
    TOKEN_LENGTH,
    TOKEN_PREFIX,
    generate_invitation_token,
    generate_short_code,
    is_valid_token_format,
    extract_token_data,
    TokenMetadata,
    create_signed_token,
    verify_signed_token,
    generate_magic_link_token,
    hash_token,
    mask_token,
    calculate_token_expiry_seconds,
    is_token_expired,
)
from app.identity.tenants.invitation.templates import (
    InvitationEmailContext,
    InvitationTemplates,
    ReminderTemplates,
)

__all__ = [
    # Manager
    "IInvitationManager",
    "InvitationManager",
    # Token
    "TOKEN_LENGTH",
    "TOKEN_PREFIX",
    "generate_invitation_token",
    "generate_short_code",
    "is_valid_token_format",
    "extract_token_data",
    "TokenMetadata",
    "create_signed_token",
    "verify_signed_token",
    "generate_magic_link_token",
    "hash_token",
    "mask_token",
    "calculate_token_expiry_seconds",
    "is_token_expired",
    # Templates
    "InvitationEmailContext",
    "InvitationTemplates",
    "ReminderTemplates",
]
