"""
Invitation token utilities.

Provides functions for generating and validating invitation tokens.
"""

import secrets
import hashlib
import hmac
from datetime import datetime, timezone
from typing import Optional
from dataclasses import dataclass


# Token configuration
TOKEN_LENGTH = 32  # Length in bytes (will be longer when URL-safe encoded)
TOKEN_PREFIX = "inv_"  # Prefix for invitation tokens


def generate_invitation_token() -> str:
    """
    Generate a secure random invitation token.

    Returns:
        URL-safe token string with prefix
    """
    random_bytes = secrets.token_urlsafe(TOKEN_LENGTH)
    return f"{TOKEN_PREFIX}{random_bytes}"


def generate_short_code(length: int = 6) -> str:
    """
    Generate a short numeric code for simple invitations.

    Args:
        length: Number of digits

    Returns:
        Numeric code string
    """
    # Use secrets for cryptographic randomness
    max_value = 10**length - 1
    code = secrets.randbelow(max_value)
    return str(code).zfill(length)


def is_valid_token_format(token: str) -> bool:
    """
    Check if a token has the correct format.

    Args:
        token: Token to validate

    Returns:
        True if format is valid
    """
    if not token:
        return False

    if not token.startswith(TOKEN_PREFIX):
        return False

    # Check minimum length (prefix + some random data)
    if len(token) < len(TOKEN_PREFIX) + 10:
        return False

    return True


def extract_token_data(token: str) -> Optional[str]:
    """
    Extract the random portion of a token.

    Args:
        token: Full token with prefix

    Returns:
        Random portion or None if invalid
    """
    if not is_valid_token_format(token):
        return None
    return token[len(TOKEN_PREFIX):]


@dataclass
class TokenMetadata:
    """Metadata that can be encoded with a token."""

    org_id: str
    email: str
    role: str
    expires_at: datetime
    created_at: datetime


def create_signed_token(
    metadata: TokenMetadata,
    secret_key: str,
) -> str:
    """
    Create a signed token with embedded metadata.

    This creates a self-contained token that includes the invitation
    details signed with HMAC for verification.

    Args:
        metadata: Token metadata to encode
        secret_key: Secret key for signing

    Returns:
        Signed token string
    """
    # Create payload
    payload = (
        f"{metadata.org_id}|"
        f"{metadata.email}|"
        f"{metadata.role}|"
        f"{metadata.expires_at.isoformat()}|"
        f"{metadata.created_at.isoformat()}"
    )

    # Create signature
    signature = hmac.new(
        secret_key.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()[:16]

    # Combine with random nonce
    nonce = secrets.token_urlsafe(8)

    return f"{TOKEN_PREFIX}{nonce}_{signature}"


def verify_signed_token(
    token: str,
    metadata: TokenMetadata,
    secret_key: str,
) -> bool:
    """
    Verify a signed token matches expected metadata.

    Args:
        token: Token to verify
        metadata: Expected metadata
        secret_key: Secret key used for signing

    Returns:
        True if token is valid for the metadata
    """
    if not is_valid_token_format(token):
        return False

    # Extract parts
    token_data = extract_token_data(token)
    if not token_data or "_" not in token_data:
        return False

    _, signature = token_data.rsplit("_", 1)

    # Recreate payload
    payload = (
        f"{metadata.org_id}|"
        f"{metadata.email}|"
        f"{metadata.role}|"
        f"{metadata.expires_at.isoformat()}|"
        f"{metadata.created_at.isoformat()}"
    )

    # Verify signature
    expected_signature = hmac.new(
        secret_key.encode(),
        payload.encode(),
        hashlib.sha256,
    ).hexdigest()[:16]

    return hmac.compare_digest(signature, expected_signature)


def generate_magic_link_token() -> str:
    """
    Generate a token suitable for magic link invitations.

    Returns:
        URL-safe token
    """
    return secrets.token_urlsafe(48)


def hash_token(token: str) -> str:
    """
    Hash a token for secure storage.

    Args:
        token: Token to hash

    Returns:
        Hashed token
    """
    return hashlib.sha256(token.encode()).hexdigest()


def mask_token(token: str, visible_chars: int = 8) -> str:
    """
    Mask a token for display, showing only first few characters.

    Args:
        token: Token to mask
        visible_chars: Number of characters to show

    Returns:
        Masked token like "inv_abc123**********"
    """
    if len(token) <= visible_chars:
        return token

    return token[:visible_chars] + "*" * (len(token) - visible_chars)


def calculate_token_expiry_seconds(expires_at: datetime) -> int:
    """
    Calculate seconds until token expiry.

    Args:
        expires_at: Expiry datetime

    Returns:
        Seconds until expiry (negative if expired)
    """
    now = datetime.now(timezone.utc)
    delta = expires_at - now
    return int(delta.total_seconds())


def is_token_expired(expires_at: datetime) -> bool:
    """
    Check if a token has expired.

    Args:
        expires_at: Expiry datetime

    Returns:
        True if expired
    """
    return calculate_token_expiry_seconds(expires_at) <= 0
