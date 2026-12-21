"""
Utility functions for authentication.

Provides:
- Password hashing and verification (bcrypt)
- JWT token creation and validation
- Secure token generation
"""

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, Tuple
from uuid import uuid4

import jwt
from passlib.context import CryptContext

from app.platform.config import get_settings
from app.platform.exceptions import AuthenticationError


# ============================================================================
# Password Hashing
# ============================================================================

# Configure bcrypt password hashing context
pwd_context = CryptContext(
    schemes=["bcrypt"],
    deprecated="auto",
    bcrypt__rounds=12,  # OWASP minimum for bcrypt (2024+)
)


def hash_password(password: str) -> str:
    """
    Hash a password using bcrypt.

    Args:
        password: Plain text password to hash

    Returns:
        Bcrypt hash of the password
    """
    return pwd_context.hash(password)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verify a password against its hash using constant-time comparison.

    Args:
        plain_password: Plain text password to verify
        hashed_password: Bcrypt hash to verify against

    Returns:
        True if password matches, False otherwise
    """
    try:
        return pwd_context.verify(plain_password, hashed_password)
    except Exception:
        # Return False for any exception (malformed hash, etc.)
        return False


def check_password_needs_rehash(hashed_password: str) -> bool:
    """
    Check if a password hash needs to be rehashed.

    This can happen when the bcrypt rounds configuration changes.

    Args:
        hashed_password: Current bcrypt hash

    Returns:
        True if hash should be regenerated
    """
    return pwd_context.needs_update(hashed_password)


# ============================================================================
# Token Generation
# ============================================================================


def generate_secure_token(length: int = 32) -> str:
    """
    Generate a cryptographically secure random token.

    Args:
        length: Number of random bytes (output will be hex-encoded, so double length)

    Returns:
        Hex-encoded random token
    """
    return secrets.token_hex(length)


def hash_token(token: str) -> str:
    """
    Hash a token for storage using SHA-256.

    We don't need bcrypt for tokens since they are already random.
    SHA-256 is faster and provides sufficient security for random tokens.

    Args:
        token: Plain token to hash

    Returns:
        SHA-256 hash of the token
    """
    return hashlib.sha256(token.encode()).hexdigest()


def verify_token_hash(token: str, stored_hash: str) -> bool:
    """
    Verify a token against its stored hash using constant-time comparison.

    Args:
        token: Plain token to verify
        stored_hash: Stored SHA-256 hash

    Returns:
        True if token matches hash
    """
    computed_hash = hash_token(token)
    return hmac.compare_digest(computed_hash, stored_hash)


# ============================================================================
# JWT Utilities
# ============================================================================


def create_access_token(
    user_id: str,
    email: str,
    org_id: Optional[str] = None,
    additional_claims: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str, datetime]:
    """
    Create a JWT access token.

    Args:
        user_id: User's unique ID (subject claim)
        email: User's email
        org_id: Optional organization ID
        additional_claims: Optional additional JWT claims

    Returns:
        Tuple of (token_string, jti, expiration_datetime)
    """
    settings = get_settings()

    now = datetime.utcnow()
    expires = now + timedelta(minutes=settings.access_token_expire_minutes)
    jti = str(uuid4())

    payload = {
        "sub": user_id,
        "email": email,
        "org_id": org_id,
        "exp": expires,
        "iat": now,
        "jti": jti,
        "type": "access",
    }

    if additional_claims:
        payload.update(additional_claims)

    token = jwt.encode(
        payload,
        settings.secret_key,
        algorithm=settings.jwt_algorithm,
    )

    return token, jti, expires


def create_refresh_token(
    user_id: str,
) -> Tuple[str, str, datetime]:
    """
    Create a JWT refresh token.

    Refresh tokens have longer expiration and fewer claims.

    Args:
        user_id: User's unique ID (subject claim)

    Returns:
        Tuple of (token_string, jti, expiration_datetime)
    """
    settings = get_settings()

    now = datetime.utcnow()
    expires = now + timedelta(days=settings.refresh_token_expire_days)
    jti = str(uuid4())

    payload = {
        "sub": user_id,
        "exp": expires,
        "iat": now,
        "jti": jti,
        "type": "refresh",
    }

    token = jwt.encode(
        payload,
        settings.secret_key,
        algorithm=settings.jwt_algorithm,
    )

    return token, jti, expires


def decode_token(
    token: str,
    expected_type: str = "access",
    verify_exp: bool = True,
) -> Dict[str, Any]:
    """
    Decode and validate a JWT token.

    Args:
        token: JWT token string
        expected_type: Expected token type ("access" or "refresh")
        verify_exp: Whether to verify token expiration

    Returns:
        Decoded token payload

    Raises:
        AuthenticationError: If token is invalid, expired, or wrong type
    """
    settings = get_settings()

    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"verify_exp": verify_exp},
        )
    except jwt.ExpiredSignatureError:
        raise AuthenticationError(
            message="Token has expired",
            reason="token_expired",
        )
    except jwt.InvalidTokenError as e:
        raise AuthenticationError(
            message=f"Invalid token: {e}",
            reason="invalid_token",
        )

    # Verify token type
    token_type = payload.get("type")
    if token_type != expected_type:
        raise AuthenticationError(
            message=f"Invalid token type. Expected {expected_type}, got {token_type}",
            reason="invalid_token_type",
        )

    return payload


def decode_access_token(token: str) -> Dict[str, Any]:
    """
    Decode and validate an access token.

    Args:
        token: JWT access token string

    Returns:
        Decoded token payload with user info

    Raises:
        AuthenticationError: If token is invalid or expired
    """
    return decode_token(token, expected_type="access")


def decode_refresh_token(token: str) -> Dict[str, Any]:
    """
    Decode and validate a refresh token.

    Args:
        token: JWT refresh token string

    Returns:
        Decoded token payload

    Raises:
        AuthenticationError: If token is invalid or expired
    """
    return decode_token(token, expected_type="refresh")


def get_token_expiry_seconds(token: str) -> int:
    """
    Get the remaining seconds until a token expires.

    Args:
        token: JWT token string

    Returns:
        Remaining seconds until expiration (0 if already expired)
    """
    settings = get_settings()

    try:
        payload = jwt.decode(
            token,
            settings.secret_key,
            algorithms=[settings.jwt_algorithm],
            options={"verify_exp": False},
        )
        exp = datetime.utcfromtimestamp(payload["exp"])
        remaining = (exp - datetime.utcnow()).total_seconds()
        return max(0, int(remaining))
    except Exception:
        return 0


# ============================================================================
# Magic Link Token
# ============================================================================


def generate_magic_link_token() -> Tuple[str, str, datetime]:
    """
    Generate a magic link token.

    Returns:
        Tuple of (plain_token, hashed_token, expiration_datetime)
    """
    # Magic links expire in 15 minutes
    expires = datetime.utcnow() + timedelta(minutes=15)
    plain_token = generate_secure_token(32)
    hashed_token = hash_token(plain_token)

    return plain_token, hashed_token, expires


# ============================================================================
# Password Reset Token
# ============================================================================


def generate_password_reset_token() -> Tuple[str, str, datetime]:
    """
    Generate a password reset token.

    Returns:
        Tuple of (plain_token, hashed_token, expiration_datetime)
    """
    # Password reset tokens expire in 1 hour
    expires = datetime.utcnow() + timedelta(hours=1)
    plain_token = generate_secure_token(32)
    hashed_token = hash_token(plain_token)

    return plain_token, hashed_token, expires
