"""
FastAPI dependencies for authentication.

Provides dependency injection for:
- Getting current authenticated user
- Requiring authentication on routes
- Session management
"""

from typing import Optional, Annotated, TYPE_CHECKING
from fastapi import Depends, HTTPException, status, Request, Cookie
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from app.platform.database import get_db
from app.platform.exceptions import AuthenticationError, NotFoundError
from app.platform.events import event_bus
from app.platform.logging import get_logger

if TYPE_CHECKING:
    from app.identity.auth.models import User
    from app.identity.auth.service import AuthService

from app.identity.auth.utils import decode_access_token

logger = get_logger(__name__)

# HTTP Bearer token security scheme
security = HTTPBearer(auto_error=False)


async def get_auth_service(
    db: AsyncSession = Depends(get_db),
) -> "AuthService":
    """
    Dependency to get AuthService instance with all repositories.

    Args:
        db: Database session

    Returns:
        Configured AuthService instance
    """
    # Lazy imports to avoid circular dependency
    from app.identity.auth.repository import (
        UserRepository,
        RefreshTokenRepository,
        MagicLinkRepository,
        PasswordResetTokenRepository,
        OAuthConnectionRepository,
    )
    from app.identity.auth.service import AuthService

    return AuthService(
        user_repo=UserRepository(db),
        refresh_token_repo=RefreshTokenRepository(db),
        magic_link_repo=MagicLinkRepository(db),
        password_reset_repo=PasswordResetTokenRepository(db),
        oauth_repo=OAuthConnectionRepository(db),
        event_bus=event_bus,
    )


async def get_token_from_header(
    credentials: HTTPAuthorizationCredentials = Depends(security),
) -> Optional[str]:
    """
    Extract bearer token from Authorization header.

    Args:
        credentials: HTTP authorization credentials

    Returns:
        Token string or None if not provided
    """
    if credentials is None:
        return None
    return credentials.credentials


async def get_token_from_cookie(
    access_token: Optional[str] = Cookie(default=None, alias="access_token"),
) -> Optional[str]:
    """
    Extract access token from cookie.

    Args:
        access_token: Token from cookie

    Returns:
        Token string or None if not provided
    """
    return access_token


async def get_token(
    header_token: Optional[str] = Depends(get_token_from_header),
    cookie_token: Optional[str] = Depends(get_token_from_cookie),
) -> Optional[str]:
    """
    Get token from either header or cookie (header takes precedence).

    Args:
        header_token: Token from Authorization header
        cookie_token: Token from cookie

    Returns:
        Token string or None if not provided
    """
    return header_token or cookie_token


async def get_current_user_optional(
    token: Optional[str] = Depends(get_token),
    auth_service: "AuthService" = Depends(get_auth_service),
) -> Optional["User"]:
    """
    Get current user if authenticated, None otherwise.

    Use this for routes that work for both authenticated and anonymous users.

    Args:
        token: JWT access token
        auth_service: Auth service instance

    Returns:
        User object if authenticated, None otherwise
    """
    if not token:
        return None

    try:
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if not user_id:
            return None

        user = await auth_service.get_current_user(user_id)
        return user

    except (AuthenticationError, NotFoundError):
        return None
    except Exception as e:
        logger.warning("Unexpected error in get_current_user_optional", error=str(e))
        return None


async def get_current_user(
    token: Optional[str] = Depends(get_token),
    auth_service: "AuthService" = Depends(get_auth_service),
) -> "User":
    """
    Get current authenticated user.

    Raises HTTPException if not authenticated.

    Args:
        token: JWT access token
        auth_service: Auth service instance

    Returns:
        Authenticated User object

    Raises:
        HTTPException: 401 if not authenticated
    """
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Not authenticated",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload = decode_access_token(token)
        user_id = payload.get("sub")
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid token: missing user ID",
                headers={"WWW-Authenticate": "Bearer"},
            )

        user = await auth_service.get_current_user(user_id)
        return user

    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
            headers={"WWW-Authenticate": "Bearer"},
        )
    except NotFoundError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
            headers={"WWW-Authenticate": "Bearer"},
        )


async def get_current_active_user(
    current_user: "User" = Depends(get_current_user),
) -> "User":
    """
    Get current user and verify they are active.

    Args:
        current_user: Current authenticated user

    Returns:
        Active User object

    Raises:
        HTTPException: 403 if user is inactive
    """
    if not current_user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="User account is inactive",
        )
    return current_user


async def get_current_verified_user(
    current_user: "User" = Depends(get_current_active_user),
) -> "User":
    """
    Get current user and verify their email is verified.

    Args:
        current_user: Current active user

    Returns:
        Verified User object

    Raises:
        HTTPException: 403 if email not verified
    """
    if not current_user.is_verified:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Email verification required",
        )
    return current_user


def require_auth(
    current_user: "User" = Depends(get_current_user),
) -> "User":
    """
    Alias for get_current_user for clearer route definitions.

    Usage:
        @router.get("/protected")
        async def protected_route(user: User = Depends(require_auth)):
            ...
    """
    return current_user


async def get_current_superuser(
    current_user: "User" = Depends(get_current_active_user),
) -> "User":
    """
    Get current user and verify they have superuser privileges.

    Args:
        current_user: Current active user

    Returns:
        Superuser object

    Raises:
        HTTPException: 403 if user is not a superuser
    """
    if not current_user.is_superuser:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return current_user


async def get_current_user_id(
    current_user: "User" = Depends(get_current_active_user),
) -> str:
    """
    Get the current authenticated user's ID.

    Convenience function for endpoints that only need the user ID.

    Args:
        current_user: Current active user

    Returns:
        User ID string
    """
    return current_user.id


def _is_trusted_proxy(ip: str) -> bool:
    """Check if IP is a trusted proxy (private/internal network).

    Trusts RFC 1918 private ranges + loopback, matching Railway/Docker
    reverse proxy patterns where the direct connection is from an
    internal load balancer.
    """
    import ipaddress
    try:
        addr = ipaddress.ip_address(ip)
        return addr.is_private or addr.is_loopback
    except ValueError:
        return False


def get_client_ip(request: Request) -> Optional[str]:
    """
    Get client IP address from request.

    Only trusts X-Forwarded-For / X-Real-IP when the direct connection
    comes from a trusted proxy (private IP). This prevents attackers
    on public networks from spoofing their IP via headers.

    Args:
        request: FastAPI request object

    Returns:
        Client IP address or None
    """
    direct_ip = request.client.host if request.client else None

    # Only trust proxy headers when the direct connection is from a
    # known proxy (private/internal IP like Railway's load balancer)
    if direct_ip and _is_trusted_proxy(direct_ip):
        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            return forwarded_for.split(",")[0].strip()

        real_ip = request.headers.get("X-Real-IP")
        if real_ip:
            return real_ip

    # Direct client IP (or untrusted proxy — use direct IP)
    return direct_ip


def get_user_agent(request: Request) -> Optional[str]:
    """
    Get user agent from request headers.

    Args:
        request: FastAPI request object

    Returns:
        User agent string or None
    """
    return request.headers.get("User-Agent")


# Type aliases for cleaner dependency injection
# Import User here to avoid circular import (after all function definitions)
from app.identity.users.models import User

CurrentUser = Annotated[User, Depends(get_current_user)]
CurrentActiveUser = Annotated[User, Depends(get_current_active_user)]
CurrentVerifiedUser = Annotated[User, Depends(get_current_verified_user)]
CurrentSuperuser = Annotated[User, Depends(get_current_superuser)]
OptionalUser = Annotated[Optional[User], Depends(get_current_user_optional)]
