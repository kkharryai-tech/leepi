"""
FastAPI router for authentication endpoints.

Provides REST API for:
- User registration
- Login/logout
- Token refresh
- Magic link authentication
- Password management
- OAuth flows
"""

from typing import Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, Response, Cookie, status, Query
from fastapi.responses import JSONResponse, RedirectResponse

from app.platform.config import get_settings
from app.platform.exceptions import (
    AuthenticationError,
    ValidationError,
    ConflictError,
    NotFoundError,
)
from app.platform.logging import get_logger
from app.security.rate_limiter import limiter

from app.identity.auth.schemas import (
    RegisterRequest,
    RegisterResponse,
    LoginRequest,
    TokenResponse,
    RefreshTokenRequest,
    RefreshTokenResponse,
    MagicLinkRequest,
    MagicLinkResponse,
    MagicLinkVerifyRequest,
    PasswordChangeRequest,
    PasswordChangeResponse,
    PasswordResetRequest,
    PasswordResetResponse,
    PasswordResetVerifyRequest,
    PasswordResetVerifyResponse,
    CurrentUserResponse,
    LogoutRequest,
    LogoutResponse,
    OAuthAuthorizeResponse,
)
from app.identity.auth.service import AuthService
from app.identity.auth.dependencies import (
    get_auth_service,
    get_current_user,
    get_client_ip,
    get_user_agent,
    CurrentUser,
)
from app.identity.auth.models import User
from app.identity.auth.oauth import get_oauth_manager, OAuthManager

logger = get_logger(__name__)
settings = get_settings()

router = APIRouter()


# ============================================================================
# Cookie Helpers — httpOnly auth token delivery
# ============================================================================


def _set_auth_cookies(response: Response, tokens: dict) -> None:
    """Set access_token and refresh_token as httpOnly cookies.

    Both cookies are set with:
    - httpOnly=True: prevents JavaScript access (XSS protection)
    - secure: HTTPS-only in production
    - samesite: 'none' in production (cross-origin leepi.ai → railway.app),
      'lax' in development (same-site localhost)

    The JSON response body still includes tokens for backward compatibility
    with mobile/API clients that use the Authorization header flow.

    Args:
        response: FastAPI Response object to set cookies on.
        tokens: Dict containing 'access_token' and 'refresh_token' values.
    """
    # Cross-origin requires SameSite=None + Secure; same-site uses Lax
    samesite_policy = "none" if settings.is_production else "lax"

    response.set_cookie(
        key="access_token",
        value=tokens["access_token"],
        httponly=True,
        secure=settings.is_production,
        samesite=samesite_policy,
        max_age=settings.access_token_expire_minutes * 60,
        path="/api/v1",
    )
    response.set_cookie(
        key="refresh_token",
        value=tokens["refresh_token"],
        httponly=True,
        secure=settings.is_production,
        samesite=samesite_policy,
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
        path="/api/v1/auth",
    )


def _clear_auth_cookies(response: Response) -> None:
    """Delete both auth cookies on logout.

    Args:
        response: FastAPI Response object to clear cookies from.
    """
    response.delete_cookie(key="access_token", path="/api/v1")
    response.delete_cookie(key="refresh_token", path="/api/v1/auth")


# ============================================================================
# Registration Endpoints
# ============================================================================


@router.post(
    "/register",
    response_model=RegisterResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Register a new user",
    description="Create a new user account with email and password.",
)
async def register(
    request: RegisterRequest,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Register a new user account.

    - **email**: Valid email address (must be unique)
    - **password**: Password with minimum 8 characters, must include
      uppercase, lowercase, number, and special character
    - **full_name**: Optional full name
    """
    try:
        user = await auth_service.register(
            email=request.email,
            password=request.password,
            full_name=request.full_name,
        )
        return RegisterResponse(
            id=user.id,
            email=user.email,
            full_name=user.full_name,
            is_verified=user.is_verified,
            created_at=user.created_at,
        )
    except ConflictError as e:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=e.message,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=e.message,
        )


# ============================================================================
# Login/Logout Endpoints
# ============================================================================


async def _check_login_rate_limit(email: str) -> None:
    """Per-email rate limit: 10 attempts/minute.

    Uses Redis INCR + EXPIRE (60s TTL). Fail-open when Redis is down.
    The existing per-account brute force lockout (5 failures → 15min)
    remains as second layer for incorrect passwords specifically.

    Args:
        email: Login email to rate-limit against.

    Raises:
        HTTPException: 429 if rate limit exceeded.
    """
    try:
        from app.platform.cache import get_cache
        cache = get_cache()
        rate_key = f"login_rate:{email.lower().strip()}"
        count = await cache.get(rate_key)
        if count is not None:
            current = int(count)
            if current >= 10:
                raise HTTPException(
                    status_code=429,
                    detail="Too many login attempts for this account. Try again in 1 minute.",
                )
        new_count = await cache.increment(rate_key)
        # Set TTL on first increment (when key is new)
        if new_count == 1:
            await cache.set(rate_key, new_count, ttl=60)
    except HTTPException:
        raise
    except Exception:
        pass  # Fail open — don't block login if Redis is down


@router.post(
    "/login",
    response_model=TokenResponse,
    summary="Login with email and password",
    description="Authenticate user and return access and refresh tokens.",
)
@limiter.limit("20/minute")  # Per-IP: generous for corporate NAT, per-email check below
async def login(
    request: Request,
    response: Response,
    login_data: LoginRequest,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Authenticate user with email and password.

    Returns access token and refresh token. Both tokens are also set
    as httpOnly cookies for browser clients (XSS protection).
    JSON body still includes tokens for mobile/API backward compatibility.

    Rate limiting: 20/min per IP (slowapi) + 10/min per email (Redis).
    """
    # Per-email rate limit (10/min) — blocks brute force per account
    await _check_login_rate_limit(login_data.email)

    try:
        ip_address = get_client_ip(request)
        user_agent = get_user_agent(request)

        tokens = await auth_service.login(
            email=login_data.email,
            password=login_data.password,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        # Set both tokens as httpOnly cookies for browser security
        _set_auth_cookies(response, tokens)

        return TokenResponse(
            access_token=tokens["access_token"],
            refresh_token=tokens["refresh_token"],
            token_type=tokens["token_type"],
            expires_in=tokens["expires_in"],
        )
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )


@router.post(
    "/logout",
    response_model=LogoutResponse,
    summary="Logout user",
    description="Revoke refresh token and clear cookies.",
)
async def logout(
    response: Response,
    request: LogoutRequest = None,
    refresh_token_cookie: Optional[str] = Cookie(
        default=None, alias="refresh_token"
    ),
    current_user: User = Depends(get_current_user),
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Logout user by revoking their refresh token.

    The refresh token can be provided in the request body or will be
    read from the httpOnly cookie.
    """
    # Get refresh token from body or cookie
    refresh_token = None
    if request and request.refresh_token:
        refresh_token = request.refresh_token
    elif refresh_token_cookie:
        refresh_token = refresh_token_cookie

    if refresh_token:
        await auth_service.logout(refresh_token)

    # Clear both auth cookies (access_token + refresh_token)
    _clear_auth_cookies(response)

    return LogoutResponse(message="Logged out successfully")


# ============================================================================
# Token Refresh Endpoint
# ============================================================================


@router.post(
    "/refresh",
    response_model=RefreshTokenResponse,
    summary="Refresh access token",
    description="Get a new access token using a valid refresh token.",
)
async def refresh_token(
    response: Response,
    request: Optional[RefreshTokenRequest] = Body(default=None),
    refresh_token_cookie: Optional[str] = Cookie(
        default=None, alias="refresh_token"
    ),
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Refresh the access token using a valid refresh token.

    The refresh token can be provided in the request body or will be
    read from the httpOnly cookie.
    """
    # Get refresh token from body or cookie
    token = None
    if request and request.refresh_token:
        token = request.refresh_token
    elif refresh_token_cookie:
        token = refresh_token_cookie

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token required",
        )

    try:
        tokens = await auth_service.refresh_token(token)

        # Set fresh access_token cookie for browser clients
        samesite_policy = "none" if settings.is_production else "lax"
        response.set_cookie(
            key="access_token",
            value=tokens["access_token"],
            httponly=True,
            secure=settings.is_production,
            samesite=samesite_policy,
            max_age=settings.access_token_expire_minutes * 60,
            path="/api/v1",
        )

        return RefreshTokenResponse(
            access_token=tokens["access_token"],
            token_type=tokens["token_type"],
            expires_in=tokens["expires_in"],
        )
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )


# ============================================================================
# Current User Endpoint
# ============================================================================


@router.get(
    "/me",
    response_model=CurrentUserResponse,
    summary="Get current user",
    description="Get the currently authenticated user's information.",
)
async def get_me(
    current_user: CurrentUser,
):
    """
    Get the current authenticated user's information.

    Requires a valid access token.
    """
    return CurrentUserResponse(
        id=current_user.id,
        email=current_user.email,
        full_name=current_user.full_name,
        avatar_url=current_user.avatar_url,
        is_verified=current_user.is_verified,
        is_active=current_user.is_active,
        is_superuser=current_user.is_superuser,
        auth_provider=current_user.auth_provider,
        org_id=current_user.current_org_id,
        created_at=current_user.created_at,
        last_login_at=current_user.last_login_at,
    )


# ============================================================================
# Magic Link Endpoints
# ============================================================================


@router.post(
    "/magic-link/request",
    response_model=MagicLinkResponse,
    summary="Request magic link",
    description="Send a passwordless login link to the specified email.",
)
@limiter.limit("5/minute")
async def request_magic_link(
    request: Request,
    body: MagicLinkRequest,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Request a magic link for passwordless login.

    A login link will be sent to the email address if an account exists.
    For security, this endpoint always returns success even if the email
    doesn't exist.
    """
    # Fire and forget - don't reveal if email exists
    await auth_service.request_magic_link(body.email)

    return MagicLinkResponse(
        message="If an account exists with this email, a magic link has been sent"
    )


@router.post(
    "/magic-link/verify",
    response_model=TokenResponse,
    summary="Verify magic link",
    description="Verify a magic link token and return authentication tokens.",
)
@limiter.limit("10/minute")
async def verify_magic_link(
    request: Request,
    body: MagicLinkVerifyRequest,
    response: Response,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Verify a magic link token and log in the user.

    Returns access and refresh tokens on successful verification.
    """
    try:
        tokens = await auth_service.verify_magic_link(body.token)

        # Set both tokens as httpOnly cookies for browser security
        _set_auth_cookies(response, tokens)

        return TokenResponse(
            access_token=tokens["access_token"],
            refresh_token=tokens["refresh_token"],
            token_type=tokens["token_type"],
            expires_in=tokens["expires_in"],
        )
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )


# ============================================================================
# Password Management Endpoints
# ============================================================================


@router.post(
    "/password/change",
    response_model=PasswordChangeResponse,
    summary="Change password",
    description="Change the current user's password.",
)
async def change_password(
    request: PasswordChangeRequest,
    current_user: CurrentUser,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Change the authenticated user's password.

    Requires the current password for verification. All other sessions
    will be revoked after a successful password change.
    """
    try:
        await auth_service.change_password(
            user_id=current_user.id,
            current_password=request.current_password,
            new_password=request.new_password,
        )
        return PasswordChangeResponse(message="Password changed successfully")
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )


@router.post(
    "/password/reset/request",
    response_model=PasswordResetResponse,
    summary="Request password reset",
    description="Request a password reset email.",
)
@limiter.limit("5/minute")
async def request_password_reset(
    request: Request,
    body: PasswordResetRequest,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Request a password reset.

    A reset link will be sent to the email address if an account exists.
    For security, this endpoint always returns success even if the email
    doesn't exist.
    """
    # Fire and forget - don't reveal if email exists
    await auth_service.request_password_reset(body.email)

    return PasswordResetResponse(
        message="If an account exists with this email, a password reset link has been sent"
    )


@router.post(
    "/password/reset/verify",
    response_model=PasswordResetVerifyResponse,
    summary="Verify password reset",
    description="Verify a password reset token and set a new password.",
)
@limiter.limit("10/minute")
async def verify_password_reset(
    request: Request,
    body: PasswordResetVerifyRequest,
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Verify a password reset token and set a new password.

    All sessions will be revoked after a successful password reset.
    """
    try:
        await auth_service.verify_password_reset(
            token=body.token,
            new_password=body.new_password,
        )
        return PasswordResetVerifyResponse(
            message="Password has been reset successfully"
        )
    except AuthenticationError as e:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )


# ============================================================================
# OAuth Endpoints
# ============================================================================


def get_oauth_redirect_uri(request: Request, provider: str, redirect_url: Optional[str] = None) -> str:
    """Build the OAuth callback URI.

    When redirect_url is provided (from frontend), derive the callback from its
    origin so the URI matches what's registered in the OAuth provider (e.g.
    leepi.ai, not the backend's Railway hostname). Falls back to request host.

    Validates redirect_url origin against allowed CORS origins to prevent
    open redirect attacks.
    """
    if redirect_url:
        from urllib.parse import urlparse
        from app.platform.config import get_settings
        settings = get_settings()

        parsed = urlparse(redirect_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"

        allowed_origins = settings.effective_cors_origins
        if origin not in allowed_origins:
            from fastapi import HTTPException
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid redirect URL origin",
            )

        return f"{origin}/api/v1/auth/oauth/{provider}/callback"
    return str(request.url_for("oauth_callback", provider=provider))


@router.get(
    "/oauth/{provider}/authorize",
    response_model=OAuthAuthorizeResponse,
    summary="OAuth authorization",
    description="Get authorization URL for OAuth provider.",
)
async def oauth_authorize(
    provider: str,
    request: Request,
    redirect_url: Optional[str] = Query(
        None, description="URL to redirect after successful authentication"
    ),
):
    """
    Get the authorization URL for an OAuth provider.

    Supported providers: google, github

    The client should redirect the user to the returned authorization_url.
    After authorization, the user will be redirected back to the callback endpoint.
    """
    try:
        oauth_manager = get_oauth_manager()
        callback_uri = get_oauth_redirect_uri(request, provider, redirect_url)

        auth_url, state = await oauth_manager.get_authorization_url(
            provider=provider,
            redirect_uri=callback_uri,
            post_auth_redirect=redirect_url,
        )

        return OAuthAuthorizeResponse(authorization_url=auth_url)

    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )


@router.get(
    "/oauth/{provider}/callback",
    summary="OAuth callback",
    description="Handle OAuth provider callback after authorization.",
)
async def oauth_callback(
    provider: str,
    request: Request,
    response: Response,
    code: str = Query(..., description="Authorization code from OAuth provider"),
    state: str = Query(..., description="State parameter for CSRF protection"),
    auth_service: AuthService = Depends(get_auth_service),
):
    """
    Handle OAuth provider callback after user authorization.

    This endpoint:
    1. Validates the state parameter (CSRF protection)
    2. Exchanges the authorization code for tokens
    3. Fetches user info from the provider
    4. Creates or links the user account
    5. Returns authentication tokens or redirects to the app
    """
    try:
        oauth_manager = get_oauth_manager()
        callback_uri = get_oauth_redirect_uri(request, provider)

        # Handle OAuth callback
        user_info, post_auth_redirect = await oauth_manager.handle_callback(
            provider=provider,
            code=code,
            state=state,
            redirect_uri=callback_uri,
        )

        # Authenticate or create user via OAuth
        ip_address = get_client_ip(request)
        user_agent = get_user_agent(request)

        tokens = await auth_service.oauth_authenticate(
            oauth_user_info=user_info,
            ip_address=ip_address,
            user_agent=user_agent,
        )

        # Redirect with httpOnly cookies (no token in URL fragment)
        if post_auth_redirect:
            redirect_response = RedirectResponse(
                url=post_auth_redirect, status_code=302
            )
            # Cookies must be set on the redirect response object itself
            samesite_policy = "none" if settings.is_production else "lax"
            redirect_response.set_cookie(
                key="access_token",
                value=tokens["access_token"],
                httponly=True,
                secure=settings.is_production,
                samesite=samesite_policy,
                max_age=settings.access_token_expire_minutes * 60,
                path="/api/v1",
            )
            redirect_response.set_cookie(
                key="refresh_token",
                value=tokens["refresh_token"],
                httponly=True,
                secure=settings.is_production,
                samesite=samesite_policy,
                max_age=settings.refresh_token_expire_days * 24 * 60 * 60,
                path="/api/v1/auth",
            )
            return redirect_response

        # Non-redirect flow: set cookies on regular response + return JSON
        _set_auth_cookies(response, tokens)

        return TokenResponse(
            access_token=tokens["access_token"],
            refresh_token=tokens["refresh_token"],
            token_type=tokens["token_type"],
            expires_in=tokens["expires_in"],
        )

    except AuthenticationError as e:
        logger.error("OAuth callback failed", provider=provider, error=e.message)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=e.message,
        )
    except ValidationError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=e.message,
        )


@router.get(
    "/oauth/providers",
    summary="List available OAuth providers",
    description="Get list of configured OAuth providers.",
)
async def list_oauth_providers():
    """
    List all available OAuth providers.

    Returns the list of OAuth providers that have been configured
    and are available for authentication.
    """
    oauth_manager = get_oauth_manager()
    return {"providers": oauth_manager.available_providers}
