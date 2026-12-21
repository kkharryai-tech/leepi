"""
OAuth provider integration for authentication.

Supports:
- Google OAuth 2.0
- GitHub OAuth

Each provider follows the OAuth 2.0 authorization code flow:
1. Generate authorization URL with state
2. Handle callback with authorization code
3. Exchange code for tokens
4. Fetch user profile
5. Create or link user account
"""

import json
import secrets
import httpx
from typing import Optional, Dict, Any, Tuple
from urllib.parse import urlencode
from dataclasses import dataclass
from abc import ABC, abstractmethod

from app.platform.config import get_settings
from app.platform.cache import get_cache
from app.platform.exceptions import AuthenticationError, ValidationError
from app.platform.logging import get_logger

logger = get_logger(__name__)


@dataclass
class OAuthUserInfo:
    """Standardized user info from OAuth providers."""
    provider: str
    provider_user_id: str
    email: str
    name: Optional[str] = None
    avatar_url: Optional[str] = None
    access_token: str = ""
    refresh_token: Optional[str] = None
    token_expires_in: Optional[int] = None
    raw_data: Dict[str, Any] = None

    def __post_init__(self):
        if self.raw_data is None:
            self.raw_data = {}


class OAuthProvider(ABC):
    """Abstract base class for OAuth providers."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider name (e.g., 'google', 'github')."""
        pass

    @abstractmethod
    def get_authorization_url(self, redirect_uri: str, state: str) -> str:
        """Generate the authorization URL for OAuth flow."""
        pass

    @abstractmethod
    async def exchange_code(self, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange authorization code for tokens."""
        pass

    @abstractmethod
    async def get_user_info(self, access_token: str) -> OAuthUserInfo:
        """Fetch user info from the provider."""
        pass


class GoogleOAuthProvider(OAuthProvider):
    """Google OAuth 2.0 provider implementation."""

    AUTHORIZATION_URL = "https://accounts.google.com/o/oauth2/v2/auth"
    TOKEN_URL = "https://oauth2.googleapis.com/token"
    USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"

    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret

    @property
    def name(self) -> str:
        return "google"

    def get_authorization_url(self, redirect_uri: str, state: str) -> str:
        """Generate Google OAuth authorization URL."""
        params = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": "openid email profile",
            "state": state,
            "access_type": "offline",  # Request refresh token
            "prompt": "consent",  # Always show consent screen for refresh token
        }
        return f"{self.AUTHORIZATION_URL}?{urlencode(params)}"

    async def exchange_code(self, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange authorization code for Google tokens."""
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                self.TOKEN_URL,
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "code": code,
                    "grant_type": "authorization_code",
                    "redirect_uri": redirect_uri,
                },
            )

            if response.status_code != 200:
                logger.error(
                    "Google token exchange failed",
                    status_code=response.status_code,
                    response=response.text,
                )
                raise AuthenticationError(
                    message="Failed to exchange authorization code",
                    details={"provider": "google"},
                )

            return response.json()

    async def get_user_info(self, access_token: str) -> OAuthUserInfo:
        """Fetch user info from Google."""
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(
                self.USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}"},
            )

            if response.status_code != 200:
                logger.error(
                    "Failed to fetch Google user info",
                    status_code=response.status_code,
                )
                raise AuthenticationError(
                    message="Failed to fetch user info from Google",
                    details={"provider": "google"},
                )

            data = response.json()

            return OAuthUserInfo(
                provider="google",
                provider_user_id=data["id"],
                email=data["email"],
                name=data.get("name"),
                avatar_url=data.get("picture"),
                access_token=access_token,
                raw_data=data,
            )


class GitHubOAuthProvider(OAuthProvider):
    """GitHub OAuth provider implementation."""

    AUTHORIZATION_URL = "https://github.com/login/oauth/authorize"
    TOKEN_URL = "https://github.com/login/oauth/access_token"
    USERINFO_URL = "https://api.github.com/user"
    USER_EMAILS_URL = "https://api.github.com/user/emails"

    def __init__(self, client_id: str, client_secret: str):
        self.client_id = client_id
        self.client_secret = client_secret

    @property
    def name(self) -> str:
        return "github"

    def get_authorization_url(self, redirect_uri: str, state: str) -> str:
        """Generate GitHub OAuth authorization URL."""
        params = {
            "client_id": self.client_id,
            "redirect_uri": redirect_uri,
            "scope": "read:user user:email",
            "state": state,
        }
        return f"{self.AUTHORIZATION_URL}?{urlencode(params)}"

    async def exchange_code(self, code: str, redirect_uri: str) -> Dict[str, Any]:
        """Exchange authorization code for GitHub tokens."""
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                self.TOKEN_URL,
                data={
                    "client_id": self.client_id,
                    "client_secret": self.client_secret,
                    "code": code,
                    "redirect_uri": redirect_uri,
                },
                headers={"Accept": "application/json"},
            )

            if response.status_code != 200:
                logger.error(
                    "GitHub token exchange failed",
                    status_code=response.status_code,
                    response=response.text,
                )
                raise AuthenticationError(
                    message="Failed to exchange authorization code",
                    details={"provider": "github"},
                )

            data = response.json()

            if "error" in data:
                logger.error("GitHub OAuth error", error=data.get("error"))
                raise AuthenticationError(
                    message=data.get("error_description", "OAuth error"),
                    details={"provider": "github", "error": data.get("error")},
                )

            return data

    async def get_user_info(self, access_token: str) -> OAuthUserInfo:
        """Fetch user info from GitHub."""
        async with httpx.AsyncClient(timeout=30) as client:
            # Get user profile
            response = await client.get(
                self.USERINFO_URL,
                headers={
                    "Authorization": f"Bearer {access_token}",
                    "Accept": "application/vnd.github.v3+json",
                },
            )

            if response.status_code != 200:
                logger.error(
                    "Failed to fetch GitHub user info",
                    status_code=response.status_code,
                )
                raise AuthenticationError(
                    message="Failed to fetch user info from GitHub",
                    details={"provider": "github"},
                )

            data = response.json()

            # Get primary email if not public
            email = data.get("email")
            if not email:
                email = await self._get_primary_email(client, access_token)

            return OAuthUserInfo(
                provider="github",
                provider_user_id=str(data["id"]),
                email=email,
                name=data.get("name") or data.get("login"),
                avatar_url=data.get("avatar_url"),
                access_token=access_token,
                raw_data=data,
            )

    async def _get_primary_email(
        self, client: httpx.AsyncClient, access_token: str
    ) -> str:
        """Get user's primary email from GitHub."""
        response = await client.get(
            self.USER_EMAILS_URL,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Accept": "application/vnd.github.v3+json",
            },
        )

        if response.status_code != 200:
            raise AuthenticationError(
                message="Failed to fetch email from GitHub",
                details={"provider": "github"},
            )

        emails = response.json()
        for email_data in emails:
            if email_data.get("primary") and email_data.get("verified"):
                return email_data["email"]

        # Fallback to first verified email
        for email_data in emails:
            if email_data.get("verified"):
                return email_data["email"]

        raise AuthenticationError(
            message="No verified email found on GitHub account",
            details={"provider": "github"},
        )


class OAuthManager:
    """
    Manager for OAuth providers.

    Handles state generation, validation, and provider routing.
    """

    _OAUTH_STATE_TTL = 600  # 10 minutes

    def __init__(self):
        self.settings = get_settings()
        self._providers: Dict[str, OAuthProvider] = {}
        self._cache = get_cache()

        # Initialize providers if configured
        self._init_providers()

    def _init_providers(self):
        """Initialize OAuth providers from settings."""
        # Google
        google_client_id = getattr(self.settings, 'google_oauth_client_id', None)
        google_client_secret = getattr(self.settings, 'google_oauth_client_secret', None)
        if google_client_id and google_client_secret:
            self._providers["google"] = GoogleOAuthProvider(
                client_id=google_client_id,
                client_secret=google_client_secret,
            )
            logger.info("Google OAuth provider initialized")

        # GitHub
        github_client_id = getattr(self.settings, 'github_oauth_client_id', None)
        github_client_secret = getattr(self.settings, 'github_oauth_client_secret', None)
        if github_client_id and github_client_secret:
            self._providers["github"] = GitHubOAuthProvider(
                client_id=github_client_id,
                client_secret=github_client_secret,
            )
            logger.info("GitHub OAuth provider initialized")

    def get_provider(self, provider_name: str) -> OAuthProvider:
        """
        Get an OAuth provider by name.

        Args:
            provider_name: Name of the provider (google, github)

        Returns:
            OAuthProvider instance

        Raises:
            ValidationError: If provider not supported or not configured
        """
        provider = self._providers.get(provider_name.lower())
        if not provider:
            available = list(self._providers.keys()) if self._providers else []
            raise ValidationError(
                message=f"OAuth provider '{provider_name}' is not configured",
                details={
                    "provider": provider_name,
                    "available_providers": available,
                },
            )
        return provider

    async def generate_state(
        self, provider: str, redirect_url: Optional[str] = None, callback_uri: Optional[str] = None
    ) -> str:
        """
        Generate a secure state token for CSRF protection.

        State is stored in Redis with a 10-minute TTL (single-use, auto-expires).

        Args:
            provider: OAuth provider name
            redirect_url: Optional URL to redirect after auth
            callback_uri: OAuth callback URI used in authorize request (stored so
                the callback endpoint can reconstruct the exact same URI for token exchange)

        Returns:
            State token string
        """
        state = secrets.token_urlsafe(32)
        cache_key = f"oauth_state:{state}"
        state_data = json.dumps({"provider": provider, "redirect_url": redirect_url, "callback_uri": callback_uri})
        await self._cache.set(cache_key, state_data, ttl=self._OAUTH_STATE_TTL)
        return state

    async def validate_state(self, state: str) -> Dict[str, Any]:
        """
        Validate and consume a state token (single-use).

        Args:
            state: State token to validate

        Returns:
            State data (provider, redirect_url)

        Raises:
            AuthenticationError: If state is invalid or expired
        """
        cache_key = f"oauth_state:{state}"
        raw = await self._cache.get(cache_key)
        if not raw:
            raise AuthenticationError(
                message="Invalid or expired OAuth state",
                details={"error_code": "invalid_state"},
            )
        # Delete immediately — single use
        await self._cache.delete(cache_key)
        return json.loads(raw) if isinstance(raw, str) else raw

    async def get_authorization_url(
        self,
        provider: str,
        redirect_uri: str,
        post_auth_redirect: Optional[str] = None,
    ) -> Tuple[str, str]:
        """
        Get authorization URL for a provider.

        Args:
            provider: OAuth provider name
            redirect_uri: Callback URI for OAuth flow
            post_auth_redirect: URL to redirect after successful auth

        Returns:
            Tuple of (authorization_url, state)
        """
        oauth_provider = self.get_provider(provider)
        state = await self.generate_state(provider, post_auth_redirect, callback_uri=redirect_uri)
        auth_url = oauth_provider.get_authorization_url(redirect_uri, state)
        return auth_url, state

    async def handle_callback(
        self,
        provider: str,
        code: str,
        state: str,
        redirect_uri: str,
    ) -> Tuple[OAuthUserInfo, Optional[str]]:
        """
        Handle OAuth callback.

        Args:
            provider: OAuth provider name
            code: Authorization code from provider
            state: State token for CSRF validation
            redirect_uri: Callback URI fallback (used if state doesn't contain callback_uri)

        Returns:
            Tuple of (OAuthUserInfo, post_auth_redirect_url)
        """
        # Validate state
        state_data = await self.validate_state(state)
        if state_data["provider"] != provider:
            raise AuthenticationError(
                message="Provider mismatch in OAuth callback",
                details={"expected": state_data["provider"], "received": provider},
            )

        # Use callback_uri from state (matches the authorize request exactly)
        # Falls back to the passed redirect_uri for backwards compatibility
        effective_redirect_uri = state_data.get("callback_uri") or redirect_uri

        # Get provider and exchange code
        oauth_provider = self.get_provider(provider)
        token_data = await oauth_provider.exchange_code(code, effective_redirect_uri)

        # Get user info
        access_token = token_data.get("access_token")
        if not access_token:
            raise AuthenticationError(
                message="No access token in OAuth response",
                details={"provider": provider},
            )

        user_info = await oauth_provider.get_user_info(access_token)

        # Add token info
        user_info.access_token = access_token
        user_info.refresh_token = token_data.get("refresh_token")
        user_info.token_expires_in = token_data.get("expires_in")

        return user_info, state_data.get("redirect_url")

    @property
    def available_providers(self) -> list:
        """Get list of available OAuth providers."""
        return list(self._providers.keys())


# Singleton instance
_oauth_manager: Optional[OAuthManager] = None


def get_oauth_manager() -> OAuthManager:
    """Get the singleton OAuth manager instance."""
    global _oauth_manager
    if _oauth_manager is None:
        _oauth_manager = OAuthManager()
    return _oauth_manager
