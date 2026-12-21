"""Async httpx wrapper around self-hosted Nango REST API.

All external calls have explicit timeouts. No calls go to Nango Cloud —
only to the self-hosted Nango server on the internal network.

Nango API docs: https://docs.nango.dev/reference/api
"""

import logging
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


class NangoAPIError(Exception):
    """Raised when a Nango API call fails."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


class NangoClient:
    """Async wrapper around self-hosted Nango REST API.

    Args:
        secret_key: Nango API secret key for authentication.
        base_url: Self-hosted Nango server URL (e.g., http://nango-server:3003).
        timeout: Default timeout in seconds for all API calls.
    """

    def __init__(self, secret_key: str, base_url: str, timeout: int = 30):
        self._secret_key = secret_key
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = httpx.AsyncClient(timeout=timeout)

    def _auth_headers(self) -> dict[str, str]:
        """Base auth headers sent on every request."""
        return {"Authorization": f"Bearer {self._secret_key}"}

    def _proxy_headers(
        self, integration_id: str, connection_id: str
    ) -> dict[str, str]:
        """Headers for proxy requests — Nango uses these to inject OAuth tokens."""
        return {
            **self._auth_headers(),
            "Connection-Id": connection_id,
            "Provider-Config-Key": integration_id,
        }

    async def get_connection(
        self, integration_id: str, connection_id: str
    ) -> dict[str, Any]:
        """Get connection details. Nango auto-refreshes tokens before responding.

        Args:
            integration_id: Nango integration config key (e.g., "google-drive").
            connection_id: Connection ID (format: "org-{org_id}").

        Returns:
            Connection details dict from Nango.

        Raises:
            NangoAPIError: On HTTP error or timeout.
        """
        url = f"{self._base_url}/connection/{connection_id}"
        try:
            resp = await self._client.get(
                url,
                headers=self._auth_headers(),
                params={"provider_config_key": integration_id},
            )
            if resp.status_code >= 400:
                raise NangoAPIError(
                    f"Nango get_connection failed: {resp.status_code}",
                    status_code=resp.status_code,
                )
            return resp.json()
        except httpx.TimeoutException as e:
            raise NangoAPIError(f"Nango get_connection timed out: {e}") from e

    async def proxy_get(
        self,
        path: str,
        integration_id: str,
        connection_id: str,
        params: Optional[dict[str, Any]] = None,
        raise_for_status: bool = False,
    ) -> httpx.Response:
        """Authenticated GET via Nango proxy. Nango injects OAuth headers.

        Args:
            path: API path (e.g., "drive/v3/files").
            integration_id: Nango integration config key.
            connection_id: Connection ID.
            params: Optional query parameters.
            raise_for_status: If True, raise NangoAPIError on 4xx/5xx.

        Returns:
            Raw httpx.Response (caller decides how to parse).

        Raises:
            NangoAPIError: On timeout or if raise_for_status and response is error.
        """
        url = f"{self._base_url}/proxy/{path}"
        try:
            resp = await self._client.get(
                url,
                headers=self._proxy_headers(integration_id, connection_id),
                params=params,
            )
            if raise_for_status and resp.status_code >= 400:
                raise NangoAPIError(
                    f"Nango proxy GET failed: {resp.status_code}",
                    status_code=resp.status_code,
                )
            return resp
        except httpx.TimeoutException as e:
            raise NangoAPIError(f"Nango proxy GET timed out: {e}") from e

    async def proxy_post(
        self,
        path: str,
        integration_id: str,
        connection_id: str,
        json_body: Optional[dict[str, Any]] = None,
        raise_for_status: bool = False,
    ) -> httpx.Response:
        """Authenticated POST via Nango proxy.

        Args:
            path: API path (e.g., "api/chat.postMessage").
            integration_id: Nango integration config key.
            connection_id: Connection ID.
            json_body: Optional JSON request body.
            raise_for_status: If True, raise NangoAPIError on 4xx/5xx.

        Returns:
            Raw httpx.Response.

        Raises:
            NangoAPIError: On timeout or if raise_for_status and response is error.
        """
        url = f"{self._base_url}/proxy/{path}"
        try:
            resp = await self._client.post(
                url,
                headers=self._proxy_headers(integration_id, connection_id),
                json=json_body,
            )
            if raise_for_status and resp.status_code >= 400:
                raise NangoAPIError(
                    f"Nango proxy POST failed: {resp.status_code}",
                    status_code=resp.status_code,
                )
            return resp
        except httpx.TimeoutException as e:
            raise NangoAPIError(f"Nango proxy POST timed out: {e}") from e

    async def proxy_get_bytes(
        self,
        path: str,
        integration_id: str,
        connection_id: str,
    ) -> bytes:
        """Download binary content via Nango proxy (file downloads).

        Args:
            path: API path with download params (e.g., "drive/v3/files/f1?alt=media").
            integration_id: Nango integration config key.
            connection_id: Connection ID.

        Returns:
            Raw bytes of the downloaded content.

        Raises:
            NangoAPIError: On HTTP error or timeout.
        """
        url = f"{self._base_url}/proxy/{path}"
        try:
            resp = await self._client.get(
                url,
                headers=self._proxy_headers(integration_id, connection_id),
            )
            if resp.status_code >= 400:
                raise NangoAPIError(
                    f"Nango proxy download failed: {resp.status_code}",
                    status_code=resp.status_code,
                )
            return resp.content
        except httpx.TimeoutException as e:
            raise NangoAPIError(f"Nango proxy download timed out: {e}") from e

    async def delete_connection(
        self, integration_id: str, connection_id: str
    ) -> None:
        """Delete a connection from Nango (revokes tokens).

        Args:
            integration_id: Nango integration config key.
            connection_id: Connection ID to delete.

        Raises:
            NangoAPIError: On HTTP error or timeout.
        """
        url = f"{self._base_url}/connection/{connection_id}"
        try:
            resp = await self._client.delete(
                url,
                headers=self._auth_headers(),
                params={"provider_config_key": integration_id},
            )
            if resp.status_code >= 400:
                raise NangoAPIError(
                    f"Nango delete_connection failed: {resp.status_code}",
                    status_code=resp.status_code,
                )
        except httpx.TimeoutException as e:
            raise NangoAPIError(
                f"Nango delete_connection timed out: {e}"
            ) from e

    async def close(self) -> None:
        """Close the underlying httpx client."""
        await self._client.aclose()
