"""HTTP client for the agent-service microservice.

Thin wrapper over httpx.AsyncClient — same pattern as RemoteRerankerClient.
All agent execution is delegated to the agent-service; this file only handles
HTTP serialisation, error mapping, and connection pooling.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class AgentServiceError(Exception):
    """Raised when the agent-service returns an error response."""

    def __init__(self, detail: str, status_code: int = 500) -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code


class RemoteAgentClient:
    """HTTP client for the agent-service microservice.

    Uses httpx.AsyncClient with persistent connection pooling to minimise
    per-request overhead over Railway's internal network (~5ms).
    """

    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=httpx.Timeout(self._timeout, connect=5.0),
                limits=httpx.Limits(
                    max_connections=20,
                    max_keepalive_connections=5,
                ),
            )
        return self._client

    async def list_agents(self) -> list[dict[str, Any]]:
        """Return metadata for all registered agents."""
        client = self._get_client()
        try:
            response = await client.get("/agents/")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise AgentServiceError(str(e), e.response.status_code) from e
        except Exception as e:
            logger.error(f"agent_service_list_agents_failed error={e}")
            raise AgentServiceError(str(e)) from e

    async def get_agent(self, slug: str) -> dict[str, Any]:
        """Return metadata for a single agent."""
        client = self._get_client()
        try:
            response = await client.get(f"/agents/{slug}")
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            raise AgentServiceError(str(e), e.response.status_code) from e
        except Exception as e:
            logger.error(f"agent_service_get_agent_failed slug={slug} error={e}")
            raise AgentServiceError(str(e)) from e

    async def run_agent(
        self,
        slug: str,
        user_id: str,
        org_id: str,
        sources: list[dict[str, Any]],
        prompt: str,
        options: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute an agent and return sections + metadata.

        Blocks until the agent completes (agent-service is synchronous).
        Typical latency: 5–30s depending on slide count and source count.
        """
        client = self._get_client()
        payload = {
            "user_id": user_id,
            "org_id": org_id,
            "sources": sources,
            "prompt": prompt,
            "options": options,
        }
        try:
            response = await client.post(f"/agents/{slug}/run", json=payload)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as e:
            detail = e.response.text[:200]
            raise AgentServiceError(detail, e.response.status_code) from e
        except httpx.TimeoutException as e:
            raise AgentServiceError(
                f"Agent service timed out after {self._timeout}s"
            ) from e
        except Exception as e:
            logger.error(f"agent_service_run_failed slug={slug} error={e}")
            raise AgentServiceError(str(e)) from e

    async def health(self) -> dict[str, Any]:
        """Check health of the agent service."""
        client = self._get_client()
        try:
            response = await client.get("/health", timeout=5.0)
            response.raise_for_status()
            return response.json()
        except Exception as e:
            return {"status": "unreachable", "error": str(e)}

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None
