"""
Factory for creating reranker instances.

Provides a centralized way to create and configure rerankers
based on application settings.
"""

from typing import Optional
from enum import Enum

from app.platform.config import get_settings
from app.platform.logging import get_logger
from app.business.search.reranking.base import IReranker
from app.business.search.reranking.cross_encoder import MockCrossEncoderReranker
from app.business.search.reranking.cohere import (
    CohereReranker,
    MockCohereReranker,
)

logger = get_logger(__name__)


class RerankerType(str, Enum):
    """Types of rerankers available."""

    COHERE = "cohere"
    REMOTE = "remote"
    MOCK = "mock"
    NONE = "none"


class RerankerFactory:
    """
    Factory for creating reranker instances.

    Manages the lifecycle of rerankers based on configuration.
    """

    _instance: Optional["RerankerFactory"] = None
    _cohere_reranker: Optional[CohereReranker] = None
    _remote_reranker: Optional[IReranker] = None
    _mock_reranker: Optional[IReranker] = None

    def __new__(cls):
        """Ensure singleton instance."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        """Initialize factory with settings."""
        self._settings = get_settings()

    def get_cohere_reranker(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> CohereReranker:
        """
        Get or create the Cohere reranker.

        Args:
            api_key: Optional API key override
            model: Optional model override

        Returns:
            CohereReranker instance
        """
        if self._cohere_reranker is None:
            self._cohere_reranker = CohereReranker(
                api_key=api_key,
                model=model,
            )
            logger.info("cohere_reranker_created")
        return self._cohere_reranker

    def get_remote_reranker(self) -> IReranker:
        """Get or create the remote reranker client.

        Returns:
            RemoteRerankerClient instance.
        """
        if self._remote_reranker is None:
            from app.business.search.reranking.remote_client import RemoteRerankerClient

            url = self._settings.reranker_service_url
            if not url:
                raise ValueError(
                    "reranker_service_url not configured. "
                    "Set RERANKER_SERVICE_URL env var to use remote reranker."
                )
            self._remote_reranker = RemoteRerankerClient(
                base_url=url,
                timeout=self._settings.reranker_service_timeout,
            )
            logger.info("remote_reranker_created", service_url=url)
        return self._remote_reranker

    def get_mock_reranker(
        self,
        reranker_type: str = "cross_encoder",
    ) -> IReranker:
        """
        Get a mock reranker for testing.

        Args:
            reranker_type: Type of mock to create

        Returns:
            Mock reranker instance
        """
        if reranker_type == "cohere":
            return MockCohereReranker()
        return MockCrossEncoderReranker()

    def get_reranker(
        self,
        reranker_type: RerankerType = RerankerType.REMOTE,
        **kwargs,
    ) -> Optional[IReranker]:
        """
        Get a reranker by type.

        Args:
            reranker_type: Type of reranker to create
            **kwargs: Additional arguments for the reranker

        Returns:
            Reranker instance or None if type is NONE
        """
        if reranker_type == RerankerType.NONE:
            return None
        elif reranker_type == RerankerType.COHERE:
            return self.get_cohere_reranker(**kwargs)
        elif reranker_type == RerankerType.REMOTE:
            return self.get_remote_reranker()
        elif reranker_type == RerankerType.MOCK:
            return self.get_mock_reranker(**kwargs)
        else:
            raise ValueError(f"Unknown reranker type: {reranker_type}")

    def reset(self) -> None:
        """Reset all cached rerankers."""
        self._cohere_reranker = None
        self._remote_reranker = None
        self._mock_reranker = None
        logger.info("reranker_factory_reset")


# Global factory instance
_factory: Optional[RerankerFactory] = None


def get_reranker_factory() -> RerankerFactory:
    """Get the global reranker factory instance."""
    global _factory
    if _factory is None:
        _factory = RerankerFactory()
    return _factory


def get_reranker(
    reranker_type: RerankerType = RerankerType.REMOTE,
    **kwargs,
) -> Optional[IReranker]:
    """
    Convenience function to get a configured reranker.

    Args:
        reranker_type: Type of reranker to create
        **kwargs: Additional arguments for the reranker

    Returns:
        Configured reranker or None
    """
    factory = get_reranker_factory()
    return factory.get_reranker(reranker_type, **kwargs)
