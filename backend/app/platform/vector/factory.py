"""
Vector store factory.

Creates the appropriate vector store based on configuration.
"""

import logging
from functools import lru_cache
from typing import Optional

from app.platform.config import get_settings
from app.platform.vector.protocol import IVectorStore
from app.platform.vector.qdrant import QdrantVectorStore
from app.platform.vector.pinecone import PineconeVectorStore

logger = logging.getLogger(__name__)


def get_vector_store(
    provider: Optional[str] = None,
    **kwargs,
) -> IVectorStore:
    """
    Factory function to get the appropriate vector store.

    Args:
        provider: Provider name override (qdrant, pinecone)
        **kwargs: Additional provider-specific arguments

    Returns:
        Configured vector store instance
    """
    settings = get_settings()
    provider_name = provider or settings.vector_provider

    logger.debug(f"Creating vector store: {provider_name}")

    if provider_name == "qdrant":
        return QdrantVectorStore(
            url=kwargs.get("url", settings.qdrant_url),
            api_key=kwargs.get("api_key", settings.qdrant_api_key),
            collection=kwargs.get("collection", settings.qdrant_collection),
            vector_size=kwargs.get("vector_size", settings.qdrant_vector_size),
        )

    elif provider_name == "pinecone":
        return PineconeVectorStore(
            api_key=kwargs.get("api_key", settings.pinecone_api_key),
            environment=kwargs.get("environment", settings.pinecone_environment),
            index_name=kwargs.get("index_name", settings.pinecone_index),
        )

    else:
        raise ValueError(f"Unknown vector store provider: {provider_name}")


@lru_cache
def get_default_vector_store() -> IVectorStore:
    """
    Get cached default vector store.

    Use this for the most common case of needing a single
    vector store instance throughout the application.
    """
    return get_vector_store()
