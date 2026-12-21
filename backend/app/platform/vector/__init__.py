"""Vector store module for Leepi.ai."""

from app.platform.vector.protocol import IVectorStore, SearchResult

# Lazy imports for vector store implementations
QdrantVectorStore = None
PineconeVectorStore = None


def _get_qdrant():
    """Lazy import QdrantVectorStore."""
    global QdrantVectorStore
    if QdrantVectorStore is None:
        try:
            from app.platform.vector.qdrant import QdrantVectorStore as _QdrantVectorStore
            QdrantVectorStore = _QdrantVectorStore
        except ImportError:
            pass
    return QdrantVectorStore


def _get_pinecone():
    """Lazy import PineconeVectorStore."""
    global PineconeVectorStore
    if PineconeVectorStore is None:
        try:
            from app.platform.vector.pinecone import PineconeVectorStore as _PineconeVectorStore
            PineconeVectorStore = _PineconeVectorStore
        except ImportError:
            pass
    return PineconeVectorStore


def get_vector_store(provider=None, **kwargs):
    """
    Factory function to get the appropriate vector store.

    Args:
        provider: Provider name override (qdrant, pinecone)
        **kwargs: Additional provider-specific arguments

    Returns:
        Configured vector store instance
    """
    from app.platform.config import get_settings

    settings = get_settings()
    provider_name = provider or settings.vector_provider

    if provider_name == "qdrant":
        qdrant_cls = _get_qdrant()
        if qdrant_cls is None:
            raise ImportError(
                "qdrant-client not installed. Install with: pip install qdrant-client"
            )
        return qdrant_cls(
            url=kwargs.get("url", settings.qdrant_url),
            api_key=kwargs.get("api_key", settings.qdrant_api_key),
            collection=kwargs.get("collection", settings.qdrant_collection),
            vector_size=kwargs.get("vector_size", settings.qdrant_vector_size),
        )

    elif provider_name == "pinecone":
        pinecone_cls = _get_pinecone()
        if pinecone_cls is None:
            raise ImportError(
                "pinecone-client not installed. Install with: pip install pinecone-client"
            )
        return pinecone_cls(
            api_key=kwargs.get("api_key", settings.pinecone_api_key),
            environment=kwargs.get("environment", settings.pinecone_environment),
            index_name=kwargs.get("index_name", settings.pinecone_index),
        )

    else:
        raise ValueError(f"Unknown vector store provider: {provider_name}")


__all__ = [
    "IVectorStore",
    "SearchResult",
    "get_vector_store",
]
