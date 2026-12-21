"""LLM embedding adapter for KG entity resolution.

Bridges ILLMProvider.get_embeddings() to the embed_batch() interface
expected by EmbeddingMatcher. Keeps the KG module decoupled from
the platform LLM layer's naming conventions.

Includes batch size limiting (max 500 per request) to stay within
OpenAI API limits, and input filtering for None/empty strings.
"""

from app.platform.config import get_settings
from app.platform.logging import get_logger

logger = get_logger(__name__)

_BATCH_SIZE = 500


class LLMEmbeddingAdapter:
    """Adapts ILLMProvider.get_embeddings() to embed_batch() interface.

    EmbeddingMatcher expects .embed_batch(texts) -> list[list[float]].
    OpenAIProvider exposes .get_embeddings(texts) -> list[list[float]].
    This adapter bridges the naming gap and adds batch size limiting.

    Args:
        provider: LLM provider with get_embeddings method.
    """

    def __init__(self, provider: object) -> None:
        self._provider = provider
        self._dim = get_settings().qdrant_vector_size

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed multiple texts via the LLM provider.

        Filters None/empty strings (replaced with zero vectors in output)
        and chunks large inputs into batches of 500 to stay within
        OpenAI API limits.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (same length as input).
        """
        if not texts:
            return []

        # Build index map: original position → valid text
        valid_indices: list[int] = []
        valid_texts: list[str] = []
        for i, t in enumerate(texts):
            if t is not None and t != "":
                valid_indices.append(i)
                valid_texts.append(t)

        if not valid_texts:
            return [[0.0] * self._dim] * len(texts)

        # Embed valid texts in batches
        all_embeddings: list[list[float]] = []
        for i in range(0, len(valid_texts), _BATCH_SIZE):
            batch = valid_texts[i:i + _BATCH_SIZE]
            batch_embeddings = await self._provider.get_embeddings(batch)
            all_embeddings.extend(batch_embeddings)

        # Reconstruct full result with zero vectors for filtered positions
        dim = len(all_embeddings[0]) if all_embeddings else self._dim
        result: list[list[float]] = [[0.0] * dim] * len(texts)
        for idx, emb in zip(valid_indices, all_embeddings):
            result[idx] = emb

        return result

    async def embed(self, text: str) -> list[float]:
        """Embed a single text string.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector.
        """
        result = await self._provider.get_embeddings([text])
        return result[0]

    @property
    def embedding_dimension(self) -> int:
        """Return the embedding dimension from settings."""
        return self._dim
