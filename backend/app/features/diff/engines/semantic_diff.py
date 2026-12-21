"""
Semantic diff engine using embeddings.

Compares text semantically using vector embeddings.
"""

import re
import hashlib
from typing import Dict, Any, Optional, List, Protocol, runtime_checkable
from functools import lru_cache


@runtime_checkable
class IEmbeddingProvider(Protocol):
    """Protocol for embedding providers."""

    def embed(self, text: str) -> List[float]:
        """Get embedding for a single text."""
        ...

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        ...


class SimpleEmbeddingProvider:
    """
    Simple embedding provider using character n-grams.

    This is a fallback when no proper embedding model is available.
    For production, use a real embedding model (e.g., sentence-transformers).
    """

    def __init__(self, dimension: int = 384):
        """Initialize with embedding dimension."""
        self.dimension = dimension

    def embed(self, text: str) -> List[float]:
        """Get embedding for text using character n-grams."""
        if not text:
            return [0.0] * self.dimension

        # Normalize text
        text = text.lower().strip()

        # Create character n-gram hash
        ngrams = set()
        for n in [2, 3, 4]:
            for i in range(len(text) - n + 1):
                ngrams.add(text[i:i+n])

        # Create deterministic embedding from n-gram hashes
        embedding = [0.0] * self.dimension
        for ngram in ngrams:
            hash_val = int(hashlib.md5(ngram.encode()).hexdigest(), 16)
            for i in range(self.dimension):
                idx = (hash_val + i) % self.dimension
                embedding[idx] += 1.0 / (1 + len(ngrams))

        # Normalize
        magnitude = sum(x * x for x in embedding) ** 0.5
        if magnitude > 0:
            embedding = [x / magnitude for x in embedding]

        return embedding

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        return [self.embed(text) for text in texts]


class SemanticDiffEngine:
    """
    Semantic diff engine using embeddings.

    Compares text sections semantically using vector similarity.
    """

    def __init__(
        self,
        embedding_provider: Optional[IEmbeddingProvider] = None,
        enable_cache: bool = True,
    ):
        """
        Initialize the semantic diff engine.

        Args:
            embedding_provider: Provider for text embeddings
            enable_cache: Whether to cache embeddings
        """
        self.embedding_provider = embedding_provider or SimpleEmbeddingProvider()
        self.enable_cache = enable_cache
        self._cache: Dict[str, List[float]] = {}

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for text, using cache if enabled."""
        if not self.enable_cache:
            return self.embedding_provider.embed(text)

        # Use hash as cache key
        cache_key = hashlib.md5(text.encode()).hexdigest()

        if cache_key not in self._cache:
            self._cache[cache_key] = self.embedding_provider.embed(text)

        return self._cache[cache_key]

    def _get_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts."""
        if not self.enable_cache:
            return self.embedding_provider.embed_batch(texts)

        # Check cache for each text
        results = []
        uncached_texts = []
        uncached_indices = []

        for i, text in enumerate(texts):
            cache_key = hashlib.md5(text.encode()).hexdigest()
            if cache_key in self._cache:
                results.append(self._cache[cache_key])
            else:
                results.append(None)
                uncached_texts.append(text)
                uncached_indices.append(i)

        # Get embeddings for uncached texts
        if uncached_texts:
            new_embeddings = self.embedding_provider.embed_batch(uncached_texts)
            for idx, embedding in zip(uncached_indices, new_embeddings):
                cache_key = hashlib.md5(texts[idx].encode()).hexdigest()
                self._cache[cache_key] = embedding
                results[idx] = embedding

        return results

    def _cosine_similarity(
        self,
        vec1: List[float],
        vec2: List[float],
    ) -> float:
        """Calculate cosine similarity between two vectors."""
        if len(vec1) != len(vec2):
            raise ValueError("Vectors must have same dimension")

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        magnitude1 = sum(a * a for a in vec1) ** 0.5
        magnitude2 = sum(b * b for b in vec2) ** 0.5

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def _split_by_paragraph(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        # Split on double newlines
        paragraphs = re.split(r"\n\s*\n", text)
        # Filter out empty paragraphs
        return [p.strip() for p in paragraphs if p.strip()]

    def _split_by_sentence(self, text: str) -> List[str]:
        """Split text into sentences."""
        # Simple sentence splitting
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    def diff(
        self,
        original: str,
        modified: str,
        similarity_threshold: float = 0.7,
        chunk_by_paragraph: bool = True,
        include_text_diff: bool = False,
    ) -> Dict[str, Any]:
        """
        Compute semantic diff between two texts.

        Args:
            original: Original text content
            modified: Modified text content
            similarity_threshold: Threshold for semantic similarity (0-1)
            chunk_by_paragraph: Split by paragraphs if True, else by sentences
            include_text_diff: Include text-level diff in output

        Returns:
            Dict containing:
            - similarity_score: Overall semantic similarity (0-1)
            - semantic_changes: List of changed sections
            - text_diff: Optional text-level diff
        """
        # Handle identical texts
        if original == modified:
            return {
                "similarity_score": 1.0,
                "semantic_changes": [],
            }

        # Handle empty texts
        if not original.strip() and not modified.strip():
            return {
                "similarity_score": 1.0,
                "semantic_changes": [],
            }

        # Split into chunks
        if chunk_by_paragraph:
            original_chunks = self._split_by_paragraph(original)
            modified_chunks = self._split_by_paragraph(modified)
        else:
            original_chunks = self._split_by_sentence(original)
            modified_chunks = self._split_by_sentence(modified)

        # Handle case where one side has no chunks
        if not original_chunks and modified_chunks:
            return {
                "similarity_score": 0.0,
                "semantic_changes": [
                    {
                        "section_index": i,
                        "original_text": "",
                        "modified_text": chunk,
                        "similarity_score": 0.0,
                        "change_description": "Added section",
                    }
                    for i, chunk in enumerate(modified_chunks)
                ],
            }

        if not modified_chunks and original_chunks:
            return {
                "similarity_score": 0.0,
                "semantic_changes": [
                    {
                        "section_index": i,
                        "original_text": chunk,
                        "modified_text": "",
                        "similarity_score": 0.0,
                        "change_description": "Removed section",
                    }
                    for i, chunk in enumerate(original_chunks)
                ],
            }

        # Get embeddings
        all_chunks = original_chunks + modified_chunks
        all_embeddings = self._get_embeddings_batch(all_chunks)

        original_embeddings = all_embeddings[:len(original_chunks)]
        modified_embeddings = all_embeddings[len(original_chunks):]

        # Match chunks and detect changes
        semantic_changes = []
        matched_modified = set()

        # First pass: match similar chunks
        chunk_similarities = []
        for i, (orig_chunk, orig_emb) in enumerate(zip(original_chunks, original_embeddings)):
            best_match_idx = -1
            best_similarity = -1

            for j, (mod_chunk, mod_emb) in enumerate(zip(modified_chunks, modified_embeddings)):
                if j in matched_modified:
                    continue

                similarity = self._cosine_similarity(orig_emb, mod_emb)
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match_idx = j

            chunk_similarities.append({
                "original_index": i,
                "modified_index": best_match_idx,
                "similarity": best_similarity,
                "original_text": orig_chunk,
                "modified_text": modified_chunks[best_match_idx] if best_match_idx >= 0 else "",
            })

            if best_match_idx >= 0 and best_similarity >= similarity_threshold:
                matched_modified.add(best_match_idx)

        # Identify changes
        for sim_info in chunk_similarities:
            if sim_info["similarity"] < similarity_threshold:
                change_desc = "Modified section" if sim_info["modified_index"] >= 0 else "Removed section"
                semantic_changes.append({
                    "section_index": sim_info["original_index"],
                    "original_text": sim_info["original_text"],
                    "modified_text": sim_info["modified_text"],
                    "similarity_score": max(0.0, sim_info["similarity"]),
                    "change_description": change_desc,
                })

        # Find added sections (in modified but not matched)
        for j, mod_chunk in enumerate(modified_chunks):
            if j not in matched_modified:
                semantic_changes.append({
                    "section_index": j,
                    "original_text": "",
                    "modified_text": mod_chunk,
                    "similarity_score": 0.0,
                    "change_description": "Added section",
                })

        # Calculate overall similarity
        if chunk_similarities:
            overall_similarity = sum(s["similarity"] for s in chunk_similarities) / len(chunk_similarities)
        else:
            overall_similarity = 0.0

        result = {
            "similarity_score": max(0.0, min(1.0, overall_similarity)),
            "semantic_changes": semantic_changes,
        }

        # Optionally include text diff
        if include_text_diff:
            from app.features.diff.engines.text_diff import TextDiffEngine
            text_engine = TextDiffEngine()
            result["text_diff"] = text_engine.diff(original, modified)

        return result

    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._cache.clear()
