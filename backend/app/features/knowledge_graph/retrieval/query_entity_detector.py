"""Entity detection in user queries for graph expansion.

Reuses spaCy NER to identify entities mentioned in the query,
then maps them to knowledge graph lookups.
"""

import asyncio
import threading
from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)


class QueryEntityDetector:
    """Detects entities in user queries for graph expansion.

    Attributes:
        _nlp: Optional spaCy model for NER.
    """

    def __init__(self, nlp: Optional[object] = None) -> None:
        self._nlp = nlp
        self._lock = threading.Lock()

    async def detect(self, query: str) -> list[dict]:
        """Detect entities in a user query.

        Args:
            query: User query string.

        Returns:
            List of detected entity dicts with value and type.
        """
        if not query:
            return []

        if self._nlp is None:
            return self._simple_detect(query)

        try:
            # spaCy nlp() is synchronous — offload to thread pool
            # Lock serializes Cython access to prevent segfaults (spaCy #3690)
            def _run_nlp():
                with self._lock:
                    return self._nlp(query)

            doc = await asyncio.to_thread(_run_nlp)
            entities = []
            seen = set()
            for ent in doc.ents:
                key = (ent.text, ent.label_)
                if key not in seen:
                    seen.add(key)
                    entities.append(
                        {"value": ent.text, "type": ent.label_}
                    )
            return entities
        except Exception as e:
            logger.warning(
                f"entity_detection_failed query_len={len(query)} error={e}"
            )
            return []

    def _simple_detect(self, query: str) -> list[dict]:
        """Simple fallback entity detection using capitalization.

        Args:
            query: User query string.

        Returns:
            List of candidate entity dicts.
        """
        # Basic heuristic: capitalized multi-word sequences
        words = query.split()
        entities = []
        current = []

        for word in words:
            if word[0:1].isupper() and not word.startswith(("What", "How", "Why", "When", "Where", "Who", "Tell", "Can", "Does", "Is", "Are", "The")):
                current.append(word)
            else:
                if len(current) >= 1:
                    name = " ".join(current)
                    entities.append(
                        {"value": name, "type": "UNKNOWN"}
                    )
                current = []

        if current:
            entities.append(
                {"value": " ".join(current), "type": "UNKNOWN"}
            )

        return entities
