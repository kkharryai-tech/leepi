"""
Query Rewriter for multi-turn conversation support.

Rewrites ambiguous follow-up queries into standalone search queries
using the LangChain pattern: if history exists, always rewrite.
This ensures the RAG pipeline retrieves relevant context even when
the user's query contains pronouns or references prior messages.
"""

import time
from typing import Dict, List

from app.platform.llm import ILLMProvider, Message
from app.platform.logging import get_logger
from app.platform.observability import traced

logger = get_logger(__name__)

# Max allowed length for a rewritten query
MAX_REWRITE_LENGTH = 500


class QueryRewriter:
    """Rewrites conversational follow-up queries into standalone search queries.

    Uses the LangChain pattern: if chat_history is empty, return query
    unchanged (zero cost). If history exists, always call the LLM to
    produce a standalone query. The LLM returns standalone queries unchanged.

    Attributes:
        _llm_provider: Fast-tier LLM provider for rewriting.
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        max_rewrite_length: int = 500,
        max_turns: int = 3,
        rewrite_max_tokens: int = 150,
    ) -> None:
        """Initialize the query rewriter.

        Args:
            llm_provider: LLM provider for query rewriting (fast tier recommended).
            max_rewrite_length: Max allowed length for rewritten query.
            max_turns: Max recent conversation turns in rewrite context.
            rewrite_max_tokens: Max tokens for LLM rewrite call.
        """
        self._llm_provider = llm_provider
        self._max_rewrite_length = max_rewrite_length
        self._max_turns = max_turns
        self._rewrite_max_tokens = rewrite_max_tokens

    @traced("query_rewriting")
    async def rewrite(
        self,
        query: str,
        chat_history: List[Dict[str, str]],
    ) -> str:
        """Rewrite a query into a standalone search query.

        If no chat history, returns the original query immediately.
        Otherwise, calls the LLM to resolve references and produce
        a self-contained search query.

        Args:
            query: The user's current query.
            chat_history: List of {"role": str, "content": str} dicts.

        Returns:
            Standalone search query (original if no history or on failure).
        """
        start = time.perf_counter()

        try:
            if not chat_history:
                # No history: typo-correction-only prompt
                prompt = (
                    f"Fix any spelling mistakes or typos in this search query. "
                    f"If the query is already correct, return it unchanged.\n"
                    f"Return ONLY the corrected query, nothing else.\n\n"
                    f"Query: \"{query}\""
                )
            else:
                # With history: pronoun resolution + typo correction
                formatted_history = self._format_history(chat_history, max_turns=self._max_turns)
                prompt = (
                    f"Given this conversation:\n{formatted_history}\n\n"
                    f"The user now asks: \"{query}\"\n\n"
                    "Rewrite this as a standalone search query that:\n"
                    "1. Resolves pronouns and references from the conversation\n"
                    "2. Fixes any spelling mistakes or typos\n"
                    "If it's already standalone and correctly spelled, return it unchanged.\n"
                    "Return ONLY the rewritten query, nothing else."
                )

            response = await self._llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._rewrite_max_tokens,
                temperature=0.0,
            )

            rewritten = self._validate_rewrite(query, response.content.strip())
            latency_ms = int((time.perf_counter() - start) * 1000)

            logger.info(
                f"query_rewrite_completed original_len={len(query)} "
                f"rewritten_len={len(rewritten)} latency_ms={latency_ms}"
            )

            return rewritten

        except Exception as e:
            latency_ms = int((time.perf_counter() - start) * 1000)
            logger.warning(f"query_rewrite_failed error={e} latency_ms={latency_ms} using_original=true")
            return query

    def _format_history(
        self,
        chat_history: List[Dict[str, str]],
        max_turns: int = 3,
    ) -> str:
        """Format recent history turns for the LLM prompt.

        Only includes the last max_turns turns (user+assistant pairs)
        to keep the prompt small and focused.

        Args:
            chat_history: Full conversation history.
            max_turns: Max number of turns to include.

        Returns:
            Formatted conversation string.
        """
        # Take last N*2 messages (each turn = user + assistant)
        recent = chat_history[-(max_turns * 2):]

        lines = []
        for msg in recent:
            role = "User" if msg["role"] == "user" else "Assistant"
            lines.append(f"{role}: {msg['content']}")

        return "\n".join(lines)

    def _validate_rewrite(self, original: str, rewritten: str) -> str:
        """Validate the LLM's rewritten query.

        Falls back to original if the rewrite is empty, too long,
        or otherwise invalid.

        Args:
            original: The original user query.
            rewritten: The LLM's rewritten query.

        Returns:
            Validated rewritten query, or original as fallback.
        """
        if not rewritten or not rewritten.strip():
            return original

        if len(rewritten) > self._max_rewrite_length:
            return original

        return rewritten.strip()
