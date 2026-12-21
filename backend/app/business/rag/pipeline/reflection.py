"""
ReflectionService — summarizes context between multi-hop iterations.

Replaces naive truncation (1000 chars) with a dense LLM summary that
preserves ALL key information from retrieved chunks. Tavily-style
"reflections" pattern: linear vs quadratic token growth across hops.

Cost: ~$0.00004 per reflection via Groq 8B (negligible).
"""

from typing import List, Optional

from app.platform.logging import get_logger
from app.platform.llm.protocol import ILLMProvider, Message
from app.business.rag.pipeline.base import RetrievedChunk

logger = get_logger(__name__)

_REFLECTION_PROMPT_TEMPLATE = (
    "Summarize the following retrieved document chunks, focusing on "
    "what they cover relative to the user's question.\n\n"
    "User Question: {query}\n\n"
    "Retrieved Chunks:\n{chunks_text}\n\n"
    "Instructions:\n"
    "- List the key facts, entities, and findings covered\n"
    "- Note what information appears to be MISSING or incomplete\n"
    "- Keep it concise (2-4 sentences)\n"
    "- Do not infer beyond what the chunks state\n\n"
    "Summary:"
)


class ReflectionService:
    """Summarizes retrieved context into dense reflections for multi-hop follow-ups."""

    def __init__(
        self,
        llm_provider: ILLMProvider,
        max_tokens: int = 500,
    ):
        self._llm_provider = llm_provider
        self._max_tokens = max_tokens

    async def reflect_context(
        self,
        chunks: List[RetrievedChunk],
        original_query: str,
    ) -> str:
        """
        Summarize chunks into a dense reflection for follow-up generation.

        Args:
            chunks: Retrieved chunks to summarize
            original_query: The user's original question

        Returns:
            Dense summary string. On error, falls back to truncated chunk text.
        """
        if not chunks:
            return ""

        chunks_text = "\n\n".join(
            f"[{i + 1}] {chunk.content}" for i, chunk in enumerate(chunks)
        )

        prompt = _REFLECTION_PROMPT_TEMPLATE.format(
            query=original_query,
            chunks_text=chunks_text,
        )

        try:
            response = await self._llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._max_tokens,
                temperature=0.1,
            )
            reflection = response.content.strip()
            logger.info(
                f"reflection_generated length={len(reflection)} "
                f"chunks={len(chunks)} query={original_query[:80]}"
            )
            return reflection

        except Exception as e:
            logger.error(f"reflection_failed error={e} — falling back to truncation")
            # Graceful fallback: return truncated chunk text
            fallback = chunks_text[:2000]
            if len(chunks_text) > 2000:
                fallback += "\n... [truncated] ..."
            return fallback
