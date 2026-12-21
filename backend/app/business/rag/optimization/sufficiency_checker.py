"""
Sufficiency Checker for Multi-Hop RAG.

Determines if retrieved context is sufficient to answer the query.
Used to decide if additional retrieval hops are needed.
"""

from typing import Dict, List, Any
import json
from app.platform.llm import ILLMProvider, Message
from app.platform.logging import get_logger
from app.platform.observability import traced

logger = get_logger(__name__)


class SufficiencyChecker:
    """
    Determines if retrieved context is sufficient to answer a query.

    Used by Multi-Hop strategy to decide if more retrieval rounds are needed.

    Example:
        checker = SufficiencyChecker(llm_provider)

        result = await checker.check_sufficiency(
            query="How did San Jose transform from agriculture to tech?",
            context="San Jose was known as Valley of Heart's Delight...",
        )

        if result["is_sufficient"]:
            # Stop hopping, synthesize answer
        else:
            # Generate follow-up query based on missing_info
            missing = result["missing_info"]
            # ["tech boom timeline", "key companies"]
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        sufficiency_max_tokens: int = 200,
        preview_chars: int = 2000,
    ):
        """
        Initialize sufficiency checker.

        Args:
            llm_provider: LLM provider for sufficiency evaluation
            sufficiency_max_tokens: Max tokens for LLM sufficiency evaluation
            preview_chars: Context preview truncation chars
        """
        self.llm_provider = llm_provider
        self._sufficiency_max_tokens = sufficiency_max_tokens
        self._preview_chars = preview_chars

    @traced("sufficiency_check")
    async def check_sufficiency(
        self,
        query: str,
        context: str,
        previous_queries: List[str] = None,
    ) -> Dict[str, Any]:
        """
        Check if context is sufficient to answer query.

        Args:
            query: Original user question
            context: Retrieved context from RAG
            previous_queries: List of previous follow-up queries (if any)

        Returns:
            {
                "is_sufficient": bool,
                "confidence": float,
                "missing_info": List[str],  # What's missing
                "reasoning": str
            }
        """
        previous_queries = previous_queries or []

        # Build prompt
        prompt = self._build_sufficiency_prompt(
            query=query,
            context=context,
            previous_queries=previous_queries,
        )

        try:
            response = await self.llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._sufficiency_max_tokens,
                temperature=0.0,  # Deterministic evaluation
            )

            # Parse JSON response
            response_text = response.content.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            result = json.loads(response_text)

            logger.info(
                "sufficiency_check_completed",
                query=query[:100],
                is_sufficient=result.get("is_sufficient", True),
                confidence=result.get("confidence", 0.5),
                missing_count=len(result.get("missing_info", [])),
            )

            return {
                "is_sufficient": result.get("is_sufficient", True),
                "confidence": result.get("confidence", 0.5),
                "missing_info": result.get("missing_info", []),
                "reasoning": result.get("reasoning", "Sufficiency check completed"),
            }

        except Exception as e:
            logger.error(
                "sufficiency_check_failed",
                query=query[:100],
                error=str(e),
                exc_info=True,
            )

            # Conservative: assume sufficient to avoid infinite loops
            return {
                "is_sufficient": True,
                "confidence": 0.5,
                "missing_info": [],
                "reasoning": f"Check failed, assuming sufficient to prevent infinite loops: {str(e)}"
            }

    def _build_sufficiency_prompt(
        self,
        query: str,
        context: str,
        previous_queries: List[str],
    ) -> str:
        """
        Build LLM prompt for sufficiency evaluation.

        Args:
            query: User question
            context: Retrieved context
            previous_queries: Previous follow-up queries

        Returns:
            Formatted prompt
        """
        # Truncate context if too long
        context_preview = context[:self._preview_chars]
        if len(context) > self._preview_chars:
            context_preview += "\n... [truncated] ..."

        # Build previous queries section
        previous_section = ""
        if previous_queries:
            previous_section = f"\n\nPrevious Follow-up Queries:\n"
            for i, pq in enumerate(previous_queries, 1):
                previous_section += f"{i}. {pq}\n"

        prompt = f"""You are evaluating if the provided context is sufficient to answer the user's question.

User Question: "{query}"

Retrieved Context:
{context_preview}{previous_section}

Evaluate:
1. Can this context FULLY answer the question?
2. What specific information is missing (if any)?
3. Should we retrieve more context?

Guidelines:
- Mark as sufficient if context contains the core answer, even if not exhaustive
- Mark as insufficient only if critical information is clearly missing
- Avoid infinite loops: if we've already done 2+ follow-ups, be lenient

Respond ONLY with valid JSON (no markdown, no extra text):
{{
    "is_sufficient": true|false,
    "confidence": 0.0-1.0,
    "missing_info": ["what's missing 1", "what's missing 2"],
    "reasoning": "brief explanation (1 sentence)"
}}"""

        return prompt
