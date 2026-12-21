"""DocumentIntelligenceService — LLM-powered document summary, vertical, and type detection.

Analyzes document chunks via LLM to produce:
- summary: 2-3 sentence overview
- vertical: free-text industry vertical (e.g., "healthcare", "culinary")
- document_type: free-text document type (e.g., "medical_report", "recipe")

Uses chunk sampling to fit within context window, aggregated entity/keyword
metadata for better classification, and structured JSON parsing with fallback.

Clean import boundary: takes chunk_texts + enrichment_metadata dicts,
does NOT import models from business.documents.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app.features.agents.core.structured_output import extract_json_from_llm_response
from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
from app.platform.config.verticals import DEFAULT_VERTICAL
from app.platform.llm.protocol import ILLMProvider, Message

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a document analyst. Given document excerpts and metadata, "
    "produce a JSON object with exactly these fields:\n"
    '- "summary": 2-3 sentence summary using ONLY facts, names, and numbers '
    "that appear verbatim in the provided excerpts. Do NOT infer, calculate, "
    "or invent any values not explicitly present in the text.\n"
    '- "vertical": a lowercase single word describing the industry/domain '
    "(e.g., healthcare, culinary, architecture, finance, education, music, engineering, legal)\n"
    '- "document_type": a lowercase 1-3 word document type '
    "(e.g., medical_report, recipe, blueprint, invoice, research_paper)\n\n"
    "Return ONLY a JSON object. No other text."
)


@dataclass
class DocumentIntelligenceResult:
    """Result of LLM document intelligence analysis."""

    summary: str
    vertical: str
    document_type: str


class DocumentIntelligenceService:
    """Analyzes documents via LLM to produce summary, vertical, and type.

    Uses chunk sampling to build a context window, sends to LLM,
    parses structured JSON response. Graceful fallback on parse failure.

    Args:
        llm_provider: ILLMProvider instance for generation.
        timeout_seconds: Max seconds for LLM call.
        max_input_chars: Max chars to send to LLM.
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        timeout_seconds: int = 30,
        max_input_chars: int = 12000,
        middle_excerpt_chars: int = 500,
    ) -> None:
        self._llm_provider = llm_provider
        self._timeout_seconds = timeout_seconds
        self._max_input_chars = max_input_chars
        self._middle_excerpt_chars = middle_excerpt_chars

    async def analyze(
        self,
        chunk_texts: List[str],
        enrichment_metadata: List[Dict[str, Any]],
        doc_id: str = "",
    ) -> DocumentIntelligenceResult:
        """Analyze document chunks and produce summary, vertical, and type.

        Args:
            chunk_texts: List of chunk content strings.
            enrichment_metadata: Per-chunk enrichment dicts from _index_chunks().
            doc_id: Document ID for logging.

        Returns:
            DocumentIntelligenceResult with summary, vertical, document_type.

        Raises:
            asyncio.TimeoutError: If LLM call exceeds timeout_seconds.
        """
        if not chunk_texts:
            logger.info(f"document_intelligence_no_chunks doc_id={doc_id}")
            return DocumentIntelligenceResult(
                summary="No content available for analysis.",
                vertical=DEFAULT_VERTICAL,
                document_type="document",
            )

        context = self._build_context(chunk_texts, enrichment_metadata)
        messages = [
            Message.system(_SYSTEM_PROMPT),
            Message.user(context),
        ]

        response = await asyncio.wait_for(
            self._llm_provider.generate(
                messages=messages,
                temperature=0.1,
                max_tokens=300,
            ),
            timeout=self._timeout_seconds,
        )

        result = self._parse_response(response.content, doc_id)
        logger.info(
            f"document_intelligence_complete doc_id={doc_id} "
            f"vertical={result.vertical} type={result.document_type}"
        )
        return result

    def _sample_chunks(self, chunk_texts: List[str]) -> List[str]:
        """Sample chunks for LLM context window.

        Strategy:
        - 5 or fewer chunks: return all
        - >5 chunks: first 3 + last 2 full + up to 20 evenly spaced middle excerpts

        Args:
            chunk_texts: All chunk content strings.

        Returns:
            Sampled subset of chunk texts.
        """
        if len(chunk_texts) <= 5:
            return list(chunk_texts)

        # Bookend chunks (full text)
        first_3 = chunk_texts[:3]
        last_2 = chunk_texts[-2:]

        # Middle chunks (truncated excerpts)
        middle = chunk_texts[3:-2]
        step = max(1, len(middle) // 20)
        excerpt_len = self._middle_excerpt_chars
        middle_samples = [m[:excerpt_len] for m in middle[::step]][:20]

        return first_3 + middle_samples + last_2

    def _build_context(
        self,
        chunk_texts: List[str],
        enrichment_metadata: List[Dict[str, Any]],
    ) -> str:
        """Build LLM user prompt from sampled chunks and aggregated metadata.

        Args:
            chunk_texts: All chunk content strings.
            enrichment_metadata: Per-chunk enrichment dicts.

        Returns:
            Formatted context string for LLM user message.
        """
        sampled = self._sample_chunks(chunk_texts)

        # Aggregate entity/keyword metadata
        aggregated = EnrichmentClassifier.aggregate_chunk_metadata(enrichment_metadata)

        parts = ["## Document Excerpts\n"]
        char_count = 0
        for i, text in enumerate(sampled):
            remaining = self._max_input_chars - char_count - 200  # Reserve for metadata
            if remaining <= 0:
                break
            truncated = text[:remaining]
            parts.append(f"[Chunk {i + 1}]: {truncated}\n")
            char_count += len(truncated)

        # Add aggregated metadata
        entities = []
        keywords = aggregated.get("keywords", [])
        for key, val in aggregated.items():
            if key.startswith("entities_") and isinstance(val, list) and val:
                entity_type = key.replace("entities_", "")
                entities.extend(f"{entity_type}: {v}" for v in val[:5])

        if entities:
            parts.append(f"\n## Detected Entities\n{', '.join(entities[:20])}\n")
        if keywords:
            parts.append(f"\n## Keywords\n{', '.join(keywords[:15])}\n")

        return "".join(parts)

    def _parse_response(self, content: str, doc_id: str) -> DocumentIntelligenceResult:
        """Parse LLM JSON response with fallback on failure.

        Args:
            content: Raw LLM response text.
            doc_id: Document ID for logging.

        Returns:
            Parsed or fallback DocumentIntelligenceResult.
        """
        try:
            json_str = extract_json_from_llm_response(content)
            if json_str:
                data = json.loads(json_str)
                return DocumentIntelligenceResult(
                    summary=str(data.get("summary", ""))[:500],
                    vertical=str(data.get("vertical", DEFAULT_VERTICAL)).lower().strip()[:50],
                    document_type=str(data.get("document_type", "document")).lower().strip()[:50],
                )
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning(f"document_intelligence_parse_fallback doc_id={doc_id} error={e}")

        # Fallback: use raw content as summary
        return DocumentIntelligenceResult(
            summary=content[:500] if content else "Document analysis could not be completed.",
            vertical=DEFAULT_VERTICAL,
            document_type="document",
        )
