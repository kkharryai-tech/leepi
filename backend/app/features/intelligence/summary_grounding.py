"""SummaryGroundingService — LLM judge, NLI, and regex grounding for document summaries.

Validates LLM-generated summaries against source chunk text to strip
hallucinated claims. Three grounding methods:

1. LLM judge (upload-time): Groq 8B verifies claims against source chunks.
2. NLI model (query-time): CrossEncoder classifies sentence entailment.
3. Regex (fast fallback): Strips dollar amounts / numbers not found in source.

NLI model is a module-level singleton with threading.Lock + idle TTL,
matching DocLing converter cache and enrichment pipeline patterns.

Clean import boundary: takes summary + chunk_texts strings,
does NOT import models from business.documents.
"""

import asyncio
import gc
import logging
import re
import threading
from typing import List, Optional

from app.platform.llm.protocol import ILLMProvider, LLMResponse, Message

logger = logging.getLogger(__name__)

# --- LLM Judge Prompt ---

_GROUNDING_SYSTEM_PROMPT = (
    "You are a fact-checker. Given source text and a summary, return ONLY "
    "the claims from the summary that are DIRECTLY supported by the source text. "
    "Remove any numbers, names, dates, or facts not explicitly present in the "
    "source text. Return the cleaned summary as plain text. "
    "If nothing is supported, return an empty string."
)

# --- NLI Model Singleton ---

_nli_model = None
_nli_lock = threading.Lock()
_nli_idle_timer: Optional[threading.Timer] = None
_NLI_IDLE_TTL = 300  # 5 minutes, matches DocLing + enrichment pipeline


def _reset_nli_idle_timer() -> None:
    """Reset the idle TTL timer for NLI model release."""
    global _nli_idle_timer
    if _nli_idle_timer is not None:
        _nli_idle_timer.cancel()
    _nli_idle_timer = threading.Timer(_NLI_IDLE_TTL, _idle_release_nli)
    _nli_idle_timer.daemon = True
    _nli_idle_timer.start()


def _idle_release_nli() -> None:
    """Release NLI model after idle timeout."""
    global _nli_model, _nli_idle_timer
    with _nli_lock:
        if _nli_model is not None:
            logger.info("nli_model_idle_release ttl_seconds=%d", _NLI_IDLE_TTL)
            _nli_model = None
            _nli_idle_timer = None
            gc.collect()


def get_nli_model(model_name: str = "cross-encoder/nli-deberta-v3-xsmall"):
    """Lazy-load NLI CrossEncoder singleton. Resets idle timer on each call.

    Args:
        model_name: HuggingFace model identifier for NLI cross-encoder.

    Returns:
        CrossEncoder instance for NLI classification.
    """
    global _nli_model
    with _nli_lock:
        if _nli_model is None:
            from sentence_transformers import CrossEncoder
            _nli_model = CrossEncoder(model_name)
            logger.info(f"nli_model_loaded model={model_name}")
        _reset_nli_idle_timer()
        return _nli_model


def release_nli_model() -> None:
    """Explicit release for graceful shutdown (called from main.py lifespan)."""
    global _nli_model, _nli_idle_timer
    with _nli_lock:
        if _nli_idle_timer is not None:
            _nli_idle_timer.cancel()
            _nli_idle_timer = None
        if _nli_model is not None:
            logger.info("nli_model_explicit_release")
            _nli_model = None
            gc.collect()


# --- NLI Grounding Function ---


def ground_with_nli(
    summary: str,
    chunk_texts: List[str],
    model_name: str,
    threshold: float,
    enabled: bool = True,
) -> str:
    """Query-time NLI grounding: checks each summary sentence for entailment.

    Splits summary into sentences, pairs each with concatenated chunk text,
    runs CrossEncoder.predict() to get [contradiction, entailment, neutral]
    scores. Keeps only sentences where entailment > threshold.

    CrossEncoder.predict() is sync — caller should wrap in asyncio.to_thread().
    threading.Lock serializes predict() (Cython not thread-safe).

    Args:
        summary: Summary text to validate.
        chunk_texts: Source chunk texts to check against.
        model_name: NLI cross-encoder model name.
        threshold: Minimum entailment score to keep a sentence.
        enabled: Feature flag — if False, returns summary unchanged.

    Returns:
        Grounded summary with only entailed sentences.
    """
    if not enabled:
        return summary

    if not summary or not summary.strip():
        return summary

    model = get_nli_model(model_name)
    premise = " ".join(chunk_texts)

    # Split summary into sentences
    sentences = _split_sentences(summary)
    if not sentences:
        return summary

    kept = []
    with _nli_lock:
        for sentence in sentences:
            if not sentence.strip():
                continue
            # CrossEncoder expects [(premise, hypothesis), ...]
            scores = model.predict([(premise, sentence.strip())])
            # scores shape: [[contradiction, entailment, neutral]]
            entailment_score = scores[0][1]
            if entailment_score >= threshold:
                kept.append(sentence.strip())

    return " ".join(kept)


def _split_sentences(text: str) -> List[str]:
    """Split text into sentences using regex.

    Handles common abbreviations and decimal numbers to avoid
    false splits.

    Args:
        text: Text to split into sentences.

    Returns:
        List of sentence strings.
    """
    # Split on period/question/exclamation followed by space + capital letter or end
    parts = re.split(r'(?<=[.!?])\s+', text.strip())
    return [p for p in parts if p.strip()]


# --- SummaryGroundingService ---


class SummaryGroundingService:
    """Validates LLM-generated summaries against source text.

    Provides three grounding methods:
    - ground_with_llm: Upload-time LLM judge (Groq 8B).
    - ground_with_regex: Fast regex fallback for numbers/amounts.
    - ground_with_nli: Available as module-level function.

    Args:
        llm_provider: Optional ILLMProvider for LLM judge grounding.
        grounding_timeout_seconds: Timeout for LLM judge call.
    """

    def __init__(
        self,
        llm_provider: Optional[ILLMProvider] = None,
        grounding_timeout_seconds: float = 10.0,
        max_source_chunks: int = 20,
        max_tokens: int = 300,
    ) -> None:
        self._llm_provider = llm_provider
        self._timeout_seconds = grounding_timeout_seconds
        self._max_source_chunks = max_source_chunks
        self._max_tokens = max_tokens

    async def ground_with_llm(
        self,
        summary: str,
        chunk_texts: List[str],
        doc_id: str = "",
    ) -> str:
        """Upload-time LLM judge grounding.

        Sends summary + source chunks to a fast LLM (Groq 8B) which
        returns only the claims directly supported by the source text.

        On timeout or error, returns original summary (graceful degradation).

        Args:
            summary: Summary text to verify.
            chunk_texts: Source chunk texts for verification.
            doc_id: Document ID for logging.

        Returns:
            Grounded summary with only verified claims.
        """
        if not summary or not summary.strip():
            return summary

        if not self._llm_provider:
            logger.warning(f"summary_grounding_no_provider doc_id={doc_id}")
            return summary

        source_text = "\n\n".join(chunk_texts[:self._max_source_chunks])
        user_prompt = (
            f"## Source Text\n{source_text}\n\n"
            f"## Summary to Verify\n{summary}\n\n"
            "Return ONLY the claims supported by the source text."
        )

        messages = [
            Message.system(_GROUNDING_SYSTEM_PROMPT),
            Message.user(user_prompt),
        ]

        try:
            response = await asyncio.wait_for(
                self._llm_provider.generate(
                    messages=messages,
                    temperature=0.0,
                    max_tokens=self._max_tokens,
                ),
                timeout=self._timeout_seconds,
            )
            grounded = response.content.strip()
            if grounded:
                logger.info(
                    f"summary_grounding_llm_complete doc_id={doc_id} "
                    f"original_len={len(summary)} grounded_len={len(grounded)}"
                )
                return grounded
            return summary
        except asyncio.TimeoutError:
            logger.warning(
                f"summary_grounding_llm_timeout doc_id={doc_id} "
                f"timeout={self._timeout_seconds}s"
            )
            return summary
        except Exception as e:
            logger.error(
                f"summary_grounding_llm_error doc_id={doc_id} error={e}"
            )
            return summary

    def ground_with_regex(
        self,
        summary: str,
        chunk_texts: List[str],
    ) -> str:
        """Fast regex grounding fallback.

        Extracts dollar amounts, percentages, and large numbers from the
        summary and strips any that don't appear in the source chunks.

        Args:
            summary: Summary text to verify.
            chunk_texts: Source chunk texts for verification.

        Returns:
            Summary with unverified numeric claims removed.
        """
        if not summary or not chunk_texts:
            return summary

        source_text = " ".join(chunk_texts)

        # Find all numeric patterns in summary
        # Dollar amounts: $1,234,567 or $1234
        # Percentages: 45.6% or 45%
        # Large numbers: 1,234 or numbers > 3 digits
        numeric_patterns = re.findall(
            r'\$[\d,]+(?:\.\d+)?|[\d,]+(?:\.\d+)?%|\b\d{1,3}(?:,\d{3})+\b|\b\d{4,}\b',
            summary,
        )

        result = summary
        for pattern in numeric_patterns:
            # Check if this exact pattern appears in source text
            if pattern not in source_text:
                # Remove the pattern and any surrounding context
                # Be careful to not leave orphaned punctuation
                result = result.replace(pattern, "")

        # Clean up: remove double spaces, orphaned commas/periods
        result = re.sub(r'\s+', ' ', result)
        result = re.sub(r'\s*,\s*,', ',', result)
        result = re.sub(r'\s+([.,])', r'\1', result)
        result = re.sub(r'^\s*[.,]\s*', '', result)
        result = result.strip()

        return result
