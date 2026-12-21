"""Pure retrieval quality metrics: MRR, NDCG, Hit Rate@K, Recall@K.

No LLM calls, no external dependencies — just math.
Used by ragas_benchmark.py for inline evaluation during query execution.

When the ground truth is too short to extract meaningful key terms (e.g. yes/no
answers common in MultiHop-RAG), the metrics fall back to using the *question*
text for relevance assessment.  A relevant chunk is one that addresses the
question, so this fallback is semantically correct.

Reference:
    - MRR: Craswell (2009), Mean Reciprocal Rank
    - NDCG: Järvelin & Kekäläinen (2002), Cumulated Gain-Based Evaluation
    - TREC Evaluation Measures: https://trec.nist.gov/pubs/trec16/appendices/measures06.pdf
"""

import math
import re
from typing import Optional

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "of", "in", "to",
    "and", "for", "it", "on", "at", "by", "with", "as", "that",
    "this", "from", "or", "its", "has", "had", "be", "been", "being",
    "have", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "shall", "can", "not", "no", "but", "if", "so",
    "than", "too", "very", "just", "about", "also", "then", "into",
    "over", "such", "only", "other", "more", "some", "any", "all",
    "each", "every", "both", "few", "most", "own", "same", "which",
    "who", "whom", "what", "when", "where", "why", "how", "there",
    "here", "out", "up", "down", "off", "between", "through", "during",
    "before", "after", "above", "below", "under", "again", "further",
    "once", "these", "those", "they", "them", "their", "he", "she",
    "him", "her", "his", "we", "us", "our", "you", "your", "my",
})

_WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

# Minimum key terms needed for meaningful keyword-overlap relevance.
# Below this threshold, fall back to question text.
_MIN_KEY_TERMS = 3


def extract_key_terms(text: str) -> set[str]:
    """Extract meaningful terms from text, removing stopwords and punctuation."""
    words = set(_WORD_RE.findall(text.lower()))
    return words - STOPWORDS


def _resolve_key_terms(ground_truth: str, question: Optional[str] = None) -> set[str]:
    """Return key terms for relevance assessment, falling back to question text.

    When the ground truth produces fewer than _MIN_KEY_TERMS (e.g. "yes", "no",
    single-word answers), the question text provides much better signal for
    deciding which chunks are relevant.
    """
    gt_terms = extract_key_terms(ground_truth)
    if len(gt_terms) >= _MIN_KEY_TERMS or not question:
        return gt_terms
    q_terms = extract_key_terms(question)
    return q_terms if q_terms else gt_terms


def chunk_relevance_score(chunk_text: str, key_terms: set[str]) -> float:
    """Fraction of key_terms found in chunk_text. Returns 0.0-1.0."""
    if not key_terms:
        return 0.0
    chunk_words = set(_WORD_RE.findall(chunk_text.lower()))
    overlap = key_terms & chunk_words
    return len(overlap) / len(key_terms)


def chunk_is_relevant(chunk_text: str, key_terms: set[str], threshold: float = 0.3) -> bool:
    """A chunk is relevant if it contains >= threshold fraction of key terms."""
    return chunk_relevance_score(chunk_text, key_terms) >= threshold


def compute_mrr(contexts: list[str], ground_truth: str, question: Optional[str] = None) -> float:
    """Mean Reciprocal Rank for a single query.

    Finds the rank of the first relevant chunk and returns 1/rank.
    Returns 0.0 if no relevant chunk found.
    Falls back to question text when ground_truth is too short.
    """
    if not contexts or not ground_truth:
        return 0.0

    key_terms = _resolve_key_terms(ground_truth, question)
    if not key_terms:
        return 0.0

    for i, chunk in enumerate(contexts):
        if chunk_is_relevant(chunk, key_terms):
            return 1.0 / (i + 1)
    return 0.0


def compute_ndcg(contexts: list[str], ground_truth: str, question: Optional[str] = None) -> float:
    """Normalized Discounted Cumulative Gain for a single query.

    Uses binary relevance (1 if relevant, 0 if not).
    Compares actual ranking against ideal ranking (all relevant first).
    Falls back to question text when ground_truth is too short.
    """
    if not contexts or not ground_truth:
        return 0.0

    key_terms = _resolve_key_terms(ground_truth, question)
    if not key_terms:
        return 0.0

    # Compute relevance for each chunk position
    relevances = [1.0 if chunk_is_relevant(chunk, key_terms) else 0.0 for chunk in contexts]

    # DCG: sum of rel_i / log2(i + 2) for i in 0..n-1 (position 1-indexed in log)
    dcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(relevances))

    if dcg == 0.0:
        return 0.0

    # IDCG: ideal ordering (all 1s first, then 0s)
    ideal = sorted(relevances, reverse=True)
    idcg = sum(rel / math.log2(i + 2) for i, rel in enumerate(ideal))

    if idcg == 0.0:
        return 0.0

    return dcg / idcg


def compute_hit_rate_at_k(contexts: list[str], ground_truth: str, k: int, question: Optional[str] = None) -> float:
    """Binary: 1.0 if any of top-k chunks is relevant, else 0.0."""
    if not contexts or not ground_truth or k <= 0:
        return 0.0

    key_terms = _resolve_key_terms(ground_truth, question)
    if not key_terms:
        return 0.0

    for chunk in contexts[:k]:
        if chunk_is_relevant(chunk, key_terms):
            return 1.0
    return 0.0


def compute_recall_at_k(contexts: list[str], ground_truth: str, k: int, question: Optional[str] = None) -> float:
    """Fraction of key terms found in top-k chunks combined.

    Uses ground_truth terms when sufficient, falls back to question terms.
    """
    if not contexts or not ground_truth or k <= 0:
        return 0.0

    key_terms = _resolve_key_terms(ground_truth, question)
    if not key_terms:
        return 0.0

    # Combine all words from top-k chunks
    combined_words: set[str] = set()
    for chunk in contexts[:k]:
        combined_words.update(_WORD_RE.findall(chunk.lower()))

    found = key_terms & combined_words
    return len(found) / len(key_terms)


def used_question_fallback(ground_truth: str, question: Optional[str] = None) -> bool:
    """Return True if metrics would use question text instead of ground_truth."""
    if not question:
        return False
    gt_terms = extract_key_terms(ground_truth)
    return len(gt_terms) < _MIN_KEY_TERMS and bool(extract_key_terms(question))


def compute_all_retrieval_metrics(
    contexts: list[str],
    ground_truth: str,
    k_values: Optional[list[int]] = None,
    question: Optional[str] = None,
) -> dict[str, float]:
    """Compute all retrieval metrics for a single query.

    Args:
        contexts: Retrieved chunk texts in ranked order.
        ground_truth: Expected answer text.
        k_values: K values for Hit Rate@K and Recall@K.
        question: Original query text. Used for relevance assessment when
            ground_truth is too short (e.g. "yes"/"no") to extract key terms.

    Returns flat dict with keys: mrr, ndcg, hit_rate_at_1, ...,
        plus ``question_fallback`` (bool) indicating whether the question text
        was used instead of ground_truth for relevance scoring.
    """
    if k_values is None:
        k_values = [1, 3, 5, 10]

    result: dict[str, float | bool] = {
        "mrr": compute_mrr(contexts, ground_truth, question),
        "ndcg": compute_ndcg(contexts, ground_truth, question),
        "question_fallback": used_question_fallback(ground_truth, question),
    }

    for k in k_values:
        result[f"hit_rate_at_{k}"] = compute_hit_rate_at_k(contexts, ground_truth, k, question)
        result[f"recall_at_{k}"] = compute_recall_at_k(contexts, ground_truth, k, question)

    return result
