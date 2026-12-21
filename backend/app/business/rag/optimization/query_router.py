"""
Query Router for RAG Strategy Selection.

Automatically determines optimal RAG strategy based on query complexity:
- Simple queries → SimpleRAGStrategy
- Comparison queries → SubQuestionStrategy (parallel decomposition)
- Complex/vague queries → MultiHopStrategy (iterative deepening)

Uses hybrid 2-tier approach:
- spaCy POS + structural regex classification (~13MB, ~1-3ms)
- LLM fallback for ambiguous cases (~200ms)
"""

from typing import Any, Dict, List, Optional
import re
import json
import threading
import time
from cachetools import TTLCache
from app.platform.llm import ILLMProvider, Message
from app.platform.logging import get_logger
from app.platform.observability import traced
from app.platform.config import get_settings

logger = get_logger(__name__)

# ---------- spaCy POS singleton ----------
_spacy_lock = threading.Lock()
_spacy_nlp = None
_spacy_last_used: float = 0.0
_spacy_idle_timer: Optional[threading.Timer] = None
_SPACY_IDLE_TTL = 300  # seconds


def _release_spacy() -> None:
    """Release spaCy model after idle TTL (called by daemon Timer)."""
    global _spacy_nlp, _spacy_idle_timer
    with _spacy_lock:
        if _spacy_nlp is not None:
            elapsed = time.monotonic() - _spacy_last_used
            if elapsed >= _SPACY_IDLE_TTL:
                logger.info("query_router_spacy_released", idle_seconds=int(elapsed))
                _spacy_nlp = None
                _spacy_idle_timer = None


def _get_spacy():
    """Load or return cached spaCy en_core_web_sm singleton (POS + NER only)."""
    global _spacy_nlp, _spacy_last_used, _spacy_idle_timer

    with _spacy_lock:
        _spacy_last_used = time.monotonic()

        # Reset idle timer
        if _spacy_idle_timer is not None:
            _spacy_idle_timer.cancel()
        _spacy_idle_timer = threading.Timer(_SPACY_IDLE_TTL, _release_spacy)
        _spacy_idle_timer.daemon = True
        _spacy_idle_timer.start()

        if _spacy_nlp is not None:
            return _spacy_nlp

        t0 = time.monotonic()
        import spacy
        _spacy_nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        load_ms = (time.monotonic() - t0) * 1000

        # ── Version guard ────────────────────────────────────────────
        # Metadata query filters depend on the API's en_core_web_sm
        # producing the SAME entity labels as the celery-worker's copy.
        # Both Dockerfiles pin the same version, but if someone rebuilds
        # one without the other, this check catches the drift at startup.
        from app.platform.constants.ner_labels import SPACY_CORE_MODEL_VERSION
        actual_version = _spacy_nlp.meta.get("version", "unknown")
        if actual_version != SPACY_CORE_MODEL_VERSION:
            logger.warning(
                f"query_router_spacy_version_mismatch "
                f"expected={SPACY_CORE_MODEL_VERSION} "
                f"actual={actual_version} "
                f"metadata_filters_may_produce_incorrect_results"
            )

        logger.info("query_router_spacy_loaded", load_ms=f"{load_ms:.0f}", version=actual_version)

        return _spacy_nlp


# ─────────────────────────────────────────────────────────────────────
# Metadata Query Filter Extraction
#
# Extracts named entities from the user's query using the SAME spaCy
# en_core_web_sm model that's already loaded for comparison detection.
# Builds a dict of {normalized_type: [values]} that can be converted
# to Qdrant payload pre-filters.
#
# WHY THIS WORKS:
#   - The enrichment pipeline (celery-worker) stores entities in Qdrant
#     payloads as `entities_{normalized_type}` (e.g., entities_organization).
#   - This function uses the SAME NER_LABEL_MAP from platform/constants/
#     to normalize spaCy labels → the same type names.
#   - So when we filter `entities_organization CONTAINS "TechCrunch"`,
#     it matches the exact value stored during enrichment.
#
# WHY ONLY CORE TYPES:
#   - API workers load only en_core_web_sm (13MB, OntoNotes 18 types).
#   - Domain models (medical, financial, etc.) run on celery-worker only.
#   - If a query mentions "diabetes" (a disease entity), en_core_web_sm
#     won't detect it → no filter is built → falls back to pure semantic
#     search (same as today, no regression).
#   - The types that MATTER for filtering (ORG, PERSON, DATE, GPE) are
#     all in en_core_web_sm's OntoNotes types.
#
# SAFETY:
#   - Feature-flagged: enable_metadata_query_filters (default False)
#   - If NER finds nothing → empty dict → no filter → same as today
#   - If filter is too aggressive (0 results from Qdrant), the search
#     service falls back to unfiltered search (handled in retriever.py)
# ─────────────────────────────────────────────────────────────────────


def extract_metadata_filters(query: str) -> Dict[str, List[str]]:
    """Extract named entities from a query for Qdrant metadata pre-filtering.

    Uses the same en_core_web_sm model and NER_LABEL_MAP as the enrichment
    pipeline to ensure extracted entity values match Qdrant payload keys.

    Args:
        query: The user's raw query text.

    Returns:
        Dict mapping normalized entity type → list of entity values.
        Example: {"organization": ["TechCrunch"], "date": ["October 2023"]}
        Empty dict if feature is disabled or no filterable entities found.
    """
    # ── Gate: feature flag ────────────────────────────────────────────
    settings = get_settings()
    if not settings.enable_metadata_query_filters:
        return {}

    if not query or not query.strip():
        return {}

    # ── Run NER on query using the already-loaded spaCy model ─────────
    # _get_spacy() returns the cached en_core_web_sm singleton.
    # It's the same model used for comparison detection (~1-3ms).
    nlp = _get_spacy()
    doc = nlp(query)

    # ── Import shared label map (single source of truth) ──────────────
    # This is the SAME map used by SpacyNERAdapter in the enrichment
    # pipeline. Importing (not copying) guarantees they stay in sync.
    from app.platform.constants.ner_labels import (
        NER_LABEL_MAP,
        FILTERABLE_ENTITY_TYPES,
    )

    # ── Extract entities and normalize labels ─────────────────────────
    entities: Dict[str, List[str]] = {}
    seen: set = set()  # Deduplicate (type, lowercase_value) pairs

    for ent in doc.ents:
        # Normalize the spaCy label using the shared map.
        # Example: "ORG" → "organization", "DATE" → "date"
        normalized_type = NER_LABEL_MAP.get(ent.label_)
        if normalized_type is None:
            # Unknown label — skip (shouldn't happen with en_core_web_sm)
            continue

        # Only filter on types that meaningfully narrow search results.
        # "cardinal" (numbers) and "ordinal" would match too many chunks.
        if normalized_type not in FILTERABLE_ENTITY_TYPES:
            continue

        value = ent.text.strip()
        if not value:
            continue

        # Deduplicate: same entity mentioned multiple times in query
        dedup_key = (normalized_type, value.lower())
        if dedup_key in seen:
            continue
        seen.add(dedup_key)

        entities.setdefault(normalized_type, []).append(value)

    if entities:
        logger.info(
            f"metadata_filter_extracted "
            f"query_length={len(query)} "
            f"entities={{{', '.join(f'{k}={v}' for k, v in entities.items())}}}"
        )

    return entities


# ---------- Structural regex patterns for comparison detection ----------
_COMPARISON_PATTERNS = [
    # Comparative adjective/adverb + than/or
    r"\b(more|less|larger|smaller|faster|slower|better|worse|higher|lower|greater|fewer|longer|shorter|bigger|taller|deeper|wider|closer|further|easier|harder|stronger|weaker)\b.{0,30}\b(than|or)\b",
    # Implicit comparison phrases
    r"\b(in common|both|each|either|neither|same as)\b",
    # "which" + alternatives
    r"\bwhich\b.{0,50}\b(or|,)\b",
    # Superlative + set reference
    r"\b(most|least|biggest|smallest|longest|shortest|tallest|fastest|slowest|highest|lowest|best|worst)\b.{0,20}\b(of|among|between)\b",
    # Decision/preference
    r"\b(should|prefer|recommend)\b.{0,30}\b(or)\b",
    # Explicit comparison keywords
    r"\b(compare|contrast|differ|versus|vs\.?)\b",
    r"\b(pros and cons|advantages and disadvantages|strengths and weaknesses|tradeoffs|trade-offs)\b",
    r"\b(difference between|differences between|similar to|similarities)\b",
]

# Pre-compiled for performance
_COMPILED_COMPARISON = [re.compile(p) for p in _COMPARISON_PATTERNS]

# ---------- SmartCards format intent detection ----------
_FORMAT_INTENT_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(
        r"\b(compare|comparison|versus|vs\.?|differ(?:ences?|ent|s)?(?:\s+between)?|"
        r"pros and cons|advantages|disadvantages|strengths and weaknesses)\b", re.I,
    ), "table"),
    (re.compile(
        r"\b(list\s|enumerate|all the\b|name all|give me all|"
        r"top \d+|steps to|key (?:points|features|takeaways))\b", re.I,
    ), "list"),
    (re.compile(
        r"\b(timeline|chronolog|history of|evolution of|sequence of events|"
        r"over time|milestones|when did .+ happen)\b", re.I,
    ), "timeline"),
    (re.compile(
        r"\b(how (?:much|many)|percentage|rate\b|score\b|total\b|count\b|"
        r"statistic|average|median|number of)\b", re.I,
    ), "metric"),
    (re.compile(
        r"\b(trend|growth|distribution|breakdown|proportion|share of|"
        r"split\b|over the (?:year|month|quarter)|quarterly|monthly)\b", re.I,
    ), "chart"),
]


class QueryRouter:
    """
    Automatically determines optimal RAG strategy + optimization techniques.

    Query Complexity Categories:
    - SIMPLE: Short factual questions (What is X? Who is Y?)
    - MULTI_TERM: Multiple concepts connected by AND/OR
    - COMPARISON: Comparison/multi-faceted queries (Compare X and Y, Differences between)
    - COMPLEX: Causal/analytical requiring reasoning (How/Why/Explain)
    - VAGUE: Ambiguous or underspecified (pronouns, very short)

    Strategy Recommendations:
    - Simple/Multi-term → SimpleRAGStrategy
    - Comparison → SubQuestionStrategy (parallel decomposition)
    - Complex/Vague → MultiHopStrategy (iterative deepening)

    Example:
        router = QueryRouter(llm_provider)

        # Classify query
        result = await router.route("How did San Jose become tech hub?")
        # Returns:
        # {
        #     "complexity": "complex",
        #     "strategy": "multi_hop",
        #     "enable_expansion": True,
        #     "enable_hyde": True,
        #     "confidence": 0.85,
        #     "reasoning": "Causal question → needs multi-step reasoning"
        # }
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        use_llm_fallback: bool = True,
        confidence_threshold: float = 0.9,
        vague_word_threshold: int = 3,
        simple_word_threshold: int = 10,
        classify_max_tokens: int = 150,
    ):
        self.llm_provider = llm_provider
        self.use_llm_fallback = use_llm_fallback
        self.confidence_threshold = confidence_threshold
        self._vague_word_threshold = vague_word_threshold
        self._simple_word_threshold = simple_word_threshold
        self._classify_max_tokens = classify_max_tokens
        self._cache: TTLCache = TTLCache(maxsize=10000, ttl=3600)

    @traced("query_routing")
    async def route(self, query: str) -> Dict[str, Any]:
        """
        Main routing method - returns complete routing decision.

        Uses 2-tier hybrid: spaCy+structural → LLM fallback.
        """
        # Check cache first
        cache_key = query.lower().strip()
        if cache_key in self._cache:
            logger.info("query_router_cache_hit", query=query)
            return self._cache[cache_key]

        # STAGE 1: spaCy + structural classification
        rule_result = self._classify_spacy_based(query)

        if rule_result["confidence"] >= self.confidence_threshold:
            result = rule_result
        elif self.use_llm_fallback:
            # STAGE 2: LLM fallback
            logger.info(
                "query_router_llm_fallback",
                query=query,
                rule_confidence=rule_result["confidence"],
            )
            result = await self._classify_llm_based(query)
        else:
            result = rule_result

        # Detect structured output format intent (regex only, ~0.1ms)
        result["format_hint"] = self._detect_format_intent(query)

        # Cache result
        self._cache[cache_key] = result

        logger.info(
            "query_routed",
            query=query,
            complexity=result["complexity"],
            strategy=result["strategy"],
            expansion=result["enable_expansion"],
            hyde=result["enable_hyde"],
            confidence=result["confidence"],
            format_hint=result["format_hint"],
        )

        return result

    def _classify_spacy_based(self, query: str) -> Dict[str, Any]:
        """
        Classify query into 5 types: simple, complex, comparison, vague, meta.

        Flow: META fast-path → spaCy POS → regex patterns → low-confidence default (→ LLM fallback).
        """
        query_lower = query.lower().strip()
        word_count = len(query_lower.split())

        # ── META fast-path — MUST be BEFORE the VAGUE check ──────
        # Rationale: "list my documents" (3w) and "show failed documents" (3w)
        # would otherwise hit the VAGUE check (word_count ≤ 3, confidence 0.9 ≥ threshold)
        # and skip the LLM fallback entirely, going straight to multi_hop RAG.
        # Inserting META first intercepts these before VAGUE fires.
        #
        # Narrow doc_nouns: excludes "report", "analysis", "page" to avoid false
        # positives on content queries like "What does the Q4 report say?".
        _doc_nouns = {
            "document", "documents", "file", "files", "doc", "docs",
            "pdf", "pdfs", "upload", "uploads", "folder", "folders",
        }
        lower_tokens = set(query_lower.split())
        has_doc_noun = bool(lower_tokens & _doc_nouns)

        if has_doc_noun:
            # Exclude imperative action verbs — "process my files", "upload a new document"
            # are commands, not collection queries.
            _action_verbs = {
                "process", "upload", "delete", "remove", "create", "add", "update",
                "edit", "move", "copy", "share", "rename", "convert", "merge", "split",
                "download", "export", "import", "open", "send", "attach", "compress",
            }
            first_word = query_lower.split()[0] if query_lower.split() else ""
            if first_word not in _action_verbs:
                has_my = (
                    "my" in lower_tokens
                    or "mine" in lower_tokens
                    or "i have" in query_lower
                    or "i've" in query_lower
                    or "i uploaded" in query_lower
                    or "i added" in query_lower
                )
                has_count_intent = (
                    "how many" in query_lower
                    or "how much" in query_lower
                    or "total" in query_lower
                    or "number of" in query_lower
                    or "count" in lower_tokens
                )
                has_status_intent = bool(
                    lower_tokens & {"failed", "processing", "pending", "completed", "ready"}
                )
                has_stats_intent = any(
                    s in query_lower for s in ("statistics", "stats", "storage", "usage", "size")
                )
                # List-intent words: "list" or "show" combined with a doc noun signals a
                # collection query — BUT exclude "the" (definite article pointing to a
                # specific content item: "show the upload process", "show the analysis").
                # "list all documents" / "show me my files" → META.
                # "show the upload process" → NOT META (the = content reference).
                has_list_intent = first_word in {"list", "show"} and "the" not in lower_tokens
                # Recent-intent: "recently", "latest", "newest" etc. combined with doc noun.
                has_recent_intent = bool(
                    lower_tokens & {"recently", "latest", "newest", "last", "recent"}
                )
                if (has_my or has_count_intent or has_status_intent or has_stats_intent
                        or has_list_intent or has_recent_intent):
                    return self._result(
                        "meta", 0.9,
                        "Collection query: possession/count/status/stats/list/recent pattern",
                    )
            else:
                # Action verb as first word → force SIMPLE with high confidence so the
                # LLM fallback is never called and can't misclassify as META.
                return self._result(
                    "simple", 0.9,
                    "Imperative command with doc noun — not a collection query",
                )

        # Storage/stats queries without doc noun — e.g. "storage usage", "how much storage am I using".
        # Require storage/stats word AND (self-reference OR ≤2-word standalone query).
        # ≤2-word guard prevents "cloud storage system" (content) from firing.
        if not has_doc_noun:
            _has_storage = any(
                s in query_lower for s in ("storage", "statistics", "stats", "usage")
            )
            _has_self_ref = (
                "my" in lower_tokens
                or "i am" in query_lower
                or "am i" in query_lower
                or "do i" in query_lower
                or "i'm" in query_lower
            )
            if _has_storage and (_has_self_ref or word_count <= 2):
                return self._result("meta", 0.9, "Storage/stats collection query without explicit doc noun")

        # ── Tier 1: spaCy ──────────────────────────────────────────

        # VAGUE: Very short queries
        if word_count <= self._vague_word_threshold:
            return self._result("vague", 0.9, f"Short query (≤{self._vague_word_threshold} words)")

        # COMPARISON: POS scoring (comparative/superlative tags, dual entities)
        spacy_result = self._classify_spacy_comparison(query, query_lower)
        if spacy_result is not None:
            return spacy_result

        # ── Tier 2: Regex ──────────────────────────────────────────

        # COMPARISON: Structural patterns ("vs", "compare", "pros and cons")
        for pattern in _COMPILED_COMPARISON:
            if pattern.search(query_lower):
                return self._result("comparison", 0.85, "Structural comparison pattern")

        # COMPLEX: Causal/analytical indicators
        causal_indicators = [
            "how did", "how was ", "how were ",
            "why is", "why did", "why does", "why do",
            "why was", "why were", "why has ", "why have ",
            "explain how", "explain why", "how does", "how do",
            "what went wrong", "what caused", "what led to",
            "what drove", "relationship between",
            "led to", "resulted in", "contributed to",
        ]
        for indicator in causal_indicators:
            if indicator in query_lower:
                return self._result("complex", 0.85, f"Causal indicator: '{indicator}'")

        # SIMPLE: Short factual questions
        simple_patterns = [
            r"^what is ", r"^who is ", r"^when was ", r"^when is ",
            r"^where is ", r"^define ", r"^what are ", r"^who are ",
            r"^how much ", r"^how many ", r"^how fast ",
            r"^how large ", r"^how long ", r"^how often ",
            r"^how old ", r"^how tall ", r"^how far ",
        ]
        if word_count <= self._simple_word_threshold:
            for pattern in simple_patterns:
                if re.match(pattern, query_lower):
                    return self._result("simple", 0.95, "Factual question pattern")

        # VAGUE: Pronouns or underspecified references
        vague_words = {"it", "this", "that", "they", "those", "these", "he", "she", "him", "her", "them"}
        if any(w in vague_words for w in query_lower.split()):
            return self._result("vague", 0.85, "Contains pronouns")

        vague_phrases = ["the thing", "the other one", "more details", "more about",
                         "tell me more", "from yesterday", "elaborate on that"]
        if any(p in query_lower for p in vague_phrases):
            return self._result("vague", 0.85, "Underspecified reference")

        # DEFAULT: Low confidence → triggers LLM fallback
        return self._result("simple", 0.6, "Unclear → LLM fallback")

    @staticmethod
    def _result(complexity: str, confidence: float, reasoning: str) -> Dict[str, Any]:
        """Build classification result. 4 types → strategy mapping."""
        strategy_map = {
            "simple": ("simple", False, False),
            "complex": ("multi_hop", True, True),
            "comparison": ("sub_question", False, False),
            "vague": ("multi_hop", True, True),
            "meta": ("simple", False, False),  # intercepted by orchestrator before RAG
        }
        strategy, expansion, hyde = strategy_map[complexity]
        return {
            "complexity": complexity,
            "strategy": strategy,
            "enable_expansion": expansion,
            "enable_hyde": hyde,
            "confidence": confidence,
            "reasoning": reasoning,
            "format_hint": None,
        }

    @staticmethod
    def _detect_format_intent(query: str) -> Optional[str]:
        """Detect structured output format intent from query text.

        Returns a format hint string (table, list, timeline, metric, chart)
        or None if no structured format is appropriate.
        """
        query_lower = query.lower().strip()
        for pattern, hint in _FORMAT_INTENT_PATTERNS:
            if pattern.search(query_lower):
                return hint
        return None

    def _classify_spacy_comparison(self, query: str, query_lower: str) -> Optional[Dict[str, Any]]:
        """Detect comparison queries using spaCy POS tags + named entity patterns.

        Scoring:
        - Comparative POS (JJR/RBR): +2  ("larger", "more east")
        - Superlative POS (JJS/RBS): +1  ("fastest", "best")
        - Dual named entities + and/or: +1
        - Implicit phrases (in common, both): +1
        - Score >= 2 → comparison
        """
        try:
            nlp = _get_spacy()
            doc = nlp(query)
        except (OSError, ImportError) as e:
            logger.warning(f"query_router_spacy_unavailable error={e}")
            return None

        score = 0
        reasons = []

        # Signal 1a: Comparative POS tags (JJR = adjective, RBR = adverb)
        comparative_tags = {"JJR", "RBR"}
        comp_tokens = [t.text for t in doc if t.tag_ in comparative_tags]
        if comp_tokens:
            score += 2
            reasons.append(f"comparative: {comp_tokens}")

        # Signal 1b: Superlative POS tags (JJS = adjective, RBS = adverb)
        superlative_tags = {"JJS", "RBS"}
        sup_tokens = [t.text for t in doc if t.tag_ in superlative_tags]
        if sup_tokens:
            score += 1
            reasons.append(f"superlative: {sup_tokens}")

        # Signal 2: Dual named entities linked by and/or
        entities = list(doc.ents)
        has_dual_entities = (
            len(entities) >= 2
            and (" and " in query_lower or " or " in query_lower)
        )
        if has_dual_entities:
            score += 1
            ent_texts = [e.text for e in entities[:3]]
            reasons.append(f"dual entities: {ent_texts}")

        # Signal 3: Implicit comparison phrases
        implicit_phrases = [
            "in common", "both", "each", "whereas", "the same",
            "different", "distinction", "on the other hand",
        ]
        if any(p in query_lower for p in implicit_phrases):
            score += 1
            reasons.append("implicit comparison phrase")

        if score >= 2:
            return {
                "complexity": "comparison",
                "strategy": "sub_question",
                "enable_expansion": False,
                "enable_hyde": False,
                "confidence": 0.85,
                "reasoning": f"spaCy POS comparison ({', '.join(reasons)}) → sub-question decomposition",
            }

        return None

    async def _classify_llm_based(self, query: str) -> Dict[str, Any]:
        """
        LLM-based classification for ambiguous queries.

        Uses Groq (free) to classify queries that don't match spaCy/structural patterns.
        """
        prompt = f"""Classify this query into ONE category and recommend optimization techniques.

Query: "{query}"

Categories:
- SIMPLE: Short factual questions (What is X? Who is Y? When was Z?)
- MULTI_TERM: Multiple concepts connected by AND/OR
- COMPARISON: Queries comparing/contrasting multiple things (Compare X and Y, Differences between)
- COMPLEX: Causal/analytical requiring reasoning (How/Why/Explain)
- VAGUE: Ambiguous or underspecified (pronouns, very short, unclear context)
- META: Questions about the user's own document collection — counting docs, listing files,
  storage stats, who uploaded what, document status/types. Examples: "how many docs do I have",
  "what files did someone else add", "show failed documents", "list all my PDFs".
  NOT meta: (a) questions about document content, summaries, analysis, or information inside docs.
  (b) imperative commands like "upload a document", "process my files", "delete this file" — these
  are actions, not collection queries.
  (c) technical questions using "file" or "format" in a system/content context: "what file format
  does the system use", "how does the storage system work", "what format is supported" — these are
  content queries about capabilities, not about the user's document collection.

Optimization Recommendations:
- enable_expansion: true for multi-term and complex queries (helps cover related concepts)
- enable_hyde: true for complex and vague queries (helps retrieve relevant documents)

Respond ONLY with valid JSON (no markdown, no extra text):
{{
    "complexity": "SIMPLE|MULTI_TERM|COMPARISON|COMPLEX|VAGUE|META",
    "reasoning": "brief explanation (1 sentence)",
    "enable_expansion": true|false,
    "enable_hyde": true|false
}}"""

        try:
            response = await self.llm_provider.generate(
                messages=[Message.user(prompt)],
                max_tokens=self._classify_max_tokens,
                temperature=0.0,
            )

            response_text = response.content.strip()

            # Remove markdown code blocks if present
            if response_text.startswith("```"):
                response_text = response_text.split("```")[1]
                if response_text.startswith("json"):
                    response_text = response_text[4:]
                response_text = response_text.strip()

            classification = json.loads(response_text)

            complexity = classification["complexity"].lower()
            if complexity == "comparison":
                strategy = "sub_question"
            elif complexity in ["complex", "vague"]:
                strategy = "multi_hop"
            elif complexity == "meta":
                strategy = "simple"  # intercepted by orchestrator before RAG
            else:
                strategy = "simple"

            result = {
                "complexity": complexity,
                "strategy": strategy,
                "enable_expansion": classification.get("enable_expansion", False),
                "enable_hyde": classification.get("enable_hyde", False),
                "confidence": 0.95,
                "reasoning": classification.get("reasoning", "LLM classification")
            }

            # Ensure HyDE enabled for multi_hop strategies (complex + vague)
            if strategy == "multi_hop":
                result["enable_hyde"] = True

            logger.info(
                "llm_classification_success",
                query=query,
                complexity=complexity,
                strategy=strategy,
            )

            return result

        except Exception as e:
            logger.error(
                "llm_classification_failed",
                query=query,
                error=str(e),
                exc_info=True,
            )

            return {
                "complexity": "complex",
                "strategy": "multi_hop",
                "enable_expansion": True,
                "enable_hyde": True,
                "confidence": 0.7,
                "reasoning": f"LLM classification failed, using conservative multi-hop: {str(e)}"
            }

    def clear_cache(self) -> int:
        """Clear routing cache."""
        count = len(self._cache)
        self._cache.clear()
        logger.info("query_router_cache_cleared", entries_cleared=count)
        return count

    def get_cache_stats(self) -> Dict[str, Any]:
        """Get cache statistics."""
        return {
            "size": len(self._cache),
            "entries": list(self._cache.keys())[:10],
        }
