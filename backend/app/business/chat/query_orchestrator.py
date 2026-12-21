"""
query_orchestrator.py — Central routing hub for all pre-RAG decisions.

Centralises logic that was previously duplicated across:
  - chat/websocket.py (injection check, zero-doc check, web-search routing)
  - chat/service.py   (same duplicates)
  - rag/service.py    (injection check, spell correct, rewrite, routing)

Routing priority order (matches plan spec):
  1. Injection check → raise ValueError (blocks malicious queries)
  2. Spell correct + rewrite (preprocessing, runs once here, skipped in RAGService)
  3. Zero-doc welcome (only when no document_ids scoped AND no completed docs in org)
  4. META query → handle_meta_query (DB answer); None result → fall through
  5. Web search → web_search decision (when flag + feature enabled)
  6. RAG → default path, carries preprocessed query + routing decision

Public API:
  QueryOrchestrator(doc_repo, query_router, spell_corrector, query_rewriter,
                    fast_llm, feature_flags) -> instance
  await orchestrator.route(query, org_id, user_id, document_ids,
                           web_search_enabled) -> RoutingDecision
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

from app.business.chat.meta_query_handler import handle_meta_query
from app.business.chat.constants import ZERO_DOC_WELCOME
from app.platform.llm import ILLMProvider
from app.platform.logging import get_logger
from app.security.prompt_protection import get_injection_detector

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# RoutingDecision — immutable result from orchestrator.route()
# ---------------------------------------------------------------------------

@dataclass
class RoutingDecision:
    """
    Immutable routing result.

    kind: one of "zero_doc" | "meta_query" | "web_search" | "rag"
    content: pre-computed response text (zero_doc, meta_query only)
    effective_query: spell-corrected + rewritten query (rag, web_search)
    routing: QueryRouter result dict (rag only — passed to RAGService to skip reprocessing)
    """
    kind: Literal["zero_doc", "meta_query", "web_search", "rag"]
    content: Optional[str] = None
    effective_query: Optional[str] = None
    routing: Optional[Dict[str, Any]] = None


# ---------------------------------------------------------------------------
# QueryOrchestrator
# ---------------------------------------------------------------------------

class QueryOrchestrator:
    """
    Central routing hub — instantiated once per request in websocket.py / service.py.

    Design rationale: keeps routing logic in one place so websocket.py and service.py
    become thin callers. RAGService no longer needs to duplicate injection/spell/route.
    """

    def __init__(
        self,
        doc_repo: Any,
        query_router: Optional[Any],
        spell_corrector: Optional[Any],
        query_rewriter: Optional[Any],
        fast_llm: ILLMProvider,
        feature_flags: Any,
    ) -> None:
        self._doc_repo = doc_repo
        self._spell_corrector = spell_corrector
        self._query_rewriter = query_rewriter
        self._fast_llm = fast_llm
        self._feature_flags = feature_flags

        # If no router provided (RAGService built with enable_auto_optimize=False),
        # create one now — the orchestrator always needs a router for META detection.
        if query_router is not None:
            self._query_router = query_router
        else:
            from app.business.rag.optimization.query_router import QueryRouter
            self._query_router = QueryRouter(
                llm_provider=fast_llm,
                use_llm_fallback=True,
                confidence_threshold=0.9,
            )

    async def route(
        self,
        query: str,
        org_id: str,
        user_id: str,
        document_ids: List[str],
        web_search_enabled: bool = False,
    ) -> RoutingDecision:
        """
        Route a query through the decision tree and return a RoutingDecision.

        Raises:
          ValueError: if injection detection blocks the query.
        """
        # ── 1. Injection check ─────────────────────────────────────────────
        injection_result = get_injection_detector().detect(query)
        if injection_result.should_block:
            logger.warning(
                "query_orchestrator_injection_blocked",
                org_id=org_id,
                user_id=user_id,
            )
            raise ValueError("Query could not be processed. Please rephrase.")

        # ── 2. Preprocessing: spell correct → rewrite ──────────────────────
        effective_query = query
        if self._spell_corrector is not None:
            try:
                corrected = self._spell_corrector.correct(effective_query)
                if corrected and corrected.strip():
                    effective_query = corrected
            except Exception as exc:
                logger.warning("orchestrator_spell_correct_failed", error=str(exc))

        if self._query_rewriter is not None:
            try:
                rewritten = await self._query_rewriter.rewrite(effective_query)
                if rewritten and rewritten.strip():
                    effective_query = rewritten
            except Exception as exc:
                logger.warning("orchestrator_rewrite_failed", error=str(exc))

        # ── 3. Zero-doc check (skip when document_ids scoped) ──────────────
        if not document_ids:
            try:
                count = await self._doc_repo.count_by_status(org_id, "completed")
                if count == 0:
                    logger.info("orchestrator_zero_doc_welcome", org_id=org_id)
                    return RoutingDecision(kind="zero_doc", content=ZERO_DOC_WELCOME)
            except Exception as exc:
                logger.warning("orchestrator_zero_doc_check_failed", error=str(exc))
                # Non-fatal: continue routing

        # ── 4. Query intent routing ────────────────────────────────────────
        routing: Optional[Dict[str, Any]] = None
        try:
            routing = await self._query_router.route(effective_query)
        except Exception as exc:
            logger.error("orchestrator_routing_failed", error=str(exc))
            routing = {"complexity": "simple", "strategy": "simple",
                       "enable_expansion": False, "enable_hyde": False,
                       "confidence": 0.6, "reasoning": "router error fallback"}

        if routing and routing.get("complexity") == "meta":
            try:
                meta_response = await handle_meta_query(
                    effective_query, org_id, user_id,
                    self._doc_repo, self._fast_llm,
                )
                if meta_response is not None:
                    logger.info(
                        "orchestrator_meta_query_answered",
                        org_id=org_id,
                        query_snippet=effective_query[:60],
                    )
                    return RoutingDecision(kind="meta_query", content=meta_response)
                # meta handler returned None (0 results) → fall through to RAG
                logger.info(
                    "orchestrator_meta_fallthrough_to_rag",
                    org_id=org_id,
                    query_snippet=effective_query[:60],
                )
            except Exception as exc:
                logger.error("orchestrator_meta_handler_error", error=str(exc))
                # Fall through to RAG on meta handler error

        # ── 5. Web search ──────────────────────────────────────────────────
        if web_search_enabled and getattr(self._feature_flags, "web_search", False):
            return RoutingDecision(
                kind="web_search",
                effective_query=effective_query,
            )

        # ── 6. Default: RAG ────────────────────────────────────────────────
        return RoutingDecision(
            kind="rag",
            effective_query=effective_query,
            routing=routing,
        )
