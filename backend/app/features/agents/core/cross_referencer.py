"""A3 Cross-Reference Matcher Agent — queries reference packs for entity matches.

Reads extracted entities from workflow state (produced by A2 Extractor),
queries a reference pack via IRefPackStore (single ref_global Qdrant collection
with pack_name filter), and returns matches with scores.

Reference data is global (ICD-10, FDA drugs, tax codes, etc.) — not per-org.

Typical usage:
    matcher = CrossReferencerAgent(
        ref_pack_store=store,
        llm_provider=llm,
        circuit_breaker=cb,
        top_k=10,
        min_score=0.75,
    )
    result = await matcher.execute(
        config={"pack_name": "icd10", "entity_key": "extracted_entities.diagnoses", "entity_field": "description"},
        state={"extracted_entities": {"diagnoses": [{"description": "cough"}]}},
        org_id="org-1",
    )
    # result = {"matches": [{"entity": "cough", "references": [{"content": "R05.9", "score": 0.92}]}]}
"""

import logging
from typing import Any, Optional

from app.features.agents.core.base import BaseAgent

logger = logging.getLogger(__name__)


class CrossReferencerAgent(BaseAgent):
    """A3 — matches extracted entities against reference pack data.

    Reads entities from workflow state via configurable dot-path key,
    deduplicates, queries ref pack via search_batch for concurrent lookup,
    filters by min_score, and returns structured matches.

    Attributes:
        _ref_pack_store: IRefPackStore for reference pack queries.
        _top_k: Maximum results per entity query.
        _min_score: Minimum similarity score threshold.
    """

    def __init__(
        self,
        ref_pack_store: Any,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        top_k: int = 10,
        min_score: float = 0.75,
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
    ):
        """Initialize A3 Cross-Reference Matcher Agent.

        Args:
            ref_pack_store: IRefPackStore for reference pack queries.
            llm_provider: LLM provider (passed to BaseAgent, not used by A3).
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            top_k: Maximum results per entity query.
            min_score: Minimum similarity score threshold.
            llm_timeout: Timeout for LLM calls (inherited, not used by A3).
            step_timeout: Timeout for the entire step execution.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._ref_pack_store = ref_pack_store
        self._top_k = top_k
        self._min_score = min_score

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "cross_referencer"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Match extracted entities against a reference pack.

        Args:
            config: Must contain 'pack_name'. Source mode determines entity extraction:
                - source='dot_path' (default): reads from 'entity_key' + 'entity_field'.
                - source='rag_metadata': reads entities from _rag_context chunk metadata.
            state: Workflow state — expects entities at the configured key path.
            org_id: Organization ID (for logging only — ref data is global).

        Returns:
            Dict with 'matches' list. Each match has 'entity' and 'references'.
        """
        pack_name = config.get("pack_name")
        if not pack_name:
            logger.info(f"cross_referencer_skipped reason=no_pack_name org_id={org_id}")
            return {"matches": []}

        source = config.get("source", "dot_path")

        if source == "rag_metadata":
            entity_types = config.get("entity_types", [])
            if not entity_types:
                logger.info(f"cross_referencer_skipped reason=no_entity_types org_id={org_id}")
                return {"matches": []}
            unique_queries = self._extract_entities_from_rag_metadata(state, entity_types)
            if not unique_queries:
                logger.info(f"cross_referencer_skipped reason=no_metadata_entities org_id={org_id}")
                return {"matches": []}
        else:
            entity_key = config.get("entity_key", "")
            entity_field = config.get("entity_field", "description")

            # Resolve dot-path to get entity list from state
            entities = self._resolve_dot_path(state, entity_key)
            if not entities:
                logger.info(f"cross_referencer_skipped reason=no_entities org_id={org_id}")
                return {"matches": []}

            # Extract query texts from entities
            raw_queries = [e.get(entity_field, "") for e in entities if isinstance(e, dict)]
            raw_queries = [q for q in raw_queries if q]

            if not raw_queries:
                return {"matches": []}

            # Deduplicate while preserving order
            seen = set()
            unique_queries = []
            for q in raw_queries:
                if q not in seen:
                    seen.add(q)
                    unique_queries.append(q)

        # Query reference pack concurrently via search_batch
        try:
            batch_results = await self._ref_pack_store.search_batch(
                pack_name,
                unique_queries,
                org_id,
                top_k=self._top_k,
            )
        except Exception as e:
            logger.warning(f"cross_referencer_query_failed pack={pack_name} org_id={org_id} error={e}")
            return {"matches": []}

        # Build structured matches with min_score filtering
        matches = []
        for i, query_text in enumerate(unique_queries):
            refs_raw = batch_results[i] if i < len(batch_results) else []
            filtered_refs = [
                r for r in refs_raw
                if r.get("score", 0) >= self._min_score
            ]
            matches.append({
                "entity": query_text,
                "references": filtered_refs,
            })

        logger.info(
            f"cross_referencer_completed pack={pack_name} "
            f"entities={len(unique_queries)} matches={len(matches)} org_id={org_id}"
        )

        return {"matches": matches}

    def _extract_entities_from_rag_metadata(
        self, state: dict[str, Any], entity_types: list[str]
    ) -> list[str]:
        """Extract entity texts from retrieved chunk metadata.

        Reads _rag_context.chunks[].metadata.entities_{type} for each requested type.
        Returns deduplicated list of entity text strings for ref pack lookup.

        Args:
            state: Workflow state with _rag_context from retriever.
            entity_types: Entity type suffixes to collect (e.g., ["disease", "chemical"]).

        Returns:
            Deduplicated list of entity text strings, capped at 50.
        """
        rag_ctx = state.get("_rag_context", {})
        chunks = rag_ctx.get("chunks", [])
        seen: set[str] = set()
        entities: list[str] = []
        for chunk in chunks:
            metadata = chunk.get("metadata", {})
            for etype in entity_types:
                key = f"entities_{etype}"
                values = metadata.get(key, [])
                if isinstance(values, list):
                    for v in values:
                        text = v if isinstance(v, str) else str(v)
                        if text and text.lower() not in seen:
                            seen.add(text.lower())
                            entities.append(text)
        return entities[:50]

    def _resolve_dot_path(self, state: dict[str, Any], path: str) -> list:
        """Resolve a dot-separated path into a nested dict.

        Args:
            state: Root dict to traverse.
            path: Dot-separated key path (e.g., "extracted_entities.diagnoses").

        Returns:
            Value at the path, or empty list if not found.
        """
        current = state
        for key in path.split("."):
            if not key:
                continue
            if isinstance(current, dict):
                current = current.get(key)
            else:
                return []
            if current is None:
                return []

        if isinstance(current, list):
            return current
        return []
