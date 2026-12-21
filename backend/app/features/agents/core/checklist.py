"""A4 Checklist Evaluator Agent — evaluates documents against compliance checklists.

Loads a checklist definition (inline or file-based), sends document chunks +
checklist items to LLM, and returns pass/fail status with evidence for each
requirement. Computes overall pass rate.

Typical usage:
    evaluator = ChecklistEvaluatorAgent(
        llm_provider=llm, circuit_breaker=cb, chunk_repo=chunk_repo,
    )
    result = await evaluator.execute(
        config={"document_id": "doc-1", "checklist": {...}},
        state={...}, org_id="org-1",
    )
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

from app.business.documents.repository import DocumentChunkRepository
from app.features.agents.core.base import BaseAgent
from app.features.agents.core.structured_output import extract_json_from_llm_response
from app.platform.llm.protocol import Message

logger = logging.getLogger(__name__)

CHECKLIST_DIR = Path(__file__).parent.parent / "workflows" / "checklists"


class ChecklistEvaluatorAgent(BaseAgent):
    """A4 — evaluates documents against compliance checklists via LLM.

    Loads checklist items, sends them with document content to LLM,
    parses pass/fail/skipped results, and computes overall pass rate.

    Attributes:
        _chunk_repo: Repository for loading document chunks.
        _max_chunks: Max chunks to send for evaluation. Configurable via
            AGENT_CHECKLIST_MAX_CHUNKS setting (default 50). Same chunk pool
            as A2 Extractor — controls how much document context the evaluator
            sees for compliance checks.
    """

    REQUIRED_CONFIG_KEYS: list[str] = ["document_id"]

    def __init__(
        self,
        llm_provider: Any,
        circuit_breaker: Any,
        chunk_repo: Any,
        prompt_guard: Optional[Any] = None,
        max_chunks: int = 50,
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
        session_factory: Optional[Any] = None,
    ):
        """Initialize A4 Checklist Evaluator Agent.

        Args:
            llm_provider: LLM provider for evaluation.
            circuit_breaker: Shared LLM circuit breaker.
            chunk_repo: Repository for document chunk access.
            prompt_guard: Optional prompt injection detector.
            max_chunks: Max chunks to load for evaluation context. Wired from
                settings.agent_checklist_max_chunks via DI. Controls how much
                of the document the LLM sees when evaluating checklist items.
            llm_timeout: Timeout for individual LLM calls.
            step_timeout: Timeout for the entire step execution.
            session_factory: Optional async session factory for short-lived DB sessions.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._chunk_repo = chunk_repo
        self._max_chunks = max_chunks
        self._session_factory = session_factory

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "checklist"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Evaluate document against checklist.

        Args:
            config: Must contain 'document_id'. Must contain 'checklist' (inline)
                or 'checklist_name' (file-based).
            state: Workflow state — expects 'user_id', optional '_chunk_cache'.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Dict with items (list of pass/fail/skipped), pass_rate, and checklist_name.
        """
        document_id = config.get("document_id", "")

        # Load checklist definition
        checklist = self._resolve_checklist(config)
        if not checklist or not checklist.get("items"):
            return {"items": [], "pass_rate": 0.0, "checklist_name": checklist.get("name", "") if checklist else ""}

        checklist_items = checklist["items"]
        checklist_name = checklist.get("name", "")

        # Load document chunks
        chunks = await self._load_chunks(document_id, org_id, state)
        if not chunks:
            # No document content available — mark all items as skipped
            logger.warning(f"checklist_no_chunks document_id={document_id}")
            skipped_items = [
                {**item, "status": "skipped", "reason": "No document content available"}
                for item in checklist_items
            ]
            return {"items": skipped_items, "pass_rate": 0.0, "checklist_name": checklist_name}
        chunk_text = "\n\n".join(
            getattr(c, "content", str(c)) for c in chunks
        )

        # Evaluate via LLM
        evaluated_items = await self._evaluate_with_llm(
            checklist_items, chunk_text
        )

        # Merge LLM results with original checklist (fill missing items)
        final_items = self._merge_results(checklist_items, evaluated_items)

        # Compute pass rate
        total = len(final_items)
        passed = sum(1 for item in final_items if item["status"] == "pass")
        pass_rate = passed / total if total > 0 else 0.0

        return {
            "items": final_items,
            "pass_rate": pass_rate,
            "checklist_name": checklist_name,
        }

    def _resolve_checklist(self, config: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Resolve checklist from config (inline or file-based).

        Args:
            config: Step config with 'checklist' or 'checklist_name'.

        Returns:
            Checklist dict with name and items, or None.
        """
        # Check both YAML key variants: "checklist" (YAML workflows) and "checklist_name" (legacy)
        checklist = config.get("checklist") or config.get("checklist_name")
        if checklist is None:
            return None
        # String value = file name to load from CHECKLIST_DIR
        if isinstance(checklist, str):
            return self._load_checklist_file(checklist)
        # Dict value = inline checklist definition
        if isinstance(checklist, dict):
            return checklist
        return None

    def _load_checklist_file(self, checklist_name: str) -> Optional[dict[str, Any]]:
        """Load checklist from JSON file by name.

        Args:
            checklist_name: Checklist filename (without extension).

        Returns:
            Parsed checklist dict, or None if not found.
        """
        try:
            path = CHECKLIST_DIR / f"{checklist_name}.json"
            with open(path) as f:
                return json.loads(f.read())
        except FileNotFoundError:
            logger.warning(f"checklist_file_not_found name={checklist_name}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"checklist_parse_error name={checklist_name} error={e}")
            return None

    async def _load_chunks(
        self, document_id: str, org_id: str, state: dict[str, Any]
    ) -> list:
        """Load document chunks from cache or repository.

        Loads up to self._max_chunks (configurable via AGENT_CHECKLIST_MAX_CHUNKS,
        default 50). Shares the same state["_chunk_cache"] as A2 Extractor —
        if extractor already loaded chunks for this doc, this is a cache hit (0 DB calls).

        When a session_factory is available, creates a short-lived DB session
        to avoid holding a long-lived session during the entire workflow.

        Args:
            document_id: Document to load chunks for.
            org_id: Organization ID for multi-tenant filtering.
            state: Workflow state with optional _chunk_cache.

        Returns:
            List of chunk objects (up to max_chunks).
        """
        # Shared chunk cache with A2 Extractor — avoids re-querying
        chunk_cache = state.get("_chunk_cache")
        if chunk_cache is not None and document_id in chunk_cache:
            return chunk_cache[document_id]

        # Single paginated DB query (page=1, page_size=max_chunks)
        if self._session_factory:
            async with self._session_factory() as session:
                repo = DocumentChunkRepository(session)
                chunks_result = await repo.get_by_document(
                    document_id, org_id, 1, self._max_chunks
                )
        else:
            chunks_result = await self._chunk_repo.get_by_document(
                document_id, org_id, 1, self._max_chunks
            )

        # get_by_document returns (chunks, total_count) tuple
        chunks = chunks_result[0] if isinstance(chunks_result, tuple) else chunks_result

        # Cache for subsequent steps in the same workflow
        if chunk_cache is not None:
            chunk_cache[document_id] = chunks

        return chunks

    async def _evaluate_with_llm(
        self, checklist_items: list[dict], chunk_text: str
    ) -> list[dict[str, Any]]:
        """Send checklist + document to LLM for evaluation.

        Args:
            checklist_items: List of requirement dicts.
            chunk_text: Concatenated document chunk content.

        Returns:
            List of evaluated items with status and evidence.
        """
        requirements_text = "\n".join(
            f"- {item['requirement']} (category: {item.get('category', 'general')})"
            for item in checklist_items
        )

        messages = [
            Message.system(
                "You are a compliance evaluator. Given a document and a checklist "
                "of requirements, evaluate each requirement against the document. "
                "Return a JSON array where each item has: requirement (string), "
                "status ('pass' or 'fail'), and evidence (quoted text from document "
                "or explanation of why it fails). Be precise and cite specific text."
            ),
            Message.user(
                f"Document content:\n{chunk_text}\n\n"
                f"Checklist requirements:\n{requirements_text}\n\n"
                "Evaluate each requirement and return JSON array."
            ),
        ]

        try:
            result = await self._llm.generate(messages)
            content = result.content if hasattr(result, "content") else str(result)

            # Try direct parse first, then extraction helper (handles markdown fences)
            try:
                return json.loads(content)
            except json.JSONDecodeError:
                extracted = extract_json_from_llm_response(content)
                if extracted:
                    parsed = json.loads(extracted)
                    if isinstance(parsed, list):
                        return parsed
                    if isinstance(parsed, dict) and "items" in parsed:
                        return parsed["items"]
                logger.warning(f"checklist_llm_response_malformed raw_length={len(content)} snippet={content[:200]}")
                return []
        except Exception as e:
            logger.warning(f"checklist_evaluation_failed error={e}")
            return []

    def _merge_results(
        self, checklist_items: list[dict], evaluated: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Merge LLM results with original checklist, filling gaps.

        Items not returned by LLM are marked as fail (missing) or skipped
        (if LLM was unavailable — indicated by empty evaluated list).

        Args:
            checklist_items: Original checklist requirements.
            evaluated: LLM evaluation results.

        Returns:
            Complete list with one entry per checklist item.
        """
        # Build lookup by requirement text
        eval_lookup = {}
        for item in evaluated:
            req = item.get("requirement", "")
            eval_lookup[req] = item

        # LLM returned nothing — mark all as skipped
        is_llm_unavailable = len(evaluated) == 0

        final = []
        for checklist_item in checklist_items:
            requirement = checklist_item["requirement"]
            if requirement in eval_lookup:
                final.append(eval_lookup[requirement])
            elif is_llm_unavailable:
                final.append({
                    "requirement": requirement,
                    "status": "skipped",
                    "evidence": "",
                    "reason": "evaluator_unavailable",
                })
            else:
                final.append({
                    "requirement": requirement,
                    "status": "fail",
                    "evidence": "Not found in evaluation",
                })

        return final
