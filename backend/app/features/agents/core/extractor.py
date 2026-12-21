"""A2 Structured Extractor Agent — wraps IntelligenceService for NER + form extraction.

3-step pipeline:
1. Load document chunks (with enrichment metadata reuse from metadata_json)
2. Extract entities + form fields via IntelligenceService (parallel asyncio.gather)
3. Structure output via Groq Structured Outputs (strict JSON schema)

Does NOT rebuild entity/form extraction — delegates to IntelligenceService.
Only new logic: chunk metadata reuse, parallel gather, schema-driven LLM structuring.

Typical usage:
    extractor = StructuredExtractorAgent(
        intelligence_service=intel_svc, llm_provider=llm,
        chunk_repo=chunk_repo, circuit_breaker=cb,
    )
    result = await extractor.execute(
        config={"document_id": "doc-1", "schema": {...}},
        state={...}, org_id="org-1",
    )
"""

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional

from app.features.agents.core.base import BaseAgent
from app.platform.llm.protocol import Message
from app.business.documents.repository import DocumentChunkRepository
from app.features.intelligence.schemas import (
    EntityExtractionRequest,
    EntityExtractionResponse,
    FormExtractionRequest,
    FormExtractionResponse,
)

logger = logging.getLogger(__name__)

# Path to schema definition files
SCHEMA_DIR = Path(__file__).parent.parent / "workflows" / "schemas"


class StructuredExtractorAgent(BaseAgent):
    """A2 — extracts structured data from documents via IntelligenceService + Groq.

    Wraps IntelligenceService.extract_entities() and extract_form_fields()
    concurrently, reuses chunk enrichment metadata when available, then
    applies Groq Structured Outputs for schema-driven structuring.

    Attributes:
        _intelligence_service: Injected IntelligenceService for NER + form extraction.
        _chunk_repo: Repository for loading document chunks.
        _max_chunks: Max chunks to load per document. Configurable via
            AGENT_EXTRACTOR_MAX_CHUNKS setting (default 50). Production data
            (Feb 2026): median=4, avg=50, P90=111, P95=152 chunks/doc.
            50 covers 82% of docs fully; old default of 10 truncated 35%.
        _max_output_tokens: Max tokens for LLM structured output.
        _model_tier: LLM model tier (fast/smart).
    """

    REQUIRED_CONFIG_KEYS: list[str] = ["document_id"]

    def __init__(
        self,
        intelligence_service: Any,
        llm_provider: Any,
        chunk_repo: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        max_chunks: int = 50,
        max_output_tokens: int = 4096,
        model_tier: str = "smart",
        llm_timeout: int = 30,
        step_timeout: Optional[int] = None,
        session_factory: Optional[Any] = None,
    ):
        """Initialize A2 Structured Extractor Agent.

        Args:
            intelligence_service: IntelligenceService for NER + form extraction.
            llm_provider: LLM provider for schema-driven structuring.
            chunk_repo: Repository for document chunk access.
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            max_chunks: Max chunks to load per document. Wired from
                settings.agent_extractor_max_chunks via DI. At 50 chunks x
                ~387 avg chars = ~19K chars ≈ ~5K tokens, well within Groq
                context window. Cached in state._chunk_cache after first load.
            max_output_tokens: Max tokens for LLM structured output.
            model_tier: LLM tier (fast/smart) for structuring call.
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
        self._intelligence_service = intelligence_service
        self._chunk_repo = chunk_repo
        self._max_chunks = max_chunks
        self._max_output_tokens = max_output_tokens
        self._model_tier = model_tier
        self._session_factory = session_factory

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "extractor"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Extract structured data from document.

        Pipeline:
        1. Load chunks (from cache or repo)
        2. Extract entities + form fields (parallel, with graceful degradation)
        3. Structure via LLM with Groq Structured Outputs (optional)

        Args:
            config: Must contain 'document_id'. Optional: 'schema', 'schema_name'.
            state: Workflow state — expects 'user_id', optional '_chunk_cache'.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Dict with entities, form_fields, chunk_metadata, and structured_data.
        """
        document_id = config.get("document_id", "")
        user_id = state.get("user_id", "")
        use_rag = config.get("use_rag_context", False)

        # Step 1: Load chunks — from RAG context or DB
        rag_context_text = None
        if use_rag and "_rag_context" in state:
            # RAG mode: use retrieved chunks instead of loading all from DB
            rag_ctx = state["_rag_context"]
            chunks = self._deserialize_rag_chunks(rag_ctx.get("chunks", []))
            chunk_metadata = [c.get("metadata", {}) for c in rag_ctx.get("chunks", []) if c.get("metadata")]
            rag_context_text = rag_ctx.get("text", "")
            logger.info(f"extractor_using_rag_context doc_id={document_id} chunks={len(chunks)}")
        else:
            if use_rag and "_rag_context" not in state:
                logger.warning(f"extractor_rag_context_missing doc_id={document_id} falling_back_to_db")
            # Non-RAG: load ALL chunks from DB (existing behavior)
            chunks = await self._load_chunks(document_id, org_id, state)
            chunk_metadata = self._extract_chunk_metadata(chunks)

        # Step 2: Parallel entity + form extraction via IntelligenceService
        entities, form_fields = await self._extract_parallel(
            document_id, org_id, user_id
        )

        # Step 3: Schema-driven LLM structuring (optional)
        schema = self._resolve_schema(config)
        structured_data = None
        if schema:
            structured_data = await self._structure_with_llm(
                entities, form_fields, chunk_metadata, schema, config,
                rag_context_text=rag_context_text,
            )

        result = {
            "entities": entities,
            "form_fields": form_fields,
            "chunk_metadata": chunk_metadata,
            "structured_data": structured_data,
        }
        return result

    def _deserialize_rag_chunks(self, chunks_data: list[dict]) -> list:
        """Convert RAG chunk dicts back to objects with content attribute.

        Args:
            chunks_data: List of chunk dicts from _rag_context.

        Returns:
            List of SimpleNamespace objects with chunk attributes.
        """
        from types import SimpleNamespace
        return [
            SimpleNamespace(
                content=c.get("content", ""),
                metadata_json=c.get("metadata", {}),
                chunk_id=c.get("chunk_id", ""),
                document_id=c.get("document_id", ""),
            )
            for c in chunks_data
        ]

    async def _load_chunks(
        self, document_id: str, org_id: str, state: dict[str, Any]
    ) -> list:
        """Load document chunks from cache or repository.

        Loads up to self._max_chunks (configurable via AGENT_EXTRACTOR_MAX_CHUNKS,
        default 50). Uses page=1 with page_size=max_chunks — a single DB query
        via get_by_document(). Results are cached in state["_chunk_cache"] so
        multiple extractor steps within the same workflow avoid redundant queries.

        When a session_factory is available, creates a short-lived DB session
        to avoid holding a long-lived session during the entire workflow
        (prevents background task session corruption).

        Args:
            document_id: Document to load chunks for.
            org_id: Organization ID for multi-tenant filtering.
            state: Workflow state with optional _chunk_cache.

        Returns:
            List of chunk objects (up to max_chunks).
        """
        # Check state-level chunk cache — avoids re-querying DB when multiple
        # extractor steps run against the same document in one workflow
        chunk_cache = state.get("_chunk_cache")
        if chunk_cache is not None and document_id in chunk_cache:
            logger.info(f"extractor_chunk_cache_hit doc_id={document_id}")
            return chunk_cache[document_id]

        # Load from repository — single paginated query (page=1, page_size=max_chunks).
        # Uses session_factory when available to create a short-lived session,
        # preventing the background task from holding one session for the entire workflow.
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

        # Cache loaded chunks in workflow state — subsequent steps (e.g. a second
        # extractor or checklist step on the same doc) get 0 DB calls
        if chunk_cache is not None:
            chunk_cache[document_id] = chunks
        elif "_chunk_cache" not in state:
            state["_chunk_cache"] = {document_id: chunks}
        else:
            state["_chunk_cache"][document_id] = chunks

        return chunks

    def _extract_chunk_metadata(self, chunks: list) -> list[dict[str, Any]]:
        """Extract enrichment metadata from chunk metadata_json fields.

        Args:
            chunks: Document chunks with optional metadata_json.

        Returns:
            List of metadata dicts from chunks that have enrichment data.
        """
        metadata = []
        for chunk in chunks:
            meta = getattr(chunk, "metadata_json", None)
            if meta:
                metadata.append(meta)
        return metadata

    async def _extract_parallel(
        self, document_id: str, org_id: str, user_id: str
    ) -> tuple[list, list]:
        """Run entity + form extraction concurrently via asyncio.gather.

        Uses return_exceptions=True so one failure doesn't cancel the other.

        Args:
            document_id: Document to extract from.
            org_id: Organization ID.
            user_id: User ID for audit.

        Returns:
            Tuple of (entities_list, form_fields_list).
        """
        entity_request = EntityExtractionRequest(document_id=document_id)
        form_request = FormExtractionRequest(document_id=document_id)

        entity_result, form_result = await asyncio.gather(
            self._intelligence_service.extract_entities(
                request=entity_request, org_id=org_id, user_id=user_id,
            ),
            self._intelligence_service.extract_form_fields(
                request=form_request, org_id=org_id, user_id=user_id,
            ),
            return_exceptions=True,
        )

        # Graceful degradation: use what succeeded
        if isinstance(entity_result, Exception):
            logger.warning(f"entity_extraction_failed doc_id={document_id} error={entity_result}")
            entities = []
        else:
            entities = [
                {"entity_type": str(e.entity_type.value) if hasattr(e.entity_type, "value") else str(e.entity_type),
                 "value": e.value, "confidence": e.confidence}
                for e in entity_result.entities
            ]

        if isinstance(form_result, Exception):
            logger.warning(f"form_extraction_failed doc_id={document_id} error={form_result}")
            form_fields = []
        else:
            form_fields = [
                {"field_name": f.field_name, "field_value": f.field_value,
                 "confidence": f.confidence}
                for f in form_result.fields
            ]

        return entities, form_fields

    def _resolve_schema(self, config: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Resolve output schema from config (inline or file-based).

        Args:
            config: Step config with optional 'schema' or 'schema_name'.

        Returns:
            JSON schema dict or None if no schema specified.
        """
        # Check both YAML key variants: "schema" (YAML workflows) and "schema_name" (legacy)
        schema = config.get("schema") or config.get("schema_name")
        if schema is None:
            return None
        # String value = file name to load from SCHEMA_DIR
        if isinstance(schema, str):
            return self._load_schema_file(schema)
        # Dict value = inline schema definition
        if isinstance(schema, dict):
            return schema
        return None

    def _load_schema_file(self, schema_name: str) -> Optional[dict[str, Any]]:
        """Load schema from file by name.

        Args:
            schema_name: Schema filename (without extension).

        Returns:
            Parsed JSON schema dict, or None if file not found.
        """
        try:
            schema_path = SCHEMA_DIR / f"{schema_name}.json"
            with open(schema_path) as f:
                return json.loads(f.read())
        except FileNotFoundError:
            logger.warning(f"schema_file_not_found schema_name={schema_name}")
            return None
        except json.JSONDecodeError as e:
            logger.error(f"schema_parse_error schema_name={schema_name} error={e}")
            return None

    async def _structure_with_llm(
        self,
        entities: list,
        form_fields: list,
        chunk_metadata: list,
        schema: dict[str, Any],
        config: dict[str, Any],
        rag_context_text: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Structure extracted data into target schema via Groq Structured Outputs.

        Args:
            entities: Extracted entity list.
            form_fields: Extracted form field list.
            chunk_metadata: Enrichment metadata from chunks.
            schema: Target JSON schema for structured output.
            config: Step config for additional parameters.
            rag_context_text: Optional RAG-retrieved text for grounding.

        Returns:
            Structured data matching schema, or None on failure.
        """
        # Build prompt with extracted data context
        context_data = {
            "entities": entities,
            "form_fields": form_fields,
            "chunk_metadata": chunk_metadata[:5],
        }
        context = json.dumps(context_data, default=str)

        # Include RAG context for better grounding when available
        user_content = f"Extracted data:\n{context}"
        if rag_context_text:
            # Truncate RAG context to avoid exceeding token limits
            truncated_rag = rag_context_text[:8000]
            user_content = (
                f"Source material:\n{truncated_rag}\n\n"
                f"Extracted data:\n{context}"
            )

        # Build schema instruction for the system prompt (Groq only supports
        # json_object response_format, not json_schema — so we embed the
        # schema as text instructions instead)
        schema_instruction = json.dumps(schema, indent=2) if schema else "{}"
        messages = [
            Message.system(
                "You are a structured data extractor. Given extracted entities, "
                "form fields, and document metadata, organize them into a JSON "
                "object matching the following schema. Only include data found "
                "in the provided context. Do not fabricate values.\n\n"
                f"Required JSON schema:\n```json\n{schema_instruction}\n```"
            ),
            Message.user(
                f"{user_content}\n\nRespond with ONLY valid JSON matching the schema above."
            ),
        ]

        # Groq supports "json_object" but NOT "json_schema" response_format
        response_format = {
            "type": "json_object",
        }

        try:
            result = await self._llm.generate(
                messages,
                response_format=response_format,
                max_tokens=self._max_output_tokens,
            )
            content = result.content if hasattr(result, "content") else str(result)
            return json.loads(content)
        except (json.JSONDecodeError, Exception) as e:
            # Fallback: retry without response_format constraint
            logger.warning(f"json_object_structuring_failed error={e}")
            try:
                result = await self._llm.generate(
                    messages,
                    max_tokens=self._max_output_tokens,
                )
                content = result.content if hasattr(result, "content") else str(result)
                return json.loads(content)
            except Exception as e2:
                logger.error(f"structuring_failed_completely error={e2}")
                return None
