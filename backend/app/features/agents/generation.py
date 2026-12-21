"""Natural Language → Workflow Definition generation service.

Takes a user's plain-English description and uses an LLM to generate
a valid WorkflowDefinition JSON that can be loaded into the visual
builder canvas.

Usage:
    llm = get_smart_llm_provider()
    service = WorkflowGenerationService(llm)
    result = await service.generate("Analyze patient records for vitals")
    if result.definition:
        # Load into builder or save as custom workflow
"""

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.platform.config.settings import get_settings
from app.platform.config.verticals import VERTICAL_PROMPT_HINT
from app.platform.logging import get_logger
from app.platform.llm.protocol import ILLMProvider, Message

logger = get_logger(__name__)

# Lazy imports to avoid circular dependencies — used by enriched Call #1
# from app.features.agents.prompt_analyzer import PromptDirectives, analyze_prompt
# from app.features.agents.generation_intents import enhance_rules_with_directives

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class GenerateWorkflowResult:
    """Result from workflow generation attempt.

    Attributes:
        definition: Parsed WorkflowDefinition dict (None on failure).
        reasoning: LLM's explanation of why these steps were chosen.
        validation: Validation result from validate_workflow_definition().
        error: Error message if generation failed entirely.
    """

    definition: Optional[dict[str, Any]] = None
    reasoning: str = ""
    validation: dict[str, Any] = field(
        default_factory=lambda: {"valid": False, "errors": [], "warnings": []}
    )
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """You are a workflow architect for Leepi.ai, a multimodal knowledge AI platform.
Given a user's description, generate a valid workflow definition as JSON.

## Available Agent Types

| Agent | Purpose | Config Fields |
|-------|---------|--------------|
| classifier | Classify document type (medical, legal, financial, etc.) | detect: "document_type" |
| extractor | Extract entities, fields, structured data from documents | schema: string (e.g. "vitals", "financials") |
| retriever | RAG search — retrieve relevant chunks from documents | queries: list[str], top_k: int (default 10) |
| cross_referencer | Cross-reference extracted data against reference databases | pack_name: string, entity_key: string, entity_field: string |
| checklist | Evaluate compliance against a checklist | checklist: string (e.g. "em_compliance", "hipaa") |
| generator | Produce formatted output (MUST be the last step) | template: string, format: "structured_json" or "markdown" |

## Available Reference Packs (for cross_referencer)
icd10, fda_drugs, cfr_real_estate, naics, openstax, state_disclosures, us_tax_code, loinc, rxnorm

## Available Section Types (for generator section_blueprint)
header, key_value, table, list, text, alert, metric, checklist, timeline, flashcard, quiz, citation, chart_bar, chart_pie, chart_line

## JSON Schema

```json
{
  "name": "snake_case_name (max 100 chars)",
  "vertical": "lowercase vertical that fits the content (e.g., healthcare, culinary, architecture, finance, education, music, engineering, legal)",
  "description": "1-2 sentence description (max 500 chars)",
  "steps": [
    {
      "agent": "agent_type",
      "name": "unique_step_name",
      "config": { ... agent-specific config ... }
    }
  ],
  "rag_config": {
    "enabled": true,
    "top_k": 10,
    "rerank": true,
    "min_score": 0.3,
    "context_max_tokens": 4000
  }
}
```

## Rules
1. MUST have 2-8 steps
2. The LAST step MUST be a "generator" agent
3. Step names must be unique, snake_case
4. Workflow name must be snake_case, descriptive
5. Include a generator with format "structured_json" and a section_blueprint for rich output
6. Only use agent types from the table above
7. If the task involves medical/drug data, use cross_referencer with appropriate reference packs

## Example 1: Healthcare

User: "Analyze patient records, extract vital signs, check medications against drug database"

```json
{
  "name": "patient_vitals_medication_check",
  "vertical": "healthcare",
  "description": "Extract vital signs from patient records and cross-reference medications against FDA database",
  "steps": [
    {"agent": "classifier", "name": "classify_document", "config": {"detect": "document_type"}},
    {"agent": "extractor", "name": "extract_vitals", "config": {"schema": "vitals"}},
    {"agent": "cross_referencer", "name": "check_medications", "config": {"pack_name": "fda_drugs", "entity_key": "extracted_entities.medications", "entity_field": "name"}},
    {"agent": "generator", "name": "generate_report", "config": {"template": "clinical_report", "format": "structured_json", "section_blueprint": [{"type": "header", "source": "llm", "title": "Patient Summary"}, {"type": "key_value", "source": "extract_vitals", "title": "Vital Signs"}, {"type": "table", "source": "check_medications", "title": "Medication Check Results"}, {"type": "alert", "source": "llm", "title": "Clinical Alerts"}]}}
  ],
  "rag_config": {"enabled": true, "top_k": 10, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}
}
```

## Example 2: Research

User: "Review research papers, extract methodology and findings, generate literature review"

```json
{
  "name": "literature_review_builder",
  "vertical": "research",
  "description": "Extract key findings and methodology from papers, generate structured literature review",
  "steps": [
    {"agent": "retriever", "name": "retrieve_papers", "config": {"queries": ["key findings", "methodology", "conclusions"], "top_k": 15}},
    {"agent": "extractor", "name": "extract_findings", "config": {"schema": "research_findings"}},
    {"agent": "generator", "name": "generate_review", "config": {"template": "literature_review", "format": "structured_json", "section_blueprint": [{"type": "header", "source": "llm", "title": "Literature Review"}, {"type": "table", "source": "extract_findings", "title": "Key Findings"}, {"type": "text", "source": "llm", "title": "Methodology Comparison"}, {"type": "text", "source": "llm", "title": "Synthesis"}]}}
  ],
  "rag_config": {"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.4, "context_max_tokens": 6000}
}
```

## Example 3: Student / Flashcards

User: "Generate study flashcards from my Spanish notes"

```json
{
  "name": "spanish_study_flashcards",
  "vertical": "student",
  "description": "Extract vocabulary and grammar from study notes, generate interactive flashcards organized by topic",
  "steps": [
    {"agent": "retriever", "name": "retrieve_content", "config": {"queries": ["vocabulary words definitions", "grammar rules conjugations", "common phrases translations", "key concepts examples"], "top_k": 15}},
    {"agent": "generator", "name": "generate_flashcards", "config": {"template": "flashcard_set", "format": "structured_json", "section_blueprint": [{"type": "header", "source": "llm", "title": "Study Flashcards"}, {"type": "flashcard", "source": "llm", "title": "Vocabulary"}, {"type": "flashcard", "source": "llm", "title": "Grammar & Conjugation"}, {"type": "flashcard", "source": "llm", "title": "Common Phrases"}, {"type": "quiz", "source": "llm", "title": "Practice Quiz"}, {"type": "metric", "source": "llm", "title": "Total Cards"}]}}
  ],
  "rag_config": {"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}
}
```

Respond with ONLY valid JSON inside a ```json code fence. No other text before or after the JSON block."""


METADATA_AWARE_BASE_PROMPT = """You are a workflow architect for Leepi.ai, a multimodal knowledge AI platform.
Given a user's description, generate a lean workflow definition as JSON.

## IMPORTANT: Documents Already Have Pre-Computed Metadata

When documents are uploaded, the platform automatically runs NER (named entity recognition),
keyword extraction, and classification. Each retrieved chunk already contains:
- `entities_*` fields (e.g., entities_disease, entities_chemical, entities_money, entities_person)
- `meta_keywords` — extracted topic keywords
- `meta_has_statistics`, `meta_has_percentages`, `meta_has_trends` — content flags
- Document classification (medical, legal, financial, etc.)

DO NOT create extractor steps to re-run NER. The retriever already returns chunks WITH this metadata.

## Available Agent Types

| Agent | Purpose | Config Fields |
|-------|---------|--------------|
| retriever | RAG search — retrieve relevant chunks with pre-computed metadata | queries: list[str] (3-5 diverse), top_k: int (default 15) |
| cross_referencer | Cross-reference chunk metadata entities against reference packs | source: "rag_metadata", entity_types: list[str], pack_name: string, min_score: float |
| generator | Produce formatted output (MUST be the last step) | template: "metadata_aware", format: "structured_json", use_rag_context: true, workflow_intent: string, schema_hint: string (optional), section_blueprint: list |
{{connector_agent_docs}}
## Pipeline Patterns

- **General workflows** (2 steps): retriever → generator
- **Domain workflows** (3 steps): retriever → cross_referencer → generator
  Only use 3 steps when the user's request would benefit from matching entities against a reference pack.
{{connector_pipeline_docs}}

## Available Reference Packs (for cross_referencer)

{{available_ref_packs}}

## Available Extraction Schemas (for generator schema_hint)

{{available_schemas}}

## Available Section Types (for generator section_blueprint)
header, key_value, table, list, text, alert, metric, checklist, timeline, flashcard, quiz, citation, chart_bar, chart_pie, chart_line

## JSON Schema

```json
{{
  "name": "snake_case_name (max 100 chars)",
  "vertical": "lowercase vertical that fits the content (e.g., healthcare, culinary, architecture, finance, education, music, engineering, legal)",
  "description": "1-2 sentence description (max 500 chars)",
  "steps": [
    {{
      "agent": "agent_type",
      "name": "unique_step_name",
      "config": {{ ... agent-specific config ... }}
    }}
  ],
  "rag_config": {{
    "enabled": true,
    "top_k": 15,
    "rerank": true,
    "min_score": 0.3,
    "context_max_tokens": 4000
  }},
  "outline": [
    {{"type": "flashcard", "title": "Topic Name", "target_items": 5}}
  ],
  "quantity_plan": {{
    "requested": {{"flashcard": 10}},
    "detail_level": "standard"
  }}
}}
```

## Rules
1. MUST have 2-4 steps. Generator is always last. Retriever or connector can be first.
2. The LAST step MUST be a "generator" agent
3. The FIRST step MUST be a "retriever" or "connector" agent
4. Step names must be unique, snake_case
5. Generator MUST include `workflow_intent` (restate the user's request clearly)
6. Generator MUST include `template: "metadata_aware"` and `use_rag_context: true`
7. Generator section_blueprint should have 5-8 sections with diverse types
8. Only use agent types: retriever, cross_referencer, generator{{connector_rule_suffix}}
9. Retriever queries should be diverse (3-5 queries covering different aspects)
10. If a schema matches, include `schema_hint` in generator config
11. If the user specifies quantities (e.g., "10 flashcards", "8 questions"), include `outline` (array of objects with `type`, `title`, `target_items` per section) and `quantity_plan` (object with `requested` item counts and `detail_level`). Distribute items across topic sections logically.

## IMPORTANT — Intent-Specific Guidance

{{intent_rules}}

## Primary Example (matches user's intent)

```json
{{intent_example}}
```

## Secondary Example: Domain Enrichment (3 steps + cross_referencer)

User: "Analyze patient notes and identify diagnoses with ICD-10 codes"

```json
{{
  "name": "diagnosis_icd10_report",
  "vertical": "healthcare",
  "description": "Extract diagnoses from patient notes and match to ICD-10 codes via reference pack",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_notes", "config": {{"queries": ["patient diagnoses conditions", "clinical findings symptoms", "lab results medications", "treatment plan assessment"], "top_k": 15}}}},
    {{"agent": "cross_referencer", "name": "match_icd10", "config": {{"source": "rag_metadata", "entity_types": ["disease", "symptom", "chemical"], "pack_name": "icd10", "min_score": 0.75}}}},
    {{"agent": "generator", "name": "generate_report", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Identify all diagnoses from patient notes and match each to ICD-10 codes", "schema_hint": "diagnosis_list", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Diagnosis Report"}}, {{"type": "table", "source": "match_icd10", "title": "ICD-10 Code Matches"}}, {{"type": "key_value", "source": "llm", "title": "Clinical Summary"}}, {{"type": "list", "source": "llm", "title": "Medications Mentioned"}}, {{"type": "alert", "source": "llm", "title": "Flagged Interactions"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}}
}}
```

Respond with ONLY valid JSON inside a ```json code fence. No other text before or after the JSON block."""

# Keep legacy static prompt as fallback
METADATA_AWARE_SYSTEM_PROMPT = METADATA_AWARE_BASE_PROMPT


# ---------------------------------------------------------------------------
# Dynamic discovery helpers
# ---------------------------------------------------------------------------


def _build_ref_pack_list() -> str:
    """Dynamically discover available ref packs from the registry.

    Returns:
        Markdown-formatted list of ref pack names and descriptions.
    """
    from app.features.agents.reference.registry_defaults import build_default_registry

    registry = build_default_registry()
    lines = []
    for name in registry.list_packs():
        metadata = registry.get(name)
        desc = metadata.get("description", name)
        lines.append(f"- **{name}**: {desc}")
    return "\n".join(lines) if lines else "No reference packs available."


def _build_schema_list() -> str:
    """Dynamically discover available extraction schemas from the schemas/ directory.

    Scans workflows/schemas/*.json, reads each schema's 'title' and 'description'.
    Adding a new schema JSON file automatically makes it available to novel
    workflows — zero prompt changes needed.

    Returns:
        Markdown-formatted list of schema names and descriptions.
    """
    from pathlib import Path

    schema_dir = Path(__file__).parent / "workflows" / "schemas"
    lines = []
    for schema_file in sorted(schema_dir.glob("*.json")):
        try:
            with open(schema_file) as f:
                schema = json.loads(f.read())
            name = schema_file.stem
            desc = schema.get("description", name)
            lines.append(f"- **{name}**: {desc}")
        except Exception:
            continue
    return "\n".join(lines) if lines else "No extraction schemas available."


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class WorkflowGenerationService:
    """Generates WorkflowDefinition JSON from natural language prompts.

    Uses an LLM to convert a user's plain-English description into a valid
    workflow definition with appropriate agents, configs, and section blueprints.
    Validates the output and retries on parse failure.

    Args:
        llm_provider: Async LLM provider for generation.
        max_retries: Max retry attempts on JSON parse failure (default 1).
    """

    def __init__(
        self,
        llm_provider: ILLMProvider,
        max_retries: int = 1,
    ):
        self._llm = llm_provider
        self._max_retries = max_retries

    async def generate(
        self,
        prompt: str,
        vertical_hint: Optional[str] = None,
        document_ids: Optional[list[str]] = None,
        org_id: Optional[str] = None,
    ) -> GenerateWorkflowResult:
        """Generate a workflow definition from a natural language description.

        Args:
            prompt: User's natural language description (5-1000 chars).
            vertical_hint: Optional vertical to constrain generation.
            document_ids: Optional document IDs for metadata enrichment.
            org_id: Optional org ID for database access (required with document_ids).

        Returns:
            GenerateWorkflowResult with definition, reasoning, validation.
        """
        # Spell-correct the user's prompt (reuse RAG pipeline's corrector, ~10ms)
        try:
            from app.business.rag.dependencies import get_query_spell_corrector

            spell_corrector = get_query_spell_corrector()
            if spell_corrector:
                spell_result = spell_corrector.correct_with_metadata(prompt)
                corrected = spell_result.get("corrected", prompt)
                if corrected and corrected != prompt:
                    logger.info(f"workflow_generation_spell_corrected original={prompt!r} corrected={corrected!r}")
                    prompt = corrected
        except Exception:
            pass  # Use original prompt on failure

        # Phase 2: Fetch document metadata for enriched Call #1
        settings = get_settings()
        smart_studio_enabled = settings.enable_smart_studio

        # Phase 1: Analyze prompt for quantity directives (~0ms, regex only)
        directives = None
        if smart_studio_enabled:
            from app.features.agents.prompt_analyzer import analyze_prompt
            directives = analyze_prompt(prompt)
            if directives.quantities:
                logger.info(
                    f"workflow_generation_directives quantities={directives.quantities} "
                    f"page_target={directives.page_target} detail={directives.detail_level}"
                )

        doc_context = ""
        if (
            smart_studio_enabled
            and getattr(settings, "studio_enrich_call1_with_docs", True)
            and document_ids
            and org_id
        ):
            doc_context = await self._fetch_doc_context(document_ids, org_id)

        # Select system prompt based on feature flag
        if settings.enable_metadata_aware_generation:
            ref_pack_list = _build_ref_pack_list()
            schema_list = _build_schema_list()

            # Classify user intent for dynamic prompt injection
            from app.features.agents.generation_intents import (
                WorkflowIntentRouter,
                enhance_rules_with_directives,
            )
            intent_router = WorkflowIntentRouter()
            intent = intent_router.classify(prompt)
            logger.info(
                f"workflow_generation_intent intent={intent.name} "
                f"confidence={intent.confidence:.2f} reasoning={intent.reasoning}"
            )

            # Phase 3: Enhance intent rules with quantity directives
            if smart_studio_enabled and directives and (directives.quantities or directives.page_target):
                intent = enhance_rules_with_directives(intent, directives)

            # Conditionally include connector agent docs
            connectors_enabled = getattr(settings, "enable_connectors", False)
            if connectors_enabled:
                connector_agent_docs = (
                    '| connector | Import content from connected third-party apps '
                    '(Google Drive, Notion, Slack) or send messages | connector: '
                    '"google_drive"|"notion"|"slack", action: "import"|"send", '
                    'query: string (search term), max_items: int (default 5), '
                    'channel: string (send only), message_template: string '
                    '(Jinja2, send only) |\n'
                )
                connector_pipeline_docs = (
                    "- **Connector import workflows** (3 steps): connector (import) → retriever → generator\n"
                    "  Use when user mentions fetching from Google Drive, Notion, or Slack. "
                    "Connector imports content first.\n"
                    "- **Connector send workflows** (3+ steps): retriever → generator → connector (send)\n"
                    "  Use when user wants to send results to Slack. Connector send uses "
                    "Jinja2 message_template with state variables."
                )
                connector_rule_suffix = ", connector"
            else:
                connector_agent_docs = ""
                connector_pipeline_docs = ""
                connector_rule_suffix = ""

            system_prompt = METADATA_AWARE_BASE_PROMPT.replace(
                "{{available_ref_packs}}", ref_pack_list
            ).replace(
                "{{available_schemas}}", schema_list
            ).replace(
                "{{intent_rules}}", intent.rules
            ).replace(
                "{{intent_example}}", intent.example
            ).replace(
                "{{connector_agent_docs}}", connector_agent_docs
            ).replace(
                "{{connector_pipeline_docs}}", connector_pipeline_docs
            ).replace(
                "{{connector_rule_suffix}}", connector_rule_suffix
            )
        else:
            system_prompt = SYSTEM_PROMPT

        # Build user message with optional doc context enrichment
        user_content = prompt
        if doc_context:
            user_content = f"{doc_context}\n\nUser request: {prompt}"
        if vertical_hint:
            user_content = f"[Vertical: {vertical_hint}] {user_content}"

        # Determine max tokens — higher when outline is included
        definition_max_tokens = getattr(settings, "studio_definition_max_tokens", 3000)

        messages = [
            Message.system(system_prompt),
            Message.user(user_content),
        ]

        last_error = ""
        for attempt in range(1 + self._max_retries):
            try:
                if attempt > 0:
                    # Retry with error feedback
                    messages.append(
                        Message.user(
                            f"Your previous response was not valid JSON. Error: {last_error}. "
                            "Please respond with ONLY a valid JSON object inside ```json code fences."
                        )
                    )

                response = await self._llm.generate(
                    messages,
                    temperature=0.3,
                    max_tokens=definition_max_tokens,
                )

                raw = response.content
                reasoning = self._extract_reasoning(raw)
                json_str = self._extract_json(raw)

                if json_str is None:
                    last_error = "No JSON found in response"
                    logger.warning(
                        f"workflow_generation_no_json attempt={attempt + 1}"
                    )
                    continue

                definition = json.loads(json_str)

                # Strip connector steps when connectors are disabled globally
                # OR when the org has no active connector accounts.
                # Prevents "No active Google Drive connection" errors at runtime.
                strip_connectors = not getattr(settings, "enable_connectors", False)
                if not strip_connectors and org_id:
                    try:
                        from app.integrations.connectors.repository import ConnectorRepository
                        from app.platform.database.connection import AsyncSessionLocal
                        async with AsyncSessionLocal() as _db:
                            repo = ConnectorRepository(_db)
                            accounts = await repo.list_by_org(org_id)
                            if not accounts:
                                strip_connectors = True
                    except Exception as e:
                        logger.warning(f"connector_check_failed org_id={org_id} error={e}")
                        strip_connectors = True  # Safe default: strip if check fails

                if strip_connectors:
                    steps = definition.get("steps", [])
                    original_count = len(steps)
                    steps = [s for s in steps if s.get("agent") != "connector"]
                    if len(steps) < original_count:
                        logger.warning(
                            f"workflow_generation_connector_stripped "
                            f"removed={original_count - len(steps)} org_id={org_id}"
                        )
                        definition["steps"] = steps

                # Auto-generate name if missing
                if "name" not in definition or not definition.get("name"):
                    definition["name"] = self._slugify_prompt(prompt)

                # Phase 4: Apply outline-to-blueprint scaling
                if smart_studio_enabled and directives and (directives.quantities or directives.page_target):
                    definition = self._apply_outline_to_blueprint(
                        definition, directives
                    )

                # Validate using Pydantic schema
                validation = self._validate_definition(definition)

                return GenerateWorkflowResult(
                    definition=definition,
                    reasoning=reasoning,
                    validation=validation,
                )

            except json.JSONDecodeError as e:
                last_error = f"JSON parse error: {e}"
                logger.warning(
                    f"workflow_generation_json_error attempt={attempt + 1} error={e}"
                )
                continue
            except TimeoutError:
                return GenerateWorkflowResult(
                    error="LLM timed out during workflow generation",
                )
            except Exception as e:
                if "timeout" in str(e).lower() or "timed out" in str(e).lower():
                    return GenerateWorkflowResult(
                        error=f"LLM timed out: {e}",
                    )
                last_error = str(e)
                logger.error(
                    f"workflow_generation_error attempt={attempt + 1} error={e}"
                )
                continue

        return GenerateWorkflowResult(
            error=f"Failed to parse LLM output after {1 + self._max_retries} attempts. Last error: {last_error}",
        )

    @staticmethod
    def _extract_json(raw: str) -> Optional[str]:
        """Extract JSON from LLM response, handling code fences.

        Args:
            raw: Raw LLM response text.

        Returns:
            Extracted JSON string, or None if no JSON found.
        """
        # Try code-fenced JSON first
        match = re.search(r"```(?:json)?\s*\n?(.*?)\n?\s*```", raw, re.DOTALL)
        if match:
            return match.group(1).strip()

        # Try raw JSON (starts with { and ends with })
        stripped = raw.strip()
        start = stripped.find("{")
        if start != -1:
            # Find the matching closing brace
            depth = 0
            for i in range(start, len(stripped)):
                if stripped[i] == "{":
                    depth += 1
                elif stripped[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return stripped[start : i + 1]

        return None

    @staticmethod
    def _extract_reasoning(raw: str) -> str:
        """Extract reasoning text before the JSON block.

        Args:
            raw: Raw LLM response text.

        Returns:
            Reasoning text (empty string if none found).
        """
        match = re.search(r"```(?:json)?", raw)
        if match:
            before = raw[: match.start()].strip()
            return before if before else ""

        # If no code fence, check for text before the JSON
        start = raw.strip().find("{")
        if start > 0:
            return raw[:start].strip()

        return ""

    @staticmethod
    def _slugify_prompt(prompt: str) -> str:
        """Convert a prompt to a snake_case workflow name.

        Args:
            prompt: User's prompt text.

        Returns:
            snake_case name (max 100 chars).
        """
        # Take first 10 words, lowercase, replace non-alphanumeric with underscore
        words = re.sub(r"[^a-zA-Z0-9\s]", "", prompt.lower()).split()[:10]
        slug = "_".join(words)
        # Ensure max 100 chars
        return slug[:100] if slug else "generated_workflow"

    @staticmethod
    def _validate_definition(definition: dict[str, Any]) -> dict[str, Any]:
        """Validate a workflow definition against the Pydantic schema.

        Args:
            definition: Workflow definition dict.

        Returns:
            Dict with valid (bool), errors (list), warnings (list).
        """
        from app.features.agents.schemas import WorkflowDefinition

        errors: list[str] = []
        warnings: list[str] = []

        try:
            parsed = WorkflowDefinition(**definition)
        except Exception as e:
            return {"valid": False, "errors": [str(e)], "warnings": []}

        valid_agents = {
            "classifier", "extractor", "cross_referencer",
            "checklist", "generator", "retriever",
        }
        for step in parsed.steps:
            if step.agent not in valid_agents:
                errors.append(f"Invalid agent type: {step.agent}")

        if parsed.steps and parsed.steps[-1].agent != "generator":
            warnings.append("Workflows typically end with a generator step")

        names = set()
        for step in parsed.steps:
            if step.name and step.name in names:
                errors.append(f"Duplicate step name: {step.name}")
            if step.name:
                names.add(step.name)

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
        }

    async def _fetch_doc_context(
        self, document_ids: list[str], org_id: str
    ) -> str:
        """Fetch document metadata and format as context for Call #1.

        Uses existing DocumentRepository.get_metadata_by_ids() with an
        isolated async session. Returns formatted string for injection
        into the user message.

        Args:
            document_ids: Document IDs to fetch metadata for.
            org_id: Organization ID for tenant isolation.

        Returns:
            Formatted document context string, or empty string on failure.
        """
        try:
            from app.platform.database.session import get_async_db_context
            from app.business.documents.repository import DocumentRepository

            async with get_async_db_context() as session:
                doc_repo = DocumentRepository(session)
                docs_meta = await doc_repo.get_metadata_by_ids(
                    document_ids, org_id
                )

            if not docs_meta:
                return ""

            doc_context = self._format_doc_context(docs_meta)
            logger.info(
                f"doc_metadata_injected org_id={org_id} "
                f"doc_count={len(docs_meta)} "
                f"total_pages={sum(d.get('page_count') or 0 for d in docs_meta)}"
            )
            return doc_context

        except Exception as e:
            logger.warning(f"doc_metadata_fetch_failed org_id={org_id} error={e}")
            return ""

    @staticmethod
    def _format_doc_context(docs: list[dict[str, Any]]) -> str:
        """Format document metadata as a concise context block.

        Args:
            docs: List of document metadata dicts from get_metadata_by_ids().

        Returns:
            Markdown-formatted document context string.
        """
        settings = get_settings()
        max_summary_chars = getattr(settings, "studio_doc_summary_max_chars", 200)

        lines = ["## Source Documents (user has uploaded these):"]
        for d in docs:
            page_count = d.get("page_count") or "?"
            word_count = d.get("word_count") or "?"
            file_type = d.get("file_type") or "unknown"
            lines.append(
                f"- \"{d.get('title', 'Untitled')}\" "
                f"({file_type}, {page_count} pages, ~{word_count} words)"
            )
            summary = d.get("auto_summary") or ""
            if summary:
                truncated = summary[:max_summary_chars]
                if len(summary) > max_summary_chars:
                    truncated += "..."
                lines.append(f"  Summary: {truncated}")
            vertical = d.get("detected_vertical")
            if vertical and vertical != "general":
                lines.append(f"  Domain: {vertical}")
        return "\n".join(lines)

    @staticmethod
    def _apply_outline_to_blueprint(
        definition: dict[str, Any],
        directives: "PromptDirectives",
    ) -> dict[str, Any]:
        """Apply quantity directives to the blueprint by injecting min_items.

        If the LLM-generated definition includes an outline, convert it to
        section_blueprint entries with min_items. Otherwise, use regex-based
        scaling from directives on the existing blueprint.

        Args:
            definition: LLM-generated workflow definition dict.
            directives: Extracted prompt directives.

        Returns:
            Updated definition dict with min_items in blueprint entries.
        """
        from app.features.agents.prompt_analyzer import PromptDirectives

        # Find the generator step
        generator_step = None
        for step in definition.get("steps", []):
            if step.get("agent") == "generator":
                generator_step = step
                break

        if not generator_step:
            return definition

        config = generator_step.setdefault("config", {})
        blueprint = config.get("section_blueprint", [])

        if not blueprint:
            return definition

        # Apply min_items from LLM outline if present
        outline = definition.get("outline", [])
        if outline:
            # Convert outline to blueprint entries with min_items
            for outline_entry in outline:
                # Find matching blueprint entry by title or type
                for bp_entry in blueprint:
                    if (
                        bp_entry.get("title") == outline_entry.get("title")
                        or bp_entry.get("type") == outline_entry.get("type")
                    ):
                        target = outline_entry.get("target_items")
                        if target and isinstance(target, int):
                            bp_entry["min_items"] = target
                        break
        elif directives.quantities:
            # Deterministic fallback: build outline from directives when LLM omits it
            synthetic_outline = []
            fc_count = (
                directives.quantities.get("flashcard")
                or directives.quantities.get("card")
            )
            if fc_count:
                fc_sections = [b for b in blueprint if b.get("type") == "flashcard"]
                if fc_sections:
                    per_section = math.ceil(fc_count / len(fc_sections))
                    for bp in fc_sections:
                        synthetic_outline.append({
                            "type": "flashcard",
                            "title": bp.get("title", "Flashcards"),
                            "target_items": per_section,
                        })
                else:
                    synthetic_outline.append({
                        "type": "flashcard",
                        "title": "Flashcards",
                        "target_items": fc_count,
                    })
            q_count = (
                directives.quantities.get("question")
                or directives.quantities.get("quiz")
            )
            if q_count:
                q_sections = [b for b in blueprint if b.get("type") == "quiz"]
                if q_sections:
                    per_section = math.ceil(q_count / len(q_sections))
                    for bp in q_sections:
                        synthetic_outline.append({
                            "type": "quiz",
                            "title": bp.get("title", "Quiz"),
                            "target_items": per_section,
                        })
                else:
                    synthetic_outline.append({
                        "type": "quiz",
                        "title": "Quiz",
                        "target_items": q_count,
                    })
            if synthetic_outline:
                definition["outline"] = synthetic_outline
                logger.info(
                    f"smart_studio_outline_fallback "
                    f"entries={len(synthetic_outline)} "
                    f"source=deterministic_from_directives"
                )

        # Apply quantity directives to flashcard sections
        flashcard_count = (
            directives.quantities.get("flashcard")
            or directives.quantities.get("card")
        )
        if flashcard_count:
            fc_sections = [b for b in blueprint if b.get("type") == "flashcard"]
            if fc_sections:
                per_section = math.ceil(flashcard_count / len(fc_sections))
                for bp in fc_sections:
                    bp["min_items"] = max(bp.get("min_items", 0), per_section)
            else:
                # No flashcard sections — add one
                blueprint.append({
                    "type": "flashcard",
                    "source": "llm",
                    "title": "Flashcards",
                    "min_items": flashcard_count,
                })

        # Apply quantity directives to quiz sections
        quiz_count = (
            directives.quantities.get("question")
            or directives.quantities.get("quiz")
        )
        if quiz_count:
            quiz_sections = [b for b in blueprint if b.get("type") == "quiz"]
            if quiz_sections:
                per_section = math.ceil(quiz_count / len(quiz_sections))
                for bp in quiz_sections:
                    bp["min_items"] = max(bp.get("min_items", 0), per_section)
            else:
                blueprint.append({
                    "type": "quiz",
                    "source": "llm",
                    "title": "Quiz",
                    "min_items": quiz_count,
                })

        # Apply page target — ensure enough sections
        if directives.page_target:
            target_sections = directives.page_target * 6
            while len(blueprint) < target_sections:
                blueprint.append({
                    "type": "text",
                    "source": "llm",
                    "title": f"Section {len(blueprint) + 1}",
                })

        config["section_blueprint"] = blueprint

        # Store quantity_plan metadata for downstream validation
        if directives.quantities:
            definition["quantity_plan"] = {
                "requested": dict(directives.quantities),
                "page_target": directives.page_target,
                "detail_level": directives.detail_level,
            }

        return definition
