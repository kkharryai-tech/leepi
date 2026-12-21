"""A5 Output Generator Agent — generates formatted output via templates + LLM.

Wraps ITemplateRenderer.render() for Jinja2 prompt construction, then sends
the rendered prompt to LLM for final output generation. Supports markdown,
JSON, and structured JSON (typed sections for SmartCardRenderer) output formats.

Does NOT rebuild template rendering — delegates to existing TemplateService.
Only new logic: loading workflow-specific prompt templates, passing state
as template variables, and output format handling.

Typical usage:
    generator = OutputGeneratorAgent(
        llm_provider=llm, template_renderer=renderer, circuit_breaker=cb,
    )
    result = await generator.execute(
        config={"document_id": "doc-1", "template_name": "patient_summary", "format": "structured_json"},
        state={...}, org_id="org-1",
    )
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional

from app.features.agents.core.base import BaseAgent
from app.features.agents.core.structured_output import (
    extract_json_from_llm_response,
    section_registry,
    validate_structured_output,
    wrap_as_text_section,
)
from app.features.agents.core.structured_prompt import (
    STRUCTURED_OUTPUT_RAG_GROUNDING,
    STRUCTURED_OUTPUT_SYSTEM_PROMPT,
)
from app.platform.llm.protocol import Message

logger = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).parent.parent / "workflows" / "prompts"

# Fallback prompt when no template file is found
# Uses Jinja2 syntax ({{ var }}) because it goes through ITemplateRenderer.render()
FALLBACK_PROMPT = (
    "Based on the following extracted data, generate a comprehensive summary.\n\n"
    "Data: {{ data_summary }}"
)

# Metadata-aware fallback prompt — used for NL-generated workflows
# Uses Jinja2 syntax ({{ var }}) because it goes through ITemplateRenderer.render()
METADATA_AWARE_FALLBACK_PROMPT = (
    "You are analyzing documents for the following purpose:\n\n"
    "## User's Request\n{{ workflow_intent }}\n\n"
    "## Source Material\n{{ rag_context }}\n\n"
    "## Pre-Computed Document Metadata\n{{ metadata_summary }}\n\n"
    "{{ ref_pack_context }}"
    "{{ schema_context }}"
    "Using the source material and metadata above, generate a comprehensive, "
    "well-structured analysis that directly addresses the user's request. "
    "Use specific data points, entity names, and numbers from the metadata. "
    "Do not fabricate information not present in the sources."
)

SCHEMA_DIR = Path(__file__).parent.parent / "workflows" / "schemas"


class OutputGeneratorAgent(BaseAgent):
    """A5 — generates formatted output from accumulated workflow state.

    Loads a prompt template, renders it with Jinja2 via ITemplateRenderer,
    sends the rendered prompt to LLM, and returns formatted output.

    Attributes:
        _template_renderer: Jinja2 template renderer (existing TemplateService).
        _max_output_tokens: Max tokens for LLM output.
    """

    REQUIRED_CONFIG_KEYS: list[str] = ["document_id"]

    def __init__(
        self,
        llm_provider: Any,
        template_renderer: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        max_output_tokens: int = 8192,
        llm_timeout: int = 45,
        step_timeout: Optional[int] = None,
        settings: Optional[Any] = None,
        design_agent: Optional[Any] = None,
        output_verifier: Optional[Any] = None,
    ):
        """Initialize A5 Output Generator Agent.

        Args:
            llm_provider: LLM provider for narrative generation.
            template_renderer: ITemplateRenderer for Jinja2 rendering.
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            max_output_tokens: Max tokens for LLM output.
            llm_timeout: Timeout for individual LLM calls.
            step_timeout: Timeout for the entire step execution.
            settings: App settings for feature flags (ENABLE_STRUCTURED_OUTPUT).
            design_agent: Optional DesignAgent for layout optimization post-pass.
            output_verifier: Optional OutputQualityVerifier for post-generation quality checks.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )
        self._template_renderer = template_renderer
        self._max_output_tokens = max_output_tokens
        self._settings = settings
        self._design_agent = design_agent
        self._output_verifier = output_verifier

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "generator"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Generate formatted output from workflow state.

        Args:
            config: Must contain 'document_id'. Optional: 'template_name', 'format'.
            state: Accumulated workflow state with prior step results.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Dict with content, format, and llm_enhanced flag.
        """
        output_format = config.get("format", "markdown")

        # Feature flag: when ENABLE_STRUCTURED_OUTPUT is False, downgrade to markdown
        if (
            output_format == "structured_json"
            and self._settings
            and not self._settings.ENABLE_STRUCTURED_OUTPUT
        ):
            logger.info(f"generator_structured_output_disabled downgrading_to_markdown")
            output_format = "markdown"

        # Check both YAML key variants: "template" (YAML workflows) and "template_name" (legacy)
        template_name = config.get("template") or config.get("template_name")
        use_rag = config.get("use_rag_context", False)

        # Load template content
        template_content = self._load_template(template_name)

        # Build template variables from state (includes RAG context when enabled)
        variables = self._build_variables(state, config)

        # Render template via ITemplateRenderer (lenient mode for workflow
        # templates — optional branches may leave variables undefined)
        rendered_prompt = self._template_renderer.render(
            template_content, variables, strict=False
        )

        # Prepend RAG context to prompt when enabled — grounds LLM in source material
        rag_preamble = ""
        if use_rag and "_rag_context" in state:
            rag_text = state["_rag_context"].get("text", "")
            if rag_text:
                rag_preamble = (
                    f"## Source Material (from document search)\n\n{rag_text[:8000]}\n\n"
                    f"---\n\n"
                )
                logger.info(f"generator_using_rag_context tokens={state['_rag_context'].get('token_count', 0)}")
        elif use_rag:
            logger.warning(f"generator_rag_context_missing falling_back_to_template_only")

        full_prompt = f"{rag_preamble}{rendered_prompt}"

        # Route to structured JSON or standard generation
        if output_format == "structured_json":
            return await self._generate_structured_json(
                full_prompt, template_name or "", vertical=config.get("vertical", ""),
                use_rag=use_rag, config=config, state=state,
            )

        # Send to LLM for final output (markdown/json formats)
        try:
            content = await self._generate_with_llm(full_prompt, output_format, use_rag=use_rag)
            return {
                "content": content,
                "format": output_format,
                "llm_enhanced": True,
            }
        except Exception as e:
            # Fallback: return template-rendered content without LLM narrative
            logger.warning(f"generator_llm_failed error={e}")
            return {
                "content": rendered_prompt,
                "format": output_format,
                "llm_enhanced": False,
            }

    def _load_template(self, template_name: Optional[str]) -> str:
        """Load prompt template from file or use fallback.

        Args:
            template_name: Template filename (without extension).

        Returns:
            Template content string.
        """
        if not template_name:
            return FALLBACK_PROMPT

        if template_name == "metadata_aware":
            return METADATA_AWARE_FALLBACK_PROMPT

        try:
            path = TEMPLATE_DIR / f"{template_name}.j2"
            with open(path) as f:
                return f.read()
        except FileNotFoundError:
            logger.warning(f"template_not_found name={template_name}")
            return FALLBACK_PROMPT

    def _build_variables(
        self, state: dict[str, Any], config: dict[str, Any]
    ) -> dict[str, Any]:
        """Extract template variables from workflow state.

        Includes all step results plus top-level state keys. For extractor
        agent results that contain a ``structured_data`` dict, the structured
        fields are promoted to the step-result top level so templates can
        access them directly (e.g. ``extract_lease_terms.monthly_rent``
        instead of ``extract_lease_terms.structured_data.monthly_rent``).

        When RAG context is enabled, injects rag_context, rag_chunks, and
        rag_stats as template variables for Jinja2 access.

        Args:
            state: Accumulated workflow state.
            config: Step config with optional use_rag_context flag.

        Returns:
            Variables dict for template rendering.
        """
        variables = {}
        for key, value in state.items():
            if key.startswith("_"):
                continue
            # Promote structured_data fields from extractor results so
            # templates can access e.g. extract_lease_terms.monthly_rent
            # directly instead of extract_lease_terms.structured_data.monthly_rent
            if isinstance(value, dict) and "structured_data" in value:
                sd = value["structured_data"]
                if isinstance(sd, dict):
                    merged = dict(value)
                    merged.update(sd)
                    variables[key] = merged
                    continue
            variables[key] = value

        # Build data_summary from all step results for fallback templates
        summary_parts = []
        for key, value in variables.items():
            if key in ("query", "document_ids", "user_id"):
                continue
            if isinstance(value, dict):
                summary_parts.append(f"### {key}\n{json.dumps(value, default=str)[:2000]}")
            elif isinstance(value, str) and value:
                summary_parts.append(f"### {key}\n{value[:2000]}")
        variables["data_summary"] = "\n\n".join(summary_parts) if summary_parts else ""

        # Inject RAG context as template variables when enabled
        if config.get("use_rag_context", False) and "_rag_context" in state:
            rag_ctx = state["_rag_context"]
            variables["rag_context"] = rag_ctx.get("text", "")
            variables["rag_chunks"] = rag_ctx.get("chunks", [])
            variables["rag_stats"] = rag_ctx.get("retrieval_stats", {})

            # Aggregate pre-computed metadata from retrieved chunks
            chunks = rag_ctx.get("chunks", [])
            if chunks:
                variables["metadata_summary"] = self._aggregate_chunk_metadata(chunks)
            else:
                variables["metadata_summary"] = "No document metadata available."

            # Inject workflow_intent from generator config
            if config.get("workflow_intent"):
                variables["workflow_intent"] = config["workflow_intent"]
            else:
                variables["workflow_intent"] = state.get("query", "Analyze the documents")

            # Inject ref pack context if cross_referencer ran before us
            ref_pack_matches = None
            for key, val in state.items():
                if isinstance(val, dict) and "matches" in val:
                    ref_pack_matches = val["matches"]
                    break
            if ref_pack_matches:
                lines = ["## Reference Pack Matches\n"]
                for m in ref_pack_matches[:30]:
                    entity = m.get("entity", "")
                    refs = m.get("references", [])
                    if refs:
                        top_ref = refs[0]
                        lines.append(
                            f"- **{entity}** → {top_ref.get('content', '')} "
                            f"(score: {top_ref.get('score', 0):.2f})"
                        )
                variables["ref_pack_context"] = "\n".join(lines) + "\n\n"
            else:
                variables["ref_pack_context"] = ""

            # Inject schema context if schema_hint provided
            schema_hint = config.get("schema_hint")
            if schema_hint:
                schema = self._load_schema_hint(schema_hint)
                if schema:
                    variables["schema_context"] = self._format_schema_for_prompt(schema)
                else:
                    variables["schema_context"] = ""
            else:
                variables["schema_context"] = ""

        # Warn when all upstream step results are empty — likely means
        # prior steps failed silently and template will render hollow output
        non_empty = [
            k for k, v in variables.items()
            if k not in ("rag_context", "rag_chunks", "rag_stats")
            and v  # truthy check — catches None, empty dict, empty string
        ]
        if not non_empty and variables:
            logger.warning(f"generator_empty_upstream_state keys={list(variables.keys())}")

        return variables

    def _aggregate_chunk_metadata(self, chunks: list[dict]) -> str:
        """Aggregate pre-computed metadata from retrieved chunks into a summary.

        Collects entities by type (capped at 20 per type), keywords (capped at 30),
        and boolean content flags. Returns a markdown-formatted string for LLM context.

        Args:
            chunks: List of chunk dicts from _rag_context["chunks"].

        Returns:
            Markdown-formatted metadata summary string.
        """
        entities_by_type: dict[str, list[str]] = {}
        keywords: set[str] = set()
        flags: dict[str, bool] = {}
        doc_titles: list[str] = []

        for chunk in chunks:
            title = chunk.get("document_title", "")
            if title and title not in doc_titles:
                doc_titles.append(title)
            metadata = chunk.get("metadata", {})
            for key, values in metadata.items():
                if key.startswith("entities_") and isinstance(values, list):
                    etype = key[len("entities_"):]
                    if etype not in entities_by_type:
                        entities_by_type[etype] = []
                    for v in values:
                        text = v if isinstance(v, str) else str(v)
                        if text and text not in entities_by_type[etype]:
                            entities_by_type[etype].append(text)
                elif key == "meta_keywords" and isinstance(values, list):
                    keywords.update(str(v) for v in values if v)
                elif key.startswith("meta_has_") and isinstance(values, bool):
                    flags[key] = flags.get(key, False) or values

        if not entities_by_type and not keywords and not doc_titles:
            return "No document metadata available."

        lines: list[str] = []
        if doc_titles:
            lines.append("### Source Documents\n")
            for t in doc_titles:
                lines.append(f"- {t}")
            lines.append("")

        lines.append("### Entities Found in Documents\n")
        for etype, ents in entities_by_type.items():
            capped = ents[:20]
            lines.append(f"- **{etype}**: {', '.join(capped)}")

        if keywords:
            capped_kw = list(keywords)[:30]
            lines.append(f"\n### Keywords\n{', '.join(capped_kw)}")

        if flags:
            flag_strs = [k.replace("meta_has_", "") for k, v in flags.items() if v]
            if flag_strs:
                lines.append(f"\n### Content Flags\n{', '.join(flag_strs)}")

        return "\n".join(lines)

    def _load_schema_hint(self, schema_name: str) -> Optional[dict[str, Any]]:
        """Load an extraction schema by name for use as generation guidance.

        Args:
            schema_name: Schema filename without extension (e.g., "invoice_fields").

        Returns:
            Parsed JSON schema dict, or None if not found.
        """
        try:
            schema_path = SCHEMA_DIR / f"{schema_name}.json"
            with open(schema_path) as f:
                return json.loads(f.read())
        except (FileNotFoundError, json.JSONDecodeError) as e:
            logger.warning(f"schema_hint_load_failed name={schema_name} error={e}")
            return None

    def _format_schema_for_prompt(self, schema: dict[str, Any]) -> str:
        """Format a JSON schema into a readable extraction field guide.

        Args:
            schema: Parsed JSON schema dict.

        Returns:
            Formatted markdown string for LLM prompt injection.
        """
        title = schema.get("title", "Extraction Schema")
        lines = [f"## Extraction Schema: {title}\n"]
        lines.append("Use these exact fields when extracting data:\n")
        self._walk_properties(schema.get("properties", {}), lines, indent=0)
        return "\n".join(lines) + "\n\n"

    def _walk_properties(
        self, properties: dict, lines: list, indent: int
    ) -> None:
        """Recursively walk schema properties into readable field list.

        Args:
            properties: Schema properties dict.
            lines: Accumulator for formatted lines.
            indent: Current indentation level.
        """
        prefix = "  " * indent
        for name, prop in properties.items():
            ptype = prop.get("type", "any")
            desc = prop.get("description", "")
            lines.append(f"{prefix}- **{name}** ({ptype}): {desc}")
            if ptype == "object" and "properties" in prop:
                self._walk_properties(prop["properties"], lines, indent + 1)
            if ptype == "array" and "items" in prop:
                items = prop["items"]
                if isinstance(items, dict) and "properties" in items:
                    self._walk_properties(items["properties"], lines, indent + 1)

    async def _generate_with_llm(
        self, rendered_prompt: str, output_format: str, use_rag: bool = False
    ) -> str:
        """Send rendered prompt to LLM for output generation.

        Args:
            rendered_prompt: The Jinja2-rendered prompt text.
            output_format: Desired output format (markdown/json).
            use_rag: When True, instructs LLM to ground output in source material.

        Returns:
            Generated content string.
        """
        format_instruction = ""
        if output_format == "json":
            format_instruction = " Return the output as valid JSON."
        elif output_format == "markdown":
            format_instruction = " Format the output as clean Markdown."

        # Ground LLM in retrieved source material when RAG is active
        grounding = ""
        if use_rag:
            grounding = (
                " Ground your output in the provided source material. "
                "Cite specific details from the sources when possible."
            )

        messages = [
            Message.system(
                "You are a professional document generator. "
                "Produce well-structured, accurate output based on the provided "
                f"data and instructions.{format_instruction}{grounding}"
            ),
            Message.user(rendered_prompt),
        ]

        result = await self._llm.generate(
            messages,
            max_tokens=self._max_output_tokens,
        )
        return result.content if hasattr(result, "content") else str(result)

    # ------------------------------------------------------------------
    # Deterministic section assembly from blueprint
    # ------------------------------------------------------------------

    def _resolve_state_path(self, state: dict[str, Any], path: str) -> Any:
        """Resolve a dot-path reference into workflow state.

        Handles structured_data promotion: ``extract_invoice.total_due`` looks
        first at ``state["extract_invoice"]["total_due"]``, then falls back to
        ``state["extract_invoice"]["structured_data"]["total_due"]``.

        Args:
            state: Raw workflow state dict.
            path: Dot-separated path (e.g. "extract_invoice.vendor").

        Returns:
            Resolved value or None if not found.
        """
        parts = path.split(".")
        step_key = parts[0]

        if step_key not in state:
            return None

        step_data = state[step_key]

        if len(parts) == 1:
            # Return structured_data if available, else full step data
            if isinstance(step_data, dict) and "structured_data" in step_data:
                return step_data["structured_data"]
            return step_data

        field_key = parts[1]

        if not isinstance(step_data, dict):
            return None

        # Check step level first, then structured_data
        if field_key in step_data and field_key != "structured_data":
            current = step_data[field_key]
        elif "structured_data" in step_data and isinstance(step_data["structured_data"], dict):
            sd = step_data["structured_data"]
            if field_key in sd:
                current = sd[field_key]
            else:
                return None
        else:
            return None

        # Traverse remaining parts (e.g. "extract.vendor.name" → parts[2:])
        for part in parts[2:]:
            if isinstance(current, dict) and part in current:
                current = current[part]
            else:
                return None

        return current

    def _build_section_from_data(
        self,
        section_id: str,
        section_type: str,
        title: str,
        order: int,
        data: Any,
        entry: dict,
    ) -> Optional[dict[str, Any]]:
        """Convert raw extractor data to a typed section dict.

        Args:
            section_id: Unique section identifier.
            section_type: One of 15 section types.
            title: Section display title.
            order: Display order.
            data: Raw data from extractor output.
            entry: Blueprint entry dict (may contain 'fields', 'label').

        Returns:
            Section dict or None if data is empty/missing.
        """
        if data is None:
            return None
        if isinstance(data, list) and len(data) == 0:
            return None

        # Apply fields filter for key_value sections
        if isinstance(data, dict) and "fields" in entry:
            data = {k: v for k, v in data.items() if k in entry["fields"]}

        section_data = self._convert_to_section_data(section_type, data, entry, title)
        if section_data is None:
            return None

        return {
            "id": section_id,
            "type": section_type,
            "title": title,
            "order": order,
            "data": section_data,
        }

    def _convert_to_section_data(
        self, section_type: str, data: Any, entry: dict, title: str
    ) -> Optional[dict[str, Any]]:
        """Convert raw data to section-type-specific data shape.

        Chart coercion (string→number, null filtering, single-slice→metric)
        is controlled by ``enable_studio_chart_validation`` setting.

        Args:
            section_type: Target section type.
            data: Raw data value.
            entry: Blueprint entry for extra config (label, fields, variant).
            title: Section title (used as fallback label).

        Returns:
            Data dict matching the section type's schema, or None.
        """
        if section_type == "key_value":
            if isinstance(data, dict):
                items = [
                    {"label": k.replace("_", " ").title(), "value": str(v) if not isinstance(v, str) else v, "highlight": False}
                    for k, v in data.items()
                ]
                return {"items": items, "columns": min(len(items), 2)}
            return {"items": [{"label": title, "value": str(data), "highlight": False}], "columns": 1}

        if section_type == "table":
            if isinstance(data, list) and data and isinstance(data[0], dict):
                raw_keys = list(data[0].keys())
                headers = [k.replace("_", " ").title() for k in raw_keys]
                rows = [[str(row.get(k, "")) for k in raw_keys] for row in data]
                return {"headers": headers, "rows": rows}
            return None

        if section_type == "metric":
            return {"value": str(data), "label": entry.get("label", title)}

        if section_type == "list":
            if isinstance(data, list):
                return {"style": "unordered", "items": [{"text": str(item)} for item in data]}
            return {"style": "unordered", "items": [{"text": str(data)}]}

        if section_type == "text":
            return {"content": str(data)}

        if section_type == "header":
            return {"content": str(data), "severity": None}

        if section_type == "checklist":
            if not isinstance(data, list):
                return None
            items = []
            for item in data:
                if isinstance(item, dict):
                    items.append({
                        "requirement": item.get("requirement", item.get("label", str(item))),
                        "passed": item.get("passed", item.get("checked", False)),
                    })
                else:
                    items.append({"requirement": str(item), "passed": False})
            passed_count = sum(1 for i in items if i.get("passed", False))
            return {
                "items": items,
                "total": len(items),
                "passed": passed_count,
                "pass_rate": passed_count / len(items) if items else 0,
            }

        # Chart validation flag — controls numeric coercion + null filtering + single-slice conversion
        chart_validation = not self._settings or getattr(self._settings, "enable_studio_chart_validation", True)

        if section_type == "chart_pie":
            if not (isinstance(data, list) and data and isinstance(data[0], dict)):
                return None
            first = data[0]
            name_key = next((k for k in first if k in ("name", "category", "label")), list(first.keys())[0])
            value_key = next(
                (k for k in first if k != name_key and isinstance(first[k], (int, float))),
                None,
            )
            if value_key is None:
                keys = [k for k in first if k != name_key]
                value_key = keys[0] if keys else name_key
            slices = []
            for item in data:
                raw_val = item.get(value_key, 0)
                val = self._coerce_numeric(raw_val) if chart_validation else raw_val
                if val is not None and (not chart_validation or val > 0):
                    slices.append({"name": str(item.get(name_key, "")), "value": val})
            if not slices:
                return None
            # Single-slice pie → convert to metric (only when chart validation enabled)
            if chart_validation and len(slices) == 1:
                return {"value": str(slices[0]["value"]), "label": slices[0]["name"]}
            return {"slices": slices, "show_legend": True, "donut": False}

        if section_type == "chart_bar":
            if not (isinstance(data, list) and data and isinstance(data[0], dict)):
                return None
            first = data[0]
            name_key = next((k for k in first if k in ("name", "category", "label")), list(first.keys())[0])
            value_key = next(
                (k for k in first if k != name_key and isinstance(first[k], (int, float))),
                None,
            )
            if value_key is None:
                keys = [k for k in first if k != name_key]
                value_key = keys[0] if keys else name_key
            series = []
            for item in data:
                raw_val = item.get(value_key, 0)
                val = self._coerce_numeric(raw_val) if chart_validation else raw_val
                if val is not None:
                    series.append({"name": str(item.get(name_key, "")), "value": val})
            if not series:
                return None
            return {"series": series}

        if section_type == "chart_line":
            # Already in correct shape
            if isinstance(data, dict) and "series" in data:
                # Validate series entries have numeric y values
                valid_series = []
                for pt in data["series"]:
                    if isinstance(pt, dict) and "x" in pt:
                        raw_y = pt.get("y", 0)
                        y_val = self._coerce_numeric(raw_y) if chart_validation else raw_y
                        if y_val is not None:
                            valid_series.append({"x": str(pt["x"]), "y": y_val})
                if not valid_series:
                    return None
                result_data = {**data, "series": valid_series}
                return result_data
            # List of dicts with x/y keys
            if isinstance(data, list) and data and isinstance(data[0], dict):
                first = data[0]
                x_key = next((k for k in first if k in ("x", "date", "month", "year", "period", "time")), list(first.keys())[0])
                y_key = next(
                    (k for k in first if k != x_key and isinstance(first[k], (int, float))),
                    None,
                )
                if y_key is None:
                    keys = [k for k in first if k != x_key]
                    y_key = keys[0] if keys else x_key
                series = []
                for item in data:
                    raw_val = item.get(y_key, 0)
                    val = self._coerce_numeric(raw_val) if chart_validation else raw_val
                    if val is not None:
                        series.append({"x": str(item.get(x_key, "")), "y": val})
                if not series:
                    return None
                return {"series": series, "x_label": x_key.replace("_", " ").title(), "y_label": y_key.replace("_", " ").title()}
            return None

        if section_type == "timeline":
            if not isinstance(data, list):
                return None
            events = []
            for item in data:
                if isinstance(item, dict):
                    events.append({
                        "date": item.get("date", ""),
                        "title": item.get("title", item.get("event", "")),
                        "description": item.get("description", ""),
                    })
                else:
                    events.append({"date": "", "title": str(item), "description": ""})
            return {"events": events}

        if section_type == "citation":
            if not isinstance(data, list):
                return None
            entries = []
            for item in data:
                if isinstance(item, dict):
                    entries.append({
                        "formatted": item.get("formatted", item.get("title", str(item))),
                        "raw": item,
                    })
                else:
                    entries.append({"formatted": str(item), "raw": {"title": str(item)}})
            return {"entries": entries}

        if section_type == "alert":
            return {"variant": entry.get("variant", "info"), "message": str(data)}

        if section_type == "flashcard":
            # Already in correct shape
            if isinstance(data, dict) and "cards" in data:
                return data
            # List of card dicts → wrap
            if isinstance(data, list):
                cards = []
                for i, item in enumerate(data):
                    if isinstance(item, dict):
                        cards.append({
                            "id": item.get("id", i + 1),
                            "question": item.get("question", ""),
                            "answer": item.get("answer", ""),
                            "topic": item.get("topic", ""),
                            "difficulty": item.get("difficulty", "medium"),
                        })
                    else:
                        cards.append({"id": i + 1, "question": str(item), "answer": "", "topic": "", "difficulty": "medium"})
                return {"cards": cards}
            return {"cards": []}

        if section_type == "quiz":
            # Already in correct shape
            if isinstance(data, dict) and "questions" in data:
                return data
            # List of question dicts → wrap
            if isinstance(data, list):
                questions = []
                for i, item in enumerate(data):
                    if isinstance(item, dict):
                        questions.append({
                            "id": item.get("id", i + 1),
                            "question": item.get("question", ""),
                            "choices": item.get("choices", {}),
                            "correct_answer": item.get("correct_answer", ""),
                            "explanation": item.get("explanation", ""),
                        })
                    else:
                        questions.append({"id": i + 1, "question": str(item), "choices": {}, "correct_answer": "", "explanation": ""})
                return {"questions": questions}
            return {"questions": []}

        # Fallback: treat as text
        return {"content": str(data)}

    @staticmethod
    def _coerce_numeric(value: Any) -> Optional[float]:
        """Coerce a value to a numeric type, returning None if not possible.

        Handles string numbers ("42", "3.14"), removes currency/percent symbols,
        and filters out None/NaN.

        Args:
            value: Raw value from LLM output.

        Returns:
            Float value or None if not coercible.
        """
        if value is None:
            return None
        if isinstance(value, (int, float)):
            if isinstance(value, float) and (value != value):  # NaN check
                return None
            return float(value)
        if isinstance(value, str):
            cleaned = value.strip().replace(",", "").replace("$", "").replace("%", "").replace("£", "").replace("€", "")
            if not cleaned:
                return None
            try:
                return float(cleaned)
            except ValueError:
                return None
        return None

    def _default_data_for_type(self, section_type: str, title: str) -> dict[str, Any]:
        """Return minimal valid data for a section type (LLM fallback).

        Args:
            section_type: Section type string.
            title: Section title used as fallback content.

        Returns:
            Minimal data dict matching the type's schema.
        """
        data = section_registry.get_default_data(section_type)
        # Inject title as content for header/text/alert fallbacks
        if section_type == "header":
            data["content"] = title
        elif section_type == "alert" and not data.get("message"):
            data["message"] = title
        elif section_type == "metric" and not data.get("label"):
            data["label"] = title
        return data

    async def _generate_llm_sections(
        self,
        requests: list[dict],
        rendered_prompt: str,
        use_rag: bool,
        retry_context: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Generate narrative sections via a single batch LLM call.

        Args:
            requests: List of section requests with id, type, title, order.
            rendered_prompt: Rendered prompt with extracted data context.
            use_rag: Whether to add RAG grounding instruction.
            retry_context: Quality feedback from previous attempt (for retry).

        Returns:
            List of section dicts. Empty list on failure.
        """
        # Build per-section descriptions with required field info (from registry)
        type_field_hints = section_registry.generate_type_hints_dict()

        # Build per-section descriptions — inject min_items when present
        section_desc_lines = []
        for r in requests:
            hint = type_field_hints.get(r["type"], "data: {...}")
            line = f"- Section {r['id']}: type=\"{r['type']}\", title=\"{r['title']}\" — REQUIRED {hint}"
            min_items = r.get("min_items")
            if min_items and r["type"] in ("flashcard", "quiz"):
                item_word = "cards" if r["type"] == "flashcard" else "questions"
                line += f" — MINIMUM {min_items} {item_word} required."
            section_desc_lines.append(line)
        section_descriptions = "\n".join(section_desc_lines)

        # Dynamic token budget based on expected output
        TOKEN_ESTIMATES = {
            "flashcard": 80, "quiz": 120, "timeline": 60, "table": 40,
            "text": 100, "key_value": 50, "chart_bar": 60, "chart_pie": 60,
            "chart_line": 60, "list": 50, "header": 30, "metric": 30,
            "alert": 30, "checklist": 50, "citation": 50,
        }
        estimated_tokens = sum(
            r.get("min_items", 3) * TOKEN_ESTIMATES.get(r["type"], 100)
            for r in requests
        )
        effective_max_tokens = max(
            self._max_output_tokens,
            min(estimated_tokens * 2, getattr(self._settings, "studio_max_output_tokens_cap", 16384) if self._settings else 16384),
        )

        llm_prompt = (
            f"Based on the following content, generate ONLY these sections as a JSON array:\n\n"
            f"{section_descriptions}\n\n"
            f"Each section MUST have: id, type, title, order, and a \"data\" object with the REQUIRED fields shown above.\n"
            f"Return ONLY a valid JSON array of section objects.\n\n"
            f"Content:\n{rendered_prompt}"
        )

        if retry_context:
            llm_prompt += (
                f"\n\n## QUALITY FEEDBACK FROM PREVIOUS ATTEMPT\n"
                f"Your previous output had quality issues. Fix these specific problems:\n"
                f"{retry_context}\n\n"
                f"Extract ACTUAL data values from the source material above. "
                f"Do NOT use page references, placeholders, or vague descriptions."
            )

        system_prompt = STRUCTURED_OUTPUT_SYSTEM_PROMPT
        if use_rag:
            system_prompt += STRUCTURED_OUTPUT_RAG_GROUNDING

        try:
            messages = [
                Message.system(system_prompt),
                Message.user(llm_prompt),
            ]
            result = await self._llm.generate(messages, max_tokens=effective_max_tokens)
            raw = result.content if hasattr(result, "content") else str(result)

            # Parse JSON — try direct parse first, then extraction helper
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                extracted = extract_json_from_llm_response(raw)
                if extracted:
                    try:
                        parsed = json.loads(extracted)
                    except json.JSONDecodeError:
                        parsed = None
                else:
                    parsed = None

            if parsed is None:
                logger.warning(f"generator_llm_sections_parse_failed raw_length={len(raw)} snippet={raw[:300]}")
                return [
                    {
                        "id": r["id"], "type": r["type"], "title": r["title"],
                        "order": r["order"], "data": self._default_data_for_type(r["type"], r["title"]),
                    }
                    for r in requests
                ]

            # Normalize to list of sections
            if isinstance(parsed, list):
                sections = parsed
            elif isinstance(parsed, dict) and "sections" in parsed:
                sections = parsed["sections"]
            else:
                sections = [parsed]

            # Filter out non-dict items (LLM sometimes returns strings in the array)
            sections = [s for s in sections if isinstance(s, dict)]

            # Ensure correct IDs and orders from requests
            result_sections = []
            consumed: set[int] = set()  # track consumed section indices
            for req in requests:
                matched = None
                # Pass 1: exact type + case-insensitive title
                for idx, s in enumerate(sections):
                    if idx in consumed:
                        continue
                    if (s.get("type") == req["type"]
                            and str(s.get("title", "")).strip().lower() == req["title"].strip().lower()):
                        matched = s
                        consumed.add(idx)
                        break
                # Pass 2: type-only fallback
                if not matched:
                    for idx, s in enumerate(sections):
                        if idx in consumed:
                            continue
                        if s.get("type") == req["type"]:
                            matched = s
                            consumed.add(idx)
                            break
                if matched:
                    matched["id"] = req["id"]
                    matched["order"] = req["order"]
                    # Ensure 'data' key exists — LLM may put fields at top level
                    if "data" not in matched:
                        # Move type-specific fields into data sub-key
                        data = {k: v for k, v in matched.items()
                                if k not in ("id", "type", "title", "order")}
                        matched["data"] = data if data else self._default_data_for_type(req["type"], req["title"])
                    # Normalize chart_bar: convert categories+series[].data → flat [{name,value}]
                    if req["type"] == "chart_bar" and isinstance(matched.get("data"), dict):
                        chart_data = matched["data"]
                        cats = chart_data.get("categories", [])
                        raw_series = chart_data.get("series", [])
                        if cats and raw_series and isinstance(raw_series[0], dict) and "data" in raw_series[0]:
                            flat = []
                            values = raw_series[0].get("data", [])
                            for ci, cat in enumerate(cats):
                                val = values[ci] if ci < len(values) else 0
                                flat.append({"name": str(cat), "value": val if isinstance(val, (int, float)) else 0})
                            matched["data"] = {"series": flat}
                    result_sections.append(matched)
                else:
                    result_sections.append({
                        "id": req["id"], "type": req["type"], "title": req["title"],
                        "order": req["order"], "data": self._default_data_for_type(req["type"], req["title"]),
                    })

            return result_sections

        except Exception as e:
            logger.warning(f"generator_llm_sections_failed error={e}")
            return []

    def _validate_sections(
        self,
        sections: list[dict],
        requests: list[dict],
    ) -> dict[str, Any]:
        """Validate generated sections against quantity targets.

        Counts items (cards, questions) per section type and compares against
        min_items targets from the blueprint. Returns completeness metadata.

        Args:
            sections: Generated section dicts.
            requests: Original request dicts with optional min_items.

        Returns:
            Completeness metadata dict with requested, generated, pct, and note.
        """
        # Build target counts per type
        targets: dict[str, int] = {}
        for req in requests:
            min_items = req.get("min_items")
            if min_items and min_items > 0:
                stype = req["type"]
                targets[stype] = targets.get(stype, 0) + min_items

        if not targets:
            return {}

        # Count actual items generated (using registry countable_key)
        actual: dict[str, int] = {}
        for section in sections:
            stype = section.get("type", "")
            data = section.get("data", {})
            if not isinstance(data, dict):
                continue
            countable = section_registry.get_countable_key(stype)
            if countable:
                actual[stype] = actual.get(stype, 0) + len(data.get(countable, []))

        # Build completeness for each targeted type
        completeness: dict[str, Any] = {}
        total_requested = 0
        total_generated = 0
        for stype, target in targets.items():
            generated = actual.get(stype, 0)
            total_requested += target
            total_generated += generated
            pct = round(generated / target * 100) if target > 0 else 100
            completeness[stype] = {
                "requested": target,
                "generated": generated,
                "completeness_pct": min(pct, 100),
            }

        overall_pct = round(total_generated / total_requested * 100) if total_requested > 0 else 100
        overall_pct = min(overall_pct, 100)

        # Use configurable augment deficit threshold (default 0.3 = 30% deficit)
        augment_threshold = getattr(self._settings, "studio_augment_deficit_threshold", 0.3) if self._settings else 0.3
        max_augment_retries = getattr(self._settings, "studio_max_augment_retries", 1) if self._settings else 1
        deficit_pct = (total_requested - total_generated) / total_requested if total_requested > 0 else 0

        note = None
        if deficit_pct > augment_threshold:
            note = (
                f"Generated {total_generated} of {total_requested} requested items. "
                f"Augmentation recommended — add more source material for complete results."
            )
        elif overall_pct < 100:
            note = f"Generated {total_generated} of {total_requested} requested items."

        logger.info(
            f"quantity_validated requested={total_requested} "
            f"generated={total_generated} completeness_pct={overall_pct} "
            f"deficit_pct={deficit_pct:.2f} augment_threshold={augment_threshold}"
        )

        return {
            "by_type": completeness,
            "total_requested": total_requested,
            "total_generated": total_generated,
            "completeness_pct": overall_pct,
            "note": note,
            "max_augment_retries": max_augment_retries,
        }

    async def _assemble_from_blueprint(
        self,
        blueprint: list[dict],
        state: dict[str, Any],
        rendered_prompt: str,
        template_name: str,
        vertical: str,
        use_rag: bool,
    ) -> dict[str, Any]:
        """Build structured output using deterministic section assembly.

        Data sections (key_value, table, metric, etc.) are assembled directly
        from extractor output. Narrative sections (header, text, alert) are
        generated by LLM. Both are merged into final output.

        Args:
            blueprint: Section blueprint from workflow config.
            state: Raw workflow state with extractor results.
            rendered_prompt: Rendered template prompt for LLM context.
            template_name: Template name for metadata.
            vertical: Business vertical for metadata.
            use_rag: Whether to ground LLM in RAG context.

        Returns:
            Dict with content, structured_sections, format, llm_enhanced.
        """
        logger.info(
            f"generator_blueprint_assembly sections={len(blueprint)} "
            f"template={template_name} vertical={vertical}"
        )

        sections: list[dict[str, Any]] = []
        llm_requests: list[dict] = []

        for i, entry in enumerate(blueprint):
            section_id = f"section_{i + 1}"
            stype = entry["type"]
            source = entry.get("source", "llm")
            title = entry.get("title", stype.replace("_", " ").title())

            if source == "llm":
                req = {
                    "id": section_id, "type": stype, "title": title,
                    "order": i + 1, "entry": entry,
                }
                # Apply explicit min_items from blueprint, or defaults from settings
                if entry.get("min_items"):
                    req["min_items"] = entry["min_items"]
                elif stype == "flashcard" and self._settings:
                    req["min_items"] = getattr(self._settings, "studio_default_flashcard_per_section", 5)
                elif stype == "quiz" and self._settings:
                    req["min_items"] = getattr(self._settings, "studio_default_quiz_per_section", 5)
                llm_requests.append(req)
            else:
                data = self._resolve_state_path(state, source)
                section = self._build_section_from_data(
                    section_id, stype, title, i + 1, data, entry,
                )
                if section:
                    sections.append(section)
                else:
                    logger.info(f"generator_blueprint_skip section={section_id} source={source} reason=no_data")

        # Generate LLM sections with optional quality verification + retry
        verification_result = None
        attempt = 0
        if llm_requests:
            max_retries = getattr(self._settings, "studio_max_augment_retries", 1) if self._settings else 0
            enable_verify = (
                self._output_verifier is not None
                and self._settings
                and getattr(self._settings, "enable_studio_quality_verification", True)
            )

            best_sections: list[dict[str, Any]] = []
            retry_context: Optional[str] = None

            for attempt in range(1 + (max_retries if enable_verify else 0)):
                llm_sections = await self._generate_llm_sections(
                    llm_requests, rendered_prompt, use_rag, retry_context=retry_context,
                )
                if not enable_verify:
                    best_sections = llm_sections
                    break

                try:
                    verification_result = await self._output_verifier.verify(
                        llm_sections, rendered_prompt,
                    )
                except Exception as e:
                    logger.warning(f"generator_quality_verify_error error={e}")
                    best_sections = llm_sections
                    break

                if not verification_result.needs_retry or attempt == max_retries:
                    best_sections = llm_sections
                    break

                retry_context = verification_result.retry_instructions
                logger.info(
                    f"generator_quality_retry attempt={attempt + 1} "
                    f"score={verification_result.overall_score:.1f}"
                )

            sections.extend(best_sections)

        # Sort by order
        sections.sort(key=lambda s: s.get("order", 0))

        # Design pass — apply layout hints, emphasis, and image queries
        if self._design_agent:
            try:
                design_result = await self._design_agent._optimize_layout(sections)
                logger.info(
                    f"design_pass_applied sections_optimized={design_result.get('sections_optimized', 0)}"
                )
            except Exception as e:
                logger.warning(f"design_pass_failed error={e}")

        # Stock image pass — fetch images for sections with image_query
        if (
            self._settings
            and getattr(self._settings, "enable_section_images", False)
            and any(s.get("image_query") for s in sections)
        ):
            await self._fetch_section_images(sections)

        # Validate output against quantity targets (guarded by enable_studio_validation)
        if self._settings and getattr(self._settings, "enable_studio_validation", True):
            completeness = self._validate_sections(sections, llm_requests)
        else:
            completeness = {}

        logger.info(
            f"generator_blueprint_complete total_sections={len(sections)} "
            f"deterministic={len(sections) - len(llm_requests)} llm={len(llm_requests)}"
        )

        result = {
            "content": json.dumps({"sections": sections}),
            "structured_sections": sections,
            "format": "structured_json",
            "llm_enhanced": bool(llm_requests),
        }
        if completeness:
            result["completeness"] = completeness
        if verification_result:
            result["quality_verification"] = {
                "overall_score": verification_result.overall_score,
                "attempts": attempt + 1,
                "rule_issues": verification_result.rule_issues,
            }
        return result

    async def _generate_structured_json(
        self,
        rendered_prompt: str,
        template_name: str,
        vertical: str = "",
        use_rag: bool = False,
        config: Optional[dict[str, Any]] = None,
        state: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Generate structured JSON output with typed sections for SmartCardRenderer.

        When a ``section_blueprint`` is present in config, uses deterministic
        assembly (data sections from extractor output, narrative from LLM).
        Otherwise falls back to full LLM generation.

        Args:
            rendered_prompt: Jinja2-rendered prompt with extracted data + instructions.
            template_name: Source template name for metadata.
            vertical: Business vertical for metadata.
            use_rag: When True, adds grounding instruction to system message.
            config: Step config (may contain section_blueprint).
            state: Raw workflow state for blueprint assembly.

        Returns:
            Dict with content, structured_sections, format, and llm_enhanced flag.
        """
        logger.info(
            f"generator_structured_json_requested template={template_name} "
            f"vertical={vertical} use_rag={use_rag}"
        )

        # Route to deterministic assembly when blueprint is configured
        if config and config.get("section_blueprint"):
            return await self._assemble_from_blueprint(
                config["section_blueprint"], state or {},
                rendered_prompt, template_name, vertical, use_rag,
            )

        # Build system message with structured output schema
        system_prompt = STRUCTURED_OUTPUT_SYSTEM_PROMPT
        if use_rag:
            system_prompt += STRUCTURED_OUTPUT_RAG_GROUNDING

        messages = [
            Message.system(system_prompt),
            Message.user(rendered_prompt),
        ]

        try:
            result = await self._llm.generate(
                messages,
                max_tokens=self._max_output_tokens,
            )
            raw_content = result.content if hasattr(result, "content") else str(result)

            # Extract JSON from LLM response (handles fences, preamble)
            extracted_json = extract_json_from_llm_response(raw_content)
            if not extracted_json:
                logger.warning(
                    f"generator_structured_json_extraction_failed "
                    f"template={template_name} raw_length={len(raw_content)}"
                )
                fallback = wrap_as_text_section(raw_content, template_name, vertical)
                return {
                    "content": json.dumps(fallback),
                    "structured_sections": fallback["sections"],
                    "format": "structured_json",
                    "llm_enhanced": True,
                }

            # Validate against StructuredOutput schema
            structured = validate_structured_output(extracted_json)
            if structured:
                structured_dict = structured.model_dump()
                logger.info(
                    f"generator_structured_json_validated "
                    f"sections={len(structured.sections)} template={template_name}"
                )
                return {
                    "content": json.dumps(structured_dict),
                    "structured_sections": structured_dict["sections"],
                    "format": "structured_json",
                    "llm_enhanced": True,
                }

            # Validation failed — use raw JSON as-is with fallback wrapper
            logger.warning(
                f"generator_structured_json_validation_failed "
                f"template={template_name} falling_back_to_text_section"
            )
            fallback = wrap_as_text_section(raw_content, template_name, vertical)
            return {
                "content": json.dumps(fallback),
                "structured_sections": fallback["sections"],
                "format": "structured_json",
                "llm_enhanced": True,
            }

        except Exception as e:
            # Complete failure — wrap rendered prompt as fallback
            logger.warning(f"generator_structured_json_failed error={e}")
            fallback = wrap_as_text_section(rendered_prompt, template_name, vertical)
            return {
                "content": json.dumps(fallback),
                "structured_sections": fallback["sections"],
                "format": "structured_json",
                "llm_enhanced": False,
            }

    async def _fetch_section_images(self, sections: list[dict[str, Any]]) -> None:
        """Fetch stock images for sections with image_query from design pass.

        Uses StockImageService (Unsplash → Pexels fallback chain) to attach
        image_url, image_alt, and image_attribution to sections. Capped by
        studio_max_images_per_run setting.

        Args:
            sections: List of section dicts (modified in place).
        """
        try:
            from app.platform.images.stock_image_service import StockImageService

            unsplash_key = getattr(self._settings, "unsplash_access_key", None)
            pexels_key = getattr(self._settings, "pexels_api_key", None)

            if not unsplash_key and not pexels_key:
                logger.info("stock_images_skip reason=no_api_keys")
                return

            service = StockImageService(
                unsplash_key=unsplash_key,
                pexels_key=pexels_key,
            )

            max_images = getattr(self._settings, "studio_max_images_per_run", 3)
            fetched = 0

            for section in sections:
                if fetched >= max_images:
                    break
                query = section.get("image_query")
                if not query:
                    continue
                results = await service.search(query, count=1)
                if results:
                    img = results[0]
                    section["image_url"] = img.url
                    section["image_alt"] = img.alt
                    section["image_attribution"] = img.attribution
                    fetched += 1

            logger.info(f"stock_images_fetched count={fetched} max={max_images}")

        except Exception as e:
            logger.warning(f"stock_images_failed error={e}")
