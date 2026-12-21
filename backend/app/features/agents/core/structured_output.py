"""Pydantic models and validation for structured JSON output from Generator (A5).

Defines the section-typed JSON schema that replaces raw markdown output.
Each section has a ``type`` discriminator that maps to a frontend component
in the SmartCardRenderer. The schema is intentionally lenient on ``data``
fields (dict[str, Any]) because LLMs can produce slightly variant shapes —
we validate required keys per section type but accept extra keys gracefully.

Section types (12):
    header, text, key_value, table, metric, list, alert, checklist,
    timeline, flashcard, quiz, citation

Typical flow:
    LLM text → extract_json_from_llm_response() → validate_structured_output()
    → StructuredOutput → sections array sent to frontend SmartCardRenderer.

On validation failure, wrap_as_text_section() provides graceful degradation
by wrapping raw markdown in a single ``text`` section.
"""

import copy
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)


# --- Self-Describing Section Type Registry ---


@dataclass(frozen=True)
class SectionTypeDef:
    """Self-describing section type definition.

    Carries all metadata needed by validation, LLM prompts, and defaults.
    Adding a new type here auto-updates the LLM system prompt and validation.

    Attributes:
        name: Type identifier (e.g. "header", "key_value").
        required_keys: Keys that MUST be present in the data dict.
        prompt_hint: LLM prompt hint showing required data shape.
        description: Human-readable description for LLM context.
        default_data: Fallback data when LLM fails to generate this type.
        countable_key: Key containing countable items (e.g. "cards" for flashcard).
    """

    name: str
    required_keys: tuple[str, ...] = ()
    prompt_hint: str = ""
    description: str = ""
    default_data: dict = field(default_factory=dict)
    countable_key: str = ""


class SectionTypeRegistry:
    """Thread-safe registry for section types. Django admin.register pattern.

    Single source of truth for backend validation (required_keys),
    LLM prompt generation (prompt_hint), default data fallbacks,
    and quantity validation (countable_key).
    """

    def __init__(self) -> None:
        self._types: dict[str, SectionTypeDef] = {}
        self._lock = threading.Lock()

    def register(self, type_def: SectionTypeDef) -> None:
        """Register a section type. Thread-safe."""
        with self._lock:
            self._types[type_def.name] = type_def

    def is_known(self, name: str) -> bool:
        return name in self._types

    def get(self, name: str) -> SectionTypeDef | None:
        return self._types.get(name)

    def get_required_keys(self, name: str) -> list[str]:
        td = self._types.get(name)
        return list(td.required_keys) if td else []

    def get_prompt_hint(self, name: str) -> str:
        td = self._types.get(name)
        return td.prompt_hint if td else ""

    def get_default_data(self, name: str) -> dict:
        td = self._types.get(name)
        return copy.deepcopy(td.default_data) if td else {"content": ""}

    def get_countable_key(self, name: str) -> str:
        td = self._types.get(name)
        return td.countable_key if td else ""

    def all_names(self) -> frozenset[str]:
        return frozenset(self._types.keys())

    def all_types(self) -> list[SectionTypeDef]:
        return list(self._types.values())

    def generate_type_hints_dict(self) -> dict[str, str]:
        """Auto-generate type_field_hints dict for _generate_llm_sections."""
        return {name: td.prompt_hint for name, td in self._types.items() if td.prompt_hint}


# Module-level singleton
section_registry = SectionTypeRegistry()

# Register all 15 built-in types
_BUILTINS: list[SectionTypeDef] = [
    SectionTypeDef(
        name="header", required_keys=("content",),
        prompt_hint='data: {"content": "..."}',
        description="Title/summary with optional severity badge",
        default_data={"content": "", "severity": None},
    ),
    SectionTypeDef(
        name="text", required_keys=("content",),
        prompt_hint='data: {"content": "string with markdown formatting"}',
        description="Rich narrative paragraph (supports markdown)",
        default_data={"content": ""},
    ),
    SectionTypeDef(
        name="key_value", required_keys=("items",),
        prompt_hint='data: {"items": [{"label": "...", "value": "...", "highlight": false}], "columns": 2}',
        description="Grid of label-value pairs (demographics, terms, specs)",
        default_data={"items": [], "columns": 2},
    ),
    SectionTypeDef(
        name="table", required_keys=("headers", "rows"),
        prompt_hint='data: {"headers": ["col1","col2"], "rows": [["v1","v2"]], "footer": "optional"}',
        description="Data table with headers and rows",
        default_data={"headers": [], "rows": []},
    ),
    SectionTypeDef(
        name="metric", required_keys=("value", "label"),
        prompt_hint='data: {"value": "95%", "label": "Compliance Rate", "unit": "%"}',
        description="Single prominent number/value with label",
        default_data={"value": "—", "label": ""},
    ),
    SectionTypeDef(
        name="list", required_keys=("style", "items"),
        prompt_hint='data: {"style": "ordered"|"unordered"|"checklist", "items": [{"text": "..."}]}',
        description="Ordered, unordered, or icon-annotated list",
        default_data={"style": "unordered", "items": []},
        countable_key="items",
    ),
    SectionTypeDef(
        name="alert", required_keys=("variant", "message"),
        prompt_hint='data: {"variant": "info"|"warning"|"success"|"error", "message": "...", "details": "optional"}',
        description="Warning/info/success/error banner for critical items",
        default_data={"variant": "info", "message": ""},
    ),
    SectionTypeDef(
        name="checklist", required_keys=("items",),
        prompt_hint='data: {"pass_rate": 0.8, "total": 10, "passed": 8, "items": [{"requirement": "...", "passed": true}]}',
        description="Pass/fail compliance checklist with summary",
        default_data={"items": [], "pass_rate": 0.0, "total": 0, "passed": 0},
        countable_key="items",
    ),
    SectionTypeDef(
        name="timeline", required_keys=("events",),
        prompt_hint='data: {"events": [{"date": "2024-01-15", "title": "Event", "description": "optional"}]}',
        description="Chronological sequence of events",
        default_data={"events": []},
        countable_key="events",
    ),
    SectionTypeDef(
        name="flashcard", required_keys=("cards",),
        prompt_hint='data: {"cards": [{"id": 1, "question": "Q?", "answer": "A", "topic": "Topic", "difficulty": "easy"|"medium"|"hard"}]} — Generate MULTIPLE cards with difficulty mix',
        description="Question/answer study cards for learning",
        default_data={"cards": []},
        countable_key="cards",
    ),
    SectionTypeDef(
        name="quiz", required_keys=("questions",),
        prompt_hint='data: {"questions": [{"id": 1, "question": "Q?", "choices": {"A": "opt1", "B": "opt2", "C": "opt3", "D": "opt4"}, "correct_answer": "A", "explanation": "Why A"}]} — Generate MULTIPLE questions with plausible distractors',
        description="Multiple choice questions with answers",
        default_data={"questions": []},
        countable_key="questions",
    ),
    SectionTypeDef(
        name="citation", required_keys=("entries",),
        prompt_hint='data: {"entries": [{"formatted": "APA string", "style": "APA", "raw": {"title": "...", "authors": ["..."]}}]}',
        description="Formatted bibliographic entries",
        default_data={"entries": []},
    ),
    SectionTypeDef(
        name="chart_bar", required_keys=("series",),
        prompt_hint='data: {"series": [{"name": "Q1", "value": 120}], "x_label": "Quarter", "y_label": "Revenue ($)"}',
        description="Bar chart for comparing categories or discrete values",
        default_data={"series": []},
    ),
    SectionTypeDef(
        name="chart_pie", required_keys=("slices",),
        prompt_hint='data: {"slices": [{"name": "Category A", "value": 45}], "show_legend": true, "donut": false}',
        description="Pie or donut chart for proportional breakdowns",
        default_data={"slices": [], "show_legend": True, "donut": False},
    ),
    SectionTypeDef(
        name="chart_line", required_keys=("series",),
        prompt_hint='data: {"series": [{"x": "Jan", "y": 100}], "x_label": "Month", "y_label": "Amount"}',
        description="Line chart for trends over time or sequential data",
        default_data={"series": []},
    ),
]

for _td in _BUILTINS:
    section_registry.register(_td)

# Backward-compatible constants (derived from registry at import time)
SECTION_TYPES = section_registry.all_names()
REQUIRED_DATA_KEYS: dict[str, list[str]] = {
    name: section_registry.get_required_keys(name) for name in SECTION_TYPES
}


class OutputSection(BaseModel):
    """A single typed section in the structured output.

    Attributes:
        id: Unique section identifier (e.g. "section_1").
        type: Section type discriminator — maps to a frontend component.
        title: Section heading displayed above the component.
        order: Rendering order (ascending). Frontend sorts by this.
        data: Type-specific payload. Validated for required keys per type.
    """

    id: str = Field(..., min_length=1, max_length=50)
    type: str = Field(..., min_length=1, max_length=30)
    title: str = Field(..., max_length=200)
    order: int = Field(..., ge=0)
    data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("type")
    @classmethod
    def validate_section_type(cls, v: str) -> str:
        """Warn on unknown types but don't reject — frontend falls back to text."""
        if not section_registry.is_known(v):
            logger.warning(f"structured_output_unknown_section_type type={v}")
        return v

    @field_validator("data")
    @classmethod
    def validate_data_keys(cls, v: dict[str, Any], info: Any) -> dict[str, Any]:
        """Validate required data keys for known section types.

        Uses lenient validation: warns on missing keys instead of raising,
        so partially valid LLM output is still usable.
        """
        section_type = info.data.get("type", "")
        required_keys = section_registry.get_required_keys(section_type)
        missing = [k for k in required_keys if k not in v]
        if missing:
            logger.warning(
                f"structured_output_missing_data_keys type={section_type} "
                f"missing={missing}"
            )
        return v


class StructuredOutput(BaseModel):
    """Top-level structured output from the Generator agent (A5).

    Contains metadata about the generation and an ordered array of typed
    sections that the frontend SmartCardRenderer maps to React components.

    Attributes:
        title: Report title (e.g. "Patient Summary").
        subtitle: Optional subtitle (e.g. "Jane Doe - MRN 12345").
        vertical: Business vertical (e.g. "healthcare").
        template_name: Source template that produced this output.
        generated_at: ISO timestamp of generation.
        sections: Ordered list of typed output sections.
        metadata: Generation statistics (model, tokens, timing).
    """

    title: str = Field(..., min_length=1, max_length=300)
    subtitle: Optional[str] = Field(None, max_length=300)
    vertical: str = Field("", max_length=50)
    template_name: str = Field("", max_length=100)
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    sections: list[OutputSection] = Field(..., min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)


def extract_json_from_llm_response(text: str) -> Optional[str]:
    """Extract JSON from an LLM response that may include markdown fences or preamble.

    LLMs commonly wrap JSON in triple backtick fences (```json ... ```) or
    add explanatory text before/after the JSON. This function handles those
    cases by extracting the JSON substring.

    Args:
        text: Raw LLM response text.

    Returns:
        Extracted JSON string, or None if no valid JSON found.
    """
    if not text or not text.strip():
        return None

    stripped = text.strip()

    # Case 1: Response is already clean JSON (starts with { or [)
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
            return stripped
        except json.JSONDecodeError:
            pass  # Fall through to other extraction strategies

    # Case 2: JSON wrapped in markdown fences (```json ... ``` or ``` ... ```)
    fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(fence_pattern, stripped, re.DOTALL)
    if match:
        candidate = match.group(1).strip()
        if candidate.startswith("{") or candidate.startswith("["):
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

    # Case 3: Preamble text followed by JSON — find outermost delimiters
    # Try array first ([ ... ]), then object ({ ... })
    first_bracket = stripped.find("[")
    last_bracket = stripped.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidate = stripped[first_bracket:last_bracket + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace:last_brace + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    return None


def validate_structured_output(raw_json: str) -> Optional[StructuredOutput]:
    """Parse and validate an LLM JSON response into StructuredOutput.

    Args:
        raw_json: Raw JSON string from the LLM.

    Returns:
        Validated StructuredOutput instance, or None on parse/validation failure.
    """
    try:
        data = json.loads(raw_json)
        result = StructuredOutput.model_validate(data)
        logger.info(
            f"structured_output_validated sections={len(result.sections)} "
            f"types={[s.type for s in result.sections]}"
        )
        return result
    except json.JSONDecodeError as e:
        logger.warning(f"structured_output_json_parse_failed error={e}")
        return None
    except Exception as e:
        logger.warning(f"structured_output_validation_failed error={e}")
        return None


def wrap_as_text_section(
    content: str,
    template_name: str = "",
    vertical: str = "",
) -> dict[str, Any]:
    """Wrap raw markdown content in a single-section structured output.

    Used as graceful degradation when the LLM fails to produce valid
    structured JSON. The frontend SmartCardRenderer can still render
    this as a single text section with markdown.

    Args:
        content: Raw markdown content from the LLM.
        template_name: Source template name for metadata.
        vertical: Business vertical for metadata.

    Returns:
        Dict matching StructuredOutput schema with one text section.
    """
    safe_content = (content or "").strip()
    if not safe_content:
        safe_content = "No content was generated. Please try again."
    return {
        "title": template_name.replace("_", " ").title() if template_name else "Generated Output",
        "subtitle": None,
        "vertical": vertical,
        "template_name": template_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "sections": [
            {
                "id": "section_1",
                "type": "text",
                "title": "Summary",
                "order": 1,
                "data": {"content": safe_content},
            }
        ],
        "metadata": {"fallback": True, "reason": "structured_json_generation_failed"},
    }
