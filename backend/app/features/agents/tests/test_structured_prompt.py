"""Tests for structured prompt hardening rules (Part 1).

Verifies that anti-garbage rules 31-36 and strengthened RAG grounding
are present in the system prompt.
"""

from app.features.agents.core.structured_prompt import (
    STRUCTURED_OUTPUT_RAG_GROUNDING,
    STRUCTURED_OUTPUT_SYSTEM_PROMPT,
)


class TestPromptHardeningRules:
    """Verify anti-garbage rules are present in system prompt."""

    def test_rule_31_no_page_references(self) -> None:
        assert "NEVER use page references as data values" in STRUCTURED_OUTPUT_SYSTEM_PROMPT

    def test_rule_32_no_placeholders(self) -> None:
        assert "NEVER use placeholder values" in STRUCTURED_OUTPUT_SYSTEM_PROMPT

    def test_rule_33_concrete_values(self) -> None:
        assert "MUST have a specific, concrete value" in STRUCTURED_OUTPUT_SYSTEM_PROMPT

    def test_rule_34_no_table_cross_references(self) -> None:
        assert "table row MUST contain actual extracted data" in STRUCTURED_OUTPUT_SYSTEM_PROMPT

    def test_rule_35_no_title_repetition(self) -> None:
        assert "Do NOT repeat the section title as content" in STRUCTURED_OUTPUT_SYSTEM_PROMPT

    def test_rule_36_prefer_actual_data(self) -> None:
        assert "Prefer ACTUAL NUMBERS, DATES, NAMES, AMOUNTS" in STRUCTURED_OUTPUT_SYSTEM_PROMPT


class TestRAGGrounding:
    """Verify strengthened RAG grounding instruction."""

    def test_forbids_page_references(self) -> None:
        assert "NEVER output page references" in STRUCTURED_OUTPUT_RAG_GROUNDING

    def test_fallback_instruction(self) -> None:
        assert "Not available in provided context" in STRUCTURED_OUTPUT_RAG_GROUNDING

    def test_extract_actual_values(self) -> None:
        assert "ACTUAL data values" in STRUCTURED_OUTPUT_RAG_GROUNDING
