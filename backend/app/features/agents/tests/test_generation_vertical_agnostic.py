"""Tests for vertical-agnostic generation prompts and intents.

TDD RED phase: verifies hardcoded vertical lists are removed from
system prompts and intent examples use generic verticals.
"""

import pytest

from app.platform.config.verticals import DEFAULT_VERTICAL


class TestSystemPromptVerticalAgnostic:
    """System prompts should not contain hardcoded vertical lists."""

    def test_system_prompt_no_hardcoded_vertical_list(self):
        from app.features.agents.generation import SYSTEM_PROMPT

        # Should NOT contain the old hardcoded list
        assert "## Available Verticals" not in SYSTEM_PROMPT
        assert "healthcare, research, real_estate, personal, student" not in SYSTEM_PROMPT

    def test_metadata_aware_prompt_no_hardcoded_vertical_list(self):
        from app.features.agents.generation import METADATA_AWARE_BASE_PROMPT

        # Should NOT contain the old hardcoded list
        assert "one of: healthcare, research, real_estate, personal, student" not in METADATA_AWARE_BASE_PROMPT


class TestIntentExamplesVerticalAgnostic:
    """Intent examples should use generic verticals, not 'personal'."""

    def test_intent_examples_use_generic_verticals(self):
        from app.features.agents.generation_intents import _ALL_INTENTS

        for intent in _ALL_INTENTS:
            example = intent.get("example", "")
            # No intent example should use "personal" as vertical
            if '"vertical"' in example:
                assert '"vertical": "personal"' not in example, (
                    f"Intent '{intent['name']}' still uses 'personal' as vertical"
                )


class TestGenerateAndRunDefaultVertical:
    """generate-and-run should use DEFAULT_VERTICAL, not 'personal'."""

    def test_generate_and_run_default_vertical_is_general(self):
        """The default vertical fallback must be 'general', not 'personal'."""
        assert DEFAULT_VERTICAL == "general"
