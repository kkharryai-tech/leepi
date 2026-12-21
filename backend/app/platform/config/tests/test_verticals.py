"""Tests for central vertical configuration module."""

from app.platform.config.verticals import (
    DEFAULT_VERTICAL,
    VERTICAL_PROMPT_HINT,
    VERTICAL_EXAMPLES,
)


class TestVerticalConstants:
    """Verify centralized vertical constants."""

    def test_default_vertical_is_general(self):
        assert DEFAULT_VERTICAL == "general"

    def test_vertical_prompt_hint_contains_examples(self):
        assert "healthcare" in VERTICAL_PROMPT_HINT
        assert "culinary" in VERTICAL_PROMPT_HINT
        assert "architecture" in VERTICAL_PROMPT_HINT

    def test_vertical_examples_are_lowercase(self):
        for v in VERTICAL_EXAMPLES:
            assert v == v.lower(), f"Vertical example '{v}' is not lowercase"

    def test_no_old_hardcoded_verticals_in_default(self):
        """DEFAULT_VERTICAL must NOT be 'personal' (old hardcoded default)."""
        assert DEFAULT_VERTICAL != "personal"
        assert DEFAULT_VERTICAL != "student"

    def test_vertical_examples_non_empty(self):
        assert len(VERTICAL_EXAMPLES) >= 8
