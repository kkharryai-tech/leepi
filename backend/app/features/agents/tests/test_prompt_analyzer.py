"""Tests for prompt_analyzer — regex-based quantity/directive extraction.

TDD: Written before implementation (Phase 1 of Smart Studio pipeline).
"""

import pytest

from app.features.agents.prompt_analyzer import PromptDirectives, analyze_prompt


class TestAnalyzePrompt:
    """Test the analyze_prompt function."""

    # --- Quantity extraction ---

    def test_extracts_flashcard_count(self):
        result = analyze_prompt("Create 10 flashcards about biology")
        assert result.quantities.get("flashcard") == 10
        assert result.total_items == 10

    def test_extracts_quiz_count(self):
        result = analyze_prompt("Generate a quiz with 8 questions")
        assert result.quantities.get("question") == 8
        assert result.total_items == 8

    def test_extracts_multiple_quantities(self):
        result = analyze_prompt("Make 5 flashcards and 3 questions")
        assert result.quantities.get("flashcard") == 5
        assert result.quantities.get("question") == 3
        assert result.total_items == 8

    def test_extracts_plural_forms(self):
        result = analyze_prompt("Create 12 cards from my notes")
        assert result.quantities.get("card") == 12

    def test_extracts_slide_count(self):
        result = analyze_prompt("Make a presentation with 15 slides")
        assert result.quantities.get("slide") == 15
        assert result.total_items == 15

    def test_extracts_section_count(self):
        result = analyze_prompt("Create a report with 6 sections")
        assert result.quantities.get("section") == 6

    def test_extracts_chart_count(self):
        result = analyze_prompt("Include 3 charts in the analysis")
        assert result.quantities.get("chart") == 3

    def test_extracts_item_count(self):
        result = analyze_prompt("Generate 20 items from the document")
        assert result.quantities.get("item") == 20

    def test_no_quantity_returns_empty(self):
        result = analyze_prompt("Summarize this document")
        assert result.quantities == {}
        assert result.total_items is None

    # --- Page target ---

    def test_extracts_page_target_with_hyphen(self):
        result = analyze_prompt("Create a 2-page report")
        assert result.page_target == 2

    def test_extracts_page_target_with_space(self):
        result = analyze_prompt("Generate a 3 page summary")
        assert result.page_target == 3

    def test_extracts_page_target_from_quantity(self):
        result = analyze_prompt("Make 5 pages of content")
        assert result.page_target == 5

    def test_no_page_target(self):
        result = analyze_prompt("Create flashcards")
        assert result.page_target is None

    # --- Detail level ---

    def test_detects_brief_detail(self):
        result = analyze_prompt("Give me a brief summary")
        assert result.detail_level == "brief"

    def test_detects_detailed_level(self):
        result = analyze_prompt("Create a detailed analysis")
        assert result.detail_level == "detailed"

    def test_detects_comprehensive_level(self):
        result = analyze_prompt("Provide a comprehensive review")
        assert result.detail_level == "comprehensive"

    def test_detects_thorough_as_comprehensive(self):
        result = analyze_prompt("Do a thorough examination")
        assert result.detail_level == "comprehensive"

    def test_detects_in_depth_as_comprehensive(self):
        result = analyze_prompt("Give me an in-depth analysis")
        assert result.detail_level == "comprehensive"

    def test_default_detail_level(self):
        result = analyze_prompt("Create 10 flashcards")
        assert result.detail_level == "default"

    # --- Raw prompt preserved ---

    def test_preserves_raw_prompt(self):
        prompt = "Create 10 flashcards about biology"
        result = analyze_prompt(prompt)
        assert result.raw_prompt == prompt

    # --- Edge cases ---

    def test_empty_prompt(self):
        result = analyze_prompt("")
        assert result.quantities == {}
        assert result.total_items is None
        assert result.page_target is None
        assert result.detail_level == "default"

    def test_prompt_with_no_numbers(self):
        result = analyze_prompt("summarize the document briefly")
        assert result.quantities == {}
        assert result.detail_level == "brief"

    def test_large_number_extraction(self):
        result = analyze_prompt("Create 100 flashcards")
        assert result.quantities.get("flashcard") == 100

    def test_case_insensitive(self):
        result = analyze_prompt("Create 10 FLASHCARDS about biology")
        assert result.quantities.get("flashcard") == 10


class TestPromptDirectives:
    """Test the PromptDirectives dataclass."""

    def test_default_values(self):
        d = PromptDirectives(raw_prompt="test")
        assert d.quantities == {}
        assert d.total_items is None
        assert d.page_target is None
        assert d.detail_level == "default"
        assert d.raw_prompt == "test"

    def test_custom_values(self):
        d = PromptDirectives(
            quantities={"flashcard": 10},
            total_items=10,
            page_target=2,
            detail_level="detailed",
            raw_prompt="test",
        )
        assert d.quantities == {"flashcard": 10}
        assert d.total_items == 10
        assert d.page_target == 2
