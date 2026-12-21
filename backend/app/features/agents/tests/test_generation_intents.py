"""Tests for WorkflowIntentRouter — keyword-based intent classification.

Tests all 12 intents: compare, study, extract, timeline, presentation,
review, analyze, report, summarize, transcribe, creative, general (fallback).
"""

import pytest

from app.features.agents.generation_intents import (
    WorkflowIntentRouter,
    WorkflowIntent,
)


@pytest.fixture
def router():
    return WorkflowIntentRouter()


# ---------------------------------------------------------------------------
# Compare Intent
# ---------------------------------------------------------------------------

class TestCompareIntent:
    """Compare intent keyword classification."""

    def test_compare_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("compare these two documents")
        assert result.name == "compare"

    def test_contrast_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("contrast the findings between reports")
        assert result.name == "compare"

    def test_side_by_side_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("show me a side by side comparison")
        assert result.name == "compare"

    def test_vs_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("document A vs document B")
        assert result.name == "compare"

    def test_compare_has_table_section(self, router: WorkflowIntentRouter):
        result = router.classify("compare these docs")
        assert "table" in result.recommended_sections

    def test_compare_has_rules(self, router: WorkflowIntentRouter):
        result = router.classify("compare docs")
        assert "COMPARISON" in result.rules

    def test_compare_has_example(self, router: WorkflowIntentRouter):
        result = router.classify("compare docs")
        assert "document_comparison" in result.example


# ---------------------------------------------------------------------------
# Study Intent
# ---------------------------------------------------------------------------

class TestStudyIntent:
    """Study/learning intent classification."""

    def test_flashcard_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("make flashcards from this chapter")
        assert result.name == "study"

    def test_quiz_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("generate a quiz for me")
        assert result.name == "study"

    def test_study_guide_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("create a study guide")
        assert result.name == "study"

    def test_exam_prep_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("help me with exam prep")
        assert result.name == "study"

    def test_study_has_flashcard_section(self, router: WorkflowIntentRouter):
        result = router.classify("make flashcards")
        assert "flashcard" in result.recommended_sections


# ---------------------------------------------------------------------------
# Extract Intent
# ---------------------------------------------------------------------------

class TestExtractIntent:
    """Extract intent classification."""

    def test_extract_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("extract all dates from the document")
        assert result.name == "extract"

    def test_list_all_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("list all the names mentioned")
        assert result.name == "extract"

    def test_pull_out_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("pull out the key figures")
        assert result.name == "extract"

    def test_extract_has_table_section(self, router: WorkflowIntentRouter):
        result = router.classify("extract data")
        assert "table" in result.recommended_sections


# ---------------------------------------------------------------------------
# Timeline Intent
# ---------------------------------------------------------------------------

class TestTimelineIntent:
    """Timeline intent classification."""

    def test_timeline_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("create a timeline of events")
        assert result.name == "timeline"

    def test_chronological_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("show events in chronological order")
        assert result.name == "timeline"

    def test_milestones_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("show the milestones over time")
        assert result.name == "timeline"

    def test_timeline_has_timeline_section(self, router: WorkflowIntentRouter):
        result = router.classify("create timeline")
        assert "timeline" in result.recommended_sections


# ---------------------------------------------------------------------------
# Presentation Intent (NEW)
# ---------------------------------------------------------------------------

class TestPresentationIntent:
    """Presentation/slide deck intent classification."""

    def test_presentation_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("create a presentation about our Q4 results")
        assert result.name == "presentation"

    def test_slide_deck_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("can u create a presentation slide deck, a 5 page slide deck")
        assert result.name == "presentation"

    def test_pptx_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("make a pptx from this document")
        assert result.name == "presentation"

    def test_powerpoint_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("generate a powerpoint from my notes")
        assert result.name == "presentation"

    def test_pitch_deck_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("create an investor pitch deck")
        assert result.name == "presentation"

    def test_keynote_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("make a keynote from this report")
        assert result.name == "presentation"

    def test_slides_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("give me 10 slides on this topic")
        assert result.name == "presentation"

    def test_presentation_has_chart_section(self, router: WorkflowIntentRouter):
        result = router.classify("create slides")
        assert "chart_bar" in result.recommended_sections

    def test_presentation_has_metric_section(self, router: WorkflowIntentRouter):
        result = router.classify("make a presentation")
        assert "metric" in result.recommended_sections

    def test_presentation_example_is_valid(self, router: WorkflowIntentRouter):
        result = router.classify("slide deck please")
        assert "presentation_generator" in result.example

    def test_presentation_confidence_above_threshold(self, router: WorkflowIntentRouter):
        result = router.classify("create a slide deck presentation")
        assert result.confidence >= 0.7


# ---------------------------------------------------------------------------
# Report Intent (NEW)
# ---------------------------------------------------------------------------

class TestReportIntent:
    """Report/formal document intent classification."""

    def test_report_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("I need a detailed report on the sales data")
        assert result.name == "report"

    def test_whitepaper_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("put together a whitepaper about best practices")
        assert result.name == "report"

    def test_audit_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("run a full audit of our financials")
        assert result.name == "report"

    def test_briefing_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("prepare a briefing document")
        assert result.name == "report"

    def test_assessment_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("provide an assessment of the situation")
        assert result.name == "report"

    def test_report_has_citation_section(self, router: WorkflowIntentRouter):
        result = router.classify("I need a report please")
        assert "citation" in result.recommended_sections

    def test_report_example_is_valid(self, router: WorkflowIntentRouter):
        result = router.classify("write a report")
        assert "formal_report" in result.example


# ---------------------------------------------------------------------------
# Creative Intent (NEW)
# ---------------------------------------------------------------------------

class TestCreativeIntent:
    """Creative/writing intent classification."""

    def test_write_email_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("write an email to the team about the project update")
        assert result.name == "creative"

    def test_draft_blog_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("draft a blog post about machine learning")
        assert result.name == "creative"

    def test_compose_letter_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("compose a formal letter to the client")
        assert result.name == "creative"

    def test_brainstorm_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("brainstorm ideas for the marketing campaign")
        assert result.name == "creative"

    def test_essay_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("write an essay on climate change")
        assert result.name == "creative"

    def test_creative_has_text_section(self, router: WorkflowIntentRouter):
        result = router.classify("write a blog post")
        assert "text" in result.recommended_sections

    def test_creative_example_is_valid(self, router: WorkflowIntentRouter):
        result = router.classify("draft an article")
        assert "content_writer" in result.example


# ---------------------------------------------------------------------------
# Transcribe Intent (NEW)
# ---------------------------------------------------------------------------

class TestTranscribeIntent:
    """Transcription/media processing intent classification."""

    def test_transcribe_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("transcribe this audio file")
        assert result.name == "transcribe"

    def test_meeting_notes_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("generate meeting notes from the recording")
        assert result.name == "transcribe"

    def test_podcast_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("process this podcast and get notes")
        assert result.name == "transcribe"

    def test_transcript_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("get the transcript of this video")
        assert result.name == "transcribe"

    def test_caption_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("add captions to this recording")
        assert result.name == "transcribe"

    def test_minutes_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("create minutes from the board meeting")
        assert result.name == "transcribe"

    def test_transcribe_has_timeline_section(self, router: WorkflowIntentRouter):
        result = router.classify("transcribe this")
        assert "timeline" in result.recommended_sections

    def test_transcribe_example_is_valid(self, router: WorkflowIntentRouter):
        result = router.classify("transcribe audio")
        assert "media_processor" in result.example


# ---------------------------------------------------------------------------
# Review Intent (NEW)
# ---------------------------------------------------------------------------

class TestReviewIntent:
    """Review/evaluation intent classification."""

    def test_review_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("review this document for errors")
        assert result.name == "review"

    def test_critique_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("critique this research paper")
        assert result.name == "review"

    def test_proofread_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("proofread my essay")
        assert result.name == "review"

    def test_grade_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("grade this assignment")
        assert result.name == "review"

    def test_compliance_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("check compliance with regulations")
        assert result.name == "review"

    def test_quality_check_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("run a quality check on the code")
        assert result.name == "review"

    def test_review_has_checklist_section(self, router: WorkflowIntentRouter):
        result = router.classify("review this")
        assert "checklist" in result.recommended_sections

    def test_review_has_metric_section(self, router: WorkflowIntentRouter):
        result = router.classify("review this")
        assert "metric" in result.recommended_sections

    def test_review_example_is_valid(self, router: WorkflowIntentRouter):
        result = router.classify("review document")
        assert "content_reviewer" in result.example


# ---------------------------------------------------------------------------
# Analyze Intent
# ---------------------------------------------------------------------------

class TestAnalyzeIntent:
    """Analyze intent classification."""

    def test_analyze_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("analyze the financial data")
        assert result.name == "analyze"

    def test_insights_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("give me insights from this dataset")
        assert result.name == "analyze"

    def test_deep_dive_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("do a deep dive into the results")
        assert result.name == "analyze"

    def test_analyze_has_chart_section(self, router: WorkflowIntentRouter):
        result = router.classify("analyze data")
        assert "chart_bar" in result.recommended_sections


# ---------------------------------------------------------------------------
# Summarize Intent
# ---------------------------------------------------------------------------

class TestSummarizeIntent:
    """Summarize intent classification."""

    def test_summarize_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("summarize this document")
        assert result.name == "summarize"

    def test_tldr_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("give me a tldr")
        assert result.name == "summarize"

    def test_key_points_keyword(self, router: WorkflowIntentRouter):
        result = router.classify("give me the key points of this document")
        assert result.name == "summarize"

    def test_summarize_has_list_section(self, router: WorkflowIntentRouter):
        result = router.classify("summarize")
        assert "list" in result.recommended_sections


# ---------------------------------------------------------------------------
# General Fallback (Permissive)
# ---------------------------------------------------------------------------

class TestGeneralFallback:
    """General fallback — permissive, lets LLM decide freely."""

    def test_unknown_prompt_falls_to_general(self, router: WorkflowIntentRouter):
        result = router.classify("convert my recipe into a shopping list")
        assert result.name == "general"

    def test_general_confidence_is_lower(self, router: WorkflowIntentRouter):
        result = router.classify("do something completely novel with this")
        assert result.confidence == 0.5

    def test_general_rules_are_permissive(self, router: WorkflowIntentRouter):
        result = router.classify("make something from my data")
        assert "complete freedom" in result.rules
        assert "15 section types" in result.rules

    def test_general_recommends_all_sections(self, router: WorkflowIntentRouter):
        result = router.classify("random request")
        assert len(result.recommended_sections) == 15

    def test_general_rules_mention_matching_request(self, router: WorkflowIntentRouter):
        result = router.classify("whatever the user wants")
        assert "Match the output to what was requested" in result.rules

    def test_general_does_not_constrain_to_generic_sections(self, router: WorkflowIntentRouter):
        result = router.classify("novel request type")
        # Should NOT have the old constraining rules
        assert "Uses diverse section types" not in result.rules


# ---------------------------------------------------------------------------
# WorkflowIntent Dataclass
# ---------------------------------------------------------------------------

class TestWorkflowIntentDataclass:
    """WorkflowIntent dataclass structure."""

    def test_intent_has_required_fields(self, router: WorkflowIntentRouter):
        result = router.classify("compare these docs")
        assert isinstance(result.name, str)
        assert isinstance(result.confidence, float)
        assert isinstance(result.rules, str)
        assert isinstance(result.example, str)
        assert isinstance(result.recommended_sections, list)
        assert isinstance(result.reasoning, str)

    def test_intent_confidence_range(self, router: WorkflowIntentRouter):
        result = router.classify("compare these docs")
        assert 0.0 <= result.confidence <= 1.0


# ---------------------------------------------------------------------------
# Priority Ordering
# ---------------------------------------------------------------------------

class TestPriorityOrdering:
    """Intent priority ordering — first match with highest count wins."""

    def test_presentation_beats_creative_for_create_presentation(
        self, router: WorkflowIntentRouter
    ):
        """'create a presentation' matches both creative ('create') and
        presentation ('presentation'). Presentation should win because it
        matches more keywords."""
        result = router.classify("create a presentation")
        assert result.name == "presentation"

    def test_study_beats_general_for_flashcard(self, router: WorkflowIntentRouter):
        result = router.classify("make flashcards")
        assert result.name == "study"

    def test_review_beats_analyze_for_review_document(
        self, router: WorkflowIntentRouter
    ):
        """'review' was removed from analyze keywords to avoid conflict."""
        result = router.classify("review this document")
        assert result.name == "review"

    def test_multiple_keyword_match_increases_confidence(
        self, router: WorkflowIntentRouter
    ):
        """More keyword matches → higher confidence."""
        single = router.classify("compare docs")
        multi = router.classify("compare and contrast the differences")
        assert multi.confidence >= single.confidence


# ---------------------------------------------------------------------------
# Confidence Threshold
# ---------------------------------------------------------------------------

class TestConfidenceThreshold:
    """Confidence threshold is configurable."""

    def test_default_threshold(self):
        router = WorkflowIntentRouter()
        assert router._confidence_threshold == 0.7

    def test_custom_threshold(self):
        router = WorkflowIntentRouter(confidence_threshold=0.9)
        assert router._confidence_threshold == 0.9

    def test_confidence_increases_with_match_count(
        self, router: WorkflowIntentRouter
    ):
        result = router.classify("compare and contrast side by side differences")
        assert result.confidence > 0.7

    def test_confidence_capped_at_095(self, router: WorkflowIntentRouter):
        result = router.classify(
            "compare contrast differences side by side versus"
        )
        assert result.confidence <= 0.95


# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge cases and robustness."""

    def test_empty_prompt(self, router: WorkflowIntentRouter):
        result = router.classify("")
        assert result.name == "general"

    def test_whitespace_only_prompt(self, router: WorkflowIntentRouter):
        result = router.classify("   ")
        assert result.name == "general"

    def test_case_insensitive(self, router: WorkflowIntentRouter):
        result = router.classify("COMPARE THESE DOCUMENTS")
        assert result.name == "compare"

    def test_mixed_case(self, router: WorkflowIntentRouter):
        result = router.classify("Create a Slide Deck")
        assert result.name == "presentation"

    def test_all_12_intent_names(self, router: WorkflowIntentRouter):
        """Verify all 12 intents are reachable."""
        prompts = {
            "compare": "compare these two docs",
            "study": "make flashcards from chapter 5",
            "extract": "extract all names from the doc",
            "timeline": "create a timeline of events",
            "presentation": "make a slide deck",
            "review": "review this for errors",
            "analyze": "analyze the financial data",
            "report": "generate a formal report",
            "summarize": "summarize the document",
            "transcribe": "transcribe this audio",
            "creative": "write a blog post about this",
            "general": "turn this into a shopping list",
        }
        for expected_name, prompt in prompts.items():
            result = router.classify(prompt)
            assert result.name == expected_name, (
                f"Expected '{expected_name}' for '{prompt}', got '{result.name}'"
            )
