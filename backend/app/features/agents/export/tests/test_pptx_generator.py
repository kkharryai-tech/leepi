"""Tests for PptxGenerator — structured sections to PPTX slides.

Tests each section type produces a valid slide in the output.
"""

import io
import pytest

from pptx import Presentation

from app.features.agents.export.pptx_generator import PptxGenerator


@pytest.fixture
def generator():
    return PptxGenerator()


def _load_pptx(buf: io.BytesIO) -> Presentation:
    """Load a PPTX from a BytesIO buffer."""
    buf.seek(0)
    return Presentation(buf)


# ---------------------------------------------------------------------------
# Basic Generation
# ---------------------------------------------------------------------------

class TestBasicGeneration:
    """Core generation behavior."""

    def test_empty_sections_produces_valid_pptx(self, generator: PptxGenerator):
        buf = generator.generate([])
        prs = _load_pptx(buf)
        assert len(prs.slides) == 0

    def test_single_section_produces_one_slide(self, generator: PptxGenerator):
        sections = [{"type": "header", "title": "Hello", "data": {}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_multiple_sections_produce_multiple_slides(self, generator: PptxGenerator):
        sections = [
            {"type": "header", "title": "Title", "data": {}},
            {"type": "text", "title": "Body", "data": {"content": "Hello world"}},
            {"type": "list", "title": "Items", "data": {"items": ["a", "b"]}},
        ]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 3

    def test_output_is_valid_bytes_io(self, generator: PptxGenerator):
        sections = [{"type": "text", "title": "Test", "data": {"content": "hi"}}]
        buf = generator.generate(sections)
        assert isinstance(buf, io.BytesIO)
        assert buf.tell() == 0  # Seek was reset
        assert len(buf.getvalue()) > 0


# ---------------------------------------------------------------------------
# Section Types — each must produce a valid slide
# ---------------------------------------------------------------------------

class TestHeaderSection:
    """Header section → title slide."""

    def test_header_section(self, generator: PptxGenerator):
        sections = [{"type": "header", "title": "My Presentation", "data": {"subtitle": "Q4 Results"}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_header_with_content_fallback(self, generator: PptxGenerator):
        sections = [{"type": "header", "title": "", "data": {"content": "Fallback Title"}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestTextSection:
    """Text section → content slide."""

    def test_text_section(self, generator: PptxGenerator):
        sections = [{"type": "text", "title": "Overview", "data": {"content": "This is a detailed overview."}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_text_with_list_content(self, generator: PptxGenerator):
        sections = [{"type": "text", "title": "Notes", "data": {"content": ["Line 1", "Line 2"]}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_text_truncates_long_content(self, generator: PptxGenerator):
        sections = [{"type": "text", "title": "Long", "data": {"content": "x" * 5000}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestKeyValueSection:
    """Key-value section → two-column layout."""

    def test_key_value_section(self, generator: PptxGenerator):
        sections = [{
            "type": "key_value", "title": "Details",
            "data": {"pairs": [
                {"key": "Author", "value": "John Doe"},
                {"key": "Date", "value": "2026-02-18"},
            ]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_key_value_from_flat_dict(self, generator: PptxGenerator):
        sections = [{
            "type": "key_value", "title": "Meta",
            "data": {"author": "Jane", "version": "2.0"},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestTableSection:
    """Table section → table slide."""

    def test_table_with_headers_and_rows(self, generator: PptxGenerator):
        sections = [{
            "type": "table", "title": "Data",
            "data": {
                "headers": ["Name", "Score", "Grade"],
                "rows": [
                    {"Name": "Alice", "Score": 95, "Grade": "A"},
                    {"Name": "Bob", "Score": 82, "Grade": "B"},
                ],
            },
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_table_with_list_rows(self, generator: PptxGenerator):
        sections = [{
            "type": "table", "title": "Grid",
            "data": {
                "headers": ["A", "B"],
                "rows": [["1", "2"], ["3", "4"]],
            },
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_table_infers_headers_from_dict_rows(self, generator: PptxGenerator):
        sections = [{
            "type": "table", "title": "Auto Headers",
            "data": {"rows": [{"x": 1, "y": 2}]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_table_no_data_falls_back_to_text(self, generator: PptxGenerator):
        sections = [{"type": "table", "title": "Empty", "data": {}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestMetricSection:
    """Metric section → big number slide."""

    def test_metric_section(self, generator: PptxGenerator):
        sections = [{
            "type": "metric", "title": "Revenue",
            "data": {"value": "$1.2M", "unit": "USD", "description": "Annual revenue"},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestListSection:
    """List section → bullet point slide."""

    def test_list_section(self, generator: PptxGenerator):
        sections = [{
            "type": "list", "title": "Takeaways",
            "data": {"items": ["First point", "Second point", "Third point"]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_list_with_dict_items(self, generator: PptxGenerator):
        sections = [{
            "type": "list", "title": "Items",
            "data": {"items": [{"text": "Item 1"}, {"text": "Item 2"}]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestChecklistSection:
    """Checklist section → check/cross marks."""

    def test_checklist_section(self, generator: PptxGenerator):
        sections = [{
            "type": "checklist", "title": "Criteria",
            "data": {"items": [
                {"label": "Grammar", "passed": True},
                {"label": "Formatting", "passed": False},
            ]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestAlertSection:
    """Alert section → colored warning slide."""

    def test_alert_section(self, generator: PptxGenerator):
        sections = [{
            "type": "alert", "title": "Warning",
            "data": {"content": "Critical issue detected!"},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestTimelineSection:
    """Timeline section → sequential entries."""

    def test_timeline_section(self, generator: PptxGenerator):
        sections = [{
            "type": "timeline", "title": "Events",
            "data": {"entries": [
                {"date": "2026-01", "event": "Project started"},
                {"date": "2026-02", "event": "MVP launched"},
            ]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestFlashcardSection:
    """Flashcard section → Q&A pairs."""

    def test_flashcard_section(self, generator: PptxGenerator):
        sections = [{
            "type": "flashcard", "title": "Study Cards",
            "data": {"cards": [
                {"front": "What is Python?", "back": "A programming language"},
                {"front": "What is FastAPI?", "back": "A web framework"},
            ]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestQuizSection:
    """Quiz section → multiple choice."""

    def test_quiz_section(self, generator: PptxGenerator):
        sections = [{
            "type": "quiz", "title": "Quiz",
            "data": {"questions": [
                {"question": "What is 2+2?", "options": ["3", "4", "5"]},
            ]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestCitationSection:
    """Citation section → reference list."""

    def test_citation_section(self, generator: PptxGenerator):
        sections = [{
            "type": "citation", "title": "References",
            "data": {"citations": ["Source 1", "Source 2"]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestChartBarSection:
    """Bar chart section."""

    def test_chart_bar_section(self, generator: PptxGenerator):
        sections = [{
            "type": "chart_bar", "title": "Sales",
            "data": {"labels": ["Q1", "Q2", "Q3"], "values": [100, 200, 150]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_chart_bar_no_data_falls_back(self, generator: PptxGenerator):
        sections = [{"type": "chart_bar", "title": "Empty", "data": {}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestChartPieSection:
    """Pie chart section."""

    def test_chart_pie_section(self, generator: PptxGenerator):
        sections = [{
            "type": "chart_pie", "title": "Market Share",
            "data": {"labels": ["A", "B", "C"], "values": [40, 35, 25]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


class TestChartLineSection:
    """Line chart section."""

    def test_chart_line_section(self, generator: PptxGenerator):
        sections = [{
            "type": "chart_line", "title": "Growth",
            "data": {"labels": ["Jan", "Feb", "Mar"], "values": [10, 20, 15]},
        }]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


# ---------------------------------------------------------------------------
# Fallback & Error Handling
# ---------------------------------------------------------------------------

class TestFallbackAndErrors:
    """Unknown types and error resilience."""

    def test_unknown_section_type_falls_back_to_text(self, generator: PptxGenerator):
        sections = [{"type": "unknown_widget", "title": "Mystery", "data": {"content": "data"}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_malformed_data_doesnt_crash(self, generator: PptxGenerator):
        sections = [{"type": "table", "title": "Bad", "data": "not a dict"}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1

    def test_missing_type_defaults_to_text(self, generator: PptxGenerator):
        sections = [{"title": "No Type", "data": {"content": "hello"}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 1


# ---------------------------------------------------------------------------
# Full Presentation Integration
# ---------------------------------------------------------------------------

class TestFullPresentation:
    """Complete presentation with mixed section types."""

    def test_complete_presentation(self, generator: PptxGenerator):
        sections = [
            {"type": "header", "title": "Q4 Results", "data": {"subtitle": "Company Overview"}},
            {"type": "text", "title": "Executive Summary", "data": {"content": "Great quarter."}},
            {"type": "metric", "title": "Revenue", "data": {"value": "$5M"}},
            {"type": "chart_bar", "title": "By Region", "data": {"labels": ["US", "EU"], "values": [3, 2]}},
            {"type": "table", "title": "Details", "data": {"headers": ["Region", "Revenue"], "rows": [["US", "3M"], ["EU", "2M"]]}},
            {"type": "key_value", "title": "Highlights", "data": {"pairs": [{"key": "Growth", "value": "25%"}]}},
            {"type": "list", "title": "Next Steps", "data": {"items": ["Expand", "Hire"]}},
            {"type": "checklist", "title": "Goals", "data": {"items": [{"label": "Revenue target", "passed": True}]}},
        ]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        assert len(prs.slides) == 8

    def test_widescreen_dimensions(self, generator: PptxGenerator):
        sections = [{"type": "header", "title": "Test", "data": {}}]
        buf = generator.generate(sections)
        prs = _load_pptx(buf)
        # Default 16:9 widescreen
        assert prs.slide_width > prs.slide_height
