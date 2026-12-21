"""Tests for platform PPTX exporter (moved from agents/export)."""

import io

import pytest
from pptx import Presentation

from app.platform.export.pptx_exporter import PptxExporter


class TestPptxExporterGenerate:
    """Tests for PptxExporter.generate() with all section types."""

    def _generate_and_load(self, sections: list[dict]) -> Presentation:
        buf = PptxExporter().generate(sections)
        assert isinstance(buf, io.BytesIO)
        buf.seek(0)
        return Presentation(buf)

    def test_empty_sections_returns_valid_pptx(self):
        prs = self._generate_and_load([])
        assert len(prs.slides) == 0

    def test_header_section(self):
        prs = self._generate_and_load([
            {"type": "header", "title": "Main Title", "data": {"subtitle": "Sub"}},
        ])
        assert len(prs.slides) == 1

    def test_text_section(self):
        prs = self._generate_and_load([
            {"type": "text", "title": "Intro", "data": {"content": "Hello world"}},
        ])
        assert len(prs.slides) == 1

    def test_key_value_section(self):
        prs = self._generate_and_load([
            {"type": "key_value", "title": "Info", "data": {"pairs": [
                {"key": "CEO", "value": "Jane"},
            ]}},
        ])
        assert len(prs.slides) == 1

    def test_table_section(self):
        prs = self._generate_and_load([
            {"type": "table", "title": "Data", "data": {
                "headers": ["A", "B"],
                "rows": [["1", "2"], ["3", "4"]],
            }},
        ])
        assert len(prs.slides) == 1

    def test_metric_section(self):
        prs = self._generate_and_load([
            {"type": "metric", "title": "Growth", "data": {"value": "23%", "unit": "YoY"}},
        ])
        assert len(prs.slides) == 1

    def test_list_section(self):
        prs = self._generate_and_load([
            {"type": "list", "title": "Items", "data": {"items": ["A", "B", "C"]}},
        ])
        assert len(prs.slides) == 1

    def test_checklist_section(self):
        prs = self._generate_and_load([
            {"type": "checklist", "title": "Checks", "data": {"items": [
                {"label": "Test", "passed": True},
                {"label": "Build", "passed": False},
            ]}},
        ])
        assert len(prs.slides) == 1

    def test_alert_section(self):
        prs = self._generate_and_load([
            {"type": "alert", "title": "Warning", "data": {"content": "Disk full"}},
        ])
        assert len(prs.slides) == 1

    def test_timeline_section(self):
        prs = self._generate_and_load([
            {"type": "timeline", "title": "History", "data": {"events": [
                {"date": "2020", "event": "Founded"},
            ]}},
        ])
        assert len(prs.slides) == 1

    def test_flashcard_section(self):
        prs = self._generate_and_load([
            {"type": "flashcard", "title": "Cards", "data": {"cards": [
                {"front": "Q", "back": "A"},
            ]}},
        ])
        assert len(prs.slides) == 1

    def test_quiz_section(self):
        prs = self._generate_and_load([
            {"type": "quiz", "title": "Quiz", "data": {"questions": [
                {"question": "2+2?", "options": ["3", "4"], "answer": "4"},
            ]}},
        ])
        assert len(prs.slides) == 1

    def test_citation_section(self):
        prs = self._generate_and_load([
            {"type": "citation", "title": "Refs", "data": {"sources": ["Source 1"]}},
        ])
        assert len(prs.slides) == 1

    def test_chart_bar_section(self):
        prs = self._generate_and_load([
            {"type": "chart_bar", "title": "Bar", "data": {
                "labels": ["Q1", "Q2"],
                "values": [100, 200],
            }},
        ])
        assert len(prs.slides) == 1

    def test_chart_pie_section(self):
        prs = self._generate_and_load([
            {"type": "chart_pie", "title": "Pie", "data": {
                "labels": ["A", "B"],
                "values": [60, 40],
            }},
        ])
        assert len(prs.slides) == 1

    def test_chart_line_section(self):
        prs = self._generate_and_load([
            {"type": "chart_line", "title": "Line", "data": {
                "labels": ["Jan", "Feb"],
                "values": [10, 20],
            }},
        ])
        assert len(prs.slides) == 1

    def test_unknown_type_falls_back_to_text(self):
        prs = self._generate_and_load([
            {"type": "custom_weird", "title": "Unknown", "data": {"content": "stuff"}},
        ])
        assert len(prs.slides) == 1

    def test_multiple_sections_create_multiple_slides(self):
        sections = [
            {"type": "header", "title": "Title", "data": {}},
            {"type": "text", "title": "Body", "data": {"content": "text"}},
            {"type": "metric", "title": "Stat", "data": {"value": "42"}},
        ]
        prs = self._generate_and_load(sections)
        assert len(prs.slides) == 3

    def test_malformed_data_does_not_crash(self):
        prs = self._generate_and_load([
            {"type": "table", "title": "Bad", "data": {"rows": "not_a_list"}},
        ])
        # Should fall back to text slide
        assert len(prs.slides) == 1


class TestPptxExporterBackwardCompat:
    """Tests for backward-compatibility shim."""

    def test_import_from_old_location(self):
        from app.features.agents.export.pptx_generator import PptxGenerator
        assert PptxGenerator is PptxExporter
