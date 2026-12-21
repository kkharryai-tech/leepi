"""Tests for platform PDF exporter."""

import io
from unittest.mock import patch, MagicMock

import pytest

from app.platform.export.pdf_exporter import ExportUnavailableError, PdfExporter
from app.platform.export.types import BrandConfig, ExportSection, ExportTable


def _make_mock_html():
    """Create a mock WeasyPrint HTML class."""
    mock_html_cls = MagicMock()
    mock_html_cls.return_value.write_pdf.return_value = b"%PDF-fake"
    return mock_html_cls


class TestPdfExporterGenerate:
    """Tests for PdfExporter.generate() from ExportSection list."""

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_generate_returns_bytesio(self, mock_get_html):
        mock_get_html.return_value = _make_mock_html()
        sections = [
            ExportSection(type="text", title="Intro", data={"content": "Hello"}),
        ]
        buf = PdfExporter().generate(sections, title="Test Report")
        assert isinstance(buf, io.BytesIO)
        buf.seek(0)
        assert buf.read() == b"%PDF-fake"

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_generate_passes_html_to_weasyprint(self, mock_get_html):
        mock_cls = _make_mock_html()
        mock_get_html.return_value = mock_cls
        sections = [
            ExportSection(type="header", title="Main Title", data={}),
            ExportSection(type="table", title="Data", data={"headers": ["A"], "rows": [["1"]]}),
        ]
        PdfExporter().generate(sections, title="Report", subtitle="Sub")
        call_args = mock_cls.call_args
        html_string = call_args.kwargs.get("string", call_args[1].get("string", ""))
        assert "Main Title" in html_string
        assert "Report" in html_string
        assert "Sub" in html_string

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_generate_renders_all_section_types(self, mock_get_html):
        mock_get_html.return_value = _make_mock_html()
        sections = [
            ExportSection(type="header", title="H", data={}),
            ExportSection(type="text", title="T", data={"content": "text"}),
            ExportSection(type="table", title="Tbl", data={"headers": ["A"], "rows": [["1"]]}),
            ExportSection(type="key_value", title="KV", data={"pairs": [{"key": "k", "value": "v"}]}),
            ExportSection(type="metric", title="M", data={"value": "99"}),
            ExportSection(type="list", title="L", data={"items": ["a"]}),
            ExportSection(type="checklist", title="CL", data={"items": [{"text": "x", "checked": True}]}),
            ExportSection(type="alert", title="A", data={"message": "warn"}),
            ExportSection(type="timeline", title="TL", data={"events": [{"date": "2020", "event": "e"}]}),
            ExportSection(type="flashcard", title="FC", data={"cards": [{"front": "q", "back": "a"}]}),
            ExportSection(type="quiz", title="Q", data={"questions": [{"question": "?", "options": ["a"], "answer": "a"}]}),
            ExportSection(type="citation", title="C", data={"sources": [{"source": "s", "text": "t"}]}),
            ExportSection(type="chart_bar", title="CB", data={"labels": ["x"], "values": [1]}),
            ExportSection(type="chart_pie", title="CP", data={"labels": ["x"], "values": [1]}),
            ExportSection(type="chart_line", title="CLn", data={"labels": ["x"], "values": [1]}),
        ]
        buf = PdfExporter().generate(sections)
        assert isinstance(buf, io.BytesIO)


class TestPdfExporterGenerateFromTables:
    """Tests for PdfExporter.generate_from_tables()."""

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_generate_from_tables(self, mock_get_html):
        mock_cls = _make_mock_html()
        mock_get_html.return_value = mock_cls
        tables = [ExportTable(title="T1", headers=["A"], rows=[["1"]])]
        buf = PdfExporter().generate_from_tables(tables, title="Tables Report")
        assert isinstance(buf, io.BytesIO)
        call_args = mock_cls.call_args
        html_string = call_args.kwargs.get("string", call_args[1].get("string", ""))
        assert "Tables Report" in html_string


class TestPdfExporterGenerateFromHtml:
    """Tests for PdfExporter.generate_from_html()."""

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_generate_from_html(self, mock_get_html):
        mock_cls = _make_mock_html()
        mock_get_html.return_value = mock_cls
        buf = PdfExporter().generate_from_html("<html><body>Hello</body></html>")
        assert isinstance(buf, io.BytesIO)
        mock_cls.assert_called_once()


class TestPdfExporterWeasyPrintUnavailable:
    """Tests for graceful handling when WeasyPrint is not installed."""

    def test_raises_export_unavailable_error(self):
        import app.platform.export.pdf_exporter as mod
        # Reset the cached HTML class
        original = mod._weasyprint_HTML
        mod._weasyprint_HTML = None
        try:
            with patch.dict("sys.modules", {"weasyprint": None}):
                with pytest.raises(ExportUnavailableError):
                    mod._get_weasyprint_html()
        finally:
            mod._weasyprint_HTML = original


class TestPdfExporterBranding:
    """Tests for brand customization."""

    @patch("app.platform.export.pdf_exporter._get_weasyprint_html")
    def test_custom_brand_in_html(self, mock_get_html):
        mock_cls = _make_mock_html()
        mock_get_html.return_value = mock_cls
        brand = BrandConfig(primary_color="#FF0000", company_name="TestCo")
        sections = [ExportSection(type="text", title="T", data={"content": "c"})]
        PdfExporter(brand=brand).generate(sections)
        call_args = mock_cls.call_args
        html_string = call_args.kwargs.get("string", call_args[1].get("string", ""))
        assert "#FF0000" in html_string
        assert "TestCo" in html_string
