"""Tests for platform export shared types."""

import pytest

from app.platform.export.types import BrandConfig, ExportSection, ExportTable


class TestBrandConfig:
    """Tests for BrandConfig defaults and customization."""

    def test_default_values(self):
        brand = BrandConfig()
        assert brand.primary_color == "#F97316"
        assert brand.dark_color == "#1A1A2E"
        assert brand.company_name == "Leepi.ai"
        assert brand.logo_path is None

    def test_custom_values(self):
        brand = BrandConfig(primary_color="#FF0000", company_name="Test Corp")
        assert brand.primary_color == "#FF0000"
        assert brand.company_name == "Test Corp"


class TestExportTable:
    """Tests for ExportTable data model."""

    def test_basic_creation(self):
        table = ExportTable(title="Revenue", headers=["Region", "Q1"], rows=[["US", "$1M"]])
        assert table.title == "Revenue"
        assert table.headers == ["Region", "Q1"]
        assert table.rows == [["US", "$1M"]]

    def test_empty_table(self):
        table = ExportTable(title="Empty", headers=[], rows=[])
        assert table.headers == []
        assert table.rows == []


class TestExportSectionToTable:
    """Tests for ExportSection.to_table() flattening all 15 types."""

    def test_table_section(self):
        section = ExportSection(
            type="table",
            title="Revenue",
            data={"headers": ["Region", "Q1"], "rows": [["US", 1.2], ["EU", 0.8]]},
        )
        table = section.to_table()
        assert table.title == "Revenue"
        assert table.headers == ["Region", "Q1"]
        assert table.rows == [["US", "1.2"], ["EU", "0.8"]]

    def test_key_value_section_with_pairs(self):
        section = ExportSection(
            type="key_value",
            title="Summary",
            data={"pairs": [{"key": "CEO", "value": "Jane"}, {"key": "Founded", "value": "2020"}]},
        )
        table = section.to_table()
        assert table.headers == ["Key", "Value"]
        assert table.rows == [["CEO", "Jane"], ["Founded", "2020"]]

    def test_key_value_section_with_items(self):
        section = ExportSection(
            type="key_value",
            title="Info",
            data={"items": [{"label": "Name", "value": "Acme"}]},
        )
        table = section.to_table()
        assert table.rows == [["Name", "Acme"]]

    def test_metric_section(self):
        section = ExportSection(
            type="metric",
            title="Growth",
            data={"value": "23%", "label": "YoY Growth", "unit": "percent"},
        )
        table = section.to_table()
        assert table.headers == ["Label", "Value", "Unit"]
        assert table.rows == [["YoY Growth", "23%", "percent"]]

    def test_metric_section_no_label_uses_title(self):
        section = ExportSection(
            type="metric",
            title="Revenue",
            data={"value": "$1M"},
        )
        table = section.to_table()
        assert table.rows[0][0] == "Revenue"

    def test_checklist_section(self):
        section = ExportSection(
            type="checklist",
            title="Checks",
            data={"items": [
                {"text": "Item A", "checked": True},
                {"text": "Item B", "checked": False},
            ]},
        )
        table = section.to_table()
        assert table.headers == ["Item", "Status"]
        assert table.rows == [["Item A", "Pass"], ["Item B", "Fail"]]

    def test_checklist_section_passed_key(self):
        section = ExportSection(
            type="checklist",
            title="Audit",
            data={"items": [{"label": "Test", "passed": True}]},
        )
        table = section.to_table()
        assert table.rows == [["Test", "Pass"]]

    def test_list_section(self):
        section = ExportSection(
            type="list",
            title="Items",
            data={"items": ["Apple", "Banana", "Cherry"]},
        )
        table = section.to_table()
        assert table.headers == ["Item"]
        assert table.rows == [["Apple"], ["Banana"], ["Cherry"]]

    def test_timeline_section(self):
        section = ExportSection(
            type="timeline",
            title="History",
            data={"events": [
                {"date": "2020", "event": "Founded", "status": "done"},
                {"date": "2021", "title": "Series A", "status": "done"},
            ]},
        )
        table = section.to_table()
        assert table.headers == ["Date", "Event", "Status"]
        assert table.rows[0] == ["2020", "Founded", "done"]
        assert table.rows[1] == ["2021", "Series A", "done"]

    def test_flashcard_section(self):
        section = ExportSection(
            type="flashcard",
            title="Cards",
            data={"cards": [
                {"front": "What is AI?", "back": "Artificial Intelligence"},
            ]},
        )
        table = section.to_table()
        assert table.headers == ["Front", "Back"]
        assert table.rows == [["What is AI?", "Artificial Intelligence"]]

    def test_quiz_section(self):
        section = ExportSection(
            type="quiz",
            title="Quiz",
            data={"questions": [
                {"question": "2+2?", "options": ["3", "4", "5"], "answer": "4"},
            ]},
        )
        table = section.to_table()
        assert table.headers == ["Question", "Options", "Answer"]
        assert table.rows == [["2+2?", "3; 4; 5", "4"]]

    def test_chart_bar_section(self):
        section = ExportSection(
            type="chart_bar",
            title="Revenue Chart",
            data={"labels": ["Q1", "Q2"], "values": [100, 200]},
        )
        table = section.to_table()
        assert table.headers == ["Label", "Value"]
        assert table.rows == [["Q1", "100"], ["Q2", "200"]]

    def test_chart_pie_section(self):
        section = ExportSection(
            type="chart_pie",
            title="Market Share",
            data={"labels": ["Us", "Them"], "values": [60, 40]},
        )
        table = section.to_table()
        assert table.rows == [["Us", "60"], ["Them", "40"]]

    def test_chart_line_section(self):
        section = ExportSection(
            type="chart_line",
            title="Trend",
            data={"labels": ["Jan", "Feb"], "values": [10, 20]},
        )
        table = section.to_table()
        assert table.rows == [["Jan", "10"], ["Feb", "20"]]

    def test_citation_section(self):
        section = ExportSection(
            type="citation",
            title="References",
            data={"sources": [
                {"source": "Wikipedia", "text": "AI article"},
            ]},
        )
        table = section.to_table()
        assert table.headers == ["Source", "Text"]
        assert table.rows == [["Wikipedia", "AI article"]]

    def test_text_section_fallback(self):
        section = ExportSection(
            type="text",
            title="Intro",
            data={"content": "Hello world"},
        )
        table = section.to_table()
        assert table.headers == ["Title", "Content"]
        assert table.rows == [["Intro", "Hello world"]]

    def test_header_section_fallback(self):
        section = ExportSection(type="header", title="Main Title", data={})
        table = section.to_table()
        assert table.rows == [["Main Title", "Main Title"]]

    def test_alert_section_fallback(self):
        section = ExportSection(
            type="alert",
            title="Warning",
            data={"message": "Disk full"},
        )
        table = section.to_table()
        assert table.rows == [["Warning", "Disk full"]]

    def test_unknown_type_uses_default(self):
        section = ExportSection(
            type="custom_unknown",
            title="Stuff",
            data={"content": "Some data"},
        )
        table = section.to_table()
        assert table.headers == ["Title", "Content"]
        assert table.rows == [["Stuff", "Some data"]]

    def test_empty_data(self):
        section = ExportSection(type="table", title="Empty", data={})
        table = section.to_table()
        assert table.headers == []
        assert table.rows == []


class TestExportSectionFromDict:
    """Tests for ExportSection.from_dict() factory."""

    def test_from_dict_basic(self):
        d = {"type": "metric", "title": "Growth", "data": {"value": "23%"}}
        section = ExportSection.from_dict(d, order=5)
        assert section.type == "metric"
        assert section.title == "Growth"
        assert section.data == {"value": "23%"}
        assert section.order == 5

    def test_from_dict_missing_fields(self):
        section = ExportSection.from_dict({})
        assert section.type == "text"
        assert section.title == ""
        assert section.data == {}
        assert section.order == 0
