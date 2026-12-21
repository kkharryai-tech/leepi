"""Shared data models for the platform export module.

ExportSection — typed section for rich exports (PDF, PPTX). Maps directly
to SmartCardRenderer's 15 section types. CSV/Excel flatten via to_table().

ExportTable — universal tabular data. The shared interchange format for
all flat exports (CSV, Excel).

BrandConfig — branding for all exported documents.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class BrandConfig:
    """Branding configuration applied to all exported documents.

    Attributes:
        primary_color: Hex color for accents (default: Leepi orange).
        dark_color: Hex color for dark backgrounds.
        company_name: Company name shown on cover pages.
        logo_path: Optional path to a logo image file.
    """

    primary_color: str = "#F97316"
    dark_color: str = "#1A1A2E"
    company_name: str = "Leepi.ai"
    logo_path: Optional[str] = None


@dataclass
class ExportTable:
    """Universal tabular data — the shared interchange format.

    Attributes:
        title: Table/section title.
        headers: Column header names.
        rows: List of row values (each row is a list of strings).
    """

    title: str
    headers: list[str]
    rows: list[list[str]]


@dataclass
class ExportSection:
    """A typed section for rich exports (PDF, PPTX).

    Maps directly to SmartCardRenderer's 15 section types.
    PDF/PPTX use type + data for rich rendering.
    CSV/Excel flatten to ExportTable via to_table().

    Attributes:
        type: Section type (header, text, key_value, table, metric, list,
              checklist, alert, timeline, flashcard, quiz, citation,
              chart_bar, chart_pie, chart_line).
        title: Section title.
        data: Section-specific data dict.
        order: Display order (0-indexed).
    """

    type: str
    title: str
    data: dict[str, Any] = field(default_factory=dict)
    order: int = 0

    def to_table(self) -> ExportTable:
        """Flatten this section to a simple table for CSV/Excel.

        Returns:
            ExportTable with headers and rows derived from section data.
        """
        section_type = self.type
        data = self.data

        if section_type == "table":
            return ExportTable(
                title=self.title,
                headers=data.get("headers", []),
                rows=[
                    [str(cell) for cell in row]
                    for row in data.get("rows", [])
                ],
            )

        if section_type == "key_value":
            items = data.get("pairs") or data.get("items") or []
            return ExportTable(
                title=self.title,
                headers=["Key", "Value"],
                rows=[
                    [
                        str(item.get("key", item.get("label", ""))),
                        str(item.get("value", "")),
                    ]
                    for item in items
                ],
            )

        if section_type == "metric":
            return ExportTable(
                title=self.title,
                headers=["Label", "Value", "Unit"],
                rows=[
                    [
                        str(data.get("label", self.title)),
                        str(data.get("value", "")),
                        str(data.get("unit", "")),
                    ]
                ],
            )

        if section_type == "checklist":
            items = data.get("items", [])
            return ExportTable(
                title=self.title,
                headers=["Item", "Status"],
                rows=[
                    [
                        str(item.get("text", item.get("label", ""))),
                        "Pass" if item.get("checked", item.get("passed", False)) else "Fail",
                    ]
                    for item in items
                ],
            )

        if section_type == "list":
            items = data.get("items", [])
            return ExportTable(
                title=self.title,
                headers=["Item"],
                rows=[[str(item)] for item in items],
            )

        if section_type == "timeline":
            events = data.get("events", data.get("items", []))
            return ExportTable(
                title=self.title,
                headers=["Date", "Event", "Status"],
                rows=[
                    [
                        str(e.get("date", e.get("time", ""))),
                        str(e.get("event", e.get("title", e.get("description", "")))),
                        str(e.get("status", "")),
                    ]
                    for e in events
                ],
            )

        if section_type == "flashcard":
            cards = data.get("cards", [])
            return ExportTable(
                title=self.title,
                headers=["Front", "Back"],
                rows=[
                    [str(c.get("front", "")), str(c.get("back", ""))]
                    for c in cards
                ],
            )

        if section_type == "quiz":
            questions = data.get("questions", [])
            return ExportTable(
                title=self.title,
                headers=["Question", "Options", "Answer"],
                rows=[
                    [
                        str(q.get("question", "")),
                        "; ".join(str(o) for o in q.get("options", [])),
                        str(q.get("answer", "")),
                    ]
                    for q in questions
                ],
            )

        if section_type in ("chart_bar", "chart_pie", "chart_line"):
            labels = data.get("labels", [])
            values = data.get("values", [])
            return ExportTable(
                title=self.title,
                headers=["Label", "Value"],
                rows=[
                    [str(labels[i]) if i < len(labels) else "", str(v)]
                    for i, v in enumerate(values)
                ],
            )

        if section_type == "citation":
            sources = data.get("sources", data.get("items", []))
            return ExportTable(
                title=self.title,
                headers=["Source", "Text"],
                rows=[
                    [
                        str(s.get("source", s.get("title", ""))),
                        str(s.get("text", s.get("content", ""))),
                    ]
                    for s in sources
                ],
            )

        # Default: text, header, alert — single row with title + content
        content = data.get("content", data.get("text", data.get("message", self.title)))
        return ExportTable(
            title=self.title,
            headers=["Title", "Content"],
            rows=[[self.title, str(content)]],
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any], order: int = 0) -> "ExportSection":
        """Create an ExportSection from a raw section dict.

        Args:
            d: Dict with 'type', 'title', 'data' keys.
            order: Display order.

        Returns:
            ExportSection instance.
        """
        return cls(
            type=d.get("type", "text"),
            title=d.get("title", ""),
            data=d.get("data", {}),
            order=order,
        )
