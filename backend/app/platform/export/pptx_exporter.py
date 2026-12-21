"""PPTX Exporter — converts structured JSON sections to PowerPoint slides.

Part of the platform export module. Each section becomes one slide.
Section types map to slide layouts:
- header → Title slide (large centered text)
- text → Content slide with body paragraphs
- key_value → Two-column key/value layout
- table → Table slide
- metric → Big number centered
- list → Bullet point slide
- checklist → Bullet slide with check/cross marks
- chart_bar/chart_pie/chart_line → Chart slide (python-pptx chart shapes)
- alert → Colored alert box slide
- timeline → Sequential entries slide
- flashcard/quiz → Text-based representation
- citation → Reference list slide
- Other types → Text content fallback

Usage:
    from app.platform.export import PptxExporter
    exporter = PptxExporter()
    pptx_bytes = exporter.generate(sections)
"""

import io
import logging
from typing import Any

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

logger = logging.getLogger(__name__)

# Brand colors
_ORANGE = RGBColor(0xF9, 0x73, 0x16)       # Leepi orange accent
_DARK_BG = RGBColor(0x1A, 0x1A, 0x2E)      # Dark background
_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
_LIGHT_GRAY = RGBColor(0xF3, 0xF4, 0xF6)
_DARK_TEXT = RGBColor(0x1F, 0x1F, 0x1F)
_AMBER = RGBColor(0xF5, 0x9E, 0x0B)        # Alert/warning
_GREEN = RGBColor(0x10, 0xB9, 0x81)         # Success/check


class PptxExporter:
    """Generates PPTX presentations from structured JSON sections.

    Attributes:
        _width: Slide width in inches.
        _height: Slide height in inches.
    """

    def __init__(self, width: float = 13.333, height: float = 7.5):
        """Initialize the PPTX generator.

        Args:
            width: Slide width in inches (default: 16:9 widescreen).
            height: Slide height in inches.
        """
        self._width = width
        self._height = height

    def generate(self, sections: list[dict[str, Any]]) -> io.BytesIO:
        """Convert structured sections to a PPTX file.

        Args:
            sections: List of section dicts with 'type', 'title', 'data' keys.

        Returns:
            BytesIO buffer containing the PPTX file.
        """
        prs = Presentation()
        prs.slide_width = Inches(self._width)
        prs.slide_height = Inches(self._height)

        for section in sections:
            section_type = section.get("type", "text")
            title = section.get("title", "")
            data = section.get("data", {})

            handler = self._get_handler(section_type)
            try:
                handler(prs, title, data)
            except Exception as e:
                logger.warning(f"pptx_section_failed type={section_type} error={e}")
                self._add_text_slide(prs, title, {"content": str(data)})

        for slide in prs.slides:
            self._add_watermark_footer(slide)

        buf = io.BytesIO()
        prs.save(buf)
        buf.seek(0)
        return buf

    def _get_handler(self, section_type: str):
        """Get the slide handler for a section type.

        Args:
            section_type: The section type string.

        Returns:
            Handler method for the section type.
        """
        handlers = {
            "header": self._add_header_slide,
            "text": self._add_text_slide,
            "key_value": self._add_key_value_slide,
            "table": self._add_table_slide,
            "metric": self._add_metric_slide,
            "list": self._add_list_slide,
            "checklist": self._add_checklist_slide,
            "alert": self._add_alert_slide,
            "timeline": self._add_timeline_slide,
            "flashcard": self._add_flashcard_slide,
            "quiz": self._add_quiz_slide,
            "citation": self._add_citation_slide,
            "chart_bar": self._add_chart_bar_slide,
            "chart_pie": self._add_chart_pie_slide,
            "chart_line": self._add_chart_line_slide,
        }
        return handlers.get(section_type, self._add_text_slide)

    # -----------------------------------------------------------------------
    # Slide Builders
    # -----------------------------------------------------------------------

    def _add_header_slide(self, prs: Presentation, title: str, data: dict):
        """Title slide with large centered text and subtitle."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout
        self._set_slide_bg(slide, _DARK_BG)

        # Title
        left = Inches(1)
        top = Inches(2)
        width = Inches(self._width - 2)
        height = Inches(2)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = title or data.get("content", "")
        p.font.size = Pt(44)
        p.font.bold = True
        p.font.color.rgb = _WHITE
        p.alignment = PP_ALIGN.CENTER

        # Subtitle
        subtitle = data.get("subtitle", data.get("content", ""))
        if subtitle and subtitle != title:
            top2 = Inches(4.2)
            txBox2 = slide.shapes.add_textbox(left, top2, width, Inches(1.5))
            tf2 = txBox2.text_frame
            tf2.word_wrap = True
            p2 = tf2.paragraphs[0]
            p2.text = str(subtitle)
            p2.font.size = Pt(20)
            p2.font.color.rgb = _ORANGE
            p2.alignment = PP_ALIGN.CENTER

    def _add_text_slide(self, prs: Presentation, title: str, data: dict):
        """Content slide with body text."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        content = data.get("content", str(data))
        if isinstance(content, list):
            content = "\n".join(str(item) for item in content)

        left = Inches(0.8)
        top = Inches(1.6)
        width = Inches(self._width - 1.6)
        height = Inches(self._height - 2.2)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = str(content)[:3000]  # Limit to prevent huge slides
        p.font.size = Pt(18)
        p.font.color.rgb = _DARK_TEXT

    def _add_key_value_slide(self, prs: Presentation, title: str, data: dict):
        """Key-value pairs in a two-column layout."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        pairs = data.get("pairs", data.get("items", []))
        if isinstance(data, dict) and not pairs:
            pairs = [{"key": k, "value": v} for k, v in data.items()
                     if k not in ("pairs", "items", "content")]

        top = Inches(1.6)
        left = Inches(0.8)
        for pair in pairs[:10]:  # Max 10 pairs per slide
            key = str(pair.get("key", pair.get("label", "")))
            value = str(pair.get("value", ""))

            # Key
            kBox = slide.shapes.add_textbox(left, top, Inches(4), Inches(0.5))
            kf = kBox.text_frame
            kp = kf.paragraphs[0]
            kp.text = key.replace("_", " ").title()
            kp.font.size = Pt(14)
            kp.font.bold = True
            kp.font.color.rgb = _ORANGE

            # Value
            vBox = slide.shapes.add_textbox(Inches(5), top, Inches(self._width - 6), Inches(0.5))
            vf = vBox.text_frame
            vf.word_wrap = True
            vp = vf.paragraphs[0]
            vp.text = value[:200]
            vp.font.size = Pt(14)
            vp.font.color.rgb = _DARK_TEXT

            top += Inches(0.55)

    def _add_table_slide(self, prs: Presentation, title: str, data: dict):
        """Table slide with headers and rows."""
        headers = data.get("headers", data.get("columns", []))
        rows = data.get("rows", [])

        if not headers and rows:
            if isinstance(rows[0], dict):
                headers = list(rows[0].keys())
            elif isinstance(rows[0], list):
                headers = [f"Col {i+1}" for i in range(len(rows[0]))]

        if not headers:
            self._add_text_slide(prs, title, {"content": str(data)})
            return

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        num_cols = len(headers)
        num_rows = min(len(rows) + 1, 15)  # +1 for header, max 15 rows

        left = Inches(0.5)
        top = Inches(1.6)
        width = Inches(self._width - 1)
        height = Inches(num_rows * 0.4)

        table_shape = slide.shapes.add_table(num_rows, num_cols, left, top, width, height)
        table = table_shape.table

        # Headers
        for i, header in enumerate(headers):
            cell = table.cell(0, i)
            cell.text = str(header).replace("_", " ").title()
            for paragraph in cell.text_frame.paragraphs:
                paragraph.font.bold = True
                paragraph.font.size = Pt(12)
                paragraph.font.color.rgb = _WHITE
            cell.fill.solid()
            cell.fill.fore_color.rgb = _DARK_BG

        # Data rows
        for r_idx, row in enumerate(rows[:num_rows - 1]):
            if isinstance(row, dict):
                values = [row.get(h, "") for h in headers]
            elif isinstance(row, list):
                values = row
            else:
                values = [str(row)]

            for c_idx, val in enumerate(values[:num_cols]):
                cell = table.cell(r_idx + 1, c_idx)
                cell.text = str(val)[:100]
                for paragraph in cell.text_frame.paragraphs:
                    paragraph.font.size = Pt(11)

    def _add_metric_slide(self, prs: Presentation, title: str, data: dict):
        """Big number centered slide."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._set_slide_bg(slide, _LIGHT_GRAY)

        # Label
        label = title or data.get("label", "Metric")
        lBox = slide.shapes.add_textbox(
            Inches(1), Inches(1.5), Inches(self._width - 2), Inches(1)
        )
        lf = lBox.text_frame
        lp = lf.paragraphs[0]
        lp.text = str(label)
        lp.font.size = Pt(24)
        lp.font.color.rgb = _DARK_TEXT
        lp.alignment = PP_ALIGN.CENTER

        # Value
        value = data.get("value", data.get("content", ""))
        vBox = slide.shapes.add_textbox(
            Inches(1), Inches(2.5), Inches(self._width - 2), Inches(2.5)
        )
        vf = vBox.text_frame
        vp = vf.paragraphs[0]
        vp.text = str(value)
        vp.font.size = Pt(72)
        vp.font.bold = True
        vp.font.color.rgb = _ORANGE
        vp.alignment = PP_ALIGN.CENTER

        # Unit / description
        unit = data.get("unit", data.get("description", ""))
        if unit:
            uBox = slide.shapes.add_textbox(
                Inches(1), Inches(5), Inches(self._width - 2), Inches(1)
            )
            uf = uBox.text_frame
            up = uf.paragraphs[0]
            up.text = str(unit)
            up.font.size = Pt(16)
            up.font.color.rgb = _DARK_TEXT
            up.alignment = PP_ALIGN.CENTER

    def _add_list_slide(self, prs: Presentation, title: str, data: dict):
        """Bullet point slide."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        items = data.get("items", data.get("content", []))
        if isinstance(items, str):
            items = [items]

        left = Inches(1)
        top = Inches(1.6)
        width = Inches(self._width - 2)
        height = Inches(self._height - 2.2)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True

        for i, item in enumerate(items[:15]):
            text = str(item.get("text", item) if isinstance(item, dict) else item)
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"  {text}"
            p.font.size = Pt(16)
            p.font.color.rgb = _DARK_TEXT
            p.space_after = Pt(8)
            p.level = 0

    def _add_checklist_slide(self, prs: Presentation, title: str, data: dict):
        """Checklist with check/cross marks."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        items = data.get("items", [])
        left = Inches(1)
        top = Inches(1.6)
        width = Inches(self._width - 2)
        height = Inches(self._height - 2.2)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True

        for i, item in enumerate(items[:15]):
            label = str(item.get("label", item.get("text", str(item))))
            passed = item.get("passed", item.get("checked", False))
            mark = "\u2713" if passed else "\u2717"

            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f" {mark}  {label}"
            p.font.size = Pt(16)
            p.font.color.rgb = _GREEN if passed else RGBColor(0xEF, 0x44, 0x44)
            p.space_after = Pt(6)

    def _add_alert_slide(self, prs: Presentation, title: str, data: dict):
        """Alert/warning slide with colored background."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._set_slide_bg(slide, _AMBER)

        # Alert icon + title
        tBox = slide.shapes.add_textbox(
            Inches(1), Inches(1.5), Inches(self._width - 2), Inches(1.5)
        )
        tf = tBox.text_frame
        p = tf.paragraphs[0]
        p.text = f"\u26A0  {title}"
        p.font.size = Pt(36)
        p.font.bold = True
        p.font.color.rgb = _WHITE
        p.alignment = PP_ALIGN.CENTER

        # Content
        content = data.get("content", data.get("message", str(data)))
        cBox = slide.shapes.add_textbox(
            Inches(1.5), Inches(3.5), Inches(self._width - 3), Inches(3)
        )
        cf = cBox.text_frame
        cf.word_wrap = True
        cp = cf.paragraphs[0]
        cp.text = str(content)[:1000]
        cp.font.size = Pt(20)
        cp.font.color.rgb = _WHITE
        cp.alignment = PP_ALIGN.CENTER

    def _add_timeline_slide(self, prs: Presentation, title: str, data: dict):
        """Timeline entries as sequential items."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        entries = data.get("entries", data.get("events", data.get("items", [])))

        top = Inches(1.6)
        for entry in entries[:8]:
            date = str(entry.get("date", entry.get("time", "")))
            event = str(entry.get("event", entry.get("title", entry.get("description", str(entry)))))
            status = str(entry.get("status", ""))

            # Date marker
            dBox = slide.shapes.add_textbox(Inches(0.8), top, Inches(2.5), Inches(0.4))
            df = dBox.text_frame
            dp = df.paragraphs[0]
            dp.text = date
            dp.font.size = Pt(12)
            dp.font.bold = True
            dp.font.color.rgb = _ORANGE

            # Event text
            eBox = slide.shapes.add_textbox(Inches(3.5), top, Inches(self._width - 4.5), Inches(0.5))
            ef = eBox.text_frame
            ef.word_wrap = True
            ep = ef.paragraphs[0]
            ep.text = f"{event}" + (f" [{status}]" if status else "")
            ep.font.size = Pt(14)
            ep.font.color.rgb = _DARK_TEXT

            top += Inches(0.65)

    def _add_flashcard_slide(self, prs: Presentation, title: str, data: dict):
        """Flashcards as Q&A pairs."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        cards = data.get("cards", [])
        top = Inches(1.6)
        for card in cards[:6]:
            front = str(card.get("front", card.get("question", "")))
            back = str(card.get("back", card.get("answer", "")))

            # Question
            qBox = slide.shapes.add_textbox(Inches(0.8), top, Inches(self._width - 1.6), Inches(0.4))
            qf = qBox.text_frame
            qp = qf.paragraphs[0]
            qp.text = f"Q: {front}"
            qp.font.size = Pt(14)
            qp.font.bold = True
            qp.font.color.rgb = _DARK_BG

            # Answer
            aBox = slide.shapes.add_textbox(Inches(0.8), top + Inches(0.4), Inches(self._width - 1.6), Inches(0.4))
            af = aBox.text_frame
            af.word_wrap = True
            ap = af.paragraphs[0]
            ap.text = f"A: {back}"
            ap.font.size = Pt(13)
            ap.font.color.rgb = _DARK_TEXT

            top += Inches(0.95)

    def _add_quiz_slide(self, prs: Presentation, title: str, data: dict):
        """Quiz questions with options."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        questions = data.get("questions", [])
        top = Inches(1.6)
        for q in questions[:4]:
            question_text = str(q.get("question", ""))
            options = q.get("options", [])

            qBox = slide.shapes.add_textbox(Inches(0.8), top, Inches(self._width - 1.6), Inches(0.5))
            qf = qBox.text_frame
            qf.word_wrap = True
            qp = qf.paragraphs[0]
            qp.text = question_text
            qp.font.size = Pt(14)
            qp.font.bold = True
            top += Inches(0.5)

            for opt in options[:4]:
                oBox = slide.shapes.add_textbox(Inches(1.2), top, Inches(self._width - 2), Inches(0.35))
                of = oBox.text_frame
                op = of.paragraphs[0]
                op.text = f"  {str(opt)}"
                op.font.size = Pt(12)
                top += Inches(0.35)

            top += Inches(0.3)

    def _add_citation_slide(self, prs: Presentation, title: str, data: dict):
        """Citation/reference list slide."""
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title or "References")

        citations = data.get("citations", data.get("sources", data.get("items", [])))
        if isinstance(citations, str):
            citations = [citations]

        left = Inches(0.8)
        top = Inches(1.6)
        width = Inches(self._width - 1.6)
        height = Inches(self._height - 2.2)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        tf.word_wrap = True

        for i, cit in enumerate(citations[:15]):
            text = str(cit.get("text", cit) if isinstance(cit, dict) else cit)
            if i == 0:
                p = tf.paragraphs[0]
            else:
                p = tf.add_paragraph()
            p.text = f"[{i + 1}] {text}"
            p.font.size = Pt(12)
            p.font.color.rgb = _DARK_TEXT
            p.space_after = Pt(4)

    def _add_chart_bar_slide(self, prs: Presentation, title: str, data: dict):
        """Bar chart slide."""
        labels = data.get("labels", data.get("categories", []))
        values = data.get("values", data.get("data", []))

        if not labels or not values:
            self._add_text_slide(prs, title, {"content": str(data)})
            return

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        chart_data = CategoryChartData()
        chart_data.categories = [str(l) for l in labels]
        chart_data.add_series("Values", [float(v) if isinstance(v, (int, float)) else 0 for v in values])

        chart = slide.shapes.add_chart(
            XL_CHART_TYPE.COLUMN_CLUSTERED,
            Inches(0.8), Inches(1.6),
            Inches(self._width - 1.6), Inches(self._height - 2.4),
            chart_data,
        ).chart
        chart.has_legend = False

    def _add_chart_pie_slide(self, prs: Presentation, title: str, data: dict):
        """Pie chart slide."""
        labels = data.get("labels", data.get("categories", []))
        values = data.get("values", data.get("data", []))

        if not labels or not values:
            self._add_text_slide(prs, title, {"content": str(data)})
            return

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        chart_data = CategoryChartData()
        chart_data.categories = [str(l) for l in labels]
        chart_data.add_series("Values", [float(v) if isinstance(v, (int, float)) else 0 for v in values])

        chart = slide.shapes.add_chart(
            XL_CHART_TYPE.PIE,
            Inches(2), Inches(1.6),
            Inches(self._width - 4), Inches(self._height - 2.4),
            chart_data,
        ).chart
        chart.has_legend = True

    def _add_chart_line_slide(self, prs: Presentation, title: str, data: dict):
        """Line chart slide."""
        labels = data.get("labels", data.get("categories", []))
        values = data.get("values", data.get("data", []))

        if not labels or not values:
            self._add_text_slide(prs, title, {"content": str(data)})
            return

        slide = prs.slides.add_slide(prs.slide_layouts[6])
        self._add_title_bar(slide, title)

        chart_data = CategoryChartData()
        chart_data.categories = [str(l) for l in labels]
        chart_data.add_series("Values", [float(v) if isinstance(v, (int, float)) else 0 for v in values])

        chart = slide.shapes.add_chart(
            XL_CHART_TYPE.LINE,
            Inches(0.8), Inches(1.6),
            Inches(self._width - 1.6), Inches(self._height - 2.4),
            chart_data,
        ).chart
        chart.has_legend = False

    # -----------------------------------------------------------------------
    # Helpers
    # -----------------------------------------------------------------------

    def _add_title_bar(self, slide, title: str):
        """Add a title bar at the top of a slide.

        Args:
            slide: The pptx slide object.
            title: Title text.
        """
        left = Inches(0)
        top = Inches(0)
        width = Inches(self._width)
        height = Inches(1.2)

        shape = slide.shapes.add_shape(1, left, top, width, height)  # MSO_SHAPE.RECTANGLE
        shape.fill.solid()
        shape.fill.fore_color.rgb = _DARK_BG
        shape.line.fill.background()

        txBox = slide.shapes.add_textbox(Inches(0.8), Inches(0.25), Inches(self._width - 1.6), Inches(0.7))
        tf = txBox.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(28)
        p.font.bold = True
        p.font.color.rgb = _WHITE

    def _add_watermark_footer(self, slide):
        """Add a subtle 'Generated with leepi.ai' watermark at the bottom-right.

        Args:
            slide: The pptx slide object.
        """
        left = Inches(self._width - 3)
        top = Inches(self._height - 0.4)
        width = Inches(3)
        height = Inches(0.3)
        txBox = slide.shapes.add_textbox(left, top, width, height)
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = "Generated with leepi.ai"
        p.font.size = Pt(8)
        p.font.color.rgb = _LIGHT_GRAY
        p.alignment = PP_ALIGN.RIGHT

    def _set_slide_bg(self, slide, color: RGBColor):
        """Set solid background color for a slide.

        Args:
            slide: The pptx slide object.
            color: RGBColor to set as background.
        """
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = color
