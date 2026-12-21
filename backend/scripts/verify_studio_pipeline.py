#!/usr/bin/env python3
"""
Leepi.ai — Studio Pipeline E2E Verification Agent (6-Flow Deep Validation)

Tests the FULL Smart Studio pipeline with real Wikipedia PDFs across 6 intents:

  SETUP:
    0. Authenticate
    1. Fetch Wikipedia article(s), convert to PDF
    2. Upload, wait for indexing + enrichment

  PER FLOW (8 validation layers):
    F0: Generate & Start  — POST /workflows/generate-and-run
    D:  Definition         — 14 checks on LLM-generated JSON
    F1: Execution          — Poll to completion
    A.R: Retriever Agent   — 7 checks on chunks/scores/stats
    A.G: Generator Agent   — 7 checks on sections/shapes/content
    F:  Fidelity           — 3 checks: blueprint vs actual output
    Q:  Quality            — 5 checks: no hallucinations/placeholders
    R:  Relevance          — 2 checks: references source material
    T:  Timing             — 3 checks: total + per-step
    X:  Flow-Specific      — 4-5 checks per flow type

  FLOWS:
    flash       — Flashcard generation (study intent)        [DEFAULT]
    summary     — Summary generation (summarize intent)      [DEFAULT]
    compare     — Side-by-side comparison (compare intent)
    extract     — Structured data extraction (extract intent)
    presentation — Slide deck generation (presentation intent)
    timeline    — Chronological timeline (timeline intent)

  CLEANUP + HTML REPORT

Usage:
    python backend/scripts/verify_studio_pipeline.py --env prod
    python backend/scripts/verify_studio_pipeline.py --env local --flows all
    python backend/scripts/verify_studio_pipeline.py --env prod --flows flash,extract,timeline
    python backend/scripts/verify_studio_pipeline.py --env prod --topic "Machine learning" --keep
"""

import io
import os
import re
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("StudioPipelineVerify")

from test_report_builder import load_env_file, pretty, HTMLReportBuilder, resolve_base_url

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_RANDOM_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/random/summary"
WIKI_UA = "LeepiStudioVerify/2.0 (test@example.com)"
MIN_EXTRACT_CHARS = 1500
MIN_PDF_KB = 50

DEFAULT_EMAIL = "test@example.com"
DEFAULT_PASSWORD = "CHANGE_ME"

POLL_INTERVAL = 4
POLL_TIMEOUT = 180
INDEXING_TIMEOUT = 60
ENRICHMENT_TIMEOUT = 120

ALL_FLOW_NAMES = ["flash", "summary", "compare", "extract", "presentation", "timeline"]
DEFAULT_FLOW_NAMES = ["flash", "summary"]

# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Result of a single validation check."""
    check_id: str
    passed: bool
    detail: str
    data: Optional[Dict[str, Any]] = None


@dataclass
class FlowConfig:
    """Configuration for a single test flow."""
    name: str
    prefix: str
    intent: str
    prompt_template: str
    vertical_hint: Optional[str]
    expected_section_types: List[str]
    expected_blueprint_min: int
    specific_validator: str
    needs_two_docs: bool = False


# ---------------------------------------------------------------------------
# Flow Registry
# ---------------------------------------------------------------------------

FLOW_REGISTRY: Dict[str, FlowConfig] = {
    "flash": FlowConfig(
        name="flash",
        prefix="Flash",
        intent="study",
        prompt_template="Create 10 flashcards about the key concepts in this document about {title}",
        vertical_hint="student",
        expected_section_types=["flashcard"],
        expected_blueprint_min=4,
        specific_validator="_validate_flashcard_specific",
    ),
    "summary": FlowConfig(
        name="summary",
        prefix="Summ",
        intent="summarize",
        prompt_template="Summarize the key points and main themes from this document about {title}",
        vertical_hint=None,
        expected_section_types=["header", "text"],
        expected_blueprint_min=4,
        specific_validator="_validate_summary_specific",
    ),
    "compare": FlowConfig(
        name="compare",
        prefix="Comp",
        intent="compare",
        prompt_template="Compare and contrast these two documents about '{title1}' and '{title2}'. What are the key differences and similarities?",
        vertical_hint=None,
        expected_section_types=["table"],
        expected_blueprint_min=4,
        specific_validator="_validate_compare_specific",
        needs_two_docs=True,
    ),
    "extract": FlowConfig(
        name="extract",
        prefix="Extr",
        intent="extract",
        prompt_template="Extract all key facts, names, dates, and numbers from this document about {title}",
        vertical_hint=None,
        expected_section_types=["table"],
        expected_blueprint_min=4,
        specific_validator="_validate_extract_specific",
    ),
    "presentation": FlowConfig(
        name="presentation",
        prefix="Pres",
        intent="presentation",
        prompt_template="Create an 8-slide presentation about {title} based on this document",
        vertical_hint=None,
        expected_section_types=["header"],
        expected_blueprint_min=5,
        specific_validator="_validate_presentation_specific",
    ),
    "timeline": FlowConfig(
        name="timeline",
        prefix="Time",
        intent="timeline",
        prompt_template="Create a chronological timeline of all events and dates mentioned in this document about {title}",
        vertical_hint=None,
        expected_section_types=["timeline"],
        expected_blueprint_min=4,
        specific_validator="_validate_timeline_specific",
    ),
}

# ---------------------------------------------------------------------------
# Section Shape Rules — required keys in section.data per type
# ---------------------------------------------------------------------------

SECTION_SHAPE_RULES: Dict[str, List[str]] = {
    "header": ["content"],
    "text": ["content"],
    "key_value": ["items"],
    "table": ["headers", "rows"],
    "metric": ["value", "label"],
    "list": ["items"],
    "alert": ["variant", "message"],
    "checklist": ["items"],
    "timeline": ["events"],
    "flashcard": ["cards"],
    "quiz": ["questions"],
    "citation": ["entries"],
    "chart_bar": ["series"],
    "chart_pie": ["slices"],
    "chart_line": ["series"],
}

# ---------------------------------------------------------------------------
# Quality check patterns
# ---------------------------------------------------------------------------

PAGE_REF_PATTERNS = [
    re.compile(r"(?i)reported\s+on\s+page\s+\d+"),
    re.compile(r"(?i)see\s+page\s+\d+"),
    re.compile(r"(?i)on\s+page\s+\d+"),
    re.compile(r"(?i)refer\s+to\s+(?:page|section|appendix)\s+"),
]

FIGURE_REF_PATTERNS = [
    re.compile(r"(?i)(?:as\s+)?shown\s+in\s+(?:box|table|figure|section)\s+\w+"),
    re.compile(r"(?i)see\s+(?:figure|table|chart)\s+\d+"),
]

PLACEHOLDER_RE = re.compile(
    r"^(?:N/?A|TBD|To be determined|Not specified|Not available|TODO|INSERT|PLACEHOLDER)$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Wikipedia fetch + PDF generation
# ---------------------------------------------------------------------------

def fetch_wikipedia_article(topic: Optional[str] = None) -> Tuple[str, str]:
    """Fetch a Wikipedia article with >= 1500 chars."""
    for attempt in range(5):
        if topic and attempt == 0:
            resp = requests.get(
                WIKI_API,
                params={"action": "query", "list": "search", "srsearch": topic,
                        "srlimit": 1, "format": "json"},
                headers={"User-Agent": WIKI_UA}, timeout=10,
            )
            resp.raise_for_status()
            results = resp.json().get("query", {}).get("search", [])
            if results:
                title = results[0]["title"]
            else:
                log.warning(f"No results for topic '{topic}', falling back to random")
                topic = None
                continue
        else:
            resp = requests.get(WIKI_RANDOM_SUMMARY,
                                headers={"User-Agent": WIKI_UA}, timeout=10)
            resp.raise_for_status()
            title = resp.json()["title"]

        resp2 = requests.get(
            WIKI_API,
            params={"action": "query", "prop": "extracts", "explaintext": "true",
                    "titles": title, "format": "json"},
            headers={"User-Agent": WIKI_UA}, timeout=10,
        )
        resp2.raise_for_status()
        pages = resp2.json().get("query", {}).get("pages", {})
        for page_id, page in pages.items():
            if page_id == "-1":
                continue
            extract = page.get("extract", "")
            for marker in ["\n== References", "\n== See also", "\n== External links"]:
                idx = extract.find(marker)
                if idx > 0:
                    extract = extract[:idx]
            extract = extract.strip()
            if len(extract) >= MIN_EXTRACT_CHARS:
                log.info(f"Wikipedia article: '{title}' ({len(extract)} chars)")
                return title, extract
        log.info(f"Article '{title}' too short, retrying...")

    raise RuntimeError("Failed to find Wikipedia article with enough content")


def generate_pdf(title: str, text: str, min_kb: int = MIN_PDF_KB) -> bytes:
    """Convert article text to a PDF of at least min_kb KB."""
    try:
        import fitz  # type: ignore[import-untyped]
    except ImportError:
        log.error("PyMuPDF (fitz) not installed — pip install pymupdf")
        sys.exit(1)

    doc = fitz.open()
    page_w, page_h = 595, 842
    margin = 50
    usable_w = page_w - 2 * margin
    font_size = 11
    line_h = font_size * 1.3

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    total_bytes = 0
    page_count = 0
    para_idx = 0

    while total_bytes < min_kb * 1024:
        page = doc.new_page(width=page_w, height=page_h)
        page_count += 1
        y = margin
        header = f"{title} — Page {page_count}"
        page.insert_text((margin, y), header, fontsize=13, fontname="helv")
        y += 13 * 2.0
        total_bytes += len(header)

        while y < page_h - margin - line_h:
            para = paragraphs[para_idx % len(paragraphs)]
            para_idx += 1
            words = para.split()
            line = ""
            for word in words:
                test = f"{line} {word}".strip() if line else word
                tw = fitz.get_text_length(test, fontname="helv", fontsize=font_size)
                if tw > usable_w:
                    if y + line_h > page_h - margin:
                        break
                    page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                    total_bytes += len(line)
                    y += line_h
                    line = word
                else:
                    line = test
            if line and y + line_h <= page_h - margin:
                page.insert_text((margin, y), line, fontsize=font_size, fontname="helv")
                total_bytes += len(line)
                y += line_h
            y += line_h * 0.5

    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    pdf_bytes = buf.getvalue()
    log.info(f"Generated PDF: {len(pdf_bytes) / 1024:.0f} KB, {page_count} pages")
    return pdf_bytes


# ---------------------------------------------------------------------------
# Verification Agent
# ---------------------------------------------------------------------------

class StudioPipelineVerifier:
    """E2E verification of the Smart Studio pipeline — 6 flows, deep validation."""

    def __init__(self, env: str, email: str, password: str,
                 flow_names: List[str], topic: Optional[str] = None,
                 keep: bool = False):
        self.env = env
        self.base_url = resolve_base_url(env)
        self.email = email
        self.password = password
        self.topic = topic
        self.keep = keep
        self.uid = uuid.uuid4().hex[:12]
        self.session = requests.Session()
        self.results: List[Dict[str, Any]] = []

        self.selected_flows: List[FlowConfig] = []
        for name in flow_names:
            if name in FLOW_REGISTRY:
                self.selected_flows.append(FLOW_REGISTRY[name])
            else:
                log.warning(f"Unknown flow '{name}', skipping")

        self.doc_id: Optional[str] = None
        self.article_title: Optional[str] = None
        self.article_extract: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None
        self.custom_workflow_ids: List[str] = []
        self.execution_ids: List[str] = []
        self.second_doc_id: Optional[str] = None
        self.second_article_title: Optional[str] = None
        self.extra_doc_ids: List[str] = []

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str,
              data: Any = None, duration_s: float = None):
        entry = {
            "step": step, "status": status, "summary": summary,
            "data": data, "ts": datetime.now().strftime("%H:%M:%S"),
        }
        if duration_s is not None:
            entry["duration_s"] = round(duration_s, 2)
        self.results.append(entry)
        icon = {"PASS": "+", "FAIL": "!", "WARN": "~", "INFO": "*"}.get(status, "?")
        log.info(f"  [{icon}] {step}: {summary}")

    def _emit_checks(self, prefix: str, category: str, checks: List[CheckResult]) -> None:
        if not checks:
            return
        passed = sum(1 for c in checks if c.passed)
        total = len(checks)
        failed_ids = [c.check_id for c in checks if not c.passed]

        if passed == total:
            overall = "PASS"
        elif passed >= total // 2:
            overall = "WARN"
        else:
            overall = "FAIL"

        summary = f"{passed}/{total} checks"
        if failed_ids:
            summary += f" | failed: {', '.join(failed_ids)}"

        self.proof(f"{prefix}.{category}", overall, summary, {
            "checks": [{"id": c.check_id, "passed": c.passed, "detail": c.detail} for c in checks],
            "pass_rate": f"{passed}/{total}",
        })
        for c in checks:
            if not c.passed:
                self.proof(f"{prefix}.{category}.{c.check_id}", "FAIL", c.detail, c.data)

    # ------------------------------------------------------------------
    # Auth
    # ------------------------------------------------------------------

    def authenticate(self):
        log.info("=" * 60)
        log.info("  SETUP: AUTHENTICATION")
        log.info("=" * 60)
        t0 = time.perf_counter()
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text,
                       duration_s=time.perf_counter() - t0)
            sys.exit(1)
        data = resp.json()
        self.session.headers.update({"Authorization": f"Bearer {data['access_token']}"})
        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})
        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}",
                   {"user_id": self.user_id, "org_id": self.org_id},
                   duration_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # Upload helpers
    # ------------------------------------------------------------------

    def _upload_pdf(self, pdf_bytes: bytes, title: str) -> Optional[str]:
        safe_title = re.sub(r'[^a-zA-Z0-9_]', '_', title[:30])
        filename = f"wiki_{self.uid}_{safe_title}.pdf"
        t0 = time.perf_counter()
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents",
            files={"file": (filename, io.BytesIO(pdf_bytes), "application/pdf")},
            timeout=120,
        )
        dur = time.perf_counter() - t0
        if resp.status_code not in (200, 201):
            self.proof("Upload", "FAIL", f"HTTP {resp.status_code}",
                       {"body": resp.text[:500]}, duration_s=dur)
            return None
        doc_id = resp.json()["id"]
        self.proof("Upload", "PASS", f"doc_id={doc_id} ({title[:40]})", duration_s=dur)
        return doc_id

    def fetch_and_upload(self, topic: Optional[str] = None):
        log.info("\n" + "=" * 60)
        log.info("  SETUP: FETCH WIKIPEDIA + UPLOAD PDF")
        log.info("=" * 60)
        t0 = time.perf_counter()
        self.article_title, self.article_extract = fetch_wikipedia_article(topic)
        self.proof("Wiki.Fetch", "PASS",
                   f"'{self.article_title}' ({len(self.article_extract)} chars)",
                   duration_s=time.perf_counter() - t0)
        t0 = time.perf_counter()
        pdf_bytes = generate_pdf(self.article_title, self.article_extract)
        self.proof("PDF.Generate", "PASS", f"{len(pdf_bytes) / 1024:.0f} KB",
                   {"size_bytes": len(pdf_bytes)}, duration_s=time.perf_counter() - t0)
        self.doc_id = self._upload_pdf(pdf_bytes, self.article_title)

    def fetch_and_upload_two_docs(self) -> Tuple[Optional[str], Optional[str]]:
        log.info("\n" + "=" * 60)
        log.info("  SETUP: FETCH 2ND ARTICLE FOR COMPARE FLOW")
        log.info("=" * 60)
        t0 = time.perf_counter()
        title2, extract2 = fetch_wikipedia_article()
        self.second_article_title = title2
        self.proof("Wiki.Fetch2", "PASS", f"'{title2}' ({len(extract2)} chars)",
                   duration_s=time.perf_counter() - t0)
        t0 = time.perf_counter()
        pdf2 = generate_pdf(title2, extract2)
        self.proof("PDF.Generate2", "PASS", f"{len(pdf2) / 1024:.0f} KB",
                   duration_s=time.perf_counter() - t0)
        doc_id_2 = self._upload_pdf(pdf2, title2)
        if doc_id_2:
            self.second_doc_id = doc_id_2
            self.extra_doc_ids.append(doc_id_2)
            self.wait_for_indexing(doc_id_2)
            self.wait_for_enrichment(doc_id_2)
        return self.doc_id, doc_id_2

    # ------------------------------------------------------------------
    # Wait for indexing + enrichment
    # ------------------------------------------------------------------

    def wait_for_indexing(self, doc_id: Optional[str] = None):
        doc_id = doc_id or self.doc_id
        if not doc_id:
            return
        log.info(f"\n  Waiting for indexing ({doc_id[:12]}...)...")
        t0 = time.perf_counter()
        status = "unknown"
        for attempt in range(1, INDEXING_TIMEOUT + 1):
            time.sleep(1)
            try:
                r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=30)
            except Exception:
                continue
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof("Indexing", "PASS", f"Completed in {attempt}s",
                           duration_s=time.perf_counter() - t0)
                return
            if status == "failed":
                self.proof("Indexing", "FAIL", "Processing failed",
                           duration_s=time.perf_counter() - t0)
                return
        self.proof("Indexing", "FAIL", f"Timed out ({INDEXING_TIMEOUT}s), status={status}",
                   duration_s=time.perf_counter() - t0)

    def wait_for_enrichment(self, doc_id: Optional[str] = None):
        doc_id = doc_id or self.doc_id
        if not doc_id:
            return
        log.info(f"\n  Waiting for enrichment ({doc_id[:12]}...)...")
        t0 = time.perf_counter()
        elapsed = 0
        while elapsed < ENRICHMENT_TIMEOUT:
            time.sleep(5)
            elapsed += 5
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/documents/{doc_id}/chunks",
                    params={"page": 1, "page_size": 100}, timeout=30)
            except Exception:
                continue
            if resp.status_code != 200:
                continue
            items = resp.json().get("items", [])
            entity_count = keyword_count = 0
            for chunk in items:
                meta = chunk.get("metadata_json") or {}
                for key, val in meta.items():
                    if key.startswith("entities_") and val:
                        entity_count += len(val) if isinstance(val, list) else 1
                kw = meta.get("keywords") or meta.get("key_phrases") or []
                keyword_count += len(kw) if isinstance(kw, list) else 0
            if entity_count > 0 or keyword_count > 0:
                self.proof("Enrichment", "PASS",
                           f"entities={entity_count}, keywords={keyword_count} ({elapsed}s)",
                           duration_s=time.perf_counter() - t0)
                return
            log.info(f"    enrichment not ready ({elapsed}s / {ENRICHMENT_TIMEOUT}s)")
        self.proof("Enrichment", "WARN",
                   f"No enrichment after {ENRICHMENT_TIMEOUT}s — workflows still work",
                   duration_s=time.perf_counter() - t0)

    # ------------------------------------------------------------------
    # API helpers
    # ------------------------------------------------------------------

    def _generate_and_run(self, prompt: str, document_ids: List[str],
                          vertical_hint: Optional[str] = None) -> Optional[Dict[str, Any]]:
        body: Dict[str, Any] = {"prompt": prompt, "document_ids": document_ids}
        if vertical_hint:
            body["vertical_hint"] = vertical_hint
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/generate-and-run",
            json=body, timeout=120)
        if resp.status_code not in (200, 201, 202):
            return {"_error": True, "_status": resp.status_code, "_body": resp.text}
        data = resp.json()
        if data.get("custom_workflow_id"):
            self.custom_workflow_ids.append(data["custom_workflow_id"])
        if data.get("execution_id"):
            self.execution_ids.append(data["execution_id"])
        return data

    def _poll_execution(self, execution_id: str) -> Optional[Dict[str, Any]]:
        deadline = time.time() + POLL_TIMEOUT
        last_status = "unknown"
        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{execution_id}",
                    timeout=30)
                if resp.status_code != 200:
                    time.sleep(POLL_INTERVAL)
                    continue
                data = resp.json()
                last_status = data.get("status", "unknown")
                log.info(f"    status={last_status} steps={data.get('steps_completed', 0)}/{data.get('steps_total', 0)}")
                if last_status in ("completed", "failed", "cancelled"):
                    return data
            except Exception as e:
                log.warning(f"    Poll error: {e}")
            time.sleep(POLL_INTERVAL)
        return {"_timeout": True, "_last_status": last_status}

    @staticmethod
    def _map_steps(definition: Dict) -> Dict[str, str]:
        step_map: Dict[str, str] = {}
        for step in definition.get("steps", []):
            step_map[step.get("agent", "")] = step.get("name", step.get("agent", ""))
        return step_map

    @staticmethod
    def _extract_all_sections(checkpoint: Dict) -> List[Dict]:
        sections: List[Dict] = []
        for step_value in checkpoint.values():
            if isinstance(step_value, dict):
                structured = step_value.get("structured_sections")
                if isinstance(structured, list):
                    sections.extend(s for s in structured if isinstance(s, dict))
        return sections

    @staticmethod
    def _extract_all_text(sections: List[Dict]) -> str:
        parts: List[str] = []
        for s in sections:
            data = s.get("data", {})
            if not isinstance(data, dict):
                continue
            for key in ("content", "message", "value"):
                v = data.get(key, "")
                if isinstance(v, str) and v:
                    parts.append(v)
            for item in data.get("items", []):
                if isinstance(item, dict):
                    for k in ("label", "value", "text", "requirement"):
                        parts.append(str(item.get(k, "")))
            for row in data.get("rows", []):
                if isinstance(row, list):
                    parts.extend(str(cell) for cell in row)
            for card in data.get("cards", []):
                if isinstance(card, dict):
                    parts.append(str(card.get("question", "")))
                    parts.append(str(card.get("answer", "")))
            for event in data.get("events", []):
                if isinstance(event, dict):
                    parts.append(str(event.get("title", "")))
                    parts.append(str(event.get("description", "")))
            for q in data.get("questions", []):
                if isinstance(q, dict):
                    parts.append(str(q.get("question", "")))
                    parts.append(str(q.get("explanation", "")))
        return " ".join(p for p in parts if p)

    # ==================================================================
    # REUSABLE VALIDATORS
    # ==================================================================

    def _validate_definition(self, definition: Dict, flow: FlowConfig) -> List[CheckResult]:
        checks: List[CheckResult] = []
        steps = definition.get("steps", [])
        name = definition.get("name", "")
        vertical = definition.get("vertical", "")
        description = definition.get("description", "")
        rag = definition.get("rag_config", {})

        # D.Name
        checks.append(CheckResult("Name",
                                   bool(re.match(r"^[a-z][a-z0-9_]{0,99}$", name)) if name else False,
                                   f"name='{name}'"))
        # D.Vertical
        checks.append(CheckResult("Vertical", bool(vertical), f"vertical='{vertical}'"))

        # D.Description
        checks.append(CheckResult("Description", 0 < len(description) <= 500,
                                   f"len={len(description)}"))
        # D.StepCount
        checks.append(CheckResult("StepCount", 2 <= len(steps) <= 8, f"steps={len(steps)}"))

        # D.FirstRetriever
        first_agent = steps[0].get("agent", "") if steps else ""
        checks.append(CheckResult("FirstRetriever", first_agent == "retriever",
                                   f"first_agent='{first_agent}'"))
        # D.LastGenerator
        last_agent = steps[-1].get("agent", "") if steps else ""
        checks.append(CheckResult("LastGenerator", last_agent == "generator",
                                   f"last_agent='{last_agent}'"))
        # D.UniqueNames
        step_names = [s.get("name", s.get("agent", "")) for s in steps]
        checks.append(CheckResult("UniqueNames", len(step_names) == len(set(step_names)),
                                   f"names={step_names}"))

        # D.Queries
        retriever_config = next((s.get("config", {}) for s in steps if s.get("agent") == "retriever"), {})
        queries = retriever_config.get("queries", [])
        queries_list = queries if isinstance(queries, list) else []
        checks.append(CheckResult("Queries",
                                   len(queries_list) >= 3 and all(isinstance(q, str) and q.strip() for q in queries_list),
                                   f"queries={len(queries_list)}",
                                   {"queries": queries_list[:5]}))

        # D.QueriesDiverse
        unique_q = len(set(q.lower().strip() for q in queries_list)) if queries_list else 0
        checks.append(CheckResult("QueriesDiverse", unique_q == len(queries_list) and unique_q > 0,
                                   f"unique={unique_q}/{len(queries_list)}"))

        # D.Blueprint
        gen_config = next((s.get("config", {}) for s in steps if s.get("agent") == "generator"), {})
        blueprint = gen_config.get("section_blueprint", [])
        bp_list = blueprint if isinstance(blueprint, list) else []
        checks.append(CheckResult("Blueprint", len(bp_list) >= flow.expected_blueprint_min,
                                   f"sections={len(bp_list)}, min={flow.expected_blueprint_min}"))

        # D.BlueprintTypes
        bp_types = {b.get("type") for b in bp_list if isinstance(b, dict)}
        checks.append(CheckResult("BlueprintTypes",
                                   all(t in bp_types for t in flow.expected_section_types),
                                   f"expected={flow.expected_section_types}, got={sorted(bp_types)}"))

        # D.RagConfig
        rag_ok = (isinstance(rag, dict) and rag.get("enabled") is True
                  and isinstance(rag.get("top_k"), int) and rag.get("top_k", 0) >= 10
                  and rag.get("rerank") is True
                  and isinstance(rag.get("min_score"), (int, float))
                  and 0.0 <= rag.get("min_score", 1.0) <= 0.5)
        checks.append(CheckResult("RagConfig", rag_ok, f"rag={rag}"))

        # D.Intent
        intent = gen_config.get("workflow_intent", "")
        checks.append(CheckResult("Intent", bool(intent and len(intent) > 10),
                                   f"intent_len={len(intent)}",
                                   {"workflow_intent": intent[:200] if intent else ""}))

        # D.IntentRelevant
        kw_map = {
            "study": ["flashcard", "study", "quiz", "learn", "card"],
            "summarize": ["summarize", "summary", "key points", "overview", "main"],
            "compare": ["compare", "contrast", "difference", "similar"],
            "extract": ["extract", "data", "facts", "names", "numbers"],
            "presentation": ["slide", "presentation", "deck"],
            "timeline": ["timeline", "chronolog", "events", "dates"],
        }
        kw_list = kw_map.get(flow.intent, [])
        intent_lower = intent.lower() if intent else ""
        checks.append(CheckResult("IntentRelevant",
                                   any(kw in intent_lower for kw in kw_list) if kw_list else True,
                                   f"keywords={kw_list}"))
        return checks

    def _validate_retriever(self, checkpoint: Dict, step_map: Dict[str, str]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        name = step_map.get("retriever", "")
        result = checkpoint.get(name) if name else None
        if not result:
            for v in checkpoint.values():
                if isinstance(v, dict) and "_rag_context" in v:
                    result = v
                    break

        checks.append(CheckResult("Present", result is not None, f"step='{name}'"))
        if not isinstance(result, dict):
            return checks

        ctx = result.get("_rag_context", {})
        checks.append(CheckResult("HasContext", bool(ctx), f"has_rag_context={bool(ctx)}"))
        if not isinstance(ctx, dict):
            return checks

        chunks = ctx.get("chunks", [])
        chunk_list = chunks if isinstance(chunks, list) else []
        checks.append(CheckResult("ChunkCount", len(chunk_list) >= 3, f"chunks={len(chunk_list)}"))

        tc = ctx.get("token_count", 0)
        checks.append(CheckResult("TokenCount", isinstance(tc, (int, float)) and tc > 0, f"token_count={tc}"))

        stats = ctx.get("retrieval_stats", {})
        checks.append(CheckResult("HasStats",
                                   isinstance(stats, dict) and "total_retrieved" in stats,
                                   f"stats_keys={list(stats.keys()) if isinstance(stats, dict) else []}",
                                   {"retrieval_stats": stats}))

        bad = [f"[{i}]={c.get('score')}" for i, c in enumerate(chunk_list)
               if isinstance(c, dict) and isinstance(c.get("score"), (int, float))
               and not (0 <= c["score"] <= 1)]
        checks.append(CheckResult("ValidScores", len(bad) == 0,
                                   f"bad={bad[:3]}" if bad else "all valid"))

        qu = ctx.get("queries_used", [])
        checks.append(CheckResult("QueriesUsed", isinstance(qu, list) and len(qu) > 0,
                                   f"count={len(qu) if isinstance(qu, list) else 0}"))
        return checks

    def _validate_generator(self, checkpoint: Dict, step_map: Dict[str, str]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        name = step_map.get("generator", "")
        result = checkpoint.get(name) if name else None
        if not result:
            for v in checkpoint.values():
                if isinstance(v, dict) and ("structured_sections" in v or "content" in v):
                    result = v
                    break

        checks.append(CheckResult("Present", result is not None, f"step='{name}'"))
        if not isinstance(result, dict):
            return checks

        content = result.get("content", "")
        fmt = result.get("format", "")
        sections = result.get("structured_sections", [])
        if not sections:
            sections = self._extract_all_sections(checkpoint)
        sec_list = sections if isinstance(sections, list) else []

        checks.append(CheckResult("HasSections", len(sec_list) > 0, f"sections={len(sec_list)}"))
        checks.append(CheckResult("HasContent", len(content) > 100 if isinstance(content, str) else False,
                                   f"content_len={len(content) if isinstance(content, str) else 0}"))
        checks.append(CheckResult("Format", fmt == "structured_json", f"format='{fmt}'"))

        # SectionFields
        missing = []
        for i, s in enumerate(sec_list):
            if not isinstance(s, dict):
                continue
            if "type" not in s or "data" not in s:
                missing.append(f"[{i}] missing type/data")
        checks.append(CheckResult("SectionFields", len(missing) == 0,
                                   f"issues={missing[:3]}" if missing else "all valid"))

        # SectionShapes
        shape_issues = []
        for i, s in enumerate(sec_list):
            if not isinstance(s, dict):
                continue
            stype = s.get("type", "")
            data = s.get("data", {})
            if not isinstance(data, dict):
                shape_issues.append(f"[{i}]({stype}): data not dict")
                continue
            for key in SECTION_SHAPE_RULES.get(stype, []):
                if key not in data:
                    shape_issues.append(f"[{i}]({stype}): missing {key}")
        checks.append(CheckResult("SectionShapes", len(shape_issues) == 0,
                                   f"issues={shape_issues[:5]}" if shape_issues else "all valid"))

        # NonEmpty
        empty = [f"[{i}]({s.get('type', '?')})" for i, s in enumerate(sec_list)
                 if isinstance(s, dict) and not s.get("data")]
        checks.append(CheckResult("NonEmpty", len(empty) == 0,
                                   f"empty={empty[:3]}" if empty else "all non-empty"))
        return checks

    def _validate_fidelity(self, definition: Dict, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        gen_config = next((s.get("config", {}) for s in definition.get("steps", [])
                           if s.get("agent") == "generator"), {})
        blueprint = gen_config.get("section_blueprint", [])
        bp_list = blueprint if isinstance(blueprint, list) else []

        bp_types = {b.get("type") for b in bp_list if isinstance(b, dict)}
        actual_types = {s.get("type") for s in sections if isinstance(s, dict)}
        coverage = len(bp_types & actual_types) / len(bp_types) if bp_types else 0.0
        checks.append(CheckResult("TypeCoverage", coverage >= 0.7,
                                   f"{coverage:.0%} ({len(bp_types & actual_types)}/{len(bp_types)})",
                                   {"missing": sorted(bp_types - actual_types)}))

        bp_titles = [b.get("title", "").lower() for b in bp_list if isinstance(b, dict)]
        actual_titles = [s.get("title", "").lower() for s in sections if isinstance(s, dict)]
        matched = sum(1 for bpt in bp_titles if bpt and any(bpt in at or at in bpt for at in actual_titles if at))
        ratio = matched / len(bp_titles) if bp_titles else 0.0
        checks.append(CheckResult("TitleMatch", ratio >= 0.5, f"{matched}/{len(bp_titles)} ({ratio:.0%})"))

        checks.append(CheckResult("CountMatch",
                                   len(sections) >= len(bp_list) - 1 if bp_list else len(sections) > 0,
                                   f"actual={len(sections)}, blueprint={len(bp_list)}"))
        return checks

    def _validate_quality(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        all_text = self._extract_all_text(sections)

        page_refs = [m.group()[:60] for pat in PAGE_REF_PATTERNS for m in pat.finditer(all_text)]
        checks.append(CheckResult("NoPageRefs", len(page_refs) == 0,
                                   f"found={page_refs[:3]}" if page_refs else "none"))

        fig_refs = [m.group()[:60] for pat in FIGURE_REF_PATTERNS for m in pat.finditer(all_text)]
        checks.append(CheckResult("NoFigureRefs", len(fig_refs) == 0,
                                   f"found={fig_refs[:3]}" if fig_refs else "none"))

        placeholders = []
        for s in sections:
            data = s.get("data", {})
            if not isinstance(data, dict):
                continue
            vals = []
            for item in data.get("items", []):
                if isinstance(item, dict):
                    vals.append(str(item.get("value", "")))
            for row in data.get("rows", []):
                if isinstance(row, list):
                    vals.extend(str(c) for c in row)
            vals.append(str(data.get("value", "")))
            for v in vals:
                if PLACEHOLDER_RE.match(v.strip()):
                    placeholders.append(v.strip()[:30])
        checks.append(CheckResult("NoPlaceholders", len(placeholders) == 0,
                                   f"found={placeholders[:3]}" if placeholders else "none"))

        empty = [f"[{i}]({s.get('type', '?')})" for i, s in enumerate(sections)
                 if isinstance(s, dict) and not s.get("data")]
        checks.append(CheckResult("NoEmpty", len(empty) == 0,
                                   f"empty={empty[:3]}" if empty else "none"))

        short = []
        for i, s in enumerate(sections):
            if s.get("type") not in ("text", "header"):
                continue
            c = s.get("data", {}).get("content", "")
            if isinstance(c, str) and len(c.strip()) <= 20:
                short.append(f"[{i}]({s.get('type')}): {len(c.strip())}ch")
        checks.append(CheckResult("MinContentLen", len(short) == 0,
                                   f"short={short[:3]}" if short else "all adequate"))
        return checks

    def _validate_relevance(self, sections: List[Dict],
                            article_title: str, article_extract: str) -> List[CheckResult]:
        checks: List[CheckResult] = []
        all_text = self._extract_all_text(sections).lower()
        title_words = {w.lower() for w in article_title.split() if len(w) > 3}
        matched = [tw for tw in title_words if tw in all_text]
        checks.append(CheckResult("TitleWords", len(matched) > 0,
                                   f"matched={matched[:5]} of {len(title_words)}"))
        ratio = len(matched) / len(title_words) if title_words else 0.0
        checks.append(CheckResult("WordRatio", ratio >= 0.3,
                                   f"{ratio:.0%} ({len(matched)}/{len(title_words)})"))
        return checks

    def _validate_timing(self, final_data: Dict) -> List[CheckResult]:
        checks: List[CheckResult] = []
        t = final_data.get("execution_time_ms", 0)
        sc = final_data.get("steps_completed", 0)
        st = final_data.get("steps_total", 0)
        checks.append(CheckResult("HasTime", isinstance(t, (int, float)) and t > 0, f"ms={t}"))
        checks.append(CheckResult("Reasonable", t < 120000, f"ms={t} (limit=120000)"))
        checks.append(CheckResult("StepsMatch", sc == st, f"completed={sc}, total={st}"))
        return checks

    # ==================================================================
    # FLOW-SPECIFIC VALIDATORS
    # ==================================================================

    def _validate_flashcard_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        fc = [s for s in sections if s.get("type") == "flashcard"]
        cards: List[Dict] = []
        for s in fc:
            c = s.get("data", {}).get("cards", [])
            if isinstance(c, list):
                cards.extend(x for x in c if isinstance(x, dict))

        checks.append(CheckResult("HasType", len(fc) > 0, f"flashcard_sections={len(fc)}"))
        checks.append(CheckResult("MinCards", len(cards) >= 5, f"cards={len(cards)}"))
        checks.append(CheckResult("CardsHaveQ",
                                   all(c.get("question", "").strip() for c in cards) if cards else False,
                                   f"{sum(1 for c in cards if c.get('question', '').strip())}/{len(cards)}"))
        checks.append(CheckResult("CardsHaveA",
                                   all(c.get("answer", "").strip() for c in cards) if cards else False,
                                   f"{sum(1 for c in cards if c.get('answer', '').strip())}/{len(cards)}"))
        diffs = {c.get("difficulty", "").lower() for c in cards if c.get("difficulty")}
        checks.append(CheckResult("Difficulty", len(diffs) >= 2, f"levels={sorted(diffs)}"))
        return checks

    def _validate_summary_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        types = {s.get("type") for s in sections if isinstance(s, dict)}
        checks.append(CheckResult("HasHeader", "header" in types, f"types={sorted(types)}"))
        checks.append(CheckResult("HasText", "text" in types, f"types={sorted(types)}"))
        checks.append(CheckResult("DiverseTypes", len(types) >= 3, f"unique={len(types)}"))
        has_overview = any(
            s.get("type") == "text"
            and ("overview" in (s.get("title") or "").lower() or "summary" in (s.get("title") or "").lower())
            for s in sections if isinstance(s, dict))
        checks.append(CheckResult("HasOverview", has_overview, f"found={has_overview}"))
        return checks

    def _validate_compare_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        tables = [s for s in sections if s.get("type") == "table"]
        checks.append(CheckResult("HasTable", len(tables) > 0, f"tables={len(tables)}"))
        if tables:
            d = tables[0].get("data", {})
            h = d.get("headers", [])
            r = d.get("rows", [])
            checks.append(CheckResult("TableCols", len(h) >= 2, f"cols={len(h)}"))
            checks.append(CheckResult("TableRows", len(r) >= 2, f"rows={len(r)}"))
        else:
            checks.append(CheckResult("TableCols", False, "no table"))
            checks.append(CheckResult("TableRows", False, "no table"))
        text = self._extract_all_text(sections).lower()
        checks.append(CheckResult("HasDiff",
                                   any(kw in text for kw in ["difference", "different", "unique", "distinct", "contrast"]),
                                   "mentions differences"))
        return checks

    def _validate_extract_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        tables = [s for s in sections if s.get("type") == "table"]
        checks.append(CheckResult("HasTable", len(tables) > 0, f"tables={len(tables)}"))
        if tables:
            d = tables[0].get("data", {})
            h = d.get("headers", [])
            r = d.get("rows", [])
            checks.append(CheckResult("Headers", len(h) > 0, f"headers={h[:5]}"))
            checks.append(CheckResult("MinRows", len(r) >= 3, f"rows={len(r)}"))
            empty = sum(1 for row in r[:3] if isinstance(row, list)
                        for cell in row if not str(cell).strip())
            total = sum(len(row) for row in r[:3] if isinstance(row, list))
            checks.append(CheckResult("CellsFilled", empty == 0, f"empty={empty}/{total}"))
        else:
            checks.append(CheckResult("Headers", False, "no table"))
            checks.append(CheckResult("MinRows", False, "no table"))
            checks.append(CheckResult("CellsFilled", False, "no table"))
        return checks

    def _validate_presentation_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        checks.append(CheckResult("MinSlides", len(sections) >= 6, f"sections={len(sections)}"))
        first = sections[0].get("type") if sections else ""
        checks.append(CheckResult("TitleSlide", first == "header", f"first='{first}'"))
        types = {s.get("type") for s in sections if isinstance(s, dict)}
        checks.append(CheckResult("DiverseTypes", len(types) >= 3, f"unique={len(types)}"))
        titles = [s.get("title", "") for s in sections if isinstance(s, dict) and s.get("title")]
        unique = len(set(t.lower() for t in titles))
        checks.append(CheckResult("UniqueTitles", unique == len(titles),
                                   f"unique={unique}/{len(titles)}"))
        return checks

    def _validate_timeline_specific(self, sections: List[Dict]) -> List[CheckResult]:
        checks: List[CheckResult] = []
        tl = [s for s in sections if s.get("type") == "timeline"]
        checks.append(CheckResult("HasTimeline", len(tl) > 0, f"timeline_sections={len(tl)}"))
        events: List[Dict] = []
        for s in tl:
            e = s.get("data", {}).get("events", [])
            if isinstance(e, list):
                events.extend(x for x in e if isinstance(x, dict))
        checks.append(CheckResult("MinEvents", len(events) >= 3, f"events={len(events)}"))
        with_date = sum(1 for e in events if e.get("date", "").strip())
        checks.append(CheckResult("HasDates", with_date == len(events),
                                   f"{with_date}/{len(events)}"))
        with_title = sum(1 for e in events if e.get("title", "").strip())
        checks.append(CheckResult("HasTitles", with_title == len(events),
                                   f"{with_title}/{len(events)}"))
        dates = [e.get("date", "") for e in events if e.get("date")]
        checks.append(CheckResult("Ordered", dates == sorted(dates) if len(dates) >= 2 else True,
                                   "best-effort string sort"))
        return checks

    # ==================================================================
    # GENERIC FLOW RUNNER
    # ==================================================================

    def run_flow(self, flow: FlowConfig, doc_ids: List[str]) -> None:
        prefix = flow.prefix
        title = self.article_title or "unknown"
        title2 = self.second_article_title or "unknown"

        if flow.needs_two_docs:
            prompt = flow.prompt_template.format(title1=title, title2=title2)
        else:
            prompt = flow.prompt_template.format(title=title)

        log.info(f"\n{'=' * 60}")
        log.info(f"  FLOW: {flow.name.upper()} ({flow.intent})")
        log.info(f"  Prompt: {prompt[:80]}...")
        log.info("=" * 60)

        # F0: Generate & Start
        log.info(f"\n  {prefix}.F0: Generate & Start")
        t0 = time.perf_counter()
        gen_resp = self._generate_and_run(prompt, doc_ids, flow.vertical_hint)
        gen_dur = time.perf_counter() - t0

        if not gen_resp or gen_resp.get("_error"):
            sc = gen_resp.get("_status", "?") if gen_resp else "no response"
            self.proof(f"{prefix}.F0", "FAIL", f"HTTP {sc}", gen_resp, duration_s=gen_dur)
            return

        execution_id = gen_resp.get("execution_id")
        definition = gen_resp.get("definition", {})
        wf_name = gen_resp.get("workflow_name", "")
        steps = definition.get("steps", [])
        agents = [s.get("agent") for s in steps if isinstance(s, dict)]
        step_map = self._map_steps(definition)

        self.proof(f"{prefix}.F0", "PASS",
                   f"workflow={wf_name} pipeline={' -> '.join(agents)}",
                   {"execution_id": execution_id, "workflow_name": wf_name,
                    "agent_pipeline": agents, "step_map": step_map},
                   duration_s=gen_dur)

        if not execution_id:
            return

        # D: Validate Definition
        log.info(f"\n  {prefix}.D: Definition")
        self._emit_checks(prefix, "D", self._validate_definition(definition, flow))

        # F1: Poll to Completion
        log.info(f"\n  {prefix}.F1: Execution")
        t0 = time.perf_counter()
        final = self._poll_execution(execution_id)
        poll_dur = time.perf_counter() - t0

        if not final or final.get("_timeout"):
            self.proof(f"{prefix}.F1", "FAIL",
                       f"Timeout {POLL_TIMEOUT}s, last={final.get('_last_status')}",
                       duration_s=poll_dur)
            return

        status = final.get("status", "unknown")
        if status != "completed":
            self.proof(f"{prefix}.F1", "FAIL",
                       f"status={status}: {final.get('error_message', '')}",
                       {"status": status, "error": final.get("error_message")},
                       duration_s=poll_dur)
            return

        checkpoint = final.get("checkpoint_state", {})
        self.proof(f"{prefix}.F1", "PASS",
                   f"steps={final.get('steps_completed')}/{final.get('steps_total')} "
                   f"time={final.get('execution_time_ms')}ms",
                   {"execution_time_ms": final.get("execution_time_ms"),
                    "checkpoint_keys": list(checkpoint.keys())},
                   duration_s=poll_dur)

        if not checkpoint:
            return

        # A.R: Retriever
        log.info(f"\n  {prefix}.A.R: Retriever")
        self._emit_checks(prefix, "A.R", self._validate_retriever(checkpoint, step_map))

        # A.G: Generator
        log.info(f"\n  {prefix}.A.G: Generator")
        self._emit_checks(prefix, "A.G", self._validate_generator(checkpoint, step_map))

        # Extract sections for remaining validators
        gen_name = step_map.get("generator", "")
        gen_result = checkpoint.get(gen_name, {}) if gen_name else {}
        sections = gen_result.get("structured_sections", []) if isinstance(gen_result, dict) else []
        if not sections:
            sections = self._extract_all_sections(checkpoint)

        # F: Fidelity
        log.info(f"\n  {prefix}.F: Fidelity")
        self._emit_checks(prefix, "F", self._validate_fidelity(definition, sections))

        # Q: Quality
        log.info(f"\n  {prefix}.Q: Quality")
        self._emit_checks(prefix, "Q", self._validate_quality(sections))

        # R: Relevance
        log.info(f"\n  {prefix}.R: Relevance")
        self._emit_checks(prefix, "R", self._validate_relevance(
            sections, self.article_title or "", self.article_extract or ""))

        # T: Timing
        log.info(f"\n  {prefix}.T: Timing")
        self._emit_checks(prefix, "T", self._validate_timing(final))

        # X: Flow-Specific
        log.info(f"\n  {prefix}.X: {flow.name}")
        self._emit_checks(prefix, "X", getattr(self, flow.specific_validator)(sections))

        # C: CRUD — NanoApp section editing
        log.info(f"\n  {prefix}.C: CRUD")
        self._emit_checks(prefix, "C", self._validate_crud(execution_id, sections))

    # ------------------------------------------------------------------
    # CRUD Validation — PATCH section edits
    # ------------------------------------------------------------------

    def _validate_crud(self, execution_id: str, sections: list) -> List[CheckResult]:
        """Test PATCH /executions/{id}/sections/{sectionId} endpoint."""
        checks: List[CheckResult] = []

        if not sections:
            checks.append(CheckResult("NoSections", False, "no sections to test CRUD"))
            return checks

        # Find a section to edit (prefer table or checklist, fall back to first)
        target = None
        for s in sections:
            if s.get("type") in ("table", "checklist"):
                target = s
                break
        if not target:
            target = sections[0]

        section_id = target.get("id", "")
        section_type = target.get("type", "unknown")
        original_data = target.get("data", {})

        if not section_id:
            checks.append(CheckResult("NoId", False, "section has no id"))
            return checks

        # C.1: PATCH — update section data
        import copy
        modified_data = copy.deepcopy(original_data)
        modified_data["_crud_test"] = True  # Add a marker field

        try:
            resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/{section_id}",
                json={"data": modified_data},
                timeout=15,
            )
            checks.append(CheckResult(
                "Patch", resp.status_code == 200,
                f"PATCH {section_type} section → {resp.status_code}",
                {"section_id": section_id, "status": resp.status_code},
            ))
            if resp.status_code != 200:
                return checks
        except Exception as e:
            checks.append(CheckResult("Patch", False, f"PATCH error: {e}"))
            return checks

        # C.2: Verify — re-fetch execution, check edit persisted
        try:
            get_resp = self.session.get(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}",
                timeout=15,
            )
            if get_resp.status_code == 200:
                exec_data = get_resp.json()
                # Check structured_data.sections first, then checkpoint_state
                found = None
                sd = exec_data.get("structured_data") or {}
                for s in sd.get("sections", []):
                    if s.get("id") == section_id:
                        found = s
                        break
                if not found:
                    for step_data in (exec_data.get("checkpoint_state") or {}).values():
                        if isinstance(step_data, dict):
                            for s in step_data.get("structured_sections", []):
                                if s.get("id") == section_id:
                                    found = s
                                    break
                            if found:
                                break
                persisted = found and found.get("data", {}).get("_crud_test") is True
                checks.append(CheckResult(
                    "Verify", persisted,
                    "edit persisted after re-fetch" if persisted else "edit NOT persisted",
                    {"found": bool(found)},
                ))
            else:
                checks.append(CheckResult("Verify", False, f"re-fetch returned {get_resp.status_code}"))
        except Exception as e:
            checks.append(CheckResult("Verify", False, f"re-fetch error: {e}"))

        # C.3: Revert — restore original data
        try:
            revert_resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/{section_id}",
                json={"data": original_data},
                timeout=15,
            )
            checks.append(CheckResult(
                "Revert", revert_resp.status_code == 200,
                f"revert → {revert_resp.status_code}",
            ))
        except Exception as e:
            checks.append(CheckResult("Revert", False, f"revert error: {e}"))

        # C.4: 404 — PATCH nonexistent section
        try:
            bad_resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/nonexistent-section-id",
                json={"data": {"test": True}},
                timeout=15,
            )
            checks.append(CheckResult(
                "404", bad_resp.status_code == 404,
                f"PATCH nonexistent → {bad_resp.status_code}",
            ))
        except Exception as e:
            checks.append(CheckResult("404", False, f"error: {e}"))

        # C.5: Oversize payload rejected (>5MB)
        try:
            huge_data = {"payload": "x" * (6 * 1024 * 1024)}
            huge_resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/{section_id}",
                json={"data": huge_data},
                timeout=30,
            )
            checks.append(CheckResult(
                "Oversize", huge_resp.status_code == 422,
                f"oversize payload → {huge_resp.status_code} (expect 422)",
            ))
        except Exception as e:
            checks.append(CheckResult("Oversize", False, f"error: {e}"))

        # C.6: Add item — add a field to section data and verify
        try:
            add_data = copy.deepcopy(original_data)
            add_data["_added_item"] = {"label": "CRUD_ADD_TEST", "value": "added"}
            add_resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/{section_id}",
                json={"data": add_data},
                timeout=15,
            )
            if add_resp.status_code == 200:
                verify_add = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{execution_id}",
                    timeout=15,
                ).json()
                found_add = False
                for sd in (verify_add.get("checkpoint_state") or {}).values():
                    if isinstance(sd, dict):
                        for sec in sd.get("structured_sections", []):
                            if sec.get("id") == section_id:
                                if sec.get("data", {}).get("_added_item", {}).get("label") == "CRUD_ADD_TEST":
                                    found_add = True
                for sec in (verify_add.get("structured_data") or {}).get("sections", []):
                    if sec.get("id") == section_id:
                        if sec.get("data", {}).get("_added_item", {}).get("label") == "CRUD_ADD_TEST":
                            found_add = True
                checks.append(CheckResult("AddItem", found_add, "add item persisted" if found_add else "add item NOT persisted"))
            else:
                checks.append(CheckResult("AddItem", False, f"add PATCH → {add_resp.status_code}"))
        except Exception as e:
            checks.append(CheckResult("AddItem", False, f"error: {e}"))

        # C.7: Delete item — remove the added field and verify
        try:
            del_resp = self.session.patch(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}/sections/{section_id}",
                json={"data": original_data},  # Revert removes the added item
                timeout=15,
            )
            if del_resp.status_code == 200:
                verify_del = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{execution_id}",
                    timeout=15,
                ).json()
                found_del = False
                for sd in (verify_del.get("checkpoint_state") or {}).values():
                    if isinstance(sd, dict):
                        for sec in sd.get("structured_sections", []):
                            if sec.get("id") == section_id:
                                if "_added_item" not in sec.get("data", {}):
                                    found_del = True
                for sec in (verify_del.get("structured_data") or {}).get("sections", []):
                    if sec.get("id") == section_id:
                        if "_added_item" not in sec.get("data", {}):
                            found_del = True
                checks.append(CheckResult("DeleteItem", found_del, "delete item persisted" if found_del else "delete item NOT persisted"))
            else:
                checks.append(CheckResult("DeleteItem", False, f"delete PATCH → {del_resp.status_code}"))
        except Exception as e:
            checks.append(CheckResult("DeleteItem", False, f"error: {e}"))

        return checks

    # ------------------------------------------------------------------
    # Cleanup + Report + Run
    # ------------------------------------------------------------------

    def cleanup(self):
        if not self.doc_id and not self.custom_workflow_ids and not self.extra_doc_ids:
            return
        log.info("\n  Cleaning up...")
        t0 = time.perf_counter()
        dd = dw = 0
        for did in [self.doc_id] + self.extra_doc_ids:
            if not did:
                continue
            try:
                r = self.session.delete(f"{self.base_url}/api/v1/documents/{did}", timeout=30)
                if r.status_code in (200, 204):
                    dd += 1
            except Exception:
                pass
        for wid in self.custom_workflow_ids:
            try:
                r = self.session.delete(f"{self.base_url}/api/v1/workflows/custom/{wid}", timeout=30)
                if r.status_code in (200, 204):
                    dw += 1
            except Exception:
                pass
        self.proof("Cleanup", "PASS", f"docs={dd} workflows={dw}",
                   duration_s=time.perf_counter() - t0)

    def generate_report(self, duration_s: float) -> str:
        return HTMLReportBuilder(
            title="Studio Pipeline E2E (Deep Validation)",
            env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(
            results=self.results,
            output_prefix="verify_studio_pipeline_report",
            duration_s=duration_s,
            extra_meta={
                "article_title": self.article_title,
                "doc_id": self.doc_id,
                "flows_tested": len(self.selected_flows),
                "flow_names": ", ".join(f.name for f in self.selected_flows),
            },
        )

    def run(self):
        t0 = time.time()
        try:
            self.authenticate()
            self.fetch_and_upload(topic=self.topic)
            if not self.doc_id:
                log.error("Upload failed — cannot continue")
                return
            self.wait_for_indexing()
            self.wait_for_enrichment()

            for flow in self.selected_flows:
                if flow.needs_two_docs:
                    d1, d2 = self.fetch_and_upload_two_docs()
                    if d1 and d2:
                        self.run_flow(flow, [d1, d2])
                    else:
                        self.proof(f"{flow.prefix}.Skip", "FAIL", "Could not upload 2 docs")
                else:
                    self.run_flow(flow, [self.doc_id])
        finally:
            if not self.keep:
                self.cleanup()
            duration = time.time() - t0
            report_path = self.generate_report(duration)
            passed = sum(1 for r in self.results if r["status"] == "PASS")
            failed = sum(1 for r in self.results if r["status"] == "FAIL")
            warned = sum(1 for r in self.results if r["status"] == "WARN")
            log.info(f"\n{'=' * 60}")
            log.info(f"  DONE: {passed} PASS / {failed} FAIL / {warned} WARN / {len(self.results)} total")
            log.info(f"  Flows: {', '.join(f.name for f in self.selected_flows)}")
            log.info(f"  Duration: {duration:.1f}s")
            log.info(f"  Report: {report_path}")
            log.info("=" * 60)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Studio Pipeline E2E Verification (6-flow deep validation)")
    parser.add_argument("--env", default="prod", choices=["local", "docker", "prod"])
    parser.add_argument("--flows", default="flash,summary",
                        help=f"Comma-separated or 'all'. Options: {', '.join(ALL_FLOW_NAMES)}")
    parser.add_argument("--email", default=DEFAULT_EMAIL)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument("--topic", default=None, help="Wikipedia topic (random if omitted)")
    parser.add_argument("--keep", action="store_true", help="Skip cleanup")
    args = parser.parse_args()

    load_env_file("backend/.env")

    if args.flows.strip().lower() == "all":
        flow_names = ALL_FLOW_NAMES
    else:
        flow_names = [f.strip() for f in args.flows.split(",") if f.strip()]

    log.info(f"\n{'=' * 60}")
    log.info(f"  Leepi.ai — Studio Pipeline E2E Verification")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Flows: {', '.join(flow_names)}")
    log.info(f"  Topic: {args.topic or '(random)'}")
    log.info("=" * 60)

    StudioPipelineVerifier(
        env=args.env, email=args.email, password=args.password,
        flow_names=flow_names, topic=args.topic, keep=args.keep,
    ).run()


if __name__ == "__main__":
    main()
