#!/usr/bin/env python3
"""
Leepi.ai -- Unified Workflow Cards E2E Testing Agent

Tests the unified card UX:

  Part A — Unified Card Flow (all cards → RunPanel → generateAndRun → results):
    1. Authenticate
    2. Upload a test document, wait for processing
    3. Template card flow: Patient Summary (curated prompt, with doc)
    4. Template card flow: Presentation Generator (new template, with doc)
    5. Template card flow: Study Materials (student vertical, with doc)
    6. Pre-built card flow: simulate a pre-built workflow via generateAndRun
    7. Verify auto-saved custom workflows in GET /workflows/custom

  Part B — Cleanup:
    8. Delete uploaded docs + custom workflows

Usage:
    python backend/scripts/test_agent_unified_tools.py --env local
    python backend/scripts/test_agent_unified_tools.py --env docker
    python backend/scripts/test_agent_unified_tools.py --env prod
"""

import io
import os
import sys
import json
import time
import struct
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
from datetime import datetime

from test_report_builder import load_env_file, pretty

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("UnifiedToolsAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


def _html_escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# Test document content
# ---------------------------------------------------------------------------
TEST_DOCUMENT_CONTENT = """QUARTERLY FINANCIAL REPORT -- Q4 2025
Acme Corporation
Prepared by: Finance Department
Date: January 15, 2026

=== EXECUTIVE SUMMARY ===

Acme Corporation achieved record revenue of $12.4M in Q4 2025, representing
a 23% year-over-year increase. Operating expenses were $8.1M, yielding an
operating margin of 34.7%. Net income reached $3.2M after tax provisions.

Key highlights:
- Revenue: $12.4M (+23% YoY, +8% QoQ)
- Operating Expenses: $8.1M (+15% YoY)
- Net Income: $3.2M (+31% YoY)
- Cash Position: $18.7M (up from $15.2M in Q3)
- Customer Count: 2,847 (net add of 312 in Q4)
- Employee Headcount: 156 (up from 142 in Q3)

=== REVENUE BREAKDOWN ===

Product Line          Q4 2025    Q3 2025    Q4 2024    YoY Change
Enterprise SaaS       $6.2M      $5.7M      $4.8M      +29.2%
SMB Platform          $3.1M      $2.9M      $2.7M      +14.8%
Professional Services $1.8M      $1.6M      $1.5M      +20.0%
Data Analytics        $1.3M      $1.1M      $1.1M      +18.2%
Total                 $12.4M     $11.3M     $10.1M     +22.8%

=== KEY METRICS ===

Customer Acquisition Cost (CAC): $2,100 (down from $2,450 in Q3)
Lifetime Value (LTV): $28,500
LTV/CAC Ratio: 13.6x
Monthly Recurring Revenue (MRR): $4.1M
Annual Recurring Revenue (ARR): $49.2M
Net Revenue Retention: 118%
Gross Margin: 72.3%
"""

POLL_INTERVAL = 3
POLL_TIMEOUT = 180


# ---------------------------------------------------------------------------
# Synthetic test file generators
# ---------------------------------------------------------------------------

def _make_minimal_pdf() -> bytes:
    """Generate a valid PDF with proper text operators for extraction testing."""
    # Build content stream with proper PDF text operators (BT/ET, Tf, Td, Tj)
    lines = [
        "Leepi.ai Quick Tools Test Document",
        "This PDF was generated for E2E testing of the PDF-to-Text tool.",
        "Section 1: Project Overview",
        "The Leepi platform provides AI-powered document analysis.",
        "Section 2: Key Features",
        "Multimodal RAG pipeline with 15 section types.",
        "Visual workflow builder with React Flow canvas.",
        "Quick Tools: PDF Image and Audio text extraction.",
        "Section 3: Performance Metrics",
        "Average query latency: 1.2 seconds.",
        "Document processing: 23 seconds average.",
    ]
    # PDF content stream with proper text rendering operators
    stream_parts = ["BT", "/F1 12 Tf", "72 720 Td"]
    for line in lines:
        # Escape parentheses in PDF string
        safe = line.replace("(", "\\(").replace(")", "\\)")
        stream_parts.append(f"({safe}) Tj")
        stream_parts.append("0 -16 Td")
    stream_parts.append("ET")
    stream_content = "\n".join(stream_parts)
    stream = stream_content.encode("latin-1")

    stream_obj = (
        b"4 0 obj\n<< /Length " + str(len(stream)).encode() + b" >>\n"
        b"stream\n" + stream + b"\nendstream\nendobj\n"
    )
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R "
            b"/MediaBox [0 0 612 792] "
            b"/Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        stream_obj,
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    body = b"%PDF-1.4\n"
    offsets = []
    for obj in objects:
        offsets.append(len(body))
        body += obj
    xref_start = len(body)
    xref = b"xref\n0 6\n"
    xref += b"0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n".encode()
    xref += (
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n" + str(xref_start).encode() + b"\n%%EOF\n"
    )
    return body + xref


def _make_minimal_png() -> bytes:
    """Generate a minimal 2x2 white PNG image."""
    # PNG signature
    sig = b'\x89PNG\r\n\x1a\n'

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        import zlib
        crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
        return struct.pack('>I', len(data)) + chunk_type + data + struct.pack('>I', crc)

    # IHDR: 2x2, 8-bit RGB
    ihdr_data = struct.pack('>IIBBBBB', 2, 2, 8, 2, 0, 0, 0)
    ihdr = _chunk(b'IHDR', ihdr_data)

    # IDAT: raw image data (filter byte + RGB pixels per row)
    import zlib
    raw_rows = b'\x00\xff\xff\xff\xff\xff\xff' * 2  # 2 rows of 2 white pixels
    compressed = zlib.compress(raw_rows)
    idat = _chunk(b'IDAT', compressed)

    # IEND
    iend = _chunk(b'IEND', b'')

    return sig + ihdr + idat + iend


def _make_minimal_wav() -> bytes:
    """Generate a minimal valid WAV file (1 second of silence)."""
    sample_rate = 16000
    num_samples = sample_rate  # 1 second
    bits_per_sample = 16
    num_channels = 1
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8
    data_size = num_samples * block_align

    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + data_size,
        b'WAVE',
        b'fmt ',
        16,  # chunk size
        1,   # PCM
        num_channels,
        sample_rate,
        byte_rate,
        block_align,
        bits_per_sample,
        b'data',
        data_size,
    )
    # Silent audio (all zeros)
    return header + b'\x00' * data_size


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class UnifiedToolsTestAgent:
    """E2E integration test agent for unified cards + quick tools."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 120
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_id: Optional[str] = None
        self.custom_workflow_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _record(
        self, step: str, passed: bool, duration_ms: int,
        proof: Optional[Dict[str, Any]] = None, error: Optional[str] = None,
    ):
        entry = {
            "step": step, "passed": passed, "duration_ms": duration_ms,
            "proof": proof or {}, "error": error,
        }
        self.results.append(entry)
        icon = "\u2705" if passed else "\u274c"
        status_str = "PASS" if passed else "FAIL"
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status_str}] {step}  ({duration_ms}ms)")
        if error:
            log.info(f"     ERROR: {error}")
        if proof:
            text = pretty(proof)
            if len(text) > 600:
                text = text[:600] + "\n  ... (truncated)"
            log.info(f"{THIN_SEP}")
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 1: Authenticate
    # ------------------------------------------------------------------

    def auth(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP 1: Authenticate")
        log.info('#' * 72)

        t0 = time.time()
        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError as e:
            self._record("auth", False, 0, error=f"Cannot connect to {self.base_url}: {e}")
            return False

        if resp.status_code != 200:
            self._record("auth", False, int((time.time() - t0) * 1000),
                         error=f"Login failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/auth/me")
        if me_resp.status_code != 200:
            self._record("auth", False, int((time.time() - t0) * 1000),
                         error=f"/me failed: HTTP {me_resp.status_code}")
            return False

        me = me_resp.json()
        self.user_id = me.get("id") or me.get("user_id")
        self.org_id = me.get("organization_id") or me.get("org_id") or me.get("current_org_id")

        if self.user_id:
            self.session.headers["X-User-Id"] = self.user_id
        if self.org_id:
            self.session.headers["X-Org-Id"] = self.org_id

        elapsed = int((time.time() - t0) * 1000)
        self._record("auth", True, elapsed, proof={
            "user_id": self.user_id, "org_id": self.org_id, "email": email,
        })
        return True

    # ------------------------------------------------------------------
    # Step 2: Upload test document
    # ------------------------------------------------------------------

    def upload_test_doc(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Upload Test Document")
        log.info('#' * 72)

        t0 = time.time()
        import uuid
        unique_content = TEST_DOCUMENT_CONTENT + f"\n\n[Test Run: {uuid.uuid4()}]"
        file_bytes = unique_content.encode("utf-8")
        files = {"file": ("quarterly_financial_report.txt", file_bytes, "text/plain")}

        try:
            resp = self.session.post(f"{self.base_url}/documents", files=files)
        except requests.ConnectionError as e:
            self._record("upload_test_doc", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record("upload_test_doc", False, int((time.time() - t0) * 1000),
                         error=f"Upload failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.doc_id = data.get("id") or data.get("document_id")

        log.info(f"  Uploaded doc_id={self.doc_id}, waiting for processing...")

        poll_deadline = time.time() + 120
        last_status = "unknown"
        while time.time() < poll_deadline:
            try:
                s_resp = self.session.get(f"{self.base_url}/documents/{self.doc_id}")
                if s_resp.status_code == 200:
                    last_status = s_resp.json().get("status", "unknown")
                    log.info(f"    processing: status={last_status}")
                    if last_status == "completed":
                        break
                    if last_status == "failed":
                        self._record("upload_test_doc", False, int((time.time() - t0) * 1000),
                                     error="Document processing failed")
                        return False
            except Exception:
                pass
            time.sleep(3)

        if last_status != "completed":
            self._record("upload_test_doc", False, int((time.time() - t0) * 1000),
                         error=f"Processing timeout. Last status: {last_status}")
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("upload_test_doc", True, elapsed, proof={
            "doc_id": self.doc_id, "status": last_status, "processing_time_ms": elapsed,
        })
        return True

    # ------------------------------------------------------------------
    # Helper: generateAndRun + poll (same as generate_and_run agent)
    # ------------------------------------------------------------------

    def _generate_and_run(self, step_name: str, prompt: str,
                          document_ids: Optional[List[str]] = None) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info(f"STEP: {step_name}")
        log.info(f"  Prompt: \"{prompt[:80]}\"")
        log.info('#' * 72)

        t0 = time.time()
        payload: Dict[str, Any] = {"prompt": prompt}
        if document_ids is not None:
            payload["document_ids"] = document_ids

        try:
            resp = self.session.post(f"{self.base_url}/workflows/generate-and-run", json=payload)
        except requests.ConnectionError as e:
            self._record(step_name, False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code == 429:
            self._record(step_name, False, int((time.time() - t0) * 1000),
                         error=f"Rate limited (429): {resp.text[:200]}")
            return False

        if resp.status_code not in (200, 201, 202):
            self._record(step_name, False, int((time.time() - t0) * 1000),
                         error=f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        execution_id = data.get("execution_id")
        workflow_name = data.get("workflow_name")
        custom_workflow_id = data.get("custom_workflow_id")
        definition = data.get("definition")

        if not execution_id:
            self._record(step_name, False, int((time.time() - t0) * 1000),
                         error=f"No execution_id in response: {list(data.keys())}")
            return False

        if custom_workflow_id:
            self.custom_workflow_ids.append(custom_workflow_id)

        gen_elapsed = int((time.time() - t0) * 1000)
        log.info(f"  Generated in {gen_elapsed}ms — exec={execution_id}")

        steps = (definition or {}).get("steps", [])
        agent_types = [s.get("agent") for s in steps]
        log.info(f"  Pipeline: {' -> '.join(agent_types)}")

        # Poll
        log.info(f"  Polling execution {execution_id}...")
        poll_deadline = time.time() + POLL_TIMEOUT
        last_status = "unknown"
        final_data: Dict[str, Any] = {}

        while time.time() < poll_deadline:
            try:
                poll_resp = self.session.get(
                    f"{self.base_url}/workflows/executions/{execution_id}")
                if poll_resp.status_code == 200:
                    poll_data = poll_resp.json()
                    last_status = poll_data.get("status", "unknown")
                    log.info(f"    status={last_status} steps={poll_data.get('steps_completed', 0)}/{poll_data.get('steps_total', 0)}")
                    if last_status == "completed":
                        final_data = poll_data
                        break
                    if last_status in ("failed", "cancelled"):
                        self._record(step_name, False, int((time.time() - t0) * 1000),
                                     error=f"Execution {last_status}: {poll_data.get('error_message', '?')}")
                        return False
            except Exception as e:
                log.warning(f"    Poll error: {e}")
            time.sleep(POLL_INTERVAL)

        if last_status != "completed":
            self._record(step_name, False, int((time.time() - t0) * 1000),
                         error=f"Poll timeout. Last status: {last_status}")
            return False

        # Extract section info from checkpoint
        checkpoint = final_data.get("checkpoint_state", {})
        section_counts: Dict[str, int] = {}
        total_sections = 0
        for _k, _v in checkpoint.items():
            if isinstance(_v, dict):
                ss = _v.get("structured_sections")
                if isinstance(ss, list):
                    for sec in ss:
                        if isinstance(sec, dict):
                            stype = sec.get("type", "unknown")
                            section_counts[stype] = section_counts.get(stype, 0) + 1
                            total_sections += 1

        elapsed = int((time.time() - t0) * 1000)
        self._record(step_name, True, elapsed, proof={
            "execution_id": execution_id,
            "workflow_name": workflow_name,
            "custom_workflow_id": custom_workflow_id,
            "agent_pipeline": agent_types,
            "execution_time_ms": final_data.get("execution_time_ms"),
            "section_types": section_counts,
            "total_sections": total_sections,
        })
        return True

    # ------------------------------------------------------------------
    # Part A: Unified card flows (template prompts → generateAndRun)
    # ------------------------------------------------------------------

    def card_patient_summary(self) -> bool:
        """Simulates clicking the Patient Summary template card."""
        return self._generate_and_run(
            step_name="card_patient_summary",
            prompt=(
                "Create a comprehensive patient summary from the uploaded medical records. "
                "Include demographics, medical history, current medications, allergies, "
                "recent lab results, and care plan recommendations."
            ),
            document_ids=[self.doc_id] if self.doc_id else [],
        )

    def card_presentation_generator(self) -> bool:
        """Simulates clicking the new Presentation Generator template card."""
        return self._generate_and_run(
            step_name="card_presentation_generator",
            prompt=(
                "Create a professional slide deck presentation from my sources. "
                "Include a title slide, executive summary, key findings with data highlights, "
                "supporting evidence, and a conclusions slide. Use charts and visual elements."
            ),
            document_ids=[self.doc_id] if self.doc_id else [],
        )

    def card_study_materials(self) -> bool:
        """Simulates clicking the new Study Materials template card."""
        return self._generate_and_run(
            step_name="card_study_materials",
            prompt=(
                "Generate comprehensive study materials from the uploaded content. "
                "Include a summary of key topics, flashcards for important terms and concepts, "
                "a practice quiz with multiple-choice questions, and a study timeline."
            ),
            document_ids=[self.doc_id] if self.doc_id else [],
        )

    def card_prebuilt_simulate(self) -> bool:
        """Simulates a pre-built workflow card click via the unified flow."""
        return self._generate_and_run(
            step_name="card_prebuilt_simulate",
            prompt=(
                "Run Invoice Processor: Extract key financial data from invoices "
                "including amounts, dates, vendor details, and line items."
            ),
            document_ids=[self.doc_id] if self.doc_id else [],
        )

    def verify_custom_workflows_saved(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP: Verify Custom Workflows Saved")
        log.info('#' * 72)

        t0 = time.time()
        try:
            resp = self.session.get(f"{self.base_url}/workflows/custom",
                                    params={"page": 1, "page_size": 50})
        except requests.ConnectionError as e:
            self._record("verify_saved", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record("verify_saved", False, int((time.time() - t0) * 1000),
                         error=f"HTTP {resp.status_code}")
            return False

        data = resp.json()
        workflows = data if isinstance(data, list) else data.get("workflows", data.get("items", []))
        listed_ids = {str(w.get("id", "")) for w in workflows}
        found = [cid for cid in self.custom_workflow_ids if str(cid) in listed_ids]

        elapsed = int((time.time() - t0) * 1000)
        passed = len(found) > 0 or len(self.custom_workflow_ids) == 0
        self._record("verify_saved", passed, elapsed, proof={
            "expected": len(self.custom_workflow_ids),
            "found": len(found),
            "found_ids": found,
        })
        return passed

    # ------------------------------------------------------------------
    # Part B: Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("STEP: Cleanup")
        log.info('#' * 72)

        t0 = time.time()
        deleted_docs = 0
        deleted_wfs = 0

        if self.doc_id:
            try:
                resp = self.session.delete(f"{self.base_url}/documents/{self.doc_id}")
                if resp.status_code in (200, 204):
                    deleted_docs += 1
                    log.info(f"  Deleted document: {self.doc_id}")
            except Exception as e:
                log.info(f"  Error deleting document: {e}")

        for wf_id in self.custom_workflow_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/workflows/custom/{wf_id}")
                if resp.status_code in (200, 204):
                    deleted_wfs += 1
                    log.info(f"  Deleted custom workflow: {wf_id}")
            except Exception as e:
                log.info(f"  Error deleting workflow: {e}")

        elapsed = int((time.time() - t0) * 1000)
        self._record("cleanup", True, elapsed, proof={
            "deleted_documents": deleted_docs,
            "deleted_custom_workflows": deleted_wfs,
        })
        return True

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------

    def _save_json_report(self, ts: str, elapsed: float) -> str:
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        report = {
            "agent": "unified_tools",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 1),
            "summary": {"total": total, "passed": passed, "failed": total - passed},
            "results": self.results,
        }
        filename = f"unified_tools_report_{self.env}_{ts}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return filename

    def _save_html_report(self, ts: str, elapsed: float) -> str:
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        html: List[str] = []
        html.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Unified Cards + Quick Tools E2E Report -- {self.env} -- {ts}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1100px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 26px; font-weight: 700; margin-bottom: 6px; }}
  h2 {{ font-size: 20px; font-weight: 600; margin: 28px 0 12px; border-bottom: 2px solid #e2e8f0; padding-bottom: 6px; }}
  .meta {{ color: #64748b; font-size: 13px; margin-bottom: 20px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap: 14px; margin: 20px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 18px; box-shadow: 0 1px 3px rgba(0,0,0,.08); text-align: center; }}
  .card .num {{ font-size: 32px; font-weight: 700; }}
  .card .label {{ font-size: 12px; color: #64748b; margin-top: 4px; text-transform: uppercase; letter-spacing: 0.5px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 22px; }}

  .step-table {{ width: 100%; border-collapse: collapse; margin: 14px 0; }}
  .step-table th {{ background: #f1f5f9; text-align: left; padding: 10px 12px; font-size: 12px; font-weight: 600; border-bottom: 2px solid #e2e8f0; text-transform: uppercase; letter-spacing: 0.5px; }}
  .step-table td {{ padding: 10px 12px; border-bottom: 1px solid #f1f5f9; font-size: 13px; vertical-align: top; }}
  .step-table tr.pass td {{ background: #f0fdf4; }}
  .step-table tr.fail td {{ background: #fef2f2; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 11px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}
  .section-types {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }}
  .section-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }}
  .tool-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #f0fdf4; color: #166534; border: 1px solid #bbf7d0; }}
  .pipeline {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0; }}
  .pipeline-step {{ background: #dbeafe; color: #1e40af; padding: 3px 10px; border-radius: 14px; font-size: 11px; font-weight: 600; }}
  .pipeline-arrow {{ color: #94a3b8; font-size: 14px; }}

  details {{ margin: 14px 0; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 14px; padding: 8px 12px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; word-break: break-word; margin-top: 6px; }}
  .error-text {{ color: #dc2626; font-size: 12px; margin-top: 4px; }}
  .text-preview {{ background: #f1f5f9; padding: 8px; border-radius: 6px; font-size: 11px; color: #475569; margin-top: 4px; max-height: 100px; overflow: hidden; }}
</style>
</head>
<body>
<div class="container">
<h1>Unified Cards + Quick Tools E2E Report</h1>
<p class="meta">
  Environment: <strong>{_html_escape(self.env)}</strong> |
  Target: <strong>{_html_escape(self.base_url)}</strong> |
  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} |
  Duration: {elapsed:.1f}s
</p>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Total Steps</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.1f}s</div><div class="label">Duration</div></div>
</div>
""")

        # Steps table
        html.append('<h2>Test Steps</h2>')
        html.append('<table class="step-table"><thead><tr>')
        html.append('<th>#</th><th>Step</th><th>Status</th><th>Duration</th><th>Details</th>')
        html.append('</tr></thead><tbody>')

        for i, r in enumerate(self.results, 1):
            row_class = "pass" if r["passed"] else "fail"
            badge_text = "PASS" if r["passed"] else "FAIL"
            proof = r.get("proof", {})
            details_parts: List[str] = []

            # Pipeline
            pipeline = proof.get("agent_pipeline", [])
            if pipeline:
                pipe_html = '<div class="pipeline">'
                for j, agent in enumerate(pipeline):
                    if j > 0:
                        pipe_html += '<span class="pipeline-arrow">&rarr;</span>'
                    pipe_html += f'<span class="pipeline-step">{_html_escape(agent)}</span>'
                pipe_html += '</div>'
                details_parts.append(pipe_html)

            # Section types
            section_types = proof.get("section_types", {})
            if section_types:
                pills = '<div class="section-types">'
                for stype, count in sorted(section_types.items()):
                    pills += f'<span class="section-pill">{_html_escape(stype)}: {count}</span>'
                pills += '</div>'
                details_parts.append(pills)

            # Tool-specific info
            tool = proof.get("tool")
            if tool:
                details_parts.append(f'<span class="tool-pill">{_html_escape(tool)}</span>')
                wc = proof.get("word_count", 0)
                tl = proof.get("text_length", 0)
                dur = proof.get("duration_ms", 0)
                details_parts.append(f'<span style="font-size:11px;color:#64748b;">{wc} words, {tl} chars, {dur}ms</span>')
                preview = proof.get("text_preview", "")
                if preview:
                    details_parts.append(f'<div class="text-preview">{_html_escape(preview)}</div>')

            # Quota
            if "used" in proof and "limit" in proof and not tool:
                details_parts.append(
                    f'<span style="font-size:11px;">Used: {proof["used"]} / Limit: {proof["limit"]} / Remaining: {proof["remaining"]}</span>'
                )

            # Error
            error = r.get("error")
            if error:
                details_parts.append(f'<div class="error-text">{_html_escape(str(error)[:200])}</div>')

            details_html = "<br>".join(details_parts) if details_parts else "-"
            html.append(
                f'<tr class="{row_class}">'
                f'<td>{i}</td>'
                f'<td><strong>{_html_escape(r["step"])}</strong></td>'
                f'<td><span class="badge {row_class}">{badge_text}</span></td>'
                f'<td>{r["duration_ms"]}ms</td>'
                f'<td>{details_html}</td>'
                f'</tr>'
            )
        html.append('</tbody></table>')

        # Step details
        html.append('<h2>Step Details</h2>')
        for i, r in enumerate(self.results, 1):
            proof = r.get("proof", {})
            if proof:
                html.append(f'<details><summary>#{i} {_html_escape(r["step"])}</summary>')
                html.append(f'<pre>{_html_escape(pretty(proof)[:5000])}</pre>')
                html.append('</details>')

        html.append('<h2>Debug</h2>')
        html.append('<details><summary>Full Raw Results JSON</summary>')
        html.append(f'<pre>{_html_escape(pretty(self.results)[:10000])}</pre>')
        html.append('</details>')

        html.append('</div></body></html>')

        filename = f"unified_tools_report_{self.env}_{ts}.html"
        with open(filename, "w") as f:
            f.write("\n".join(html))
        return filename

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _print_summary(self) -> bool:
        elapsed = time.time() - self.start_time
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self._save_json_report(ts, elapsed)
        html_path = self._save_html_report(ts, elapsed)

        log.info(f"\n\n{'=' * 72}")
        log.info("UNIFIED CARDS + QUICK TOOLS E2E SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment:   {self.env}")
        log.info(f"  Base URL:      {self.base_url}")
        log.info(f"  Total steps:   {total}")
        log.info(f"  PASS:          {passed}")
        log.info(f"  FAIL:          {failed}")
        log.info(f"  Duration:      {elapsed:.1f}s")

        failures = [r for r in self.results if not r["passed"]]
        if failures:
            log.info(f"\n  Failures:")
            for r in failures:
                log.info(f"    - {r['step']}: {(r.get('error') or 'no error')[:120]}")

        log.info(f"\n  JSON report: {json_path}")
        log.info(f"  HTML report: {html_path}")
        log.info(f"{'=' * 72}")

        return failed == 0

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run(self) -> bool:
        # Part A: Unified card flow
        if not self.auth():
            return self._print_summary()

        if not self.upload_test_doc():
            self.cleanup()
            return self._print_summary()

        self.card_patient_summary()
        self.card_presentation_generator()
        self.card_study_materials()
        self.card_prebuilt_simulate()
        self.verify_custom_workflows_saved()

        # Part B: Cleanup
        self.cleanup()

        return self._print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
ENVS = {
    "local": "http://localhost:8001/api/v1",
    "docker": "http://localhost:8001/api/v1",
    "prod": "https://api.example.com/api/v1",
}


def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai -- Unified Cards + Quick Tools E2E Test Agent"
    )
    parser.add_argument("--env", choices=["local", "docker", "prod"], default="local",
                        help="Target environment (default: local)")
    parser.add_argument("--url", default=None, help="Override base URL")
    args = parser.parse_args()

    load_env_file(".env")
    load_env_file("backend/.env")

    base_url = args.url or ENVS[args.env]

    log.info(f"\n{'=' * 72}")
    log.info("Leepi.ai -- Unified Cards + Quick Tools E2E Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Target:      {base_url}")
    log.info(f"{'=' * 72}")

    agent = UnifiedToolsTestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
