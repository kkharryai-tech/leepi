#!/usr/bin/env python3
"""
Leepi.ai — Financial PDF Golden Test Agent

Validates that parallel pdfplumber extraction + section-header propagation
enables correct RAG responses for financial PDFs. Uploads the Robinhood 1099
PDF (from ~/Downloads/), waits for processing, queries "what were the SHORT
TERM TRANSACTIONS FOR COVERED TAX LOTS?", and asserts the golden answer
contains all expected securities and dollar amounts.

Produces an HTML + JSON report.

Usage:
    python3 backend/scripts/test_agent_financial_pdf.py --env prod
    python3 backend/scripts/test_agent_financial_pdf.py --env docker
    python3 backend/scripts/test_agent_financial_pdf.py --env prod --pdf /path/to/1099.pdf
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("FinancialPdfAgent")

SEP = "=" * 72
THIN = "-" * 72

# ---------------------------------------------------------------------------
# Environment configs
# ---------------------------------------------------------------------------
ENVS = {
    "prod": "https://api.example.com",
    "docker": "http://localhost:8001",
    "local": "http://localhost:8001",
}

DEFAULT_CREDS = {
    "email": "test@example.com",
    "password": "CHANGE_ME",
}

# ---------------------------------------------------------------------------
# Golden answer expectations
# ---------------------------------------------------------------------------
GOLDEN_QUERY = "what were the SHORT TERM TRANSACTIONS FOR COVERED TAX LOTS?"

# Unique security names (case-insensitive check)
REQUIRED_SECURITIES = [
    "YIELDMAX", "AMD", "AMZN", "AVGO", "DAL", "DNUT",
    "INTC", "MARA", "NVDA", "QBTS", "QS", "RBLX",
    "RIVN", "SOFI",
]

# Must appear in answer
REQUIRED_DOLLAR_AMOUNTS = [
    "12,653.72",    # Total proceeds
    "1,136.77",     # Net short-term loss (may appear as -1,136.77)
]

# Should appear (at least 3 of 6)
OPTIONAL_DETAIL_AMOUNTS = [
    "2,691.52",     # YIELDMAX security total proceeds
    "889.88",       # AVGO proceeds
    "1,559.95",     # SOFI 01/16/2026 proceeds
    "971.65",       # NVDA 02/21/2025 security total gain
    "807.36",       # QS 01/16/2026 security total gain
    "1,461.86",     # SOFI 01/16/2026 gain
]

# Vague patterns that should NOT appear (indicates bad retrieval)
VAGUE_PATTERNS = [
    "not detailed",
    "not provided",
    "specific transactions are not",
    "cannot provide",
    "i don't have",
    "no specific",
]

# Minimum thresholds
MIN_SECURITIES = 10      # of 14 unique
MIN_DETAIL_AMOUNTS = 3   # of 6
MIN_CONFIDENCE = 0.5


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class TestResult:
    step: str
    status: str  # PASS, FAIL, WARN, INFO
    summary: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GoldenResult:
    query: str = ""
    answer: str = ""
    confidence: float = 0.0
    strategy: str = ""
    citation_count: int = 0
    securities_found: List[str] = field(default_factory=list)
    securities_missing: List[str] = field(default_factory=list)
    required_amounts_found: List[str] = field(default_factory=list)
    required_amounts_missing: List[str] = field(default_factory=list)
    detail_amounts_found: List[str] = field(default_factory=list)
    vague_patterns_found: List[str] = field(default_factory=list)
    latency_ms: float = 0
    passed: bool = False
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class FinancialPdfAgent:
    def __init__(self, env: str, pdf_path: Optional[str] = None):
        self.base_url = ENVS[env]
        self.env = env
        self.email = DEFAULT_CREDS["email"]
        self.password = DEFAULT_CREDS["password"]
        self.pdf_path = pdf_path
        self.session = requests.Session()
        self.session.timeout = 180
        self.user_id = None
        self.org_id = None
        self.doc_id = None
        self.proofs: List[TestResult] = []
        self.golden: Optional[GoldenResult] = None

    def proof(self, step: str, status: str, summary: str, data: dict = None):
        entry = TestResult(step=step, status=status, summary=summary, data=data or {})
        self.proofs.append(entry)
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "?")
        print(f"\n{SEP}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data and isinstance(data, dict):
            for k, v in list(data.items())[:10]:
                print(f"   {k}: {v}")
        print(SEP)

    # ------------------------------------------------------------------ #
    # Step 1: Auth
    # ------------------------------------------------------------------ #
    def authenticate(self):
        print(f"\n{SEP}\n  Step 1: AUTH\n{SEP}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth", "FAIL", f"Login failed: HTTP {resp.status_code}", {"body": resp.text[:300]})
            sys.exit(1)
        data = resp.json()
        self.session.headers.update({"Authorization": f"Bearer {data['access_token']}"})
        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})
        self.proof("Auth", "PASS", f"Logged in as {self.email}",
                   {"user_id": self.user_id, "org_id": self.org_id})

    # ------------------------------------------------------------------ #
    # Step 2: Find or upload Robinhood 1099
    # ------------------------------------------------------------------ #
    def find_or_upload_pdf(self):
        print(f"\n{SEP}\n  Step 2: FIND OR UPLOAD PDF\n{SEP}")

        # Check if already uploaded
        resp = self.session.get(f"{self.base_url}/api/v1/documents/", params={"limit": 100})
        if resp.status_code == 200:
            docs = resp.json()
            items = docs if isinstance(docs, list) else docs.get("items", docs.get("documents", []))
            for doc in items:
                title = (doc.get("title") or doc.get("filename") or "").lower()
                if "1099" in title and "robinhood" in title:
                    self.doc_id = doc["id"]
                    status = doc.get("status", "")
                    self.proof("Find PDF", "PASS", f"Found existing Robinhood 1099: {self.doc_id}",
                               {"title": doc.get("title"), "status": status})
                    if status.lower() == "completed":
                        return
                    # Exists but not completed — wait
                    self._poll_until_completed()
                    return

        # Not found — upload from disk
        pdf_path = self._resolve_pdf_path()
        if not pdf_path:
            self.proof("Upload PDF", "FAIL", "No Robinhood 1099 PDF found")
            sys.exit(1)

        with open(pdf_path, "rb") as f:
            file_bytes = f.read()
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        unique_suffix = f"\n<!-- test-run-{uuid.uuid4()} -->".encode()
        file_bytes = file_bytes + unique_suffix
        from io import BytesIO
        files = {"file": (os.path.basename(pdf_path), BytesIO(file_bytes), "application/pdf")}
        t0 = time.time()
        resp = self.session.post(f"{self.base_url}/api/v1/documents/", files=files)
        upload_ms = (time.time() - t0) * 1000

        if resp.status_code not in (200, 201):
            self.proof("Upload PDF", "FAIL", f"Upload failed: HTTP {resp.status_code}",
                       {"body": resp.text[:500]})
            sys.exit(1)

        data = resp.json()
        self.doc_id = data["id"]
        self.proof("Upload PDF", "PASS", f"Uploaded: {self.doc_id}",
                   {"upload_ms": f"{upload_ms:.0f}", "filename": os.path.basename(pdf_path)})
        self._poll_until_completed()

    def _resolve_pdf_path(self) -> Optional[str]:
        """Find the Robinhood 1099 PDF."""
        if self.pdf_path and os.path.exists(self.pdf_path):
            return self.pdf_path

        # Search common locations
        search_dirs = [
            os.path.expanduser("~/Downloads"),
            os.path.expanduser("~/Documents"),
            os.path.expanduser("~/Desktop"),
            ".",
        ]
        patterns = ["*1099*robinhood*", "*robinhood*1099*", "*Robinhood*1099*"]
        for d in search_dirs:
            p = Path(d)
            if not p.exists():
                continue
            for pattern in patterns:
                matches = list(p.glob(pattern))
                for m in matches:
                    if m.suffix.lower() == ".pdf":
                        log.info(f"Found PDF: {m}")
                        return str(m)
        return None

    def _poll_until_completed(self, max_wait_s: int = 180):
        """Poll document status until COMPLETED or timeout."""
        print(f"   Polling document {self.doc_id} until COMPLETED (max {max_wait_s}s)...")
        t0 = time.time()
        polls = 0
        while time.time() - t0 < max_wait_s:
            polls += 1
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
            if resp.status_code != 200:
                time.sleep(3)
                continue
            doc = resp.json()
            status = doc.get("status", "").lower()
            if status == "completed":
                elapsed = time.time() - t0
                metadata = doc.get("metadata") or doc.get("processing_metadata") or {}
                self.proof("Poll", "PASS", f"Document COMPLETED after {elapsed:.1f}s ({polls} polls)",
                           {"table_count": metadata.get("table_count", "?"),
                            "processor": metadata.get("processor", "?"),
                            "pdfplumber_parallel": metadata.get("pdfplumber_parallel", "?")})
                return
            if status == "failed":
                self.proof("Poll", "FAIL", f"Document FAILED after {polls} polls",
                           {"error": doc.get("error", "?")})
                sys.exit(1)
            time.sleep(3)

        self.proof("Poll", "FAIL", f"Timeout after {max_wait_s}s ({polls} polls)")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # Step 3: Verify extraction metadata
    # ------------------------------------------------------------------ #
    def verify_extraction(self):
        print(f"\n{SEP}\n  Step 3: VERIFY EXTRACTION METADATA\n{SEP}")
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{self.doc_id}")
        doc = resp.json()
        metadata = doc.get("metadata") or doc.get("processing_metadata") or {}

        processor = metadata.get("processor", "unknown")
        table_count = metadata.get("table_count", 0)
        pdfplumber_parallel = metadata.get("pdfplumber_parallel", False)

        self.proof("Extraction", "PASS" if processor == "docling" else "WARN",
                   f"Processor: {processor}, Tables: {table_count}, Parallel: {pdfplumber_parallel}",
                   {"processor": processor, "table_count": table_count,
                    "pdfplumber_parallel": pdfplumber_parallel,
                    "page_count": metadata.get("page_count", "?")})

    # ------------------------------------------------------------------ #
    # Step 4: Verify chunks have section headers
    # ------------------------------------------------------------------ #
    def verify_chunks(self):
        print(f"\n{SEP}\n  Step 4: VERIFY CHUNK SECTION HEADERS\n{SEP}")
        # Fetch chunks
        all_chunks = []
        page = 1
        while True:
            resp = self.session.get(
                f"{self.base_url}/api/v1/documents/{self.doc_id}/chunks",
                params={"page": page, "limit": 100},
            )
            if resp.status_code != 200:
                break
            data = resp.json()
            if isinstance(data, dict):
                items = data.get("items", data.get("chunks", []))
                has_next = data.get("has_next", False)
                total_from_api = data.get("total", 0)
            elif isinstance(data, list):
                items = data
                has_next = False
                total_from_api = 0
            else:
                break
            if not items:
                break
            all_chunks.extend(items)
            if not has_next:
                break
            page += 1

        total = len(all_chunks)
        section_header_count = 0
        section_prefix_count = 0
        table_chunk_count = 0
        short_term_section = 0

        for c in all_chunks:
            content = c.get("content", "")
            meta = c.get("metadata_json") or c.get("metadata") or {}
            if isinstance(meta, str):
                try:
                    meta = json.loads(meta)
                except Exception:
                    meta = {}

            if meta.get("section_header"):
                section_header_count += 1
            if "[Section:" in content:
                section_prefix_count += 1
            if meta.get("chunk_type") == "table":
                table_chunk_count += 1
            if "SHORT TERM TRANSACTIONS" in content.upper():
                short_term_section += 1

        has_sections = section_header_count > 0 or section_prefix_count > 0
        self.proof("Chunks", "PASS" if has_sections else "WARN",
                   f"Total: {total}, Section headers: {section_header_count}, "
                   f"[Section:] prefixed: {section_prefix_count}, Tables: {table_chunk_count}, "
                   f"Short-term ref: {short_term_section}",
                   {"total_chunks": total, "section_header_metadata": section_header_count,
                    "section_prefix_in_content": section_prefix_count,
                    "table_chunks": table_chunk_count,
                    "short_term_transaction_chunks": short_term_section})

    # ------------------------------------------------------------------ #
    # Step 5: Create chat session + golden query
    # ------------------------------------------------------------------ #
    def run_golden_query(self):
        print(f"\n{SEP}\n  Step 5: GOLDEN QUERY\n{SEP}")
        result = GoldenResult(query=GOLDEN_QUERY)

        # Create chat session with document scope
        sess_resp = self.session.post(f"{self.base_url}/api/v1/chat/sessions", json={
            "title": "Financial PDF Golden Test",
            "document_ids": [self.doc_id],
        })
        if sess_resp.status_code not in (200, 201):
            result.error = f"Session create failed: HTTP {sess_resp.status_code}"
            self.golden = result
            self.proof("Golden Query", "FAIL", result.error)
            return

        session_data = sess_resp.json()
        session_id = session_data["id"]

        # Send the golden query
        t0 = time.time()
        msg_resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json={"content": GOLDEN_QUERY, "document_ids": [self.doc_id]},
            timeout=120,
        )
        result.latency_ms = (time.time() - t0) * 1000

        if msg_resp.status_code not in (200, 201):
            result.error = f"Message failed: HTTP {msg_resp.status_code} — {msg_resp.text[:300]}"
            self.golden = result
            self.proof("Golden Query", "FAIL", result.error)
            return

        msg_data = msg_resp.json()
        # Navigate response structure — may be nested
        if isinstance(msg_data, dict):
            result.answer = (
                msg_data.get("answer")
                or msg_data.get("content")
                or msg_data.get("assistant_message", {}).get("content", "")
                or msg_data.get("response", {}).get("answer", "")
                or str(msg_data)
            )
            result.confidence = float(
                msg_data.get("confidence_score")
                or msg_data.get("confidence")
                or msg_data.get("response", {}).get("confidence_score", 0)
                or 0
            )
            result.strategy = (
                msg_data.get("strategy")
                or msg_data.get("response", {}).get("strategy", "")
                or ""
            )
            sources = msg_data.get("sources") or msg_data.get("citations") or []
            result.citation_count = len(sources) if isinstance(sources, list) else 0

        self._evaluate_golden_answer(result)
        self.golden = result

    def _evaluate_golden_answer(self, result: GoldenResult):
        """Evaluate golden answer against success criteria."""
        answer = result.answer
        answer_upper = answer.upper()

        # Check securities
        for sec in REQUIRED_SECURITIES:
            if sec in answer_upper:
                result.securities_found.append(sec)
            else:
                result.securities_missing.append(sec)

        # Check required dollar amounts
        for amt in REQUIRED_DOLLAR_AMOUNTS:
            if amt in answer:
                result.required_amounts_found.append(amt)
            else:
                result.required_amounts_missing.append(amt)

        # Check optional detail amounts
        for amt in OPTIONAL_DETAIL_AMOUNTS:
            if amt in answer:
                result.detail_amounts_found.append(amt)

        # Check vague patterns
        answer_lower = answer.lower()
        for pattern in VAGUE_PATTERNS:
            if pattern.lower() in answer_lower:
                result.vague_patterns_found.append(pattern)

        # Determine pass/fail
        sec_ok = len(result.securities_found) >= MIN_SECURITIES
        req_ok = len(result.required_amounts_found) == len(REQUIRED_DOLLAR_AMOUNTS)
        detail_ok = len(result.detail_amounts_found) >= MIN_DETAIL_AMOUNTS
        conf_ok = result.confidence >= MIN_CONFIDENCE
        vague_ok = len(result.vague_patterns_found) == 0

        result.passed = sec_ok and req_ok and detail_ok and vague_ok

        # Report each criterion
        self.proof("Securities", "PASS" if sec_ok else "FAIL",
                   f"Found {len(result.securities_found)}/{len(REQUIRED_SECURITIES)} "
                   f"(need >={MIN_SECURITIES})",
                   {"found": result.securities_found, "missing": result.securities_missing})

        self.proof("Required Amounts", "PASS" if req_ok else "FAIL",
                   f"Found {len(result.required_amounts_found)}/{len(REQUIRED_DOLLAR_AMOUNTS)}",
                   {"found": result.required_amounts_found, "missing": result.required_amounts_missing})

        self.proof("Detail Amounts", "PASS" if detail_ok else "FAIL",
                   f"Found {len(result.detail_amounts_found)}/{len(OPTIONAL_DETAIL_AMOUNTS)} "
                   f"(need >={MIN_DETAIL_AMOUNTS})",
                   {"found": result.detail_amounts_found})

        self.proof("Confidence", "PASS" if conf_ok else "WARN",
                   f"Score: {result.confidence:.2f} (need >={MIN_CONFIDENCE})")

        self.proof("No Vague Patterns", "PASS" if vague_ok else "FAIL",
                   f"Found {len(result.vague_patterns_found)} vague patterns",
                   {"patterns": result.vague_patterns_found} if result.vague_patterns_found else {})

        overall = "PASS" if result.passed else "FAIL"
        self.proof("GOLDEN TEST", overall,
                   f"{'ALL CRITERIA MET' if result.passed else 'SOME CRITERIA FAILED'}",
                   {"latency_ms": f"{result.latency_ms:.0f}",
                    "confidence": f"{result.confidence:.2f}",
                    "strategy": result.strategy,
                    "citations": result.citation_count,
                    "answer_length": len(result.answer)})

    # ------------------------------------------------------------------ #
    # Report generation
    # ------------------------------------------------------------------ #
    def generate_report(self):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = f"financial_pdf_report_{self.env}_{ts}.json"
        html_path = f"financial_pdf_report_{self.env}_{ts}.html"

        # JSON report
        report_data = {
            "timestamp": datetime.now().isoformat(),
            "env": self.env,
            "doc_id": self.doc_id,
            "proofs": [{"step": p.step, "status": p.status, "summary": p.summary, "data": p.data}
                       for p in self.proofs],
            "golden": {
                "query": self.golden.query if self.golden else "",
                "answer": self.golden.answer if self.golden else "",
                "confidence": self.golden.confidence if self.golden else 0,
                "strategy": self.golden.strategy if self.golden else "",
                "citation_count": self.golden.citation_count if self.golden else 0,
                "securities_found": self.golden.securities_found if self.golden else [],
                "securities_missing": self.golden.securities_missing if self.golden else [],
                "required_amounts_found": self.golden.required_amounts_found if self.golden else [],
                "required_amounts_missing": self.golden.required_amounts_missing if self.golden else [],
                "detail_amounts_found": self.golden.detail_amounts_found if self.golden else [],
                "vague_patterns_found": self.golden.vague_patterns_found if self.golden else [],
                "latency_ms": self.golden.latency_ms if self.golden else 0,
                "passed": self.golden.passed if self.golden else False,
            } if self.golden else {},
        }

        with open(json_path, "w") as f:
            json.dump(report_data, f, indent=2)
        log.info(f"JSON report: {json_path}")

        # HTML report
        html = self._build_html(report_data)
        with open(html_path, "w") as f:
            f.write(html)
        log.info(f"HTML report: {html_path}")
        self.proof("Report", "INFO", f"Reports saved: {html_path}, {json_path}")

    def _build_html(self, data: dict) -> str:
        g = data.get("golden", {})
        pass_count = sum(1 for p in self.proofs if p.status == "PASS")
        fail_count = sum(1 for p in self.proofs if p.status == "FAIL")
        overall = "PASS" if fail_count == 0 else "FAIL"
        color = "#22c55e" if overall == "PASS" else "#ef4444"

        rows = ""
        for p in self.proofs:
            sc = {"PASS": "#22c55e", "FAIL": "#ef4444", "WARN": "#f59e0b", "INFO": "#3b82f6"}.get(p.status, "#888")
            data_str = ""
            if p.data:
                data_str = "<br>".join(f"<b>{k}:</b> {v}" for k, v in list(p.data.items())[:8])
            rows += f"""<tr>
                <td style="color:{sc};font-weight:700">{p.status}</td>
                <td>{p.step}</td>
                <td>{p.summary}</td>
                <td style="font-size:12px">{data_str}</td>
            </tr>"""

        answer_html = (g.get("answer", "") or "").replace("\n", "<br>").replace("<", "&lt;").replace(">", "&gt;").replace("&lt;br&gt;", "<br>")

        return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Financial PDF Golden Test — {data['env']}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; max-width: 1200px; margin: 20px auto; padding: 0 20px; background: #0f172a; color: #e2e8f0; }}
h1 {{ color: #f97316; }} h2 {{ color: #94a3b8; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
th, td {{ padding: 8px 12px; border: 1px solid #334155; text-align: left; vertical-align: top; }}
th {{ background: #1e293b; color: #94a3b8; }}
tr:nth-child(even) {{ background: #1e293b; }}
.badge {{ display: inline-block; padding: 4px 12px; border-radius: 4px; font-weight: 700; font-size: 18px; }}
.answer-box {{ background: #1e293b; padding: 16px; border-radius: 8px; margin: 12px 0; font-size: 14px; line-height: 1.6; max-height: 600px; overflow-y: auto; }}
</style></head><body>
<h1>Financial PDF Golden Test Report</h1>
<p>Environment: <b>{data['env']}</b> | Doc: <code>{data.get('doc_id', '?')}</code> | {data['timestamp']}</p>
<p><span class="badge" style="background:{color};color:#fff">{overall}</span>
   {pass_count} passed, {fail_count} failed</p>

<h2>Test Steps</h2>
<table><thead><tr><th>Status</th><th>Step</th><th>Summary</th><th>Details</th></tr></thead>
<tbody>{rows}</tbody></table>

<h2>Golden Query</h2>
<p><b>Query:</b> {g.get('query', '?')}</p>
<p><b>Confidence:</b> {g.get('confidence', 0):.2f} | <b>Strategy:</b> {g.get('strategy', '?')} |
   <b>Citations:</b> {g.get('citation_count', 0)} | <b>Latency:</b> {g.get('latency_ms', 0):.0f}ms</p>
<p><b>Securities found:</b> {len(g.get('securities_found', []))}/{len(REQUIRED_SECURITIES)} —
   {', '.join(g.get('securities_found', []))}</p>
<p><b>Missing:</b> {', '.join(g.get('securities_missing', [])) or 'none'}</p>
<p><b>Required amounts:</b> {', '.join(g.get('required_amounts_found', [])) or 'none'}</p>
<p><b>Detail amounts:</b> {len(g.get('detail_amounts_found', []))}/{len(OPTIONAL_DETAIL_AMOUNTS)} —
   {', '.join(g.get('detail_amounts_found', [])) or 'none'}</p>

<h2>Full Answer</h2>
<div class="answer-box">{answer_html}</div>

</body></html>"""

    # ------------------------------------------------------------------ #
    # Run all steps
    # ------------------------------------------------------------------ #
    def run(self):
        print(f"\n{'#' * 72}")
        print(f"  Leepi.ai — Financial PDF Golden Test Agent")
        print(f"  Env: {self.env} ({self.base_url})")
        print(f"{'#' * 72}\n")

        self.authenticate()
        self.find_or_upload_pdf()
        self.verify_extraction()
        self.verify_chunks()
        self.run_golden_query()
        self.generate_report()

        # Final summary
        fail_count = sum(1 for p in self.proofs if p.status == "FAIL")
        if fail_count > 0:
            print(f"\n\u274c  FAILED — {fail_count} step(s) failed")
            return 1
        else:
            print(f"\n\u2705  ALL TESTS PASSED")
            return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Financial PDF Golden Test Agent")
    parser.add_argument("--env", choices=list(ENVS.keys()), default="prod",
                        help="Target environment")
    parser.add_argument("--pdf", type=str, default=None,
                        help="Path to Robinhood 1099 PDF (auto-searches ~/Downloads if omitted)")
    args = parser.parse_args()

    agent = FinancialPdfAgent(env=args.env, pdf_path=args.pdf)
    exit_code = agent.run()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
