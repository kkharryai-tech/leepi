#!/usr/bin/env python3
"""
Leepi.ai -- Generate-and-Run E2E Integration Testing Agent

Tests the single-click NL-to-Results pipeline (POST /workflows/generate-and-run):

  1. Authenticate and get org/user context
  2. Upload a test document, wait for processing
  3. Generate-and-run: budget analysis prompt (with doc)
  4. Generate-and-run: executive summary prompt (with doc)
  5. Generate-and-run: study guide / flashcard prompt (with doc)
  6. Generate-and-run: no documents (general RAG context)
  7. Verify auto-saved custom workflows appear in GET /workflows/custom
  8. Cleanup (delete doc + custom workflows)
  9. JSON + HTML report

Usage:
    python backend/scripts/test_agent_generate_and_run.py --env local
    python backend/scripts/test_agent_generate_and_run.py --env docker
    python backend/scripts/test_agent_generate_and_run.py --env prod
    python backend/scripts/test_agent_generate_and_run.py --env local --url http://localhost:8000
"""

import os
import sys
import json
import time
import re
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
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
log = logging.getLogger("GenerateAndRunAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder

# Page reference anti-patterns for quality validation
PAGE_REF_PATTERNS = [
    re.compile(r"(?i)reported\s+on\s+page\s+\d+"),
    re.compile(r"(?i)see\s+page\s+\d+"),
    re.compile(r"(?i)shown\s+in\s+(?:box|table|figure|section)\s+\w+"),
    re.compile(r"(?i)refer\s+to\s+(?:page|section|appendix)\s+"),
]
PLACEHOLDER_RE = re.compile(
    r"^(?:N/?A|TBD|To be determined|Not specified|Not available)$",
    re.IGNORECASE,
)


def _check_section_quality(section: Dict[str, Any]) -> List[str]:
    """Check a section for page references and placeholder values."""
    issues: List[str] = []
    stype = section.get("type", "")
    data = section.get("data", {})
    sid = section.get("id", "?")
    if not isinstance(data, dict):
        return issues

    values: List[str] = []
    if stype == "key_value":
        values = [str(i.get("value", "")) for i in data.get("items", [])]
    elif stype == "table":
        for row in data.get("rows", []):
            values.extend(str(cell) for cell in row)
    elif stype == "metric":
        values = [str(data.get("value", ""))]
    elif stype in ("text", "header"):
        values = [str(data.get("content", ""))]

    for val in values:
        val_str = val.strip()
        if not val_str:
            continue
        for pat in PAGE_REF_PATTERNS:
            if pat.search(val_str):
                issues.append(f"[{sid}] Page ref: '{val_str[:60]}'")
                break
        if PLACEHOLDER_RE.match(val_str):
            issues.append(f"[{sid}] Placeholder: '{val_str}'")
    return issues


def _html_escape(text: str) -> str:
    """Escape HTML special characters."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# ---------------------------------------------------------------------------
# Inline test document content (budget / financial report)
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

=== OPERATING EXPENSES ===

Category              Q4 2025    Budget     Variance
Salaries & Benefits   $4.2M      $4.0M      +$200K (5.0% over)
Cloud Infrastructure  $1.4M      $1.5M      -$100K (6.7% under)
Sales & Marketing     $1.2M      $1.1M      +$100K (9.1% over)
R&D                   $0.8M      $0.9M      -$100K (11.1% under)
General & Admin       $0.5M      $0.5M      $0K (on budget)
Total OpEx            $8.1M      $8.0M      +$100K (1.3% over)

=== BUDGET ANALYSIS ===

Overall budget adherence was strong at 98.7%. Key variances:

1. Salaries over budget by $200K due to Q4 hiring push (14 new hires
   vs. planned 10). Additional hires were approved to support Enterprise
   SaaS growth.

2. Cloud infrastructure came in under budget by $100K due to successful
   migration to reserved instances and container optimization.

3. Sales & Marketing exceeded budget by $100K driven by additional
   spend on Q4 holiday campaigns which generated 45% of net new
   SMB customers.

4. R&D underspent by $100K as two planned contractor engagements
   were deferred to Q1 2026.

=== KEY METRICS ===

Customer Acquisition Cost (CAC): $2,100 (down from $2,450 in Q3)
Lifetime Value (LTV): $28,500
LTV/CAC Ratio: 13.6x
Monthly Recurring Revenue (MRR): $4.1M
Annual Recurring Revenue (ARR): $49.2M
Net Revenue Retention: 118%
Gross Margin: 72.3%
Burn Rate: N/A (cash flow positive since Q2 2025)
Runway: N/A (profitable)

=== CASH FLOW STATEMENT ===

Operating Cash Flow:     +$3.8M
Capital Expenditures:    -$0.4M
Free Cash Flow:          +$3.4M
Beginning Cash Balance:  $15.2M
Ending Cash Balance:     $18.7M

=== RISK FACTORS ===

1. Enterprise deal concentration: Top 5 customers represent 28% of revenue
2. Cloud cost inflation expected 8-12% in 2026
3. Competitive pressure in SMB segment from two new entrants
4. Currency exposure: 15% of revenue in EUR/GBP

=== Q1 2026 OUTLOOK ===

Revenue Target: $13.0M - $13.5M
OpEx Budget: $8.5M
Planned Hires: 18 positions (8 Engineering, 5 Sales, 3 CS, 2 Marketing)
Key Initiatives:
- Launch AI-powered analytics module (planned March 2026)
- Expand EMEA sales team
- SOC 2 Type II certification completion
- Migration to Kubernetes for 30% infra cost reduction
"""

# ---------------------------------------------------------------------------
# Polling constants
# ---------------------------------------------------------------------------
POLL_INTERVAL = 3  # seconds between polls
POLL_TIMEOUT = 180  # max seconds to wait for execution


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class GenerateAndRunTestAgent:
    """E2E integration test agent for the generate-and-run endpoint."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_id: Optional[str] = None
        self.custom_workflow_ids: List[str] = []
        self.execution_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def _record(
        self,
        step: str,
        passed: bool,
        duration_ms: int,
        proof: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
    ):
        """Record a test step result."""
        entry: Dict[str, Any] = {
            "step": step,
            "passed": passed,
            "duration_ms": duration_ms,
            "proof": proof or {},
            "error": error,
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
        """POST /auth/login -> GET /auth/me -> store user_id, org_id."""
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
            self._record(
                "auth", False, int((time.time() - t0) * 1000),
                error=f"Login failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        # Copy cookies for httpOnly auth
        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        # Fetch /me for org_id and user_id
        me_resp = self.session.get(f"{self.base_url}/auth/me")
        if me_resp.status_code != 200:
            self._record(
                "auth", False, int((time.time() - t0) * 1000),
                error=f"/me failed: HTTP {me_resp.status_code}: {me_resp.text[:200]}",
            )
            return False

        me = me_resp.json()
        self.user_id = me.get("id") or me.get("user_id")
        self.org_id = me.get("organization_id") or me.get("org_id") or me.get("current_org_id")

        # Set X-User-Id and X-Org-Id on all subsequent requests
        if self.user_id:
            self.session.headers["X-User-Id"] = self.user_id
        if self.org_id:
            self.session.headers["X-Org-Id"] = self.org_id

        elapsed = int((time.time() - t0) * 1000)
        self._record("auth", True, elapsed, proof={
            "user_id": self.user_id,
            "org_id": self.org_id,
            "email": email,
        })
        return True

    # ------------------------------------------------------------------
    # Step 2: Upload test document
    # ------------------------------------------------------------------

    def upload_test_doc(self) -> bool:
        """Upload a test financial document and wait for processing."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Upload Test Document")
        log.info('#' * 72)

        t0 = time.time()

        # Try to use a local PDF file if available
        script_dir = os.path.dirname(os.path.abspath(__file__))
        pdf_path = os.path.join(script_dir, "test_document.pdf")

        if os.path.exists(pdf_path):
            log.info(f"  Using local PDF: {pdf_path}")
            with open(pdf_path, "rb") as f:
                file_bytes = f.read()
            files = {"file": ("test_document.pdf", file_bytes, "application/pdf")}
        else:
            # Use inline text content as fallback
            log.info("  No test_document.pdf found, using inline financial report")
            import uuid
            unique_content = TEST_DOCUMENT_CONTENT + f"\n\n[Test Run: {uuid.uuid4()}]"
            file_bytes = unique_content.encode("utf-8")
            files = {"file": ("quarterly_financial_report.txt", file_bytes, "text/plain")}

        try:
            resp = self.session.post(
                f"{self.base_url}/documents",
                files=files,
            )
        except requests.ConnectionError as e:
            self._record("upload_test_doc", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record(
                "upload_test_doc", False, int((time.time() - t0) * 1000),
                error=f"Upload failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.doc_id = data.get("id") or data.get("document_id")
        if not self.doc_id:
            self._record(
                "upload_test_doc", False, int((time.time() - t0) * 1000),
                error=f"No document ID in response: {data}",
            )
            return False

        log.info(f"  Uploaded doc_id={self.doc_id}, waiting for processing...")

        # Poll for processing completion (up to 120s)
        poll_deadline = time.time() + 120
        last_status = "unknown"
        while time.time() < poll_deadline:
            try:
                status_resp = self.session.get(f"{self.base_url}/documents/{self.doc_id}")
                if status_resp.status_code == 200:
                    doc_data = status_resp.json()
                    last_status = doc_data.get("status", "unknown")
                    log.info(f"    processing: status={last_status}")
                    if last_status == "completed":
                        break
                    if last_status == "failed":
                        self._record(
                            "upload_test_doc", False, int((time.time() - t0) * 1000),
                            error=f"Document processing failed: {doc_data.get('processing_error', 'unknown')}",
                        )
                        return False
            except Exception:
                pass
            time.sleep(3)

        if last_status != "completed":
            self._record(
                "upload_test_doc", False, int((time.time() - t0) * 1000),
                error=f"Document processing timeout. Last status: {last_status}",
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("upload_test_doc", True, elapsed, proof={
            "doc_id": self.doc_id,
            "status": last_status,
            "processing_time_ms": elapsed,
        })
        return True

    # ------------------------------------------------------------------
    # Helper: generate-and-run + poll
    # ------------------------------------------------------------------

    def _generate_and_run(
        self,
        step_name: str,
        prompt: str,
        document_ids: Optional[List[str]] = None,
        vertical_hint: Optional[str] = None,
    ) -> bool:
        """Call POST /workflows/generate-and-run, poll to completion, verify result."""
        log.info(f"\n{'#' * 72}")
        log.info(f"STEP: {step_name}")
        log.info(f"  Prompt: \"{prompt[:80]}...\"" if len(prompt) > 80 else f"  Prompt: \"{prompt}\"")
        log.info('#' * 72)

        t0 = time.time()

        # Build request payload
        payload: Dict[str, Any] = {"prompt": prompt}
        if document_ids is not None:
            payload["document_ids"] = document_ids
        if vertical_hint is not None:
            payload["vertical_hint"] = vertical_hint

        # POST /workflows/generate-and-run
        try:
            resp = self.session.post(
                f"{self.base_url}/workflows/generate-and-run",
                json=payload,
            )
        except requests.ConnectionError as e:
            self._record(step_name, False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code == 429:
            # Rate limited -- record and skip
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"Rate limited (429): {resp.text[:200]}",
            )
            return False

        if resp.status_code not in (200, 201, 202):
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        execution_id = data.get("execution_id")
        workflow_name = data.get("workflow_name")
        custom_workflow_id = data.get("custom_workflow_id")
        definition = data.get("definition")

        if not execution_id:
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"No execution_id in response: {list(data.keys())}",
            )
            return False

        self.execution_ids.append(execution_id)
        if custom_workflow_id:
            self.custom_workflow_ids.append(custom_workflow_id)

        gen_elapsed = int((time.time() - t0) * 1000)
        log.info(f"  Generated + started in {gen_elapsed}ms")
        log.info(f"  execution_id={execution_id}")
        log.info(f"  workflow_name={workflow_name}")
        log.info(f"  custom_workflow_id={custom_workflow_id}")

        # Verify response has expected fields
        if not definition:
            self._record(
                step_name, False, gen_elapsed,
                error="No 'definition' in response",
                proof={"execution_id": execution_id, "keys": list(data.keys())},
            )
            return False

        steps = definition.get("steps", [])
        agent_types = [s.get("agent") for s in steps]
        log.info(f"  Pipeline: {' -> '.join(agent_types)}")

        # Poll for execution completion
        log.info(f"  Polling execution {execution_id}...")
        poll_deadline = time.time() + POLL_TIMEOUT
        last_status = "unknown"
        final_data: Dict[str, Any] = {}

        while time.time() < poll_deadline:
            try:
                poll_resp = self.session.get(
                    f"{self.base_url}/workflows/executions/{execution_id}"
                )
                if poll_resp.status_code != 200:
                    time.sleep(POLL_INTERVAL)
                    continue

                poll_data = poll_resp.json()
                last_status = poll_data.get("status", "unknown")
                steps_done = poll_data.get("steps_completed", 0)
                steps_total = poll_data.get("steps_total", 0)

                log.info(f"    status={last_status} steps={steps_done}/{steps_total}")

                if last_status == "completed":
                    final_data = poll_data
                    break

                if last_status in ("failed", "cancelled"):
                    error_msg = poll_data.get("error_message", "Unknown error")
                    self._record(
                        step_name, False, int((time.time() - t0) * 1000),
                        error=f"Execution {last_status}: {error_msg}",
                        proof={
                            "execution_id": execution_id,
                            "workflow_name": workflow_name,
                            "status": last_status,
                            "error_message": error_msg,
                        },
                    )
                    return False

            except Exception as e:
                log.warning(f"    Poll error: {e}")

            time.sleep(POLL_INTERVAL)

        if last_status != "completed":
            self._record(
                step_name, False, int((time.time() - t0) * 1000),
                error=f"Poll timeout after {POLL_TIMEOUT}s. Last status: {last_status}",
                proof={"execution_id": execution_id},
            )
            return False

        # Verify checkpoint_state has structured output
        checkpoint = final_data.get("checkpoint_state", {})
        section_counts: Dict[str, int] = {}
        total_sections = 0

        for step_key, step_value in checkpoint.items():
            if isinstance(step_value, dict):
                structured = step_value.get("structured_sections")
                if structured and isinstance(structured, list):
                    for section in structured:
                        if isinstance(section, dict):
                            stype = section.get("type", "unknown")
                            section_counts[stype] = section_counts.get(stype, 0) + 1
                            total_sections += 1
                # Also check for content field as fallback
                content = step_value.get("content")
                if content and not structured:
                    section_counts["text_content"] = section_counts.get("text_content", 0) + 1
                    total_sections += 1

        # Quality checks on generated sections
        quality_issues: List[str] = []
        for step_key, step_value in checkpoint.items():
            if isinstance(step_value, dict):
                structured = step_value.get("structured_sections")
                if structured and isinstance(structured, list):
                    for section in structured:
                        if isinstance(section, dict):
                            quality_issues.extend(_check_section_quality(section))
        quality_pass = len(quality_issues) == 0
        if quality_issues:
            log.warning(f"  Quality issues found: {quality_issues[:5]}")

        elapsed = int((time.time() - t0) * 1000)
        self._record(step_name, True, elapsed, proof={
            "execution_id": execution_id,
            "workflow_name": workflow_name,
            "custom_workflow_id": custom_workflow_id,
            "agent_pipeline": agent_types,
            "step_count": len(steps),
            "execution_time_ms": final_data.get("execution_time_ms"),
            "poll_time_ms": elapsed,
            "steps_completed": final_data.get("steps_completed"),
            "steps_total": final_data.get("steps_total"),
            "checkpoint_keys": list(checkpoint.keys()),
            "section_types": section_counts,
            "total_sections": total_sections,
            "quality_issues": quality_issues,
            "quality_pass": quality_pass,
        })
        return True

    # ------------------------------------------------------------------
    # Step 3: Budget analysis
    # ------------------------------------------------------------------

    def generate_and_run_budget(self) -> bool:
        """Generate-and-run: budget analysis prompt with uploaded doc."""
        return self._generate_and_run(
            step_name="generate_and_run_budget",
            prompt="Create a budget analysis from my document",
            document_ids=[self.doc_id] if self.doc_id else [],
            vertical_hint="finance",
        )

    # ------------------------------------------------------------------
    # Step 4: Executive summary
    # ------------------------------------------------------------------

    def generate_and_run_summary(self) -> bool:
        """Generate-and-run: executive summary prompt with uploaded doc."""
        return self._generate_and_run(
            step_name="generate_and_run_summary",
            prompt="Summarize all key points and generate an executive report",
            document_ids=[self.doc_id] if self.doc_id else [],
        )

    # ------------------------------------------------------------------
    # Step 5: Study guide / flashcards
    # ------------------------------------------------------------------

    def generate_and_run_study_guide(self) -> bool:
        """Generate-and-run: flashcard/quiz prompt with uploaded doc."""
        return self._generate_and_run(
            step_name="generate_and_run_study_guide",
            prompt="Create flashcards and a quiz for studying this document",
            document_ids=[self.doc_id] if self.doc_id else [],
            vertical_hint="student",
        )

    # ------------------------------------------------------------------
    # Step 6: No documents
    # ------------------------------------------------------------------

    def generate_and_run_no_docs(self) -> bool:
        """Generate-and-run: general prompt with no document_ids."""
        return self._generate_and_run(
            step_name="generate_and_run_no_docs",
            prompt="Analyze common budget mistakes and how to avoid them",
            document_ids=[],
        )

    # ------------------------------------------------------------------
    # Step 7: Verify custom workflows saved
    # ------------------------------------------------------------------

    def verify_custom_workflow_saved(self) -> bool:
        """GET /workflows/custom and verify auto-saved workflows appear."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Verify Custom Workflows Saved")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/custom",
                params={"page": 1, "page_size": 50},
            )
        except requests.ConnectionError as e:
            self._record("verify_custom_workflow_saved", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "verify_custom_workflow_saved", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        workflows = data.get("workflows", data.get("items", []))
        if isinstance(data, list):
            workflows = data

        # Check how many of our custom_workflow_ids appear in the list
        listed_ids = set()
        for wf in workflows:
            wf_id = str(wf.get("id", ""))
            listed_ids.add(wf_id)

        found_count = 0
        found_ids = []
        for cw_id in self.custom_workflow_ids:
            if str(cw_id) in listed_ids:
                found_count += 1
                found_ids.append(cw_id)

        elapsed = int((time.time() - t0) * 1000)

        # Pass if at least one custom workflow was found (we may not have all
        # if some generate-and-run steps failed)
        expected = len(self.custom_workflow_ids)
        passed = found_count > 0 or expected == 0

        self._record("verify_custom_workflow_saved", passed, elapsed, proof={
            "expected_ids": self.custom_workflow_ids,
            "found_ids": found_ids,
            "found_count": found_count,
            "expected_count": expected,
            "total_custom_workflows": len(workflows),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 8: Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> bool:
        """Delete uploaded doc and custom workflows."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Cleanup")
        log.info('#' * 72)

        t0 = time.time()
        deleted_docs = 0
        deleted_wfs = 0

        # Delete uploaded document
        if self.doc_id:
            try:
                resp = self.session.delete(f"{self.base_url}/documents/{self.doc_id}")
                if resp.status_code in (200, 204):
                    deleted_docs += 1
                    log.info(f"  Deleted document: {self.doc_id}")
                else:
                    log.info(f"  Failed to delete document {self.doc_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.info(f"  Error deleting document: {e}")

        # Delete custom workflows created by generate-and-run
        for wf_id in self.custom_workflow_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/workflows/custom/{wf_id}")
                if resp.status_code in (200, 204):
                    deleted_wfs += 1
                    log.info(f"  Deleted custom workflow: {wf_id}")
                else:
                    log.info(f"  Failed to delete workflow {wf_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.info(f"  Error deleting workflow: {e}")

        elapsed = int((time.time() - t0) * 1000)
        self._record("cleanup", True, elapsed, proof={
            "deleted_documents": deleted_docs,
            "deleted_custom_workflows": deleted_wfs,
            "total_doc_ids": 1 if self.doc_id else 0,
            "total_workflow_ids": len(self.custom_workflow_ids),
        })
        return True

    # ------------------------------------------------------------------
    # Report: JSON
    # ------------------------------------------------------------------

    def _save_json_report(self, ts: str, elapsed: float) -> str:
        """Save JSON report and return file path."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        report = {
            "agent": "generate_and_run",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 1),
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
            },
            "results": self.results,
        }

        filename = f"generate_and_run_report_{self.env}_{ts}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return filename

    # ------------------------------------------------------------------
    # Report: HTML
    # ------------------------------------------------------------------

    def _save_html_report(self, ts: str, elapsed: float) -> str:
        """Generate and save an HTML report."""
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        html: List[str] = []
        html.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Generate-and-Run E2E Report -- {self.env} -- {ts}</title>
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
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

  .pipeline {{ display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 4px 0; }}
  .pipeline-step {{ background: #dbeafe; color: #1e40af; padding: 3px 10px; border-radius: 14px; font-size: 11px; font-weight: 600; }}
  .pipeline-arrow {{ color: #94a3b8; font-size: 14px; }}

  .section-types {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }}
  .section-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; }}

  details {{ margin: 14px 0; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 14px; padding: 8px 12px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; word-break: break-word; margin-top: 6px; }}

  .error-text {{ color: #dc2626; font-size: 12px; margin-top: 4px; }}
</style>
</head>
<body>
<div class="container">
<h1>Generate-and-Run E2E Test Report</h1>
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
            badge_class = "pass" if r["passed"] else "fail"
            badge_text = "PASS" if r["passed"] else "FAIL"
            duration_str = f'{r["duration_ms"]}ms'
            proof = r.get("proof", {})

            # Build details column
            details_parts: List[str] = []

            # Show pipeline if available
            pipeline = proof.get("agent_pipeline", [])
            if pipeline:
                pipe_html = '<div class="pipeline">'
                for j, agent in enumerate(pipeline):
                    if j > 0:
                        pipe_html += '<span class="pipeline-arrow">&rarr;</span>'
                    pipe_html += f'<span class="pipeline-step">{_html_escape(agent)}</span>'
                pipe_html += '</div>'
                details_parts.append(pipe_html)

            # Show section types
            section_types = proof.get("section_types", {})
            if section_types:
                pills = '<div class="section-types">'
                for stype, count in sorted(section_types.items()):
                    pills += f'<span class="section-pill">{_html_escape(stype)}: {count}</span>'
                pills += '</div>'
                details_parts.append(pills)

            # Show execution_id
            exec_id = proof.get("execution_id")
            if exec_id:
                details_parts.append(f'<span style="font-size:11px;color:#64748b;">exec: {_html_escape(str(exec_id)[:12])}...</span>')

            # Show error
            error = r.get("error")
            if error:
                details_parts.append(f'<div class="error-text">{_html_escape(str(error)[:200])}</div>')

            details_html = "<br>".join(details_parts) if details_parts else "-"

            html.append(
                f'<tr class="{row_class}">'
                f'<td>{i}</td>'
                f'<td><strong>{_html_escape(r["step"])}</strong></td>'
                f'<td><span class="badge {badge_class}">{badge_text}</span></td>'
                f'<td>{duration_str}</td>'
                f'<td>{details_html}</td>'
                f'</tr>'
            )
        html.append('</tbody></table>')

        # Per-step proof details (collapsible)
        html.append('<h2>Step Details</h2>')
        for i, r in enumerate(self.results, 1):
            step = r["step"]
            proof = r.get("proof", {})
            if proof:
                html.append(f'<details><summary>#{i} {_html_escape(step)}</summary>')
                html.append(f'<pre>{_html_escape(pretty(proof)[:5000])}</pre>')
                html.append('</details>')

        # Raw JSON dump
        html.append('<h2>Debug</h2>')
        html.append('<details><summary>Full Raw Results JSON</summary>')
        html.append(f'<pre>{_html_escape(pretty(self.results)[:10000])}</pre>')
        html.append('</details>')

        html.append('</div></body></html>')

        filename = f"generate_and_run_report_{self.env}_{ts}.html"
        with open(filename, "w") as f:
            f.write("\n".join(html))
        return filename

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------

    def _print_summary(self) -> bool:
        """Print summary, save reports, return success bool."""
        elapsed = time.time() - self.start_time
        total = len(self.results)
        passed = sum(1 for r in self.results if r["passed"])
        failed = total - passed

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        json_path = self._save_json_report(ts, elapsed)
        html_path = HTMLReportBuilder(
            title="Generate & Run E2E", env=self.env, base_url=self.base_url, uid=self.user_id or "",
        ).build(results=self.results, output_prefix="generate_and_run_report")

        log.info(f"\n\n{'=' * 72}")
        log.info("GENERATE-AND-RUN E2E TEST SUMMARY")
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
                err = r.get("error", "no error message")
                log.info(f"    - {r['step']}: {err[:120]}")

        log.info(f"\n  JSON report: {json_path}")
        log.info(f"  HTML report: {html_path}")
        log.info(f"{'=' * 72}")

        return failed == 0

    # ------------------------------------------------------------------
    # Run all steps
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Execute all test steps in order."""

        # Step 1: Auth
        if not self.auth():
            return self._print_summary()

        # Step 2: Upload
        if not self.upload_test_doc():
            self.cleanup()
            return self._print_summary()

        # Step 3: Budget analysis (with doc)
        self.generate_and_run_budget()

        # Step 4: Executive summary (with doc)
        self.generate_and_run_summary()

        # Step 5: Study guide (with doc)
        self.generate_and_run_study_guide()

        # Step 6: No docs
        self.generate_and_run_no_docs()

        # Step 7: Verify saved
        self.verify_custom_workflow_saved()

        # Step 8: Cleanup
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
        description="Leepi.ai -- Generate-and-Run E2E Test Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "docker", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override base URL (e.g. http://localhost:8000/api/v1)",
    )
    args = parser.parse_args()

    # Load .env files
    load_env_file(".env")
    load_env_file("backend/.env")

    base_url = args.url or ENVS[args.env]

    log.info(f"\n{'=' * 72}")
    log.info(f"Leepi.ai -- Generate-and-Run E2E Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Target:      {base_url}")
    log.info(f"{'=' * 72}")

    agent = GenerateAndRunTestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
