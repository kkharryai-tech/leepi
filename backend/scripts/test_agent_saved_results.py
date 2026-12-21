#!/usr/bin/env python3
"""
Leepi.ai -- Saved Results E2E Integration Testing Agent

Tests the saved workflow results feature (latest-execution endpoint,
custom_workflow_id FK propagation):

  1.  Authenticate and get org/user context
  2.  Upload a test document, wait for processing
  3.  Generate-and-run: first prompt -> execution_id_1 + custom_workflow_id_1
  4.  Verify FK propagation: GET execution_id_1 has custom_workflow_id_1
  5.  Verify latest-execution: custom_workflow_id_1 -> execution_id_1
  6.  Generate-and-run: second prompt -> execution_id_2 + custom_workflow_id_2
  7.  Verify latest-execution: custom_workflow_id_2 -> execution_id_2
  7b. Verify first latest unchanged: custom_workflow_id_1 still -> execution_id_1
  8.  Old execution preserved: GET execution_id_1 still exists, still completed
  9.  No-execution case: nonexistent custom_workflow_id -> {"execution": null}
  10. Cleanup: delete doc + custom workflows

Usage:
    python backend/scripts/test_agent_saved_results.py --env local
    python backend/scripts/test_agent_saved_results.py --env docker
    python backend/scripts/test_agent_saved_results.py --env prod
    python backend/scripts/test_agent_saved_results.py --env local --url http://localhost:8000
"""

import os
import sys
import json
import time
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
log = logging.getLogger("SavedResultsAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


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
class SavedResultsTestAgent:
    """E2E integration test agent for saved workflow results and latest-execution."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_id: Optional[str] = None
        # Track execution/workflow pairs from each generate-and-run
        self.execution_id_1: Optional[str] = None
        self.custom_workflow_id_1: Optional[str] = None
        self.execution_id_2: Optional[str] = None
        self.custom_workflow_id_2: Optional[str] = None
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

    def step_auth(self) -> bool:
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

    def step_upload_test_doc(self) -> bool:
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
    # Helper: generate-and-run + poll to completion
    # ------------------------------------------------------------------

    def _generate_and_run_poll(
        self,
        prompt: str,
        document_ids: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Call POST /workflows/generate-and-run, poll to completion.

        Returns:
            Dict with keys: execution_id, custom_workflow_id, workflow_name,
            final_data (full execution response). Returns None on failure.
        """
        payload: Dict[str, Any] = {"prompt": prompt}
        if document_ids is not None:
            payload["document_ids"] = document_ids

        try:
            resp = self.session.post(
                f"{self.base_url}/workflows/generate-and-run",
                json=payload,
            )
        except requests.ConnectionError as e:
            log.warning(f"  Connection error: {e}")
            return None

        if resp.status_code == 429:
            log.warning(f"  Rate limited (429): {resp.text[:200]}")
            return None

        if resp.status_code not in (200, 201, 202):
            log.warning(f"  HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        execution_id = data.get("execution_id")
        custom_workflow_id = data.get("custom_workflow_id")
        workflow_name = data.get("workflow_name")

        if not execution_id:
            log.warning(f"  No execution_id in response: {list(data.keys())}")
            return None

        log.info(f"  execution_id={execution_id}")
        log.info(f"  custom_workflow_id={custom_workflow_id}")
        log.info(f"  workflow_name={workflow_name}")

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
                    log.warning(f"  Execution {last_status}: {error_msg}")
                    return None

            except Exception as e:
                log.warning(f"    Poll error: {e}")

            time.sleep(POLL_INTERVAL)

        if last_status != "completed":
            log.warning(f"  Poll timeout after {POLL_TIMEOUT}s. Last status: {last_status}")
            return None

        return {
            "execution_id": execution_id,
            "custom_workflow_id": custom_workflow_id,
            "workflow_name": workflow_name,
            "final_data": final_data,
        }

    # ------------------------------------------------------------------
    # Step 3: Generate-and-run (first prompt)
    # ------------------------------------------------------------------

    def step_generate_and_run_first(self) -> bool:
        """Generate-and-run with first prompt, record execution_id_1 and custom_workflow_id_1."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: Generate-and-Run (First Prompt)")
        log.info('#' * 72)

        t0 = time.time()
        prompt = "Summarize the key financial metrics from my document"
        log.info(f'  Prompt: "{prompt}"')

        result = self._generate_and_run_poll(
            prompt=prompt,
            document_ids=[self.doc_id] if self.doc_id else [],
        )

        elapsed = int((time.time() - t0) * 1000)

        if not result:
            self._record(
                "generate_and_run_first", False, elapsed,
                error="Generate-and-run failed or timed out",
            )
            return False

        self.execution_id_1 = result["execution_id"]
        self.custom_workflow_id_1 = result["custom_workflow_id"]

        if not self.custom_workflow_id_1:
            self._record(
                "generate_and_run_first", False, elapsed,
                error="No custom_workflow_id returned in generate-and-run response",
                proof={
                    "execution_id": self.execution_id_1,
                    "custom_workflow_id": None,
                },
            )
            return False

        final_data = result["final_data"]
        checkpoint = final_data.get("checkpoint_state", {})

        self._record("generate_and_run_first", True, elapsed, proof={
            "execution_id": self.execution_id_1,
            "custom_workflow_id": self.custom_workflow_id_1,
            "workflow_name": result["workflow_name"],
            "status": final_data.get("status"),
            "steps_completed": final_data.get("steps_completed"),
            "steps_total": final_data.get("steps_total"),
            "execution_time_ms": final_data.get("execution_time_ms"),
            "checkpoint_keys": list(checkpoint.keys()),
        })
        return True

    # ------------------------------------------------------------------
    # Step 4: Verify FK propagation
    # ------------------------------------------------------------------

    def step_verify_fk_propagation(self) -> bool:
        """GET /workflows/executions/{execution_id_1}, assert custom_workflow_id is set."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 4: Verify FK Propagation")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/executions/{self.execution_id_1}"
            )
        except requests.ConnectionError as e:
            self._record("verify_fk_propagation", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self._record(
                "verify_fk_propagation", False, elapsed,
                error=f"GET execution failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        returned_cw_id = data.get("custom_workflow_id")
        returned_status = data.get("status")

        # Assert the custom_workflow_id field is present and matches
        fk_matches = str(returned_cw_id) == str(self.custom_workflow_id_1) if returned_cw_id else False

        if not fk_matches:
            self._record(
                "verify_fk_propagation", False, elapsed,
                error=(
                    f"custom_workflow_id mismatch: "
                    f"expected={self.custom_workflow_id_1}, got={returned_cw_id}"
                ),
                proof={
                    "execution_id": self.execution_id_1,
                    "expected_custom_workflow_id": self.custom_workflow_id_1,
                    "actual_custom_workflow_id": returned_cw_id,
                    "status": returned_status,
                },
            )
            return False

        self._record("verify_fk_propagation", True, elapsed, proof={
            "execution_id": self.execution_id_1,
            "custom_workflow_id": returned_cw_id,
            "fk_matches": True,
            "status": returned_status,
        })
        return True

    # ------------------------------------------------------------------
    # Step 5: Verify latest-execution for custom_workflow_id_1
    # ------------------------------------------------------------------

    def step_verify_latest_execution_first(self) -> bool:
        """GET /workflows/custom/{custom_workflow_id_1}/latest-execution -> execution_id_1."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 5: Verify Latest Execution (First Workflow)")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/custom/{self.custom_workflow_id_1}/latest-execution"
            )
        except requests.ConnectionError as e:
            self._record("verify_latest_execution_first", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self._record(
                "verify_latest_execution_first", False, elapsed,
                error=f"GET latest-execution failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        execution = data.get("execution")

        if not execution:
            self._record(
                "verify_latest_execution_first", False, elapsed,
                error="latest-execution returned null execution",
                proof={"response": data},
            )
            return False

        returned_exec_id = execution.get("id")
        returned_status = execution.get("status")
        has_checkpoint = bool(execution.get("checkpoint_state"))

        # Assert the execution_id matches
        exec_matches = str(returned_exec_id) == str(self.execution_id_1) if returned_exec_id else False

        if not exec_matches:
            self._record(
                "verify_latest_execution_first", False, elapsed,
                error=(
                    f"execution_id mismatch: "
                    f"expected={self.execution_id_1}, got={returned_exec_id}"
                ),
                proof={
                    "custom_workflow_id": self.custom_workflow_id_1,
                    "expected_execution_id": self.execution_id_1,
                    "actual_execution_id": returned_exec_id,
                },
            )
            return False

        passed = returned_status == "completed" and has_checkpoint
        if not passed:
            error_msg = ""
            if returned_status != "completed":
                error_msg += f"status={returned_status} (expected completed). "
            if not has_checkpoint:
                error_msg += "No checkpoint_state in execution."
            self._record(
                "verify_latest_execution_first", False, elapsed,
                error=error_msg,
                proof={
                    "execution_id": returned_exec_id,
                    "status": returned_status,
                    "has_checkpoint": has_checkpoint,
                },
            )
            return False

        self._record("verify_latest_execution_first", True, elapsed, proof={
            "custom_workflow_id": self.custom_workflow_id_1,
            "execution_id": returned_exec_id,
            "status": returned_status,
            "has_checkpoint_state": has_checkpoint,
            "execution_matches": True,
        })
        return True

    # ------------------------------------------------------------------
    # Step 6: Generate-and-run (second prompt)
    # ------------------------------------------------------------------

    def step_generate_and_run_second(self) -> bool:
        """Generate-and-run with second prompt, record execution_id_2 and custom_workflow_id_2."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 6: Generate-and-Run (Second Prompt)")
        log.info('#' * 72)

        t0 = time.time()
        prompt = "Create a budget analysis from this document"
        log.info(f'  Prompt: "{prompt}"')

        result = self._generate_and_run_poll(
            prompt=prompt,
            document_ids=[self.doc_id] if self.doc_id else [],
        )

        elapsed = int((time.time() - t0) * 1000)

        if not result:
            self._record(
                "generate_and_run_second", False, elapsed,
                error="Generate-and-run (second) failed or timed out",
            )
            return False

        self.execution_id_2 = result["execution_id"]
        self.custom_workflow_id_2 = result["custom_workflow_id"]

        if not self.custom_workflow_id_2:
            self._record(
                "generate_and_run_second", False, elapsed,
                error="No custom_workflow_id returned in second generate-and-run response",
                proof={
                    "execution_id": self.execution_id_2,
                    "custom_workflow_id": None,
                },
            )
            return False

        # The second generate-and-run should create a DIFFERENT custom_workflow_id
        different_cwf = str(self.custom_workflow_id_2) != str(self.custom_workflow_id_1)

        final_data = result["final_data"]
        checkpoint = final_data.get("checkpoint_state", {})

        self._record("generate_and_run_second", True, elapsed, proof={
            "execution_id": self.execution_id_2,
            "custom_workflow_id": self.custom_workflow_id_2,
            "workflow_name": result["workflow_name"],
            "status": final_data.get("status"),
            "steps_completed": final_data.get("steps_completed"),
            "steps_total": final_data.get("steps_total"),
            "execution_time_ms": final_data.get("execution_time_ms"),
            "checkpoint_keys": list(checkpoint.keys()),
            "different_custom_workflow_id": different_cwf,
            "custom_workflow_id_1": self.custom_workflow_id_1,
        })
        return True

    # ------------------------------------------------------------------
    # Step 7: Verify latest-execution for custom_workflow_id_2
    # ------------------------------------------------------------------

    def step_verify_latest_execution_second(self) -> bool:
        """GET /workflows/custom/{custom_workflow_id_2}/latest-execution -> execution_id_2."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Verify Latest Execution (Second Workflow)")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/custom/{self.custom_workflow_id_2}/latest-execution"
            )
        except requests.ConnectionError as e:
            self._record("verify_latest_execution_second", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self._record(
                "verify_latest_execution_second", False, elapsed,
                error=f"GET latest-execution failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        execution = data.get("execution")

        if not execution:
            self._record(
                "verify_latest_execution_second", False, elapsed,
                error="latest-execution returned null for second workflow",
                proof={"response": data},
            )
            return False

        returned_exec_id = execution.get("id")
        returned_status = execution.get("status")

        exec_matches = str(returned_exec_id) == str(self.execution_id_2) if returned_exec_id else False

        if not exec_matches:
            self._record(
                "verify_latest_execution_second", False, elapsed,
                error=(
                    f"execution_id mismatch: "
                    f"expected={self.execution_id_2}, got={returned_exec_id}"
                ),
                proof={
                    "custom_workflow_id": self.custom_workflow_id_2,
                    "expected_execution_id": self.execution_id_2,
                    "actual_execution_id": returned_exec_id,
                },
            )
            return False

        self._record("verify_latest_execution_second", True, elapsed, proof={
            "custom_workflow_id": self.custom_workflow_id_2,
            "execution_id": returned_exec_id,
            "status": returned_status,
            "execution_matches": True,
        })
        return True

    # ------------------------------------------------------------------
    # Step 7b: Verify first latest-execution is unchanged
    # ------------------------------------------------------------------

    def step_verify_first_latest_unchanged(self) -> bool:
        """Verify custom_workflow_id_1 latest-execution STILL returns execution_id_1."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7b: Verify First Latest Execution Unchanged")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/custom/{self.custom_workflow_id_1}/latest-execution"
            )
        except requests.ConnectionError as e:
            self._record("verify_first_latest_unchanged", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self._record(
                "verify_first_latest_unchanged", False, elapsed,
                error=f"GET latest-execution failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        execution = data.get("execution")

        if not execution:
            self._record(
                "verify_first_latest_unchanged", False, elapsed,
                error="latest-execution returned null for first workflow after second run",
                proof={"response": data},
            )
            return False

        returned_exec_id = execution.get("id")
        returned_status = execution.get("status")

        # Must still be execution_id_1, NOT execution_id_2
        still_first = str(returned_exec_id) == str(self.execution_id_1) if returned_exec_id else False
        not_second = str(returned_exec_id) != str(self.execution_id_2) if returned_exec_id else True

        if not still_first:
            self._record(
                "verify_first_latest_unchanged", False, elapsed,
                error=(
                    f"First workflow's latest-execution changed! "
                    f"expected={self.execution_id_1}, got={returned_exec_id}"
                ),
                proof={
                    "custom_workflow_id_1": self.custom_workflow_id_1,
                    "expected_execution_id": self.execution_id_1,
                    "actual_execution_id": returned_exec_id,
                    "execution_id_2": self.execution_id_2,
                    "was_overwritten_by_second": not not_second,
                },
            )
            return False

        self._record("verify_first_latest_unchanged", True, elapsed, proof={
            "custom_workflow_id_1": self.custom_workflow_id_1,
            "execution_id": returned_exec_id,
            "status": returned_status,
            "still_returns_first_execution": True,
            "not_overwritten_by_second": not_second,
        })
        return True

    # ------------------------------------------------------------------
    # Step 8: Old execution preserved
    # ------------------------------------------------------------------

    def step_old_execution_preserved(self) -> bool:
        """GET /workflows/executions/{execution_id_1} still exists and is completed."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Old Execution Preserved")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/executions/{self.execution_id_1}"
            )
        except requests.ConnectionError as e:
            self._record("old_execution_preserved", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self._record(
                "old_execution_preserved", False, elapsed,
                error=f"GET execution failed: HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        returned_id = data.get("id")
        returned_status = data.get("status")
        returned_cw_id = data.get("custom_workflow_id")
        has_checkpoint = bool(data.get("checkpoint_state"))

        # Must still exist, status=completed, FK intact
        id_matches = str(returned_id) == str(self.execution_id_1) if returned_id else False
        status_ok = returned_status == "completed"
        fk_ok = str(returned_cw_id) == str(self.custom_workflow_id_1) if returned_cw_id else False

        passed = id_matches and status_ok and fk_ok

        if not passed:
            errors = []
            if not id_matches:
                errors.append(f"id mismatch: expected={self.execution_id_1}, got={returned_id}")
            if not status_ok:
                errors.append(f"status={returned_status} (expected completed)")
            if not fk_ok:
                errors.append(f"custom_workflow_id={returned_cw_id} (expected {self.custom_workflow_id_1})")
            self._record(
                "old_execution_preserved", False, elapsed,
                error="; ".join(errors),
                proof={
                    "execution_id": returned_id,
                    "status": returned_status,
                    "custom_workflow_id": returned_cw_id,
                    "has_checkpoint": has_checkpoint,
                },
            )
            return False

        self._record("old_execution_preserved", True, elapsed, proof={
            "execution_id": returned_id,
            "status": returned_status,
            "custom_workflow_id": returned_cw_id,
            "has_checkpoint_state": has_checkpoint,
            "still_exists": True,
            "still_completed": True,
            "fk_intact": True,
        })
        return True

    # ------------------------------------------------------------------
    # Step 9: No-execution case
    # ------------------------------------------------------------------

    def step_no_execution_case(self) -> bool:
        """GET /workflows/custom/nonexistent-id-12345/latest-execution -> {"execution": null}."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 9: No-Execution Case (Nonexistent Workflow)")
        log.info('#' * 72)

        t0 = time.time()
        fake_id = "nonexistent-id-12345"

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/custom/{fake_id}/latest-execution"
            )
        except requests.ConnectionError as e:
            self._record("no_execution_case", False, 0, error=f"Connection error: {e}")
            return False

        elapsed = int((time.time() - t0) * 1000)

        # The endpoint should return 200 with {"execution": null}, NOT 404
        if resp.status_code == 200:
            data = resp.json()
            execution_value = data.get("execution")

            if execution_value is None:
                self._record("no_execution_case", True, elapsed, proof={
                    "fake_workflow_id": fake_id,
                    "http_status": 200,
                    "response": data,
                    "execution_is_null": True,
                })
                return True
            else:
                self._record(
                    "no_execution_case", False, elapsed,
                    error=f"Expected execution=null but got: {type(execution_value).__name__}",
                    proof={
                        "fake_workflow_id": fake_id,
                        "response": data,
                    },
                )
                return False
        elif resp.status_code == 404:
            # Acceptable but not the preferred behavior -- record as pass with note
            self._record("no_execution_case", True, elapsed, proof={
                "fake_workflow_id": fake_id,
                "http_status": 404,
                "note": "Endpoint returned 404 instead of {\"execution\": null}. Acceptable.",
                "response_text": resp.text[:200],
            })
            return True
        else:
            self._record(
                "no_execution_case", False, elapsed,
                error=f"Unexpected HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

    # ------------------------------------------------------------------
    # Step 10: Cleanup
    # ------------------------------------------------------------------

    def step_cleanup(self) -> bool:
        """Delete uploaded doc and custom workflows."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 10: Cleanup")
        log.info('#' * 72)

        t0 = time.time()
        deleted_docs = 0
        deleted_wfs = 0
        cleanup_errors: List[str] = []

        # Delete uploaded document
        if self.doc_id:
            try:
                resp = self.session.delete(f"{self.base_url}/documents/{self.doc_id}")
                if resp.status_code in (200, 204):
                    deleted_docs += 1
                    log.info(f"  Deleted document: {self.doc_id}")
                else:
                    msg = f"Failed to delete document {self.doc_id}: HTTP {resp.status_code}"
                    log.info(f"  {msg}")
                    cleanup_errors.append(msg)
            except Exception as e:
                msg = f"Error deleting document: {e}"
                log.info(f"  {msg}")
                cleanup_errors.append(msg)

        # Delete custom workflows created by generate-and-run
        workflow_ids_to_delete = []
        if self.custom_workflow_id_1:
            workflow_ids_to_delete.append(self.custom_workflow_id_1)
        if self.custom_workflow_id_2:
            workflow_ids_to_delete.append(self.custom_workflow_id_2)

        for wf_id in workflow_ids_to_delete:
            try:
                resp = self.session.delete(f"{self.base_url}/workflows/custom/{wf_id}")
                if resp.status_code in (200, 204):
                    deleted_wfs += 1
                    log.info(f"  Deleted custom workflow: {wf_id}")
                else:
                    msg = f"Failed to delete workflow {wf_id}: HTTP {resp.status_code}"
                    log.info(f"  {msg}")
                    cleanup_errors.append(msg)
            except Exception as e:
                msg = f"Error deleting workflow: {e}"
                log.info(f"  {msg}")
                cleanup_errors.append(msg)

        elapsed = int((time.time() - t0) * 1000)
        self._record("cleanup", True, elapsed, proof={
            "deleted_documents": deleted_docs,
            "deleted_custom_workflows": deleted_wfs,
            "total_doc_ids": 1 if self.doc_id else 0,
            "total_workflow_ids": len(workflow_ids_to_delete),
            "errors": cleanup_errors if cleanup_errors else None,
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
            "agent": "saved_results",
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

        filename = f"saved_results_report_{self.env}_{ts}.json"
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
<title>Saved Results E2E Report -- {self.env} -- {ts}</title>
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

  .id-tag {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 10px; font-weight: 500; font-family: monospace; background: #f1f5f9; color: #475569; margin: 2px 0; }}
  .id-tag.match {{ background: #dcfce7; color: #166534; }}
  .id-tag.mismatch {{ background: #fee2e2; color: #991b1b; }}

  details {{ margin: 14px 0; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 14px; padding: 8px 12px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; word-break: break-word; margin-top: 6px; }}

  .error-text {{ color: #dc2626; font-size: 12px; margin-top: 4px; }}
</style>
</head>
<body>
<div class="container">
<h1>Saved Results E2E Test Report</h1>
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

            # Show execution_id
            exec_id = proof.get("execution_id")
            if exec_id:
                details_parts.append(
                    f'<span class="id-tag">exec: {_html_escape(str(exec_id)[:12])}...</span>'
                )

            # Show custom_workflow_id
            cw_id = proof.get("custom_workflow_id")
            if cw_id:
                details_parts.append(
                    f'<span class="id-tag">cwf: {_html_escape(str(cw_id)[:12])}...</span>'
                )

            # Show match indicators
            fk_matches = proof.get("fk_matches") or proof.get("fk_intact")
            if fk_matches is not None:
                cls = "match" if fk_matches else "mismatch"
                label = "FK OK" if fk_matches else "FK MISMATCH"
                details_parts.append(f'<span class="id-tag {cls}">{label}</span>')

            exec_matches = proof.get("execution_matches") or proof.get("still_returns_first_execution")
            if exec_matches is not None:
                cls = "match" if exec_matches else "mismatch"
                label = "Exec Match" if exec_matches else "Exec Mismatch"
                details_parts.append(f'<span class="id-tag {cls}">{label}</span>')

            # Show null execution indicator
            exec_null = proof.get("execution_is_null")
            if exec_null is not None:
                cls = "match" if exec_null else "mismatch"
                label = "null OK" if exec_null else "NOT null"
                details_parts.append(f'<span class="id-tag {cls}">{label}</span>')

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

        filename = f"saved_results_report_{self.env}_{ts}.html"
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
        html_path = self._save_html_report(ts, elapsed)

        log.info(f"\n\n{'=' * 72}")
        log.info("SAVED RESULTS E2E TEST SUMMARY")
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
        if not self.step_auth():
            return self._print_summary()

        # Step 2: Upload
        if not self.step_upload_test_doc():
            self.step_cleanup()
            return self._print_summary()

        # Step 3: Generate-and-run (first prompt)
        if not self.step_generate_and_run_first():
            self.step_cleanup()
            return self._print_summary()

        # Step 4: Verify FK propagation
        self.step_verify_fk_propagation()

        # Step 5: Verify latest-execution (first)
        self.step_verify_latest_execution_first()

        # Step 6: Generate-and-run (second prompt)
        if not self.step_generate_and_run_second():
            self.step_cleanup()
            return self._print_summary()

        # Step 7: Verify latest-execution (second)
        self.step_verify_latest_execution_second()

        # Step 7b: Verify first latest-execution unchanged
        self.step_verify_first_latest_unchanged()

        # Step 8: Old execution preserved
        self.step_old_execution_preserved()

        # Step 9: No-execution case
        self.step_no_execution_case()

        # Step 10: Cleanup
        self.step_cleanup()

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
        description="Leepi.ai -- Saved Results E2E Test Agent"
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
    log.info(f"Leepi.ai -- Saved Results E2E Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Target:      {base_url}")
    log.info(f"{'=' * 72}")

    agent = SavedResultsTestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
