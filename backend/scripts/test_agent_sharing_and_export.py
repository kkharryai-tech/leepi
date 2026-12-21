#!/usr/bin/env python3
"""
Leepi.ai -- Sharing & Export E2E Integration Testing Agent

Tests the full sharing and export pipeline for both workflows and chat:

  Workflow Sharing + Export:
   1. Auth — login, get user/org context
   2. Upload test document (.txt with financial content), poll until completed
   3. Generate and run a workflow (NL prompt with doc)
   4. Create workflow share link — POST /workflows/executions/{id}/share
   5. Access shared link (public, no auth) — GET /workflows/shared/{token}
   6. Export PDF (authenticated) — GET /workflows/executions/{id}/export/pdf
   7. Export CSV (authenticated) — GET /workflows/executions/{id}/export/csv
   8. Export PDF (public via share) — GET /workflows/shared/{token}/export/pdf
   9. Export CSV (public via share) — GET /workflows/shared/{token}/export/csv
  10. Export PPTX (public via share) — GET /workflows/shared/{token}/export/pptx
  11. Revoke workflow share — DELETE /workflows/executions/{id}/share
  12. Verify revoked — GET /workflows/shared/{token} -> 404

  Chat Sharing:
  13. Create chat session — POST /chat/sessions
  14. Send chat message — POST /chat/sessions/{id}/messages
  15. Create chat share link — POST /chat/sessions/{id}/share
  16. Access chat share (public) — GET /chat/shared/{token}
  17. Verify privacy — no org_id, user_id, attachments, tokens_used, feedback_rating
  18. Revoke chat share — DELETE /chat/sessions/{id}/share
  19. Verify chat revoked — GET /chat/shared/{token} -> 404

  Cleanup:
  20. Delete test document
  21. Delete custom workflows

Usage:
    python backend/scripts/test_agent_sharing_and_export.py --env local
    python backend/scripts/test_agent_sharing_and_export.py --env docker
    python backend/scripts/test_agent_sharing_and_export.py --env prod
    python backend/scripts/test_agent_sharing_and_export.py --env local --url http://localhost:8000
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
log = logging.getLogger("SharingAndExportAgent")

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
POLL_TIMEOUT = 180  # max seconds to wait for execution

# Escalating delays: 1s, 1s, 2s, 2s, 3s, 5s, 5s, 5s, ...
POLL_DELAYS = [1, 1, 2, 2, 3, 5, 5, 5, 5, 5]
MAX_POLL_ATTEMPTS = 120


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class SharingAndExportTestAgent:
    """E2E integration test agent for sharing and export endpoints."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_id: Optional[str] = None
        self.execution_id: Optional[str] = None
        self.custom_workflow_ids: List[str] = []
        self.workflow_share_token: Optional[str] = None
        self.chat_session_id: Optional[str] = None
        self.chat_share_token: Optional[str] = None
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
    # Helper: get poll delay for attempt index
    # ------------------------------------------------------------------

    def _poll_delay(self, attempt: int) -> float:
        """Return escalating poll delay for given attempt index."""
        if attempt < len(POLL_DELAYS):
            return POLL_DELAYS[attempt]
        return 5  # cap at 5s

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

        # Poll for processing completion (up to 120s) with escalating delays
        poll_deadline = time.time() + 120
        last_status = "unknown"
        attempt = 0
        while time.time() < poll_deadline and attempt < MAX_POLL_ATTEMPTS:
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
            time.sleep(self._poll_delay(attempt))
            attempt += 1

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
    # Step 3: Generate and run a workflow
    # ------------------------------------------------------------------

    def step_generate_and_run(self) -> bool:
        """Call POST /workflows/generate-and-run with budget analysis prompt, poll to completion."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: Generate and Run Workflow")
        log.info('#' * 72)

        t0 = time.time()
        prompt = "Create a budget analysis report from my document"

        payload: Dict[str, Any] = {
            "prompt": prompt,
            "document_ids": [self.doc_id] if self.doc_id else [],
            "vertical_hint": "finance",
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/workflows/generate-and-run",
                json=payload,
            )
        except requests.ConnectionError as e:
            self._record("generate_and_run", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code == 429:
            self._record(
                "generate_and_run", False, int((time.time() - t0) * 1000),
                error=f"Rate limited (429): {resp.text[:200]}",
            )
            return False

        if resp.status_code not in (200, 201, 202):
            self._record(
                "generate_and_run", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.execution_id = data.get("execution_id")
        workflow_name = data.get("workflow_name")
        custom_workflow_id = data.get("custom_workflow_id")

        if not self.execution_id:
            self._record(
                "generate_and_run", False, int((time.time() - t0) * 1000),
                error=f"No execution_id in response: {list(data.keys())}",
            )
            return False

        if custom_workflow_id:
            self.custom_workflow_ids.append(custom_workflow_id)

        gen_elapsed = int((time.time() - t0) * 1000)
        log.info(f"  Generated + started in {gen_elapsed}ms")
        log.info(f"  execution_id={self.execution_id}")
        log.info(f"  workflow_name={workflow_name}")
        log.info(f"  custom_workflow_id={custom_workflow_id}")

        # Poll for execution completion
        log.info(f"  Polling execution {self.execution_id}...")
        poll_deadline = time.time() + POLL_TIMEOUT
        last_status = "unknown"
        attempt = 0

        while time.time() < poll_deadline and attempt < MAX_POLL_ATTEMPTS:
            try:
                poll_resp = self.session.get(
                    f"{self.base_url}/workflows/executions/{self.execution_id}"
                )
                if poll_resp.status_code == 200:
                    poll_data = poll_resp.json()
                    last_status = poll_data.get("status", "unknown")
                    steps_done = poll_data.get("steps_completed", 0)
                    steps_total = poll_data.get("steps_total", 0)

                    log.info(f"    status={last_status} steps={steps_done}/{steps_total}")

                    if last_status == "completed":
                        break

                    if last_status in ("failed", "cancelled"):
                        error_msg = poll_data.get("error_message", "Unknown error")
                        self._record(
                            "generate_and_run", False, int((time.time() - t0) * 1000),
                            error=f"Execution {last_status}: {error_msg}",
                            proof={
                                "execution_id": self.execution_id,
                                "workflow_name": workflow_name,
                                "status": last_status,
                            },
                        )
                        return False
            except Exception as e:
                log.warning(f"    Poll error: {e}")

            time.sleep(self._poll_delay(attempt))
            attempt += 1

        if last_status != "completed":
            self._record(
                "generate_and_run", False, int((time.time() - t0) * 1000),
                error=f"Poll timeout after {POLL_TIMEOUT}s. Last status: {last_status}",
                proof={"execution_id": self.execution_id},
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("generate_and_run", True, elapsed, proof={
            "execution_id": self.execution_id,
            "workflow_name": workflow_name,
            "custom_workflow_id": custom_workflow_id,
            "execution_time_ms": elapsed,
        })
        return True

    # ------------------------------------------------------------------
    # Step 4: Create workflow share link
    # ------------------------------------------------------------------

    def step_create_workflow_share(self) -> bool:
        """POST /workflows/executions/{id}/share -> get token + URL."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 4: Create Workflow Share Link")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.post(
                f"{self.base_url}/workflows/executions/{self.execution_id}/share",
                json={},
            )
        except requests.ConnectionError as e:
            self._record("create_workflow_share", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record(
                "create_workflow_share", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.workflow_share_token = data.get("share_token")
        share_url = data.get("share_url")
        expires_at = data.get("expires_at")

        if not self.workflow_share_token:
            self._record(
                "create_workflow_share", False, int((time.time() - t0) * 1000),
                error=f"No share_token in response: {list(data.keys())}",
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("create_workflow_share", True, elapsed, proof={
            "share_token": self.workflow_share_token,
            "share_url": share_url,
            "expires_at": expires_at,
            "access_count": data.get("access_count", 0),
        })
        return True

    # ------------------------------------------------------------------
    # Step 5: Access shared link (public, no auth)
    # ------------------------------------------------------------------

    def step_access_shared_workflow(self) -> bool:
        """GET /workflows/shared/{token} with a fresh session (no auth)."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 5: Access Shared Workflow (Public, No Auth)")
        log.info('#' * 72)

        t0 = time.time()

        # Use a completely fresh session with NO auth cookies
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/workflows/shared/{self.workflow_share_token}"
            )
        except requests.ConnectionError as e:
            self._record("access_shared_workflow", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "access_shared_workflow", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        workflow_name = data.get("workflow_name")
        sections = data.get("sections", [])
        status_val = data.get("status")
        share_token_returned = data.get("share_token")

        # Verify no org_id leaked
        has_org_id = "org_id" in data
        has_user_id = "user_id" in data

        # Verify sections are returned
        has_sections = len(sections) > 0

        passed = has_sections and not has_org_id and not has_user_id
        elapsed = int((time.time() - t0) * 1000)

        self._record("access_shared_workflow", passed, elapsed, proof={
            "workflow_name": workflow_name,
            "status": status_val,
            "section_count": len(sections),
            "has_sections": has_sections,
            "org_id_leaked": has_org_id,
            "user_id_leaked": has_user_id,
            "share_token_matches": share_token_returned == self.workflow_share_token,
            "response_keys": list(data.keys()),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 6: Export PDF (authenticated)
    # ------------------------------------------------------------------

    def step_export_pdf_authenticated(self) -> bool:
        """GET /workflows/executions/{id}/export/pdf with auth."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 6: Export PDF (Authenticated)")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/executions/{self.execution_id}/export/pdf"
            )
        except requests.ConnectionError as e:
            self._record("export_pdf_authenticated", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "export_pdf_authenticated", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        content_type = resp.headers.get("Content-Type", "")
        content_disp = resp.headers.get("Content-Disposition", "")
        file_size = len(resp.content)

        # Save the PDF to disk for verification
        pdf_filename = f"test_export_{self.execution_id[:8]}.pdf"
        with open(pdf_filename, "wb") as f:
            f.write(resp.content)

        passed = file_size > 0 and "pdf" in content_type.lower()
        elapsed = int((time.time() - t0) * 1000)

        self._record("export_pdf_authenticated", passed, elapsed, proof={
            "content_type": content_type,
            "content_disposition": content_disp,
            "file_size_bytes": file_size,
            "saved_as": pdf_filename,
            "has_pdf_content_type": "pdf" in content_type.lower(),
        })

        # Clean up saved file
        try:
            os.remove(pdf_filename)
        except OSError:
            pass

        return passed

    # ------------------------------------------------------------------
    # Step 7: Export CSV (authenticated)
    # ------------------------------------------------------------------

    def step_export_csv_authenticated(self) -> bool:
        """GET /workflows/executions/{id}/export/csv with auth."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Export CSV (Authenticated)")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.get(
                f"{self.base_url}/workflows/executions/{self.execution_id}/export/csv"
            )
        except requests.ConnectionError as e:
            self._record("export_csv_authenticated", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "export_csv_authenticated", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        content_type = resp.headers.get("Content-Type", "")
        csv_text = resp.text
        csv_lines = [line for line in csv_text.strip().split("\n") if line.strip()]

        passed = len(csv_lines) > 0 and "csv" in content_type.lower()
        elapsed = int((time.time() - t0) * 1000)

        self._record("export_csv_authenticated", passed, elapsed, proof={
            "content_type": content_type,
            "csv_line_count": len(csv_lines),
            "first_line_preview": csv_lines[0][:120] if csv_lines else "",
            "has_csv_content_type": "csv" in content_type.lower(),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 8: Export PDF (public via share)
    # ------------------------------------------------------------------

    def step_export_pdf_public(self) -> bool:
        """GET /workflows/shared/{token}/export/pdf with no auth."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Export PDF (Public via Share)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/workflows/shared/{self.workflow_share_token}/export/pdf"
            )
        except requests.ConnectionError as e:
            self._record("export_pdf_public", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "export_pdf_public", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        content_type = resp.headers.get("Content-Type", "")
        file_size = len(resp.content)

        passed = file_size > 0 and "pdf" in content_type.lower()
        elapsed = int((time.time() - t0) * 1000)

        self._record("export_pdf_public", passed, elapsed, proof={
            "content_type": content_type,
            "file_size_bytes": file_size,
            "has_pdf_content_type": "pdf" in content_type.lower(),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 9: Export CSV (public via share)
    # ------------------------------------------------------------------

    def step_export_csv_public(self) -> bool:
        """GET /workflows/shared/{token}/export/csv with no auth."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 9: Export CSV (Public via Share)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/workflows/shared/{self.workflow_share_token}/export/csv"
            )
        except requests.ConnectionError as e:
            self._record("export_csv_public", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "export_csv_public", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        content_type = resp.headers.get("Content-Type", "")
        csv_text = resp.text
        csv_lines = [line for line in csv_text.strip().split("\n") if line.strip()]

        passed = len(csv_lines) > 0 and "csv" in content_type.lower()
        elapsed = int((time.time() - t0) * 1000)

        self._record("export_csv_public", passed, elapsed, proof={
            "content_type": content_type,
            "csv_line_count": len(csv_lines),
            "first_line_preview": csv_lines[0][:120] if csv_lines else "",
        })
        return passed

    # ------------------------------------------------------------------
    # Step 10: Export PPTX (public via share)
    # ------------------------------------------------------------------

    def step_export_pptx_public(self) -> bool:
        """GET /workflows/shared/{token}/export/pptx with no auth."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 10: Export PPTX (Public via Share)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/workflows/shared/{self.workflow_share_token}/export/pptx"
            )
        except requests.ConnectionError as e:
            self._record("export_pptx_public", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "export_pptx_public", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        content_type = resp.headers.get("Content-Type", "")
        file_size = len(resp.content)

        # PPTX files start with PK (ZIP magic bytes)
        is_valid_zip = resp.content[:2] == b"PK" if file_size > 2 else False

        passed = file_size > 0 and is_valid_zip
        elapsed = int((time.time() - t0) * 1000)

        self._record("export_pptx_public", passed, elapsed, proof={
            "content_type": content_type,
            "file_size_bytes": file_size,
            "is_valid_zip": is_valid_zip,
        })
        return passed

    # ------------------------------------------------------------------
    # Step 11: Revoke workflow share
    # ------------------------------------------------------------------

    def step_revoke_workflow_share(self) -> bool:
        """DELETE /workflows/executions/{id}/share -> 204."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 11: Revoke Workflow Share")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.delete(
                f"{self.base_url}/workflows/executions/{self.execution_id}/share"
            )
        except requests.ConnectionError as e:
            self._record("revoke_workflow_share", False, 0, error=f"Connection error: {e}")
            return False

        passed = resp.status_code == 204
        elapsed = int((time.time() - t0) * 1000)

        self._record("revoke_workflow_share", passed, elapsed, proof={
            "http_status": resp.status_code,
            "expected_status": 204,
        })
        return passed

    # ------------------------------------------------------------------
    # Step 12: Verify revoked share returns 404
    # ------------------------------------------------------------------

    def step_verify_workflow_share_revoked(self) -> bool:
        """GET /workflows/shared/{token} -> 404 after revocation."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 12: Verify Workflow Share Revoked (404)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/workflows/shared/{self.workflow_share_token}"
            )
        except requests.ConnectionError as e:
            self._record("verify_workflow_share_revoked", False, 0, error=f"Connection error: {e}")
            return False

        passed = resp.status_code == 404
        elapsed = int((time.time() - t0) * 1000)

        self._record("verify_workflow_share_revoked", passed, elapsed, proof={
            "http_status": resp.status_code,
            "expected_status": 404,
            "response_body": resp.text[:200] if not passed else "404 as expected",
        })
        return passed

    # ------------------------------------------------------------------
    # Step 13: Create chat session
    # ------------------------------------------------------------------

    def step_create_chat_session(self) -> bool:
        """POST /chat/sessions with doc scope."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 13: Create Chat Session")
        log.info('#' * 72)

        t0 = time.time()

        payload: Dict[str, Any] = {
            "title": "Sharing Test Chat Session",
            "document_ids": [self.doc_id] if self.doc_id else [],
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/chat/sessions",
                json=payload,
            )
        except requests.ConnectionError as e:
            self._record("create_chat_session", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record(
                "create_chat_session", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.chat_session_id = data.get("id") or data.get("session_id")

        if not self.chat_session_id:
            self._record(
                "create_chat_session", False, int((time.time() - t0) * 1000),
                error=f"No session ID in response: {list(data.keys())}",
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("create_chat_session", True, elapsed, proof={
            "session_id": self.chat_session_id,
            "title": data.get("title"),
        })
        return True

    # ------------------------------------------------------------------
    # Step 14: Send chat message
    # ------------------------------------------------------------------

    def step_send_chat_message(self) -> bool:
        """POST /chat/sessions/{id}/messages with stream=false."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 14: Send Chat Message")
        log.info('#' * 72)

        t0 = time.time()

        payload: Dict[str, Any] = {
            "content": "Summarize the key financial highlights",
            "stream": False,
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/chat/sessions/{self.chat_session_id}/messages",
                json=payload,
                timeout=120,  # LLM calls can be slow
            )
        except requests.ConnectionError as e:
            self._record("send_chat_message", False, 0, error=f"Connection error: {e}")
            return False
        except requests.Timeout as e:
            self._record(
                "send_chat_message", False, int((time.time() - t0) * 1000),
                error=f"Request timed out: {e}",
            )
            return False

        if resp.status_code not in (200, 201):
            self._record(
                "send_chat_message", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        content = data.get("content", "")
        role = data.get("role", "")

        passed = len(content) > 0 and role == "assistant"
        elapsed = int((time.time() - t0) * 1000)

        self._record("send_chat_message", passed, elapsed, proof={
            "role": role,
            "content_length": len(content),
            "content_preview": content[:200] if content else "",
            "has_citations": bool(data.get("citations")),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 15: Create chat share link
    # ------------------------------------------------------------------

    def step_create_chat_share(self) -> bool:
        """POST /chat/sessions/{id}/share."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 15: Create Chat Share Link")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.post(
                f"{self.base_url}/chat/sessions/{self.chat_session_id}/share",
            )
        except requests.ConnectionError as e:
            self._record("create_chat_share", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self._record(
                "create_chat_share", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        self.chat_share_token = data.get("share_token")
        share_url = data.get("share_url")

        if not self.chat_share_token:
            self._record(
                "create_chat_share", False, int((time.time() - t0) * 1000),
                error=f"No share_token in response: {list(data.keys())}",
            )
            return False

        elapsed = int((time.time() - t0) * 1000)
        self._record("create_chat_share", True, elapsed, proof={
            "share_token": self.chat_share_token,
            "share_url": share_url,
            "access_count": data.get("access_count", 0),
        })
        return True

    # ------------------------------------------------------------------
    # Step 16: Access chat share (public, no auth)
    # ------------------------------------------------------------------

    def step_access_shared_chat(self) -> bool:
        """GET /chat/shared/{token} with a fresh session (no auth)."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 16: Access Shared Chat (Public, No Auth)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/chat/shared/{self.chat_share_token}"
            )
        except requests.ConnectionError as e:
            self._record("access_shared_chat", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "access_shared_chat", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        messages = data.get("messages", [])
        title = data.get("title")
        message_count = data.get("message_count", 0)

        # Verify at least 2 messages (user + assistant)
        has_enough_messages = len(messages) >= 2

        # Verify title is present
        has_title = title is not None

        passed = has_enough_messages
        elapsed = int((time.time() - t0) * 1000)

        self._record("access_shared_chat", passed, elapsed, proof={
            "title": title,
            "message_count": message_count,
            "actual_messages": len(messages),
            "has_enough_messages": has_enough_messages,
            "has_title": has_title,
            "message_roles": [m.get("role") for m in messages],
            "response_keys": list(data.keys()),
        })
        return passed

    # ------------------------------------------------------------------
    # Step 17: Verify privacy (no sensitive fields in shared chat)
    # ------------------------------------------------------------------

    def step_verify_chat_privacy(self) -> bool:
        """Confirm shared chat response has NO org_id, user_id, attachments, tokens_used, feedback_rating."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 17: Verify Chat Share Privacy")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/chat/shared/{self.chat_share_token}"
            )
        except requests.ConnectionError as e:
            self._record("verify_chat_privacy", False, 0, error=f"Connection error: {e}")
            return False

        if resp.status_code != 200:
            self._record(
                "verify_chat_privacy", False, int((time.time() - t0) * 1000),
                error=f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return False

        data = resp.json()
        response_text = json.dumps(data)

        # Check top-level fields
        sensitive_fields_top = ["org_id", "user_id", "document_ids", "settings"]
        leaked_top = [f for f in sensitive_fields_top if f in data]

        # Check message-level fields
        sensitive_fields_msg = ["tokens_used", "feedback_rating", "attachments", "metadata_json", "rag_query_id"]
        leaked_msg = []
        messages = data.get("messages", [])
        for msg in messages:
            for f in sensitive_fields_msg:
                if f in msg:
                    leaked_msg.append(f)

        all_leaked = leaked_top + list(set(leaked_msg))
        passed = len(all_leaked) == 0

        elapsed = int((time.time() - t0) * 1000)
        self._record("verify_chat_privacy", passed, elapsed, proof={
            "leaked_top_level_fields": leaked_top,
            "leaked_message_fields": list(set(leaked_msg)),
            "top_level_keys": list(data.keys()),
            "message_keys_sample": list(messages[0].keys()) if messages else [],
            "no_sensitive_data_leaked": passed,
        })
        return passed

    # ------------------------------------------------------------------
    # Step 18: Revoke chat share
    # ------------------------------------------------------------------

    def step_revoke_chat_share(self) -> bool:
        """DELETE /chat/sessions/{id}/share -> 204."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 18: Revoke Chat Share")
        log.info('#' * 72)

        t0 = time.time()

        try:
            resp = self.session.delete(
                f"{self.base_url}/chat/sessions/{self.chat_session_id}/share"
            )
        except requests.ConnectionError as e:
            self._record("revoke_chat_share", False, 0, error=f"Connection error: {e}")
            return False

        passed = resp.status_code == 204
        elapsed = int((time.time() - t0) * 1000)

        self._record("revoke_chat_share", passed, elapsed, proof={
            "http_status": resp.status_code,
            "expected_status": 204,
        })
        return passed

    # ------------------------------------------------------------------
    # Step 19: Verify chat share revoked
    # ------------------------------------------------------------------

    def step_verify_chat_share_revoked(self) -> bool:
        """GET /chat/shared/{token} -> 404 after revocation."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 19: Verify Chat Share Revoked (404)")
        log.info('#' * 72)

        t0 = time.time()
        public_session = requests.Session()
        public_session.timeout = 60

        try:
            resp = public_session.get(
                f"{self.base_url}/chat/shared/{self.chat_share_token}"
            )
        except requests.ConnectionError as e:
            self._record("verify_chat_share_revoked", False, 0, error=f"Connection error: {e}")
            return False

        passed = resp.status_code == 404
        elapsed = int((time.time() - t0) * 1000)

        self._record("verify_chat_share_revoked", passed, elapsed, proof={
            "http_status": resp.status_code,
            "expected_status": 404,
            "response_body": resp.text[:200] if not passed else "404 as expected",
        })
        return passed

    # ------------------------------------------------------------------
    # Step 20-21: Cleanup
    # ------------------------------------------------------------------

    def step_cleanup(self) -> bool:
        """Delete uploaded doc and custom workflows."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 20-21: Cleanup")
        log.info('#' * 72)

        t0 = time.time()
        deleted_docs = 0
        deleted_wfs = 0
        deleted_sessions = 0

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

        # Delete chat session
        if self.chat_session_id:
            try:
                resp = self.session.delete(f"{self.base_url}/chat/sessions/{self.chat_session_id}")
                if resp.status_code in (200, 204):
                    deleted_sessions += 1
                    log.info(f"  Deleted chat session: {self.chat_session_id}")
                else:
                    log.info(f"  Failed to delete chat session {self.chat_session_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.info(f"  Error deleting chat session: {e}")

        elapsed = int((time.time() - t0) * 1000)
        self._record("cleanup", True, elapsed, proof={
            "deleted_documents": deleted_docs,
            "deleted_custom_workflows": deleted_wfs,
            "deleted_chat_sessions": deleted_sessions,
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
            "agent": "sharing_and_export",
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

        filename = f"sharing_export_report_{self.env}_{ts}.json"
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
<title>Sharing &amp; Export E2E Report -- {_html_escape(self.env)} -- {ts}</title>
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

  .section-group {{ margin: 10px 0 4px; padding: 6px 12px; background: #eef2ff; border-radius: 8px; font-size: 12px; font-weight: 600; color: #4338ca; }}

  details {{ margin: 14px 0; }}
  summary {{ cursor: pointer; font-weight: 600; font-size: 14px; padding: 8px 12px; background: #f1f5f9; border-radius: 8px; }}
  details pre {{ background: #1e293b; color: #e2e8f0; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 11px; white-space: pre-wrap; word-break: break-word; margin-top: 6px; }}

  .error-text {{ color: #dc2626; font-size: 12px; margin-top: 4px; }}
  .proof-pill {{ display: inline-block; padding: 2px 8px; border-radius: 10px; font-size: 10px; font-weight: 600; background: #f0f9ff; color: #0369a1; border: 1px solid #bae6fd; margin: 2px; }}
</style>
</head>
<body>
<div class="container">
<h1>Sharing &amp; Export E2E Test Report</h1>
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

        # Section group labels for visual separation
        step_groups = {
            "auth": "Setup",
            "upload_test_doc": "Setup",
            "generate_and_run": "Setup",
            "create_workflow_share": "Workflow Sharing",
            "access_shared_workflow": "Workflow Sharing",
            "export_pdf_authenticated": "Workflow Export (Auth)",
            "export_csv_authenticated": "Workflow Export (Auth)",
            "export_pdf_public": "Workflow Export (Public)",
            "export_csv_public": "Workflow Export (Public)",
            "export_pptx_public": "Workflow Export (Public)",
            "revoke_workflow_share": "Workflow Share Lifecycle",
            "verify_workflow_share_revoked": "Workflow Share Lifecycle",
            "create_chat_session": "Chat Sharing",
            "send_chat_message": "Chat Sharing",
            "create_chat_share": "Chat Sharing",
            "access_shared_chat": "Chat Sharing",
            "verify_chat_privacy": "Chat Privacy",
            "revoke_chat_share": "Chat Share Lifecycle",
            "verify_chat_share_revoked": "Chat Share Lifecycle",
            "cleanup": "Cleanup",
        }

        # Steps table
        html.append('<h2>Test Steps</h2>')
        html.append('<table class="step-table"><thead><tr>')
        html.append('<th>#</th><th>Step</th><th>Status</th><th>Duration</th><th>Details</th>')
        html.append('</tr></thead><tbody>')

        last_group = ""
        for i, r in enumerate(self.results, 1):
            step_name = r["step"]
            current_group = step_groups.get(step_name, "")

            # Insert section group header if group changed
            if current_group and current_group != last_group:
                html.append(
                    f'<tr><td colspan="5"><div class="section-group">{_html_escape(current_group)}</div></td></tr>'
                )
                last_group = current_group

            row_class = "pass" if r["passed"] else "fail"
            badge_class = "pass" if r["passed"] else "fail"
            badge_text = "PASS" if r["passed"] else "FAIL"
            duration_str = f'{r["duration_ms"]}ms'
            proof = r.get("proof", {})

            # Build details column
            details_parts: List[str] = []

            # Show key proof items as pills
            pill_keys = [
                "share_token", "file_size_bytes", "csv_line_count",
                "message_count", "actual_messages", "http_status",
                "content_type", "section_count",
            ]
            for pk in pill_keys:
                val = proof.get(pk)
                if val is not None:
                    label = pk.replace("_", " ").title()
                    display_val = str(val)
                    if pk == "share_token" and len(display_val) > 12:
                        display_val = display_val[:12] + "..."
                    details_parts.append(f'<span class="proof-pill">{_html_escape(label)}: {_html_escape(display_val)}</span>')

            # Show error
            error = r.get("error")
            if error:
                details_parts.append(f'<div class="error-text">{_html_escape(str(error)[:200])}</div>')

            details_html = " ".join(details_parts) if details_parts else "-"

            html.append(
                f'<tr class="{row_class}">'
                f'<td>{i}</td>'
                f'<td><strong>{_html_escape(step_name)}</strong></td>'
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

        filename = f"sharing_export_report_{self.env}_{ts}.html"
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
        log.info("SHARING & EXPORT E2E TEST SUMMARY")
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

        # Step 2: Upload test document
        if not self.step_upload_test_doc():
            self.step_cleanup()
            return self._print_summary()

        # Step 3: Generate and run workflow
        if not self.step_generate_and_run():
            self.step_cleanup()
            return self._print_summary()

        # === Workflow Sharing + Export ===

        # Step 4: Create workflow share link
        share_created = self.step_create_workflow_share()

        if share_created:
            # Step 5: Access shared link (public)
            self.step_access_shared_workflow()

            # Step 6: Export PDF (authenticated)
            self.step_export_pdf_authenticated()

            # Step 7: Export CSV (authenticated)
            self.step_export_csv_authenticated()

            # Step 8: Export PDF (public via share)
            self.step_export_pdf_public()

            # Step 9: Export CSV (public via share)
            self.step_export_csv_public()

            # Step 10: Export PPTX (public via share)
            self.step_export_pptx_public()

            # Step 11: Revoke workflow share
            self.step_revoke_workflow_share()

            # Step 12: Verify revoked
            self.step_verify_workflow_share_revoked()
        else:
            log.info("  Skipping workflow share steps (share creation failed)")

        # === Chat Sharing ===

        # Step 13: Create chat session
        chat_created = self.step_create_chat_session()

        if chat_created:
            # Step 14: Send chat message
            msg_sent = self.step_send_chat_message()

            if msg_sent:
                # Step 15: Create chat share link
                chat_shared = self.step_create_chat_share()

                if chat_shared:
                    # Step 16: Access chat share (public)
                    self.step_access_shared_chat()

                    # Step 17: Verify privacy
                    self.step_verify_chat_privacy()

                    # Step 18: Revoke chat share
                    self.step_revoke_chat_share()

                    # Step 19: Verify chat share revoked
                    self.step_verify_chat_share_revoked()
                else:
                    log.info("  Skipping chat share verification steps (share creation failed)")
            else:
                log.info("  Skipping chat share steps (message send failed)")
        else:
            log.info("  Skipping chat steps (session creation failed)")

        # === Cleanup ===

        # Step 20-21: Cleanup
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
        description="Leepi.ai -- Sharing & Export E2E Test Agent"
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
    log.info(f"Leepi.ai -- Sharing & Export E2E Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Target:      {base_url}")
    log.info(f"{'=' * 72}")

    agent = SharingAndExportTestAgent(base_url=base_url, env=args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
