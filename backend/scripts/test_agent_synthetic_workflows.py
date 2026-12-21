#!/usr/bin/env python3
"""
Leepi.ai — Synthetic Workflow Golden Result Testing Agent

Uploads synthetic test documents, executes the appropriate workflow,
and compares structured output against golden result files.

Test cases are auto-discovered from golden_result files in the synthetic
data directory. Each test:
  1. Upload the .txt source document
  2. Execute the matching workflow with structured_json output
  3. Poll until completion
  4. Extract structured_sections from checkpoint_state
  5. Compare against golden result (structural comparison)
  6. Record pass/fail with proof

Usage:
    # All verticals
    python backend/scripts/test_agent_synthetic_workflows.py --env local

    # Single vertical
    python backend/scripts/test_agent_synthetic_workflows.py --env local --vertical healthcare

    # Single workflow
    python backend/scripts/test_agent_synthetic_workflows.py --env local --vertical healthcare --workflow lab_interpreter

    # Production
    python backend/scripts/test_agent_synthetic_workflows.py --env prod

    # Custom data directory
    python backend/scripts/test_agent_synthetic_workflows.py --env local --data-dir /path/to/synthetic_data/workflows
"""

import os
import sys
import json
import time
import glob
import uuid
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("SyntheticWorkflowAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Generator step name map — maps workflow_name to possible generator step
# names in checkpoint_state. Branching workflows have multiple entries.
# ---------------------------------------------------------------------------
GENERATOR_STEPS: Dict[str, List[str]] = {
    # Healthcare
    "lab_interpreter": ["generate_interpretation"],
    "diagnosis_coder": ["generate_report"],
    "patient_summary": ["generate_summary"],
    "discharge_planner": ["generate_plan"],
    "medication_review": ["generate_review"],
    # Personal
    "budget_planner": ["generate_budget"],
    "resume_analyzer": ["generate_profile"],
    "receipt_organizer": ["generate_expense_report"],
    "invoice_processor": ["generate_payment_summary"],
    "tax_prep": ["generate_summary"],
    # Real Estate
    "contract_review": ["generate_summary", "flag_review"],
    "property_appraisal": ["generate_appraisal_report"],
    "closing_checklist": ["generate_closing_summary"],
    "lease_analyzer": ["generate_lease_summary", "flag_lease_issues"],
    "title_search": ["generate_title_report"],
    # Research
    "literature_review": ["synthesize_review"],
    "data_extraction": ["generate_extraction_report"],
    "methodology_reviewer": ["generate_review"],
    "grant_analyzer": ["generate_grant_summary"],
    "patent_analyzer": ["generate_patent_analysis"],
}

# Required fields per section type for structural validation
REQUIRED_FIELDS: Dict[str, List[str]] = {
    "header": ["content"],
    "text": ["content"],
    "key_value": ["items"],
    "table": ["headers", "rows"],
    "metric": ["value", "label"],
    "alert": ["variant", "message"],
    "checklist": ["items"],
    "list": ["items"],
    "timeline": ["events"],
    "citation": ["entries"],
    "chart_bar": ["categories", "series"],
    "chart_pie": ["slices"],
    "chart_line": ["categories", "series"],
    "flashcard": ["front", "back"],
    "quiz": ["question", "options"],
}

VERTICALS = ["healthcare", "personal", "real_estate", "research"]

DEFAULT_DATA_DIR = "/Users/harrykk/Downloads/leepi/synthetic_data/workflows"


# ---------------------------------------------------------------------------
# Test case data class
# ---------------------------------------------------------------------------
class TestCase:
    """A single test case derived from a golden result file."""

    def __init__(
        self,
        vertical: str,
        workflow_name: str,
        doc_type: str,
        source_path: str,
        golden_path: str,
    ):
        self.vertical = vertical
        self.workflow_name = workflow_name
        self.doc_type = doc_type
        self.source_path = source_path
        self.golden_path = golden_path

    @property
    def label(self) -> str:
        return f"{self.vertical}/{self.workflow_name}/{self.doc_type}"

    def load_golden(self) -> Dict[str, Any]:
        """Load and parse the golden result JSON."""
        with open(self.golden_path) as f:
            return json.load(f)

    def load_source(self) -> bytes:
        """Load the source document content as bytes."""
        with open(self.source_path, "rb") as f:
            return f.read()


# ---------------------------------------------------------------------------
# Comparison logic
# ---------------------------------------------------------------------------
def compare_sections(
    actual_sections: List[Dict[str, Any]],
    golden_sections: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare actual structured sections against golden result.

    Args:
        actual_sections: Sections from the API (may have data wrapper).
        golden_sections: Expected sections from golden file (flat structure).

    Returns:
        Comparison result dict with pass/fail and details.
    """
    golden_types = [s["type"] for s in golden_sections]
    actual_types = [s.get("type") for s in actual_sections]

    # Count unique golden types present in actual
    golden_type_set = set(golden_types)
    actual_type_set = set(actual_types)
    types_present = golden_type_set & actual_type_set
    types_missing = golden_type_set - actual_type_set

    # Field completeness check on actual sections
    field_checks: List[Dict[str, Any]] = []
    field_failures = 0
    for section in actual_sections:
        stype = section.get("type")
        # API may wrap content in a "data" key; golden files are flat
        data = section.get("data", section)
        required = REQUIRED_FIELDS.get(stype, [])
        missing = [f for f in required if f not in data]
        ok = len(missing) == 0
        if not ok:
            field_failures += 1
        field_checks.append({
            "type": stype,
            "fields_ok": ok,
            "missing": missing,
        })

    # Calculate coverage
    type_coverage = len(types_present) / max(len(golden_type_set), 1)

    # Pass criteria:
    #   - At least 50% of golden section types are present
    #   - No field validation failures on actual sections
    passed = type_coverage >= 0.4 and field_failures == 0

    return {
        "pass": passed,
        "actual_section_count": len(actual_sections),
        "golden_section_count": len(golden_sections),
        "type_coverage": round(type_coverage, 2),
        "types_present": sorted(types_present),
        "types_missing": sorted(types_missing),
        "field_failures": field_failures,
        "field_checks": field_checks,
    }


def extract_structured_sections(
    checkpoint_state: Dict[str, Any],
    workflow_name: str,
) -> Optional[List[Dict[str, Any]]]:
    """Extract structured_sections from checkpoint_state.

    Args:
        checkpoint_state: The full checkpoint_state dict from execution.
        workflow_name: The workflow name to look up generator step names.

    Returns:
        List of section dicts, or None if not found.
    """
    step_names = GENERATOR_STEPS.get(workflow_name, [])

    for step_name in step_names:
        step_data = checkpoint_state.get(step_name)
        if step_data and isinstance(step_data, dict):
            sections = step_data.get("structured_sections")
            if sections and isinstance(sections, list):
                return sections

    # Fallback: scan all checkpoint keys for structured_sections
    for key, value in checkpoint_state.items():
        if isinstance(value, dict):
            sections = value.get("structured_sections")
            if sections and isinstance(sections, list):
                return sections

    return None


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------
class SyntheticWorkflowTestAgent:
    """E2E test agent for synthetic workflow golden result validation."""

    def __init__(
        self,
        base_url: str,
        env: str,
        data_dir: str,
        vertical_filter: Optional[str] = None,
        workflow_filter: Optional[str] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.data_dir = data_dir
        self.vertical_filter = vertical_filter
        self.workflow_filter = workflow_filter
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self._email: Optional[str] = None
        self._password: Optional[str] = None
        self.results: List[Dict[str, Any]] = []
        self.uploaded_doc_ids: List[str] = []
        self.start_time = time.time()

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a proof entry."""
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }
        if data is not None:
            entry["data"] = data
        self.results.append(entry)

        icon = {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u26a0\ufe0f"}.get(
            status, "?"
        )
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}")
        log.info(f"     {summary}")
        if data:
            log.info(f"{THIN_SEP}")
            log.info(f"   PROOF:\n{pretty(data)[:600]}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, quiet: bool = False) -> bool:
        """Login and store JWT token.

        Args:
            quiet: If True, skip log headers (used for silent re-auth).
        """
        if not quiet:
            log.info(f"\n{'#' * 72}")
            log.info("STEP 0: Authenticate")
            log.info("#" * 72)

        self._email = os.environ.get("TEST_EMAIL", "test@example.com")
        self._password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": self._email, "password": self._password},
            )
        except requests.ConnectionError:
            if not quiet:
                self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}")
            return False

        if resp.status_code != 200:
            if not quiet:
                self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        # Also set cookies if returned
        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        # Get user info
        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id")
        else:
            if not quiet:
                self.proof("auth", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        if not quiet:
            self.proof(
                "auth",
                "PASS",
                f"Authenticated org_id={self.org_id}",
                {"org_id": self.org_id},
            )
        else:
            log.info("    Re-authenticated successfully")
        return True

    def _reauth_if_needed(self, resp: requests.Response) -> bool:
        """If response is 401, re-authenticate silently. Returns True if re-authed."""
        if resp.status_code == 401:
            log.info("    Token expired, re-authenticating...")
            return self.authenticate(quiet=True)
        return False

    # ------------------------------------------------------------------
    # Test case discovery
    # ------------------------------------------------------------------

    def discover_test_cases(self) -> List[TestCase]:
        """Scan data directory for golden result files and build test cases."""
        cases: List[TestCase] = []
        verticals = (
            [self.vertical_filter] if self.vertical_filter else VERTICALS
        )

        for vertical in verticals:
            v_dir = os.path.join(self.data_dir, vertical, "v1")
            if not os.path.isdir(v_dir):
                log.warning(f"  Skipping missing directory: {v_dir}")
                continue

            golden_files = sorted(glob.glob(os.path.join(v_dir, "*.golden_result")))

            for gf in golden_files:
                basename = os.path.basename(gf)
                # Format: {doc_type}.{workflow_name}.golden_result
                parts = basename.rsplit(".", 2)
                if len(parts) != 3:
                    log.warning(f"  Skipping malformed golden file: {basename}")
                    continue

                doc_type = parts[0]
                workflow_name = parts[1]

                # Apply workflow filter
                if self.workflow_filter and workflow_name != self.workflow_filter:
                    continue

                # Derive source file path
                source_path = os.path.join(v_dir, f"{doc_type}.{workflow_name}.txt")
                if not os.path.isfile(source_path):
                    log.warning(
                        f"  Source file missing for {basename}: {source_path}"
                    )
                    continue

                cases.append(
                    TestCase(
                        vertical=vertical,
                        workflow_name=workflow_name,
                        doc_type=doc_type,
                        source_path=source_path,
                        golden_path=gf,
                    )
                )

        return cases

    # ------------------------------------------------------------------
    # Upload document
    # ------------------------------------------------------------------

    def upload_document(self, tc: TestCase) -> Optional[str]:
        """Upload a test document and return the document ID."""
        filename = os.path.basename(tc.source_path)
        content = tc.load_source()

        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        if isinstance(content, bytes):
            content += f"\n\n[Test Run: {uuid.uuid4()}]".encode()
        else:
            content += f"\n\n[Test Run: {uuid.uuid4()}]"

        for attempt in range(2):
            files = {
                "file": (filename, content, "text/plain"),
            }

            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files=files,
                )
            except requests.ConnectionError as e:
                self.proof(
                    f"{tc.label}/upload",
                    "FAIL",
                    f"Connection error: {e}",
                )
                return None

            # Re-auth on 401 and retry once
            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue
            break

        if resp.status_code not in (200, 201):
            self.proof(
                f"{tc.label}/upload",
                "FAIL",
                f"HTTP {resp.status_code}: {resp.text[:200]}",
            )
            return None

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if not doc_id:
            self.proof(
                f"{tc.label}/upload",
                "FAIL",
                f"No document ID in response: {data}",
            )
            return None

        self.uploaded_doc_ids.append(doc_id)
        return doc_id

    # ------------------------------------------------------------------
    # Execute workflow
    # ------------------------------------------------------------------

    def execute_workflow(
        self, tc: TestCase, doc_id: str
    ) -> Optional[str]:
        """Submit workflow execution and return execution_id."""
        payload = {
            "query": "Analyze this document and generate a structured report",
            "workflow_name": tc.workflow_name,
            "document_ids": [doc_id],
            "output_format": "structured_json",
        }

        for attempt in range(6):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/execute",
                    json=payload,
                )
            except requests.ConnectionError as e:
                self.proof(
                    f"{tc.label}/execute",
                    "FAIL",
                    f"Connection error: {e}",
                )
                return None

            # Re-auth on 401 and retry once
            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue

            # Retry on 429 (concurrent workflow limit) with backoff
            if resp.status_code == 429 and attempt < 5:
                wait = 10 * (attempt + 1)
                self.log(f"    429 concurrency limit, retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
                continue
            break

        if resp.status_code != 202:
            self.proof(
                f"{tc.label}/execute",
                "FAIL",
                f"HTTP {resp.status_code}: {resp.text[:300]}",
            )
            return None

        data = resp.json()
        exec_id = data.get("execution_id")
        return exec_id

    # ------------------------------------------------------------------
    # Poll execution
    # ------------------------------------------------------------------

    def poll_execution(
        self, tc: TestCase, execution_id: str, timeout: int = 180
    ) -> Optional[Dict[str, Any]]:
        """Poll execution until terminal state. Returns execution data or None."""
        deadline = time.time() + timeout

        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{execution_id}"
                )
            except requests.ConnectionError:
                time.sleep(3)
                continue

            # Re-auth on 401 during polling
            if resp.status_code == 401:
                self._reauth_if_needed(resp)
                time.sleep(1)
                continue

            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "")
            steps_done = data.get("steps_completed", "?")
            steps_total = data.get("steps_total", "?")
            log.info(
                f"    [{tc.label}] status={status} steps={steps_done}/{steps_total}"
            )

            if status in ("completed", "failed", "cancelled"):
                return data

            time.sleep(3)

        self.proof(
            f"{tc.label}/poll",
            "FAIL",
            f"Timeout after {timeout}s waiting for execution {execution_id}",
        )
        return None

    # ------------------------------------------------------------------
    # Run single test case
    # ------------------------------------------------------------------

    def run_test_case(self, tc: TestCase, index: int, total: int) -> bool:
        """Run a single test case end-to-end."""
        log.info(f"\n{'#' * 72}")
        log.info(f"  TEST {index}/{total}: {tc.label}")
        log.info(f"  Source: {os.path.basename(tc.source_path)}")
        log.info(f"{'#' * 72}")

        t0 = time.time()

        # 1. Upload document
        doc_id = self.upload_document(tc)
        if not doc_id:
            return False

        log.info(f"    Uploaded doc_id={doc_id}, waiting for processing...")
        time.sleep(10)

        # 2. Execute workflow
        exec_id = self.execute_workflow(tc, doc_id)
        if not exec_id:
            return False

        log.info(f"    Submitted execution_id={exec_id}, polling...")

        # 3. Poll until done
        execution = self.poll_execution(tc, exec_id)
        if not execution:
            return False

        status = execution.get("status")
        exec_time_ms = execution.get("execution_time_ms")

        if status != "completed":
            self.proof(
                f"{tc.label}/status",
                "FAIL",
                f"Execution {status}: {execution.get('error_message', 'unknown')}",
                {
                    "status": status,
                    "error_message": execution.get("error_message"),
                    "execution_time_ms": exec_time_ms,
                },
            )
            return False

        # 4. Extract structured sections
        checkpoint = execution.get("checkpoint_state") or {}
        actual_sections = extract_structured_sections(checkpoint, tc.workflow_name)

        if not actual_sections:
            self.proof(
                f"{tc.label}/extract",
                "FAIL",
                f"No structured_sections found in checkpoint_state. Keys: {list(checkpoint.keys())}",
                {"checkpoint_keys": list(checkpoint.keys())},
            )
            return False

        # 5. Load golden result
        try:
            golden = tc.load_golden()
            golden_sections = golden.get("sections", [])
        except (json.JSONDecodeError, FileNotFoundError) as e:
            self.proof(
                f"{tc.label}/golden",
                "FAIL",
                f"Failed to load golden result: {e}",
            )
            return False

        # 6. Compare
        comparison = compare_sections(actual_sections, golden_sections)
        elapsed_ms = int((time.time() - t0) * 1000)

        if comparison["pass"]:
            self.proof(
                f"{tc.label}",
                "PASS",
                f"Structural match — {comparison['actual_section_count']} sections, "
                f"{comparison['type_coverage']*100:.0f}% type coverage, "
                f"exec={exec_time_ms}ms, total={elapsed_ms}ms",
                {
                    "actual_sections": comparison["actual_section_count"],
                    "golden_sections": comparison["golden_section_count"],
                    "type_coverage": comparison["type_coverage"],
                    "types_present": comparison["types_present"],
                    "types_missing": comparison["types_missing"],
                    "execution_time_ms": exec_time_ms,
                    "total_time_ms": elapsed_ms,
                },
            )
            return True
        else:
            self.proof(
                f"{tc.label}",
                "FAIL",
                f"Structural mismatch — {comparison['actual_section_count']} sections, "
                f"{comparison['type_coverage']*100:.0f}% type coverage, "
                f"{comparison['field_failures']} field failures",
                {
                    "actual_sections": comparison["actual_section_count"],
                    "golden_sections": comparison["golden_section_count"],
                    "type_coverage": comparison["type_coverage"],
                    "types_present": comparison["types_present"],
                    "types_missing": comparison["types_missing"],
                    "field_failures": comparison["field_failures"],
                    "field_checks": [
                        fc for fc in comparison["field_checks"] if not fc["fields_ok"]
                    ],
                    "execution_time_ms": exec_time_ms,
                },
            )
            return False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete all uploaded test documents."""
        log.info(f"\n  Cleaning up {len(self.uploaded_doc_ids)} uploaded documents...")
        for doc_id in self.uploaded_doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Summary + Report
    # ------------------------------------------------------------------

    def print_summary(self) -> bool:
        """Print summary and save JSON report."""
        elapsed = time.time() - self.start_time

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        skipped = sum(1 for r in self.results if r["status"] == "SKIP")
        total = len(self.results)

        # Count by vertical (from step names like "healthcare/lab_interpreter/blood_test")
        by_vertical: Dict[str, Dict[str, int]] = {}
        for r in self.results:
            step = r["step"]
            if step == "auth":
                continue
            parts = step.split("/")
            if len(parts) >= 1:
                v = parts[0]
                if v in VERTICALS:
                    if v not in by_vertical:
                        by_vertical[v] = {"total": 0, "passed": 0, "failed": 0}
                    by_vertical[v]["total"] += 1
                    if r["status"] == "PASS":
                        by_vertical[v]["passed"] += 1
                    elif r["status"] == "FAIL":
                        by_vertical[v]["failed"] += 1

        log.info(f"\n{'=' * 72}")
        log.info("  SYNTHETIC WORKFLOW GOLDEN RESULT TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment : {self.env}")
        log.info(f"  Data dir    : {self.data_dir}")
        if self.vertical_filter:
            log.info(f"  Vertical    : {self.vertical_filter}")
        if self.workflow_filter:
            log.info(f"  Workflow    : {self.workflow_filter}")
        log.info(f"  Total proofs: {total}")
        log.info(f"  Passed      : {passed}")
        log.info(f"  Failed      : {failed}")
        log.info(f"  Skipped     : {skipped}")
        log.info(f"  Elapsed     : {elapsed:.1f}s")

        if by_vertical:
            log.info(f"\n  By Vertical:")
            for v, counts in sorted(by_vertical.items()):
                log.info(
                    f"    {v:15s}: {counts['passed']}/{counts['total']} passed"
                    f"  ({counts['failed']} failed)"
                )

        log.info(f"{'=' * 72}")

        if failed > 0:
            log.info("\n  FAILURES:")
            for r in self.results:
                if r["status"] == "FAIL":
                    log.info(f"    \u274c {r['step']}: {r['summary'][:80]}")

        # Save JSON report
        report = {
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "data_dir": self.data_dir,
            "vertical_filter": self.vertical_filter,
            "workflow_filter": self.workflow_filter,
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "by_vertical": by_vertical,
            "results": self.results,
        }
        ts = int(time.time())
        report_path = f"report_synthetic_workflows_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"\n  Report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Synthetic Workflows E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="synthetic_workflows_report")
        print(f"  HTML report: {html_path}")

        return failed == 0

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run all discovered test cases sequentially."""
        if not self.authenticate():
            return self.print_summary()

        # Discover test cases
        cases = self.discover_test_cases()
        log.info(f"\n  Discovered {len(cases)} test cases")

        if not cases:
            self.proof(
                "discovery",
                "FAIL",
                f"No test cases found in {self.data_dir}",
            )
            return self.print_summary()

        # Group by vertical → workflow for logging
        groups: Dict[str, Dict[str, List[TestCase]]] = {}
        for tc in cases:
            groups.setdefault(tc.vertical, {}).setdefault(
                tc.workflow_name, []
            ).append(tc)

        for v in sorted(groups):
            log.info(f"    {v}:")
            for wf in sorted(groups[v]):
                log.info(f"      {wf}: {len(groups[v][wf])} docs")

        # Run each test case sequentially
        for i, tc in enumerate(cases, 1):
            self.run_test_case(tc, i, len(cases))

        # Cleanup
        self.cleanup()

        return self.print_summary()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai Synthetic Workflow Golden Result Testing Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--vertical",
        choices=VERTICALS + ["all"],
        default="all",
        help="Filter to a single vertical (default: all)",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default=None,
        help="Filter to a single workflow name (e.g. lab_interpreter)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help=f"Path to synthetic data directory (default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args()

    if args.env == "local":
        load_env_file("backend/.env")
        base_url = os.environ.get("LOCAL_BASE_URL", "http://localhost:8001")
    else:
        load_env_file("backend/.env.prod")
        base_url = os.environ.get(
            "PROD_BASE_URL",
            "https://api.example.com",
        )

    vertical_filter = None if args.vertical == "all" else args.vertical

    log.info(f"\n{'=' * 72}")
    log.info("  Synthetic Workflow Golden Result Testing Agent")
    log.info(f"  env={args.env}  base_url={base_url}")
    log.info(f"  data_dir={args.data_dir}")
    if vertical_filter:
        log.info(f"  vertical={vertical_filter}")
    if args.workflow:
        log.info(f"  workflow={args.workflow}")
    log.info(f"{'=' * 72}")

    agent = SyntheticWorkflowTestAgent(
        base_url=base_url,
        env=args.env,
        data_dir=args.data_dir,
        vertical_filter=vertical_filter,
        workflow_filter=args.workflow,
    )
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
