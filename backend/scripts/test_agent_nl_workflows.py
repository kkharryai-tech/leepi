#!/usr/bin/env python3
"""
Leepi.ai — NL Workflow Generation E2E Integration Testing Agent

Tests the Natural Language → Workflow generation pipeline with PROOF at every step:
  1. Authenticate and get org/user context
  2. Upload a healthcare test document, wait for processing
  3. GENERATE workflow via NL prompt (POST /workflows/generate)
  4. VALIDATE generated definition structure
  5. SAVE as custom workflow (POST /workflows/custom)
  6. EXECUTE the generated workflow with uploaded document
  7. POLL to completion
  8. VERIFY execution result
  9. GENERATE for different verticals (research, real_estate)
  10. NEGATIVE tests (empty prompt, short prompt)
  11. Cleanup (delete docs + custom workflows)
  12. JSON report with all proof entries

Usage:
    python backend/scripts/test_agent_nl_workflows.py --env local
    python backend/scripts/test_agent_nl_workflows.py --env prod
"""

import os
import sys
import json
import time
import uuid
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
log = logging.getLogger("NLWorkflowAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Test Document — Healthcare patient record
# ---------------------------------------------------------------------------

HEALTHCARE_DOC = {
    "filename": "patient_vitals_record.txt",
    "content": """PATIENT VITALS RECORD
Patient: John Anderson
Date of Birth: 1958-07-22
MRN: MRN-2026-99001
Visit Date: 2026-02-10

VITAL SIGNS:
Blood Pressure: 152/94 mmHg (HIGH)
Heart Rate: 82 bpm (Normal)
Temperature: 98.6 F (Normal)
Respiratory Rate: 18 breaths/min (Normal)
SpO2: 97% on room air (Normal)
Weight: 198 lbs
Height: 5'10"
BMI: 28.4 (Overweight)

LABORATORY RESULTS:
- HbA1c: 6.8% (Prediabetes range, target < 5.7%)
- Fasting Glucose: 128 mg/dL (HIGH, reference 70-100)
- Total Cholesterol: 235 mg/dL (HIGH, reference < 200)
- LDL: 148 mg/dL (HIGH, reference < 100)
- HDL: 38 mg/dL (LOW, reference > 40)
- Triglycerides: 195 mg/dL (HIGH, reference < 150)
- Creatinine: 1.1 mg/dL (Normal)
- eGFR: 72 mL/min (Mildly decreased)

CURRENT MEDICATIONS:
1. Lisinopril 10mg PO daily
2. Metformin 500mg PO BID
3. Atorvastatin 20mg PO daily

DIAGNOSES:
1. Essential Hypertension - ICD-10: I10
2. Prediabetes - ICD-10: R73.03
3. Hyperlipidemia - ICD-10: E78.5
""",
}

# ---------------------------------------------------------------------------
# NL Prompts for different verticals
# ---------------------------------------------------------------------------

NL_PROMPTS = {
    "healthcare": (
        "Analyze this patient record, extract vital signs and medications, "
        "cross-reference medications against the FDA drug database, "
        "and generate a clinical summary report"
    ),
    "research": (
        "Review research papers, extract key findings and methodology, "
        "and generate a structured literature review"
    ),
    "real_estate": (
        "Analyze property documents, extract key terms and financial details, "
        "check compliance against real estate regulations, "
        "and generate a property assessment report"
    ),
}


class NLWorkflowTestAgent:
    """E2E integration test agent for NL workflow generation + execution."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_ids: List[str] = []
        self.custom_workflow_ids: List[str] = []
        self.execution_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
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

        icon = {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u26a0\ufe0f"}.get(status, "?")
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}")
        log.info(f"     {summary}")
        if data:
            log.info(f"{THIN_SEP}")
            log.info(f"   PROOF:\n{pretty(data)[:500]}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 0: Authenticate
    # ------------------------------------------------------------------

    def authenticate(self) -> bool:
        """Login and store JWT token."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 0: Authenticate")
        log.info('#' * 72)

        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError:
            self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}")
            return False

        if resp.status_code != 200:
            self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id")
            self.user_id = me.get("id") or me.get("user_id")
        else:
            self.proof("auth", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        self.proof("auth", "PASS", f"Authenticated org_id={self.org_id}", {
            "org_id": self.org_id,
            "user_id": self.user_id,
        })
        return True

    # ------------------------------------------------------------------
    # Step 1: Upload document
    # ------------------------------------------------------------------

    def upload_document(self) -> bool:
        """Upload a healthcare test document."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 1: Upload Healthcare Document")
        log.info('#' * 72)

        doc = HEALTHCARE_DOC
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        content = doc["content"] + f"\n\n[Test Run: {uuid.uuid4()}]"
        files = {
            "file": (doc["filename"], content.encode(), "text/plain"),
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/documents",
                files=files,
            )
        except requests.ConnectionError as e:
            self.proof("upload", "FAIL", f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self.proof("upload", "FAIL", f"HTTP {resp.status_code}: {resp.text[:200]}")
            return False

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if not doc_id:
            self.proof("upload", "FAIL", f"No document ID in response: {data}")
            return False

        self.doc_ids.append(doc_id)
        self.proof("upload", "PASS", f"Uploaded doc_id={doc_id}", {
            "doc_id": doc_id,
            "filename": doc["filename"],
        })

        log.info("  Waiting for document processing...")
        time.sleep(10)
        return True

    # ------------------------------------------------------------------
    # Step 2: Generate workflow via NL prompt
    # ------------------------------------------------------------------

    def test_generate_healthcare(self) -> bool:
        """POST /workflows/generate with healthcare prompt."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Generate Healthcare Workflow via NL Prompt")
        log.info('#' * 72)

        prompt = NL_PROMPTS["healthcare"]
        t0 = time.time()

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/generate",
                json={"prompt": prompt, "vertical_hint": "healthcare"},
            )
        except requests.ConnectionError as e:
            self.proof("generate_healthcare", "FAIL", f"Connection error: {e}")
            return False

        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self.proof("generate_healthcare", "FAIL",
                        f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        definition = data.get("definition")
        reasoning = data.get("reasoning", "")
        validation = data.get("validation", {})

        if not definition:
            self.proof("generate_healthcare", "FAIL", "No definition in response")
            return False

        # Validate structure
        steps = definition.get("steps", [])
        valid_agents = {"classifier", "extractor", "cross_referencer", "checklist", "generator", "retriever"}
        agent_types_used = [s.get("agent") for s in steps]
        all_valid = all(a in valid_agents for a in agent_types_used)
        has_generator = any(a == "generator" for a in agent_types_used)

        if not all_valid:
            self.proof("generate_healthcare", "FAIL",
                        f"Invalid agent types: {agent_types_used}")
            return False

        if not has_generator:
            self.proof("generate_healthcare", "FAIL", "No generator step in workflow")
            return False

        self._generated_definition = definition

        self.proof("generate_healthcare", "PASS",
                    f"Generated {len(steps)}-step workflow in {elapsed_ms}ms", {
                        "name": definition.get("name"),
                        "vertical": definition.get("vertical"),
                        "steps": agent_types_used,
                        "validation": validation,
                        "reasoning_preview": reasoning[:200],
                        "latency_ms": elapsed_ms,
                    })
        return True

    # ------------------------------------------------------------------
    # Step 3: Validate definition structure
    # ------------------------------------------------------------------

    def test_validate_definition(self) -> bool:
        """Verify generated definition has valid schema."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: Validate Generated Definition Structure")
        log.info('#' * 72)

        defn = getattr(self, "_generated_definition", None)
        if not defn:
            self.proof("validate_definition", "SKIP", "No definition to validate")
            return False

        required_fields = ["name", "vertical", "steps"]
        missing = [f for f in required_fields if f not in defn]
        if missing:
            self.proof("validate_definition", "FAIL", f"Missing fields: {missing}")
            return False

        steps = defn["steps"]
        step_names = [s.get("name") for s in steps]
        if len(set(step_names)) != len(step_names):
            self.proof("validate_definition", "FAIL",
                        f"Duplicate step names: {step_names}")
            return False

        if not (1 <= len(steps) <= 10):
            self.proof("validate_definition", "FAIL",
                        f"Step count out of range: {len(steps)}")
            return False

        self.proof("validate_definition", "PASS",
                    f"Valid definition: {len(steps)} steps, unique names", {
                        "step_names": step_names,
                        "vertical": defn["vertical"],
                    })
        return True

    # ------------------------------------------------------------------
    # Step 4: Save as custom workflow
    # ------------------------------------------------------------------

    def test_save_as_custom(self) -> bool:
        """POST /workflows/custom with generated definition."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 4: Save Generated Workflow as Custom")
        log.info('#' * 72)

        defn = getattr(self, "_generated_definition", None)
        if not defn:
            self.proof("save_custom", "SKIP", "No definition to save")
            return False

        uid = uuid.uuid4().hex[:8]
        name = f"nlgen_{defn.get('name', 'test')}_{uid}"

        payload = {
            "name": name,
            "vertical": defn.get("vertical", "personal"),
            "description": f"NL-generated: {defn.get('description', '')}",
            "definition": defn,
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/custom",
                json=payload,
            )
        except requests.ConnectionError as e:
            self.proof("save_custom", "FAIL", f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201):
            self.proof("save_custom", "FAIL",
                        f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        wf_id = data.get("id")
        if wf_id:
            self.custom_workflow_ids.append(wf_id)
        self._saved_workflow_name = name

        self.proof("save_custom", "PASS", f"Saved as custom: {name}", {
            "workflow_id": wf_id,
            "name": name,
        })
        return True

    # ------------------------------------------------------------------
    # Step 5: Execute the generated workflow
    # ------------------------------------------------------------------

    def test_execute(self) -> bool:
        """POST /workflows/execute with the NL-generated workflow."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 5: Execute Generated Workflow")
        log.info('#' * 72)

        name = getattr(self, "_saved_workflow_name", None)
        if not name:
            self.proof("execute", "SKIP", "No saved workflow to execute")
            return False

        payload = {
            "query": "Analyze the patient vitals and medications",
            "workflow_name": name,
            "document_ids": self.doc_ids,
        }

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/execute",
                json=payload,
            )
        except requests.ConnectionError as e:
            self.proof("execute", "FAIL", f"Connection error: {e}")
            return False

        if resp.status_code not in (200, 201, 202):
            self.proof("execute", "FAIL",
                        f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        exec_id = data.get("execution_id") or data.get("id")
        if not exec_id:
            self.proof("execute", "FAIL", "No execution ID in response")
            return False

        self.execution_ids.append(exec_id)
        self.proof("execute", "PASS", f"Execution started: {exec_id}", {
            "execution_id": exec_id,
            "workflow_name": name,
        })
        return True

    # ------------------------------------------------------------------
    # Step 6: Poll for completion
    # ------------------------------------------------------------------

    def test_poll_completion(self) -> bool:
        """Poll execution until completed/failed (180s timeout)."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 6: Poll Execution to Completion")
        log.info('#' * 72)

        if not self.execution_ids:
            self.proof("poll", "SKIP", "No execution to poll")
            return False

        exec_id = self.execution_ids[-1]
        deadline = time.time() + 180
        last_status = "unknown"

        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{exec_id}"
                )
                if resp.status_code != 200:
                    time.sleep(3)
                    continue

                data = resp.json()
                last_status = data.get("status", "unknown")
                steps_done = data.get("steps_completed", 0)
                steps_total = data.get("steps_total", 0)

                log.info(f"  Poll: status={last_status} steps={steps_done}/{steps_total}")

                if last_status == "completed":
                    self._execution_result = data
                    self.proof("poll", "PASS",
                                f"Completed: {steps_done}/{steps_total} steps", {
                                    "execution_id": exec_id,
                                    "steps_completed": steps_done,
                                    "steps_total": steps_total,
                                    "execution_time_ms": data.get("execution_time_ms"),
                                })
                    return True

                if last_status in ("failed", "cancelled"):
                    self.proof("poll", "FAIL",
                                f"Execution {last_status}: {data.get('error_message', 'unknown')}")
                    return False

            except Exception as e:
                log.warning(f"  Poll error: {e}")

            time.sleep(3)

        self.proof("poll", "FAIL", f"Timeout after 180s. Last status: {last_status}")
        return False

    # ------------------------------------------------------------------
    # Step 7: Verify execution result
    # ------------------------------------------------------------------

    def test_verify_result(self) -> bool:
        """Verify execution has checkpoint_state with step outputs."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Verify Execution Result")
        log.info('#' * 72)

        data = getattr(self, "_execution_result", None)
        if not data:
            self.proof("verify_result", "SKIP", "No execution result")
            return False

        checkpoint = data.get("checkpoint_state", {})
        if not checkpoint:
            self.proof("verify_result", "FAIL", "Empty checkpoint_state")
            return False

        step_keys = list(checkpoint.keys())
        self.proof("verify_result", "PASS",
                    f"Result has {len(step_keys)} step outputs", {
                        "step_keys": step_keys,
                        "checkpoint_preview": {k: str(v)[:100] for k, v in checkpoint.items()},
                    })
        return True

    # ------------------------------------------------------------------
    # Step 8: Generate for other verticals
    # ------------------------------------------------------------------

    def test_generate_other_verticals(self) -> bool:
        """Generate workflows for research and real_estate verticals."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Generate for Other Verticals")
        log.info('#' * 72)

        passed = 0
        for vertical in ["research", "real_estate"]:
            prompt = NL_PROMPTS[vertical]
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/generate",
                    json={"prompt": prompt, "vertical_hint": vertical},
                )
            except requests.ConnectionError as e:
                self.proof(f"generate_{vertical}", "FAIL", f"Connection error: {e}")
                continue

            if resp.status_code != 200:
                self.proof(f"generate_{vertical}", "FAIL",
                            f"HTTP {resp.status_code}: {resp.text[:200]}")
                continue

            data = resp.json()
            defn = data.get("definition")
            if defn and defn.get("steps"):
                passed += 1
                self.proof(f"generate_{vertical}", "PASS",
                            f"Generated {len(defn['steps'])}-step workflow", {
                                "name": defn.get("name"),
                                "steps": [s.get("agent") for s in defn["steps"]],
                            })
            else:
                self.proof(f"generate_{vertical}", "FAIL", "No definition returned")

        return passed >= 1

    # ------------------------------------------------------------------
    # Step 9: Negative tests
    # ------------------------------------------------------------------

    def test_negative(self) -> bool:
        """Test error cases: short prompt → 422."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 9: Negative Tests")
        log.info('#' * 72)

        passed = 0

        # Short prompt → 422
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/generate",
            json={"prompt": "Hi"},
        )
        if resp.status_code == 422:
            passed += 1
            self.proof("negative_short_prompt", "PASS",
                        f"Short prompt → HTTP 422 as expected")
        else:
            self.proof("negative_short_prompt", "FAIL",
                        f"Expected 422, got {resp.status_code}")

        # Missing prompt → 422
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/generate",
            json={},
        )
        if resp.status_code == 422:
            passed += 1
            self.proof("negative_missing_prompt", "PASS",
                        f"Missing prompt → HTTP 422 as expected")
        else:
            self.proof("negative_missing_prompt", "FAIL",
                        f"Expected 422, got {resp.status_code}")

        return passed >= 1

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete uploaded docs and custom workflows."""
        log.info(f"\n{'#' * 72}")
        log.info("CLEANUP")
        log.info('#' * 72)

        for doc_id in self.doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                log.info(f"  Deleted doc: {doc_id}")
            except Exception:
                pass

        for wf_id in self.custom_workflow_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/workflows/custom/{wf_id}")
                log.info(f"  Deleted custom workflow: {wf_id}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def save_report(self):
        """Save JSON report with all proof entries."""
        elapsed = time.time() - self.start_time
        total = len(self.results)
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        skipped = sum(1 for r in self.results if r["status"] == "SKIP")

        report = {
            "agent": "nl_workflow_generation",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_seconds": round(elapsed, 1),
            "summary": {
                "total": total,
                "passed": passed,
                "failed": failed,
                "skipped": skipped,
            },
            "results": self.results,
        }

        filename = f"report_nl_workflows_{self.env}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filename, "w") as f:
            json.dump(report, f, indent=2, default=str)

        html_path = HTMLReportBuilder(
            title="NL Workflows E2E", env=self.env, base_url=self.base_url, uid=self.user_id or "",
        ).build(results=self.results, output_prefix="nl_workflows_report")
        print(f"  HTML report: {html_path}")

        log.info(f"\n{'#' * 72}")
        log.info("REPORT SUMMARY")
        log.info('#' * 72)
        log.info(f"  Total: {total}  |  PASS: {passed}  |  FAIL: {failed}  |  SKIP: {skipped}")
        log.info(f"  Duration: {elapsed:.1f}s")
        log.info(f"  Report: {filename}")
        log.info('#' * 72)

        return failed == 0

    # ------------------------------------------------------------------
    # Run all
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Execute all test steps in order."""
        if not self.authenticate():
            self.save_report()
            return False

        if not self.upload_document():
            self.cleanup()
            self.save_report()
            return False

        self.test_generate_healthcare()
        self.test_validate_definition()
        self.test_save_as_custom()
        self.test_execute()
        self.test_poll_completion()
        self.test_verify_result()
        self.test_generate_other_verticals()
        self.test_negative()

        self.cleanup()
        return self.save_report()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

ENV_URLS = {
    "local": "http://localhost:8000",
    "docker": "http://localhost:8001",
    "prod": "https://api.example.com",
}


def main():
    parser = argparse.ArgumentParser(description="NL Workflow Generation E2E Test Agent")
    parser.add_argument(
        "--env",
        choices=["local", "docker", "prod"],
        default="local",
        help="Target environment",
    )
    parser.add_argument("--url", default=None, help="Override base URL")
    args = parser.parse_args()

    # Load .env
    load_env_file(".env")
    load_env_file("backend/.env")

    base_url = args.url or ENV_URLS[args.env]
    log.info(f"\n{'=' * 72}")
    log.info(f"NL Workflow Generation E2E Agent — {args.env}")
    log.info(f"Target: {base_url}")
    log.info(f"{'=' * 72}")

    agent = NLWorkflowTestAgent(base_url, args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
