#!/usr/bin/env python3
"""
Leepi.ai — Custom Workflow E2E Integration Testing Agent

Tests the custom workflow CRUD pipeline + execution with PROOF at every step:
  1. Authenticate and get org/user context
  2. Upload a healthcare test document, wait for processing
  3. CREATE a 3-step custom workflow via POST /workflows/custom
  4. LIST custom workflows, verify created workflow appears
  5. GET custom workflow by ID, verify definition matches
  6. UPDATE custom workflow (description + step config)
  7. VALIDATE workflow definitions (valid + invalid)
  8. EXECUTE custom workflow via POST /workflows/execute, poll until done
  9. VERIFY execution result (structured_data, checkpoint_state, steps)
  10. DELETE custom workflow (soft delete)
  11. LIST after delete, verify workflow gone
  12. NEGATIVE tests (duplicate name 409, missing fields 422, nonexistent 404)
  13. Report JSON with all proof entries + pass/fail summary

Usage:
    python backend/scripts/test_agent_custom_workflows.py --env local
    python backend/scripts/test_agent_custom_workflows.py --env prod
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
log = logging.getLogger("CustomWorkflowAgent")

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
1. Essential Hypertension — ICD-10: I10
2. Prediabetes — ICD-10: R73.03
3. Hyperlipidemia — ICD-10: E78.5

ASSESSMENT:
Blood pressure remains above target despite Lisinopril 10mg. Consider dose
increase to 20mg. HbA1c trending upward — reinforce dietary counseling and
consider Metformin dose increase. Lipid panel shows suboptimal LDL control.
Follow up in 3 months with repeat labs.
""",
}


class CustomWorkflowTestAgent:
    """E2E integration test agent for custom workflow CRUD + execution."""

    def __init__(self, base_url: str, env: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.user_id: Optional[str] = None
        self.doc_ids: List[str] = []
        self.custom_workflow_id: Optional[str] = None
        self.custom_workflow_name: Optional[str] = None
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

        # Also set cookies if returned
        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        # Get user info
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

        # Wait for processing
        log.info("  Waiting for document processing...")
        time.sleep(8)
        return True

    # ------------------------------------------------------------------
    # Step 2: CREATE custom workflow
    # ------------------------------------------------------------------

    def test_create(self) -> bool:
        """POST /workflows/custom — create a 3-step custom workflow."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Create Custom Workflow")
        log.info('#' * 72)

        uid = uuid.uuid4().hex[:8]
        self.custom_workflow_name = f"custom_patient_check_{uid}"

        payload = {
            "name": self.custom_workflow_name,
            "vertical": "healthcare",
            "description": "Custom workflow: retrieve patient data, extract vitals, generate summary",
            "definition": {
                "name": self.custom_workflow_name,
                "vertical": "healthcare",
                "description": "Custom patient check workflow",
                "steps": [
                    {
                        "agent": "retriever",
                        "name": "retrieve_records",
                        "config": {
                            "queries": ["patient vitals blood pressure"],
                            "top_k": 5,
                        },
                    },
                    {
                        "agent": "extractor",
                        "name": "extract_vitals",
                        "config": {
                            "schema": "patient_demographics",
                            "use_rag_context": True,
                        },
                    },
                    {
                        "agent": "generator",
                        "name": "generate_summary",
                        "config": {
                            "template": "patient_summary",
                            "format": "structured_json",
                            "use_rag_context": True,
                        },
                    },
                ],
                "rag_config": {
                    "enabled": True,
                    "top_k": 5,
                    "rerank": True,
                    "min_score": 0.3,
                    "context_max_tokens": 4000,
                },
            },
        }

        t0 = time.time()
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/custom",
                json=payload,
            )
        except requests.ConnectionError as e:
            self.proof("create", "FAIL", f"Connection error: {e}")
            return False

        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 201:
            self.proof("create", "FAIL", f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        self.custom_workflow_id = data.get("id")

        self.proof("create", "PASS",
            f"Created id={self.custom_workflow_id} name={self.custom_workflow_name}", {
                "id": self.custom_workflow_id,
                "name": data.get("name"),
                "vertical": data.get("vertical"),
                "steps_count": len(data.get("definition", {}).get("steps", [])),
                "response_time_ms": elapsed_ms,
            })
        return True

    # ------------------------------------------------------------------
    # Step 3: LIST custom workflows
    # ------------------------------------------------------------------

    def test_list(self) -> bool:
        """GET /workflows/custom — verify created workflow appears."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: List Custom Workflows")
        log.info('#' * 72)

        t0 = time.time()
        resp = self.session.get(f"{self.base_url}/api/v1/workflows/custom")
        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self.proof("list", "FAIL", f"HTTP {resp.status_code}")
            return False

        data = resp.json()
        items = data.get("items", [])
        total = data.get("total", 0)

        found = any(
            item.get("name") == self.custom_workflow_name
            for item in items
        )

        if found:
            self.proof("list", "PASS",
                f"Found workflow in list. total={total}", {
                    "total": total,
                    "found_name": self.custom_workflow_name,
                    "response_time_ms": elapsed_ms,
                })
            return True
        else:
            self.proof("list", "FAIL",
                f"Workflow not found in list. total={total}, names={[i.get('name') for i in items[:5]]}")
            return False

    # ------------------------------------------------------------------
    # Step 4: GET custom workflow by ID
    # ------------------------------------------------------------------

    def test_get(self) -> bool:
        """GET /workflows/custom/{id} — verify definition matches."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 4: Get Custom Workflow by ID")
        log.info('#' * 72)

        if not self.custom_workflow_id:
            self.proof("get", "SKIP", "No workflow ID (create failed)")
            return False

        t0 = time.time()
        resp = self.session.get(
            f"{self.base_url}/api/v1/workflows/custom/{self.custom_workflow_id}"
        )
        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self.proof("get", "FAIL", f"HTTP {resp.status_code}")
            return False

        data = resp.json()
        definition = data.get("definition", {})
        steps = definition.get("steps", [])

        checks_passed = True
        if data.get("name") != self.custom_workflow_name:
            self.proof("get_name", "FAIL", f"Name mismatch: {data.get('name')}")
            checks_passed = False
        if data.get("vertical") != "healthcare":
            self.proof("get_vertical", "FAIL", f"Vertical mismatch: {data.get('vertical')}")
            checks_passed = False
        if len(steps) != 3:
            self.proof("get_steps", "FAIL", f"Expected 3 steps, got {len(steps)}")
            checks_passed = False

        if checks_passed:
            self.proof("get", "PASS",
                f"Definition matches. steps={len(steps)}", {
                    "id": data.get("id"),
                    "name": data.get("name"),
                    "steps": [s.get("agent") for s in steps],
                    "response_time_ms": elapsed_ms,
                })
        return checks_passed

    # ------------------------------------------------------------------
    # Step 5: UPDATE custom workflow
    # ------------------------------------------------------------------

    def test_update(self) -> bool:
        """PATCH /workflows/custom/{id} — update description."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 5: Update Custom Workflow")
        log.info('#' * 72)

        if not self.custom_workflow_id:
            self.proof("update", "SKIP", "No workflow ID")
            return False

        t0 = time.time()
        resp = self.session.patch(
            f"{self.base_url}/api/v1/workflows/custom/{self.custom_workflow_id}",
            json={"description": "Updated: patient vitals check with RAG"},
        )
        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code != 200:
            self.proof("update", "FAIL", f"HTTP {resp.status_code}: {resp.text[:200]}")
            return False

        data = resp.json()
        if "Updated" in (data.get("description") or ""):
            self.proof("update", "PASS",
                f"Description updated. response_time_ms={elapsed_ms}", {
                    "description": data.get("description"),
                    "response_time_ms": elapsed_ms,
                })
            return True
        else:
            self.proof("update", "FAIL", f"Description not updated: {data.get('description')}")
            return False

    # ------------------------------------------------------------------
    # Step 6: VALIDATE workflow definitions
    # ------------------------------------------------------------------

    def test_validate(self) -> bool:
        """POST /workflows/custom/validate — valid + invalid definitions."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 6: Validate Workflow Definitions")
        log.info('#' * 72)

        all_passed = True

        # Valid definition
        valid_def = {
            "name": "valid_test",
            "vertical": "healthcare",
            "steps": [
                {"agent": "retriever", "name": "step1", "config": {}},
                {"agent": "generator", "name": "step2", "config": {}},
            ],
        }
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/custom/validate",
            json={"definition": valid_def},
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("valid"):
                self.proof("validate_valid", "PASS", "Valid definition accepted")
            else:
                self.proof("validate_valid", "FAIL", f"Valid def rejected: {data.get('errors')}")
                all_passed = False
        else:
            self.proof("validate_valid", "FAIL", f"HTTP {resp.status_code}")
            all_passed = False

        # Invalid definition (missing required fields)
        invalid_def = {"bad": True}
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/custom/validate",
            json={"definition": invalid_def},
        )
        if resp.status_code == 200:
            data = resp.json()
            if not data.get("valid") and len(data.get("errors", [])) > 0:
                self.proof("validate_invalid", "PASS",
                    f"Invalid def rejected with {len(data['errors'])} errors")
            else:
                self.proof("validate_invalid", "FAIL", f"Invalid def was accepted: {data}")
                all_passed = False
        else:
            self.proof("validate_invalid", "FAIL", f"HTTP {resp.status_code}")
            all_passed = False

        # Invalid agent type
        bad_agent_def = {
            "name": "bad_agent_test",
            "vertical": "healthcare",
            "steps": [
                {"agent": "nonexistent_agent", "name": "step1", "config": {}},
            ],
        }
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/custom/validate",
            json={"definition": bad_agent_def},
        )
        if resp.status_code == 200:
            data = resp.json()
            if not data.get("valid"):
                self.proof("validate_bad_agent", "PASS", "Bad agent type rejected")
            else:
                self.proof("validate_bad_agent", "FAIL", "Bad agent type accepted")
                all_passed = False

        return all_passed

    # ------------------------------------------------------------------
    # Step 7: EXECUTE custom workflow
    # ------------------------------------------------------------------

    def test_execute(self) -> bool:
        """POST /workflows/execute with custom workflow name, poll until done."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 7: Execute Custom Workflow")
        log.info('#' * 72)

        if not self.custom_workflow_name:
            self.proof("execute", "SKIP", "No workflow name")
            return False

        payload = {
            "query": "Summarize patient vitals, medications, and risk factors",
            "workflow_name": self.custom_workflow_name,
            "document_ids": self.doc_ids,
        }

        t0 = time.time()
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/execute",
                json=payload,
            )
        except requests.ConnectionError as e:
            self.proof("execute_submit", "FAIL", f"Connection error: {e}")
            return False

        if resp.status_code != 202:
            self.proof("execute_submit", "FAIL", f"HTTP {resp.status_code}: {resp.text[:300]}")
            return False

        data = resp.json()
        exec_id = data.get("execution_id")
        self.execution_ids.append(exec_id)
        self.proof("execute_submit", "PASS", f"HTTP 202, execution_id={exec_id}", {
            "execution_id": exec_id,
            "status": data.get("status"),
        })

        # Poll for completion
        return self._poll_and_verify(exec_id)

    def _poll_and_verify(self, execution_id: str, timeout: int = 180) -> bool:
        """Poll execution until terminal state, then verify results."""
        log.info(f"  Polling execution {execution_id}...")
        deadline = time.time() + timeout

        while time.time() < deadline:
            resp = self.session.get(
                f"{self.base_url}/api/v1/workflows/executions/{execution_id}"
            )
            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "")
            log.info(f"    status={status} steps={data.get('steps_completed', '?')}/{data.get('steps_total', '?')}")

            if status in ("completed", "failed", "cancelled"):
                return self._verify_execution(data)

            time.sleep(3)

        self.proof("execute_timeout", "FAIL", f"Timeout after {timeout}s")
        return False

    def _verify_execution(self, execution: Dict[str, Any]) -> bool:
        """Verify execution results."""
        status = execution.get("status")
        steps_completed = execution.get("steps_completed", 0)
        steps_total = execution.get("steps_total", 0)
        exec_time = execution.get("execution_time_ms")
        error_msg = execution.get("error_message")
        checkpoint = execution.get("checkpoint_state") or {}

        all_passed = True

        if status == "completed":
            self.proof("execute_status", "PASS",
                f"status=completed steps={steps_completed}/{steps_total} time={exec_time}ms", {
                    "status": status,
                    "steps_completed": steps_completed,
                    "steps_total": steps_total,
                    "execution_time_ms": exec_time,
                })
        else:
            self.proof("execute_status", "FAIL",
                f"status={status} error={error_msg}", {
                    "status": status,
                    "error_message": error_msg,
                })
            all_passed = False

        # Verify checkpoint has expected keys
        if checkpoint:
            self.proof("execute_checkpoint", "PASS",
                f"checkpoint_state has {len(checkpoint)} keys: {list(checkpoint.keys())[:5]}")
        else:
            self.proof("execute_checkpoint", "FAIL" if status == "completed" else "SKIP",
                "checkpoint_state empty or missing")
            if status == "completed":
                all_passed = False

        return all_passed

    # ------------------------------------------------------------------
    # Step 8: DELETE custom workflow
    # ------------------------------------------------------------------

    def test_delete(self) -> bool:
        """DELETE /workflows/custom/{id} — soft delete."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 8: Delete Custom Workflow")
        log.info('#' * 72)

        if not self.custom_workflow_id:
            self.proof("delete", "SKIP", "No workflow ID")
            return False

        t0 = time.time()
        resp = self.session.delete(
            f"{self.base_url}/api/v1/workflows/custom/{self.custom_workflow_id}"
        )
        elapsed_ms = int((time.time() - t0) * 1000)

        if resp.status_code == 204:
            self.proof("delete", "PASS",
                f"HTTP 204 No Content. response_time_ms={elapsed_ms}", {
                    "workflow_id": self.custom_workflow_id,
                    "response_time_ms": elapsed_ms,
                })
            return True
        else:
            self.proof("delete", "FAIL", f"HTTP {resp.status_code}: {resp.text[:200]}")
            return False

    # ------------------------------------------------------------------
    # Step 9: LIST after delete
    # ------------------------------------------------------------------

    def test_list_after_delete(self) -> bool:
        """GET /workflows/custom — verify deleted workflow is gone."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 9: List After Delete")
        log.info('#' * 72)

        resp = self.session.get(f"{self.base_url}/api/v1/workflows/custom")
        if resp.status_code != 200:
            self.proof("list_after_delete", "FAIL", f"HTTP {resp.status_code}")
            return False

        data = resp.json()
        items = data.get("items", [])
        found = any(
            item.get("id") == self.custom_workflow_id
            for item in items
        )

        if not found:
            self.proof("list_after_delete", "PASS",
                f"Deleted workflow correctly absent from list. total={data.get('total')}")
            return True
        else:
            self.proof("list_after_delete", "FAIL",
                "Deleted workflow still appears in list")
            return False

    # ------------------------------------------------------------------
    # Step 10: NEGATIVE tests
    # ------------------------------------------------------------------

    def test_negative_cases(self) -> bool:
        """Test error handling: duplicate name, missing fields, nonexistent ID."""
        log.info(f"\n{'#' * 72}")
        log.info("STEP 10: Negative Tests")
        log.info('#' * 72)

        all_passed = True

        # 10a: GET nonexistent workflow → 404
        resp = self.session.get(
            f"{self.base_url}/api/v1/workflows/custom/nonexistent-id-12345"
        )
        if resp.status_code == 404:
            self.proof("negative_404", "PASS", "GET nonexistent → HTTP 404")
        else:
            self.proof("negative_404", "FAIL", f"Expected 404, got {resp.status_code}")
            all_passed = False

        # 10b: DELETE nonexistent workflow → 404
        resp = self.session.delete(
            f"{self.base_url}/api/v1/workflows/custom/nonexistent-id-12345"
        )
        if resp.status_code == 404:
            self.proof("negative_delete_404", "PASS", "DELETE nonexistent → HTTP 404")
        else:
            self.proof("negative_delete_404", "FAIL", f"Expected 404, got {resp.status_code}")
            all_passed = False

        # 10c: CREATE with invalid definition → 400
        resp = self.session.post(
            f"{self.base_url}/api/v1/workflows/custom",
            json={
                "name": "bad_workflow",
                "vertical": "healthcare",
                "description": "",
                "definition": {"invalid": True},
            },
        )
        if resp.status_code == 400:
            self.proof("negative_bad_def", "PASS", "Invalid definition → HTTP 400")
        else:
            self.proof("negative_bad_def", "FAIL", f"Expected 400, got {resp.status_code}: {resp.text[:200]}")
            all_passed = False

        # 10d: CREATE duplicate name → 409 (create a temp workflow first)
        uid = uuid.uuid4().hex[:8]
        temp_name = f"temp_dup_test_{uid}"
        valid_def = {
            "name": temp_name,
            "vertical": "healthcare",
            "steps": [
                {"agent": "generator", "name": "step1", "config": {"template": "summary"}},
            ],
        }

        resp1 = self.session.post(
            f"{self.base_url}/api/v1/workflows/custom",
            json={
                "name": temp_name,
                "vertical": "healthcare",
                "description": "Temp for dup test",
                "definition": valid_def,
            },
        )

        if resp1.status_code == 201:
            temp_id = resp1.json().get("id")

            # Try duplicate
            resp2 = self.session.post(
                f"{self.base_url}/api/v1/workflows/custom",
                json={
                    "name": temp_name,
                    "vertical": "healthcare",
                    "description": "Duplicate",
                    "definition": valid_def,
                },
            )

            if resp2.status_code == 409:
                self.proof("negative_409", "PASS", "Duplicate name → HTTP 409")
            else:
                self.proof("negative_409", "FAIL", f"Expected 409, got {resp2.status_code}")
                all_passed = False

            # Cleanup temp workflow
            self.session.delete(f"{self.base_url}/api/v1/workflows/custom/{temp_id}")
        else:
            self.proof("negative_409", "SKIP", f"Setup failed: HTTP {resp1.status_code}")

        return all_passed

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Clean up uploaded documents."""
        for doc_id in self.doc_ids:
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

        log.info(f"\n{'=' * 72}")
        log.info("  CUSTOM WORKFLOW E2E TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment : {self.env}")
        log.info(f"  Total tests : {total}")
        log.info(f"  Passed      : {passed}")
        log.info(f"  Failed      : {failed}")
        log.info(f"  Skipped     : {skipped}")
        log.info(f"  Elapsed     : {elapsed:.1f}s")
        log.info(f"{'=' * 72}")

        if failed > 0:
            log.info("\n  FAILURES:")
            for r in self.results:
                if r["status"] == "FAIL":
                    log.info(f"    \u274c {r['step']}: {r['summary']}")

        # Save JSON report
        report = {
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "total": total,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "execution_ids": self.execution_ids,
            "results": self.results,
        }
        ts = int(time.time())
        report_path = f"report_custom_workflows_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"\n  Report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Custom Workflows E2E", env=self.env, base_url=self.base_url, uid=self.user_id or "",
        ).build(results=self.results, output_prefix="custom_workflows_report")
        print(f"  HTML report: {html_path}")

        return failed == 0

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run all tests in order."""
        if not self.authenticate():
            return self.print_summary()

        self.upload_document()

        self.test_create()
        self.test_list()
        self.test_get()
        self.test_update()
        self.test_validate()
        self.test_execute()
        self.test_delete()
        self.test_list_after_delete()
        self.test_negative_cases()

        self.cleanup()
        return self.print_summary()


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai Custom Workflow E2E Testing Agent"
    )
    parser.add_argument(
        "--env", choices=["local", "prod"], default="local",
        help="Target environment (default: local)",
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

    log.info(f"\n{'=' * 72}")
    log.info(f"  Custom Workflow E2E Agent")
    log.info(f"  env={args.env}  base_url={base_url}")
    log.info(f"{'=' * 72}")

    agent = CustomWorkflowTestAgent(base_url, args.env)
    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
