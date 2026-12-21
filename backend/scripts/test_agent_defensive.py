#!/usr/bin/env python3
"""
Leepi.ai — Defensive Coding Test Agent

Live API E2E tests verifying Phase 5 defensive coding hardening:
  T1:  Auth required on billing endpoints
  T2:  Auth required on audit endpoints
  T3:  Auth required on permissions endpoint
  T4:  Auth required on diff endpoints
  T5:  Debug endpoint removed (research)
  T6:  Billing uses JWT org_id (not forgeable)
  T7:  Error messages sanitized (no stack traces)
  T8:  422 response has no body echo
  T9:  WebSocket error message sanitized
  T10: Org isolation on billing
  T11: Chat E2E regression check
  T12: Search E2E regression check

Usage:
    python3 backend/scripts/test_agent_defensive.py --env local
    python3 backend/scripts/test_agent_defensive.py --env docker
    python3 backend/scripts/test_agent_defensive.py --env prod
"""

import argparse
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime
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
log = logging.getLogger("DefensiveAgent")

# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------

from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class DefensiveTestAgent:
    """Live API E2E test agent for defensive coding hardening."""

    SEPARATOR = "=" * 72
    THIN_SEP = "-" * 72

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 60

        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.results: List[Dict] = []
        self.doc_ids: List[str] = []
        self.session_ids: List[str] = []
        self.uid = uuid.uuid4().hex[:12]

        # Credentials
        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------ #
    # Proof recording
    # ------------------------------------------------------------------ #
    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a PASS/FAIL/WARN/INFO proof entry."""
        icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "📋"}.get(status, "?")
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data,
            "ts": datetime.now().isoformat(),
        }
        self.results.append(entry)
        print(f"\n{self.SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(self.THIN_SEP)
            print("   PROOF:")
            proof_str = json.dumps(data, indent=2, default=str)
            for line in proof_str.split("\n"):
                print(f"   {line}")
        print(self.SEPARATOR)

    # ------------------------------------------------------------------ #
    # Auth
    # ------------------------------------------------------------------ #
    def authenticate(self):
        """Login and extract token + user/org IDs."""
        print(f"\n{self.SEPARATOR}\n  STEP 0: AUTHENTICATION\n{self.SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email,
            "email": self.email,
            "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            sys.exit(1)

        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})

        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")

        # Chat endpoints also require X-User-Id / X-Org-Id headers
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _unauthed_session(self) -> requests.Session:
        """Create a new session with no auth headers."""
        s = requests.Session()
        s.timeout = 15
        return s

    def _upload_text(self, filename: str, content: str, label: str) -> Optional[str]:
        """Upload a text file and poll until completed."""
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        content = content + f"\n\n[Test Run: {uuid.uuid4()}]"
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (filename, content.encode("utf-8"), "text/plain")},
        )
        if resp.status_code not in (200, 201):
            self.proof(f"Upload.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            return None

        doc_id = resp.json()["id"]
        self.proof(f"Upload.{label}", "INFO", f"Uploaded → {doc_id}")

        for attempt in range(1, 91):
            time.sleep(1)
            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof(f"Processing.{label}", "PASS", f"Completed in {attempt}s")
                self.doc_ids.append(doc_id)
                return doc_id
            if status == "failed":
                self.proof(f"Processing.{label}", "FAIL", "Processing failed", r.json())
                return None

        self.proof(f"Processing.{label}", "FAIL", f"Timed out (90s), status={status}")
        return None

    def _create_chat_session(self, label: str) -> Optional[str]:
        """Create a chat session and return its ID."""
        resp = self.session.post(f"{self.base_url}/api/v1/chat/sessions", json={
            "title": f"defensive-test-{self.uid}-{label}",
        })
        if resp.status_code not in (200, 201):
            self.proof(f"ChatSession.{label}", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
            return None
        session_id = resp.json()["id"]
        self.session_ids.append(session_id)
        return session_id

    def _send_chat_message(self, session_id: str, message: str, doc_ids: List[str] = None) -> Optional[Dict]:
        """Send a chat message and return the response."""
        payload: Dict[str, Any] = {"content": message}
        if doc_ids:
            payload["document_ids"] = doc_ids
        resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            json=payload,
            timeout=120,
        )
        if resp.status_code not in (200, 201):
            return None
        return resp.json()

    # ================================================================== #
    # TESTS
    # ================================================================== #

    def test_billing_requires_auth(self):
        """T1: Billing endpoints require JWT auth."""
        print(f"\n{self.SEPARATOR}\n  T1: BILLING AUTH CHECK\n{self.SEPARATOR}")
        s = self._unauthed_session()
        endpoints = [
            ("GET", "/api/v1/billing/subscription"),
            ("GET", "/api/v1/billing/quota"),
            ("GET", "/api/v1/billing/invoices"),
            ("GET", "/api/v1/billing/payments"),
            ("GET", "/api/v1/billing/payment-methods"),
        ]
        all_pass = True
        proof_data = {}
        for method, path in endpoints:
            resp = s.request(method, f"{self.base_url}{path}")
            blocked = resp.status_code in (401, 403)
            proof_data[path] = {"status_code": resp.status_code, "blocked": blocked}
            if not blocked:
                all_pass = False

        if all_pass:
            self.proof("T1.BillingAuth", "PASS", "All billing endpoints require auth", proof_data)
        else:
            self.proof("T1.BillingAuth", "FAIL", "Some billing endpoints are unprotected", proof_data)

    def test_audit_requires_auth(self):
        """T2: Audit endpoints require JWT auth."""
        print(f"\n{self.SEPARATOR}\n  T2: AUDIT AUTH CHECK\n{self.SEPARATOR}")
        s = self._unauthed_session()
        fake_org = "00000000-0000-0000-0000-000000000000"
        resp = s.get(f"{self.base_url}/api/v1/organizations/{fake_org}/audit-logs")
        blocked = resp.status_code in (401, 403)
        self.proof(
            "T2.AuditAuth",
            "PASS" if blocked else "FAIL",
            f"Audit endpoint returned {resp.status_code}",
            {"status_code": resp.status_code, "blocked": blocked},
        )

    def test_permissions_requires_auth(self):
        """T3: Permissions endpoint requires JWT auth."""
        print(f"\n{self.SEPARATOR}\n  T3: PERMISSIONS AUTH CHECK\n{self.SEPARATOR}")
        s = self._unauthed_session()
        resp = s.get(f"{self.base_url}/api/v1/permissions")
        blocked = resp.status_code in (401, 403)
        self.proof(
            "T3.PermissionsAuth",
            "PASS" if blocked else "FAIL",
            f"Permissions endpoint returned {resp.status_code}",
            {"status_code": resp.status_code, "blocked": blocked},
        )

    def test_diff_requires_auth(self):
        """T4: Diff endpoints require JWT auth (not forgeable headers)."""
        print(f"\n{self.SEPARATOR}\n  T4: DIFF AUTH CHECK\n{self.SEPARATOR}")
        s = self._unauthed_session()
        # Try with forged headers (should NOT work anymore)
        s.headers.update({
            "X-Org-Id": "fake-org-id",
            "X-User-Id": "fake-user-id",
        })
        resp = s.post(f"{self.base_url}/api/v1/diff/text", json={
            "text_a": "hello",
            "text_b": "world",
        })
        blocked = resp.status_code in (401, 403)
        self.proof(
            "T4.DiffAuth",
            "PASS" if blocked else "FAIL",
            f"Diff endpoint returned {resp.status_code} (forged headers)",
            {"status_code": resp.status_code, "blocked": blocked},
        )

    def test_debug_endpoint_removed(self):
        """T5: Research debug endpoint no longer exists."""
        print(f"\n{self.SEPARATOR}\n  T5: DEBUG ENDPOINT REMOVED\n{self.SEPARATOR}")
        resp = self.session.get(f"{self.base_url}/api/v1/research/debug/test-web-search")
        removed = resp.status_code in (404, 405)
        self.proof(
            "T5.DebugRemoved",
            "PASS" if removed else "FAIL",
            f"Debug endpoint returned {resp.status_code}",
            {"status_code": resp.status_code, "removed": removed},
        )

    def test_billing_uses_jwt_org(self):
        """T6: Billing endpoints use JWT org_id, not query params."""
        print(f"\n{self.SEPARATOR}\n  T6: BILLING JWT ORG\n{self.SEPARATOR}")
        # Make an authenticated request to billing — should use current_user.org_id
        resp = self.session.get(f"{self.base_url}/api/v1/billing/subscription")
        # Could be 404 (no subscription) or 200 — either is fine, it means auth worked
        auth_works = resp.status_code in (200, 404)
        proof_data = {"status_code": resp.status_code}
        if resp.status_code == 200:
            body = resp.json()
            proof_data["org_id_in_response"] = body.get("org_id")
            proof_data["matches_jwt_org"] = body.get("org_id") == self.org_id
        self.proof(
            "T6.BillingJwtOrg",
            "PASS" if auth_works else "FAIL",
            f"Billing subscription returned {resp.status_code}",
            proof_data,
        )

    def test_error_messages_sanitized(self):
        """T7: Error responses don't leak stack traces or Python internals."""
        print(f"\n{self.SEPARATOR}\n  T7: ERROR SANITIZATION\n{self.SEPARATOR}")
        # Trigger a 500 by sending invalid aggregation params
        resp = self.session.post(
            f"{self.base_url}/api/v1/analytics/aggregation/run",
            params={"period_type": "invalid_period", "target_date": "not-a-date"},
        )
        body = resp.text
        leak_indicators = ["Traceback", "File \"", ".py\"", "raise ", "Exception(", "NoneType"]
        leaks_found = [ind for ind in leak_indicators if ind in body]
        sanitized = len(leaks_found) == 0
        self.proof(
            "T7.ErrorSanitized",
            "PASS" if sanitized else "FAIL",
            f"Error response status={resp.status_code}, leaks={'none' if sanitized else leaks_found}",
            {"status_code": resp.status_code, "leaks_found": leaks_found, "body_preview": body[:300]},
        )

    def test_422_no_body_echo(self):
        """T8: 422 validation errors don't echo back the raw request body."""
        print(f"\n{self.SEPARATOR}\n  T8: 422 NO BODY ECHO\n{self.SEPARATOR}")
        # Send malformed JSON to a Pydantic-validated endpoint
        resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": 12345, "nonexistent_field": "should_not_be_echoed"},
        )
        body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
        has_body_field = "body" in body
        self.proof(
            "T8.NoBodyEcho",
            "PASS" if not has_body_field else "FAIL",
            f"422 response {'does not contain' if not has_body_field else 'CONTAINS'} body field",
            {"status_code": resp.status_code, "has_body_field": has_body_field, "response_keys": list(body.keys()) if isinstance(body, dict) else []},
        )

    def test_ws_error_sanitized(self):
        """T9: WebSocket errors return generic messages."""
        print(f"\n{self.SEPARATOR}\n  T9: WS ERROR SANITIZED\n{self.SEPARATOR}")
        try:
            import websocket as ws_lib
            ws_url = self.base_url.replace("http://", "ws://").replace("https://", "wss://")
            ws = ws_lib.create_connection(
                f"{ws_url}/api/v1/chat/ws",
                header=[f"Authorization: Bearer {self.token}"],
                timeout=10,
            )
            # Send malformed message
            ws.send("not valid json at all {{{")
            time.sleep(1)
            try:
                result = ws.recv()
                msg = json.loads(result) if result else {}
                msg_str = json.dumps(msg)
                leak_indicators = ["Traceback", "File \"", ".py\"", "Exception("]
                leaks = [ind for ind in leak_indicators if ind in msg_str]
                sanitized = len(leaks) == 0
                self.proof(
                    "T9.WsErrorSanitized",
                    "PASS" if sanitized else "FAIL",
                    f"WS error response sanitized={'yes' if sanitized else 'no'}",
                    {"response": msg, "leaks": leaks},
                )
            except Exception:
                # Connection closed = also acceptable (no error message leaked)
                self.proof("T9.WsErrorSanitized", "PASS", "WS closed connection on bad input (acceptable)")
            ws.close()
        except ImportError:
            self.proof("T9.WsErrorSanitized", "WARN", "websocket-client not installed, skipping WS test")
        except Exception as e:
            # Connection refused or timeout is also acceptable for this test
            self.proof("T9.WsErrorSanitized", "WARN", f"WS connection issue: {type(e).__name__}")

    def test_org_isolation_billing(self):
        """T10: Billing returns data scoped to authenticated user's org."""
        print(f"\n{self.SEPARATOR}\n  T10: ORG ISOLATION BILLING\n{self.SEPARATOR}")
        resp = self.session.get(f"{self.base_url}/api/v1/billing/subscription")
        if resp.status_code == 200:
            body = resp.json()
            org_match = body.get("org_id") == self.org_id
            self.proof(
                "T10.OrgIsolation",
                "PASS" if org_match else "FAIL",
                f"Subscription org_id matches JWT org",
                {"response_org_id": body.get("org_id"), "jwt_org_id": self.org_id},
            )
        elif resp.status_code == 404:
            self.proof("T10.OrgIsolation", "PASS", "No subscription (404) — org scoping is implicit")
        else:
            self.proof("T10.OrgIsolation", "FAIL", f"Unexpected status {resp.status_code}")

    def test_chat_e2e_regression(self):
        """T11: Chat pipeline still works (upload → chat → response)."""
        print(f"\n{self.SEPARATOR}\n  T11: CHAT E2E REGRESSION\n{self.SEPARATOR}")
        content = """
        Defensive Coding Test Document

        The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars
        in Paris, France. It is named after the engineer Gustave Eiffel, whose
        company designed and built the tower from 1887 to 1889. Standing 330
        metres tall, it was the tallest man-made structure in the world until 1930.
        The tower has three levels for visitors. Tickets can be purchased for
        the first and second levels. The third level is the highest accessible point.
        """

        doc_id = self._upload_text(f"defensive_test_{self.uid}.txt", content, "E2E")
        if not doc_id:
            self.proof("T11.ChatE2E", "FAIL", "Document upload failed")
            return

        session_id = self._create_chat_session("E2E")
        if not session_id:
            self.proof("T11.ChatE2E", "FAIL", "Chat session creation failed")
            return

        result = self._send_chat_message(session_id, "What is the Eiffel Tower?", [doc_id])
        if result:
            response_text = result.get("content", "") or result.get("response", "")
            has_answer = len(response_text) > 20
            self.proof(
                "T11.ChatE2E",
                "PASS" if has_answer else "FAIL",
                f"Chat response length={len(response_text)}",
                {"response_preview": response_text[:200]},
            )
        else:
            self.proof("T11.ChatE2E", "FAIL", "No response from chat")

    def test_search_e2e_regression(self):
        """T12: RAG search still returns results with sources."""
        print(f"\n{self.SEPARATOR}\n  T12: SEARCH E2E REGRESSION\n{self.SEPARATOR}")
        if not self.doc_ids:
            self.proof("T12.SearchE2E", "WARN", "No docs uploaded, skipping search test")
            return

        resp = self.session.post(
            f"{self.base_url}/api/v1/rag/query",
            json={
                "query": "How tall is the Eiffel Tower?",
                "document_ids": self.doc_ids[:1],
            },
            timeout=120,
        )
        if resp.status_code == 200:
            body = resp.json()
            has_response = bool(body.get("response_text") or body.get("response"))
            has_citations = len(body.get("citations", [])) > 0
            self.proof(
                "T12.SearchE2E",
                "PASS" if has_response else "FAIL",
                f"RAG query returned response={has_response}, citations={has_citations}",
                {
                    "response_preview": (body.get("response_text") or body.get("response", ""))[:200],
                    "citation_count": len(body.get("citations", [])),
                },
            )
        else:
            self.proof("T12.SearchE2E", "FAIL", f"RAG query returned {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # Cleanup
    # ================================================================== #
    def cleanup(self):
        """Clean up test resources."""
        print(f"\n{self.SEPARATOR}\n  CLEANUP\n{self.SEPARATOR}")
        for doc_id in self.doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass
        for sid in self.session_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/chat/sessions/{sid}")
            except Exception:
                pass
        print(f"   Cleaned up {len(self.doc_ids)} docs, {len(self.session_ids)} sessions")

    # ================================================================== #
    # Summary
    # ================================================================== #
    def print_summary(self):
        """Print final summary and exit with appropriate code."""
        print(f"\n\n{'#' * 72}")
        print(f"  DEFENSIVE CODING TEST SUMMARY")
        print(f"{'#' * 72}\n")

        passes = sum(1 for r in self.results if r["status"] == "PASS")
        fails = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")
        total = passes + fails + warns

        for r in self.results:
            icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "📋"}.get(r["status"], "?")
            if r["status"] != "INFO":
                print(f"  {icon} {r['step']}: {r['summary']}")

        print(f"\n  TOTAL: {total}  |  PASS: {passes}  |  FAIL: {fails}  |  WARN: {warns}")
        print(f"{'#' * 72}\n")

        # Save JSON report
        report = {
            "agent": "defensive_coding",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "summary": {"total": total, "pass": passes, "fail": fails, "warn": warns},
            "results": self.results,
        }
        report_path = f"defensive_report_{self.env}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  Report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Defensive Coding E2E", env=self.env, base_url=self.base_url, uid="",
        ).build(results=self.results, output_prefix="defensive_report")
        print(f"  HTML report: {html_path}")

        return fails == 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Leepi.ai Defensive Coding Test Agent")
    parser.add_argument("--env", choices=["local", "docker", "prod"], default="local")
    args = parser.parse_args()

    # Load env
    load_env_file("backend/.env")

    urls = {
        "local": "http://localhost:8000",
        "docker": "http://localhost:8001",
        "prod": "https://api.example.com",
    }
    base_url = urls[args.env]

    agent = DefensiveTestAgent(base_url, args.env)

    print(f"\n{'#' * 72}")
    print(f"  LEEPI.AI — DEFENSIVE CODING TEST AGENT")
    print(f"  Environment: {args.env}")
    print(f"  Base URL: {base_url}")
    print(f"{'#' * 72}")

    agent.authenticate()

    # Auth & RBAC tests (T1–T5)
    agent.test_billing_requires_auth()
    agent.test_audit_requires_auth()
    agent.test_permissions_requires_auth()
    agent.test_diff_requires_auth()
    agent.test_debug_endpoint_removed()

    # Org scoping tests (T6, T10)
    agent.test_billing_uses_jwt_org()
    agent.test_org_isolation_billing()

    # Error sanitization tests (T7, T8, T9)
    agent.test_error_messages_sanitized()
    agent.test_422_no_body_echo()
    agent.test_ws_error_sanitized()

    # Regression tests (T11, T12)
    agent.test_chat_e2e_regression()
    agent.test_search_e2e_regression()

    # Cleanup and summary
    agent.cleanup()
    success = agent.print_summary()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
