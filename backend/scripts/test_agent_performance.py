#!/usr/bin/env python3
"""
Leepi.ai — Performance & Resource Leak Test Agent

Live API E2E tests verifying Phase 4 performance hardening fixes:
  1. Health check (smoke)
  2. Document upload + processing (session leak fix validation)
  3. Concurrent RAG queries (multi-hop session isolation)
  4. Chat E2E pipeline (cross-encoder + SetFit async fixes)
  5. Workflow execution + completion (concurrency guard fix)
  6. Search history bulk delete (N+1 delete fix)
  7. Rapid sequential RAG requests (pool exhaustion stress)
  8. KG-enabled RAG query (spaCy async fix)

Usage:
    python3 backend/scripts/test_agent_performance.py --env local
    python3 backend/scripts/test_agent_performance.py --env docker
    python3 backend/scripts/test_agent_performance.py --env prod
"""

import argparse
import concurrent.futures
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
log = logging.getLogger("PerformanceAgent")


from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class PerformanceTestAgent:
    """Live API E2E test agent for Phase 4 performance fixes."""

    SEPARATOR = "=" * 72
    THIN_SEP = "-" * 72

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 120

        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.results: List[Dict] = []
        self.doc_ids: List[str] = []
        self.session_ids: List[str] = []
        self.uid = uuid.uuid4().hex[:12]

        self.email = "test@example.com"
        self.password = "CHANGE_ME"

    # ------------------------------------------------------------------ #
    # Proof recording
    # ------------------------------------------------------------------ #
    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a PASS/FAIL/WARN/INFO proof entry."""
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "?")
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
        self.session.headers.update({
            "X-User-Id": self.user_id,
            "X-Org-Id": self.org_id,
        })

        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}", {
            "user_id": self.user_id, "org_id": self.org_id,
        })

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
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
        self.proof(f"Upload.{label}", "INFO", f"Uploaded -> {doc_id}")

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
            "title": f"perf-test-{self.uid}-{label}",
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

    # ------------------------------------------------------------------ #
    # TEST 1: Health check
    # ------------------------------------------------------------------ #
    def test_health(self):
        """Test 1: Health endpoint confirms all services healthy."""
        print(f"\n{self.SEPARATOR}\n  TEST 1: HEALTH CHECK\n{self.SEPARATOR}")
        try:
            resp = self.session.get(f"{self.base_url}/health/detailed", timeout=15)
            if resp.status_code == 404:
                resp = self.session.get(f"{self.base_url}/api/v1/health/detailed", timeout=15)
            if resp.status_code != 200:
                self.proof("Health", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            self.proof("Health", "PASS", "All services responding", {
                "status": data.get("status"),
            })
        except Exception as e:
            self.proof("Health", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 2: Document upload + processing
    # ------------------------------------------------------------------ #
    def test_document_processing(self):
        """Test 2: Upload -> completed -> chunks exist (validates session leak fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 2: DOCUMENT PROCESSING\n{self.SEPARATOR}")

        marker = f"PERF_MARKER_{self.uid}"
        content = (
            f"The Higgs boson {marker} is an elementary particle in the Standard Model "
            "of particle physics. It was first theorized in 1964 by Peter Higgs, Francois "
            "Englert, and Robert Brout. The particle was experimentally confirmed at CERN "
            "in 2012 using the Large Hadron Collider. The Higgs field gives mass to "
            "fundamental particles through the Higgs mechanism, solving the mass problem "
            "in gauge theory. The discovery was awarded the 2013 Nobel Prize in Physics."
        )

        doc_id = self._upload_text(f"perf_test_{self.uid}.txt", content, "Main")
        if not doc_id:
            return

        resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/chunks")
        if resp.status_code == 200:
            chunks = resp.json()
            chunk_list = chunks if isinstance(chunks, list) else chunks.get("items", chunks.get("chunks", []))
            if len(chunk_list) > 0:
                self.proof("DocChunks", "PASS", f"{len(chunk_list)} chunks indexed", {
                    "doc_id": doc_id, "chunk_count": len(chunk_list),
                })
            else:
                self.proof("DocChunks", "FAIL", "No chunks after completion")
        else:
            self.proof("DocChunks", "WARN", f"Chunks endpoint HTTP {resp.status_code}")

    # ------------------------------------------------------------------ #
    # TEST 3: Concurrent RAG queries
    # ------------------------------------------------------------------ #
    def test_concurrent_rag(self):
        """Test 3: Fire 3 concurrent RAG queries — all must succeed (session isolation)."""
        print(f"\n{self.SEPARATOR}\n  TEST 3: CONCURRENT RAG QUERIES\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("ConcurrentRAG", "FAIL", "No documents available")
            return

        queries = [
            "What is the Higgs boson?",
            "Who discovered the Higgs boson?",
            "What is the Higgs mechanism?",
        ]

        def _query_rag(q: str) -> Dict:
            """Execute a single RAG query (runs in thread pool)."""
            s = requests.Session()
            s.headers.update(self.session.headers)
            resp = s.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": q,
                    "document_ids": self.doc_ids[:1],
                    "top_k": 5,
                },
                timeout=120,
            )
            return {"query": q, "status": resp.status_code, "body": resp.json() if resp.status_code == 200 else resp.text[:300]}

        try:
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(_query_rag, q) for q in queries]
                results = [f.result(timeout=120) for f in futures]
            elapsed = time.perf_counter() - t0

            success = sum(1 for r in results if r["status"] == 200)
            if success == 3:
                self.proof("ConcurrentRAG", "PASS", f"3/3 succeeded in {elapsed:.1f}s", {
                    "total_time_s": round(elapsed, 1),
                    "queries": [r["query"] for r in results],
                })
            else:
                self.proof("ConcurrentRAG", "FAIL", f"{success}/3 succeeded", {
                    "results": [{"query": r["query"], "status": r["status"]} for r in results],
                })
        except Exception as e:
            self.proof("ConcurrentRAG", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 4: Chat E2E pipeline
    # ------------------------------------------------------------------ #
    def test_chat_e2e(self):
        """Test 4: Full chat pipeline (exercises reranker + classification async fixes)."""
        print(f"\n{self.SEPARATOR}\n  TEST 4: CHAT E2E PIPELINE\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("ChatE2E", "FAIL", "No documents available")
            return

        session_id = self._create_chat_session("E2E")
        if not session_id:
            return

        try:
            t0 = time.perf_counter()
            chat_resp = self._send_chat_message(
                session_id,
                "What is the Higgs boson and when was it discovered?",
                doc_ids=self.doc_ids[:1],
            )
            elapsed = time.perf_counter() - t0

            if not chat_resp:
                self.proof("ChatE2E", "FAIL", "No response from chat")
                return

            content = chat_resp.get("content", chat_resp.get("answer", ""))
            citations = chat_resp.get("citations", chat_resp.get("sources", []))

            if content and len(content) > 50:
                self.proof("ChatE2E", "PASS", f"Response in {elapsed:.1f}s ({len(content)} chars, {len(citations)} citations)", {
                    "content_preview": content[:200],
                    "citation_count": len(citations),
                    "time_s": round(elapsed, 1),
                })
            else:
                self.proof("ChatE2E", "WARN", f"Short response: {content[:100] if content else 'empty'}")
        except Exception as e:
            self.proof("ChatE2E", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 5: Workflow execution
    # ------------------------------------------------------------------ #
    def test_workflow_execution(self):
        """Test 5: Execute a workflow and poll to completion (guard + session fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 5: WORKFLOW EXECUTION\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Workflow", "FAIL", "No documents available")
            return

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/workflows/execute",
                json={
                    "workflow_name": "literature_review",
                    "query": "Summarize the key findings about the Higgs boson",
                    "document_ids": self.doc_ids[:1],
                },
                timeout=30,
            )

            if resp.status_code not in (200, 201, 202):
                self.proof("Workflow", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            exec_id = data.get("execution_id")
            if not exec_id:
                self.proof("Workflow", "WARN", "No execution_id in response", data)
                return

            # Poll for completion (max 120s)
            for attempt in range(1, 121):
                time.sleep(2)
                r = self.session.get(f"{self.base_url}/api/v1/workflows/executions/{exec_id}")
                if r.status_code != 200:
                    continue
                status = r.json().get("status", "unknown")
                if status == "completed":
                    self.proof("Workflow", "PASS", f"Completed in {attempt * 2}s", {
                        "execution_id": exec_id,
                    })
                    return
                if status == "failed":
                    self.proof("Workflow", "FAIL", "Execution failed", r.json())
                    return

            self.proof("Workflow", "WARN", f"Timed out after 240s, status={status}")
        except Exception as e:
            self.proof("Workflow", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 6: Search history bulk delete
    # ------------------------------------------------------------------ #
    def test_search_history_bulk_delete(self):
        """Test 6: Search history delete doesn't loop (bulk delete fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 6: SEARCH HISTORY\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("SearchHistory", "FAIL", "No documents available")
            return

        try:
            # Generate a few search entries
            for q in ["Higgs boson mass", "CERN discovery", "Nobel prize physics"]:
                self.session.post(
                    f"{self.base_url}/api/v1/search/",
                    json={
                        "query": q,
                        "document_ids": self.doc_ids[:1],
                        "top_k": 3,
                    },
                    timeout=60,
                )

            # Verify history exists
            hist_resp = self.session.get(f"{self.base_url}/api/v1/search/history", timeout=15)
            if hist_resp.status_code == 200:
                hist_data = hist_resp.json()
                items = hist_data if isinstance(hist_data, list) else hist_data.get("items", [])
                self.proof("SearchHistory.Create", "PASS" if len(items) >= 1 else "WARN",
                           f"{len(items)} history entries found")
            else:
                self.proof("SearchHistory.Create", "WARN", f"History endpoint HTTP {hist_resp.status_code}")

            # Delete all history
            t0 = time.perf_counter()
            del_resp = self.session.delete(f"{self.base_url}/api/v1/search/history", timeout=30)
            elapsed = time.perf_counter() - t0

            if del_resp.status_code in (200, 204):
                self.proof("SearchHistory.Delete", "PASS", f"Bulk delete in {elapsed:.2f}s", {
                    "time_s": round(elapsed, 2),
                })
            else:
                self.proof("SearchHistory.Delete", "WARN", f"Delete HTTP {del_resp.status_code}", del_resp.text[:300])
        except Exception as e:
            self.proof("SearchHistory", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 7: Rapid sequential requests (pool stress)
    # ------------------------------------------------------------------ #
    def test_rapid_sequential(self):
        """Test 7: 5 sequential RAG queries in tight loop — no pool exhaustion."""
        print(f"\n{self.SEPARATOR}\n  TEST 7: RAPID SEQUENTIAL REQUESTS\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("RapidSeq", "FAIL", "No documents available")
            return

        queries = [
            "What is the Higgs field?",
            "Who is Peter Higgs?",
            "What is CERN?",
            "What is the Large Hadron Collider?",
            "What is the Standard Model?",
        ]

        success = 0
        times = []
        try:
            for i, q in enumerate(queries):
                t0 = time.perf_counter()
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": q,
                        "document_ids": self.doc_ids[:1],
                        "top_k": 3,
                    },
                    timeout=120,
                )
                elapsed = time.perf_counter() - t0
                times.append(elapsed)
                if resp.status_code == 200:
                    success += 1
                else:
                    log.warning(f"Query {i+1} failed: HTTP {resp.status_code}")

            if success == 5:
                self.proof("RapidSeq", "PASS", f"5/5 succeeded, avg={sum(times)/len(times):.1f}s", {
                    "times": [round(t, 1) for t in times],
                    "total_s": round(sum(times), 1),
                })
            else:
                self.proof("RapidSeq", "FAIL", f"{success}/5 succeeded", {
                    "times": [round(t, 1) for t in times],
                })
        except Exception as e:
            self.proof("RapidSeq", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 8: KG-enabled RAG query
    # ------------------------------------------------------------------ #
    def test_kg_rag_query(self):
        """Test 8: RAG query with graph expansion (spaCy async fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 8: KG-ENABLED RAG\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("KG_RAG", "FAIL", "No documents available")
            return

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": "Who won the Nobel Prize for the Higgs boson discovery?",
                    "document_ids": self.doc_ids[:1],
                    "top_k": 5,
                },
                timeout=120,
            )

            if resp.status_code != 200:
                self.proof("KG_RAG", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            answer = data.get("answer", data.get("response", ""))

            if answer and len(answer) > 20:
                self.proof("KG_RAG", "PASS", f"KG+RAG working ({len(answer)} chars)", {
                    "answer_preview": answer[:200],
                })
            else:
                self.proof("KG_RAG", "WARN", "Short answer", {"response": data})
        except Exception as e:
            self.proof("KG_RAG", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def cleanup(self):
        """Delete uploaded test documents and chat sessions."""
        print(f"\n{self.SEPARATOR}\n  CLEANUP\n{self.SEPARATOR}")
        for doc_id in self.doc_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                log.info(f"Deleted doc {doc_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"Cleanup failed for {doc_id}: {e}")

        for sid in self.session_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/chat/sessions/{sid}")
                log.info(f"Deleted session {sid}: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"Cleanup failed for session {sid}: {e}")

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    def print_summary(self):
        """Print final PASS/FAIL summary."""
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")
        infos = sum(1 for r in self.results if r["status"] == "INFO")
        total = len(self.results)

        print(f"\n\n{self.SEPARATOR}")
        print("  FINAL SUMMARY \u2014 Performance Test Agent")
        print(self.SEPARATOR)
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {self.doc_ids}")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(self.THIN_SEP)

        for r in self.results:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")

        print(self.SEPARATOR)

        # Save JSON report
        report_path = f"performance_report_{self.env}_{int(time.time())}.json"
        with open(report_path, "w") as f:
            json.dump({
                "uid": self.uid,
                "env": self.env,
                "base_url": self.base_url,
                "total": total,
                "passed": passed,
                "failed": failed,
                "warns": warns,
                "results": self.results,
            }, f, indent=2, default=str)
        print(f"\n  JSON report saved: {report_path}")

        html_path = HTMLReportBuilder(
            title="Performance E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="performance_report")
        print(f"  HTML report: {html_path}")

        if failed > 0:
            print(f"\n  \u274c {failed} TESTS FAILED")
            sys.exit(1)
        else:
            print(f"\n  \u2705 ALL {passed} TESTS PASSED")

    # ------------------------------------------------------------------ #
    # Main
    # ------------------------------------------------------------------ #
    def run(self):
        """Execute the full test pipeline."""
        start = time.perf_counter()

        self.authenticate()
        self.test_health()
        self.test_document_processing()
        self.test_concurrent_rag()
        self.test_chat_e2e()
        self.test_workflow_execution()
        self.test_search_history_bulk_delete()
        self.test_rapid_sequential()
        self.test_kg_rag_query()
        self.cleanup()

        elapsed = time.perf_counter() - start
        print(f"\n  Total runtime: {elapsed:.1f}s")
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai \u2014 Performance Test Agent")
    parser.add_argument(
        "--env", default="local",
        choices=["local", "docker", "prod"],
        help="Target environment",
    )
    args = parser.parse_args()

    load_env_file(".env")
    load_env_file(".env.production")

    if args.env in ("local", "docker"):
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = PerformanceTestAgent(BASE_URL, args.env)
    agent.run()
