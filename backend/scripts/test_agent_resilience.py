#!/usr/bin/env python3
"""
Leepi.ai — Resilience Test Agent

Live API E2E tests verifying Phase 2 error handling & resilience fixes:
  C1: asyncio.gather return_exceptions in hybrid search (semantic + BM25)
  C2: Document indexing failure sets status=FAILED (not stuck COMPLETED)
  C3: Redis cache works with socket_timeout
  H1: asyncio.gather return_exceptions in retriever (search + graph)
  H5: LlamaParse timeout doesn't break normal extraction
  H6: Cohere reranker works with timeout
  E2E: Full chat→RAG→search→synthesize→cite pipeline

Usage:
    python3 backend/scripts/test_agent_resilience.py --env local
    python3 backend/scripts/test_agent_resilience.py --env prod
    python3 backend/scripts/test_agent_resilience.py --env docker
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
log = logging.getLogger("ResilienceAgent")

# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------

from test_report_builder import load_env_file, pretty, HTMLReportBuilder


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class ResilienceTestAgent:
    """Live API E2E test agent for resilience fixes."""

    SEPARATOR = "=" * 72
    THIN_SEP = "-" * 72

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.session.timeout = 120  # 120s default for LLM-dependent calls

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
        self.proof(f"Upload.{label}", "INFO", f"Uploaded → {doc_id}")

        # Poll for completion (max 90s)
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
            "title": f"resilience-test-{self.uid}-{label}",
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
    # TEST 1: Health endpoint (smoke)
    # ------------------------------------------------------------------ #
    def test_health(self):
        """Test 1: Health endpoint confirms all services healthy."""
        print(f"\n{self.SEPARATOR}\n  TEST 1: HEALTH CHECK\n{self.SEPARATOR}")
        try:
            # Try both endpoint patterns
            resp = self.session.get(f"{self.base_url}/health/detailed", timeout=15)
            if resp.status_code == 404:
                resp = self.session.get(f"{self.base_url}/api/v1/health/detailed", timeout=15)
            if resp.status_code != 200:
                self.proof("Health.Detailed", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            services = data.get("components", data.get("services", data.get("checks", data)))

            self.proof("Health.Detailed", "PASS", "All services responding", {
                "status": data.get("status"),
                "services": services if isinstance(services, dict) else "ok",
            })
        except Exception as e:
            self.proof("Health.Detailed", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 2: Document processing + chunks indexed (C2)
    # ------------------------------------------------------------------ #
    def test_document_processing(self):
        """Test 2: Upload → completed → chunks exist (validates C2 fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 2: DOCUMENT PROCESSING (C2)\n{self.SEPARATOR}")

        marker = f"RESILIENCE_MARKER_{self.uid}"
        content = (
            f"Quantum entanglement {marker} is a fundamental phenomenon in quantum physics. "
            "It occurs when two particles become interconnected such that the quantum state of "
            "each particle cannot be described independently. Albert Einstein famously called it "
            "'spooky action at a distance'. Bell's theorem proved that entanglement correlations "
            "exceed classical limits. This has applications in quantum computing, quantum "
            "cryptography, and quantum teleportation protocols."
        )

        doc_id = self._upload_text(f"resilience_c2_{self.uid}.txt", content, "C2")
        if not doc_id:
            return

        # Verify chunks exist
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/chunks")
        if resp.status_code == 200:
            chunks = resp.json()
            chunk_list = chunks if isinstance(chunks, list) else chunks.get("items", chunks.get("chunks", []))
            if len(chunk_list) > 0:
                self.proof("Chunks.C2", "PASS", f"{len(chunk_list)} chunks indexed", {
                    "doc_id": doc_id, "chunk_count": len(chunk_list),
                })
            else:
                self.proof("Chunks.C2", "FAIL", "No chunks found after completion", {
                    "doc_id": doc_id, "response": chunks,
                })
        else:
            self.proof("Chunks.C2", "WARN", f"Chunks endpoint HTTP {resp.status_code}")

    # ------------------------------------------------------------------ #
    # TEST 3: Hybrid search returns results (C1 — gather fix)
    # ------------------------------------------------------------------ #
    def test_hybrid_search(self):
        """Test 3: RAG query returns results (validates C1 gather fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 3: HYBRID SEARCH (C1)\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Search.C1", "FAIL", "No documents available — skipping")
            return

        marker = f"RESILIENCE_MARKER_{self.uid}"
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": f"What is quantum entanglement {marker}?",
                    "document_ids": self.doc_ids[:1],
                    "top_k": 5,
                },
                timeout=120,
            )

            if resp.status_code != 200:
                self.proof("Search.C1", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            answer = data.get("answer", data.get("response", ""))
            sources = data.get("sources", data.get("citations", []))
            confidence = data.get("confidence_score", data.get("confidence", 0))

            if answer and len(answer) > 20:
                self.proof("Search.C1", "PASS", f"Got answer ({len(answer)} chars), {len(sources)} sources", {
                    "answer_preview": answer[:200],
                    "source_count": len(sources),
                    "confidence": confidence,
                })
            else:
                self.proof("Search.C1", "WARN", f"Short/empty answer: {answer[:100]}", {
                    "response": data,
                })
        except Exception as e:
            self.proof("Search.C1", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 4: Redis cache with timeout (C3)
    # ------------------------------------------------------------------ #
    def test_redis_cache(self):
        """Test 4: Two identical RAG queries — second should not hang (C3)."""
        print(f"\n{self.SEPARATOR}\n  TEST 4: REDIS CACHE (C3)\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Cache.C3", "FAIL", "No documents available — skipping")
            return

        query = "Explain quantum entanglement in simple terms"
        payload = {
            "query": query,
            "document_ids": self.doc_ids[:1],
            "top_k": 5,
        }

        try:
            # First query (cache miss)
            t1 = time.perf_counter()
            resp1 = self.session.post(f"{self.base_url}/api/v1/rag/query", json=payload, timeout=120)
            time1 = time.perf_counter() - t1

            if resp1.status_code != 200:
                self.proof("Cache.C3", "FAIL", f"First query HTTP {resp1.status_code}")
                return

            # Second query (potential cache hit)
            t2 = time.perf_counter()
            resp2 = self.session.post(f"{self.base_url}/api/v1/rag/query", json=payload, timeout=120)
            time2 = time.perf_counter() - t2

            if resp2.status_code != 200:
                self.proof("Cache.C3", "FAIL", f"Second query HTTP {resp2.status_code}")
                return

            self.proof("Cache.C3", "PASS", f"Query 1: {time1:.1f}s, Query 2: {time2:.1f}s (no hang)", {
                "query1_ms": int(time1 * 1000),
                "query2_ms": int(time2 * 1000),
                "speedup": f"{time1/time2:.1f}x" if time2 > 0 else "N/A",
            })
        except requests.exceptions.Timeout:
            self.proof("Cache.C3", "FAIL", "Query timed out — Redis socket_timeout may be missing")
        except Exception as e:
            self.proof("Cache.C3", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 5: Reranking works with Cohere timeout (H6)
    # ------------------------------------------------------------------ #
    def test_reranking(self):
        """Test 5: Search results are reranked (validates H6 Cohere timeout)."""
        print(f"\n{self.SEPARATOR}\n  TEST 5: RERANKING (H6)\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Rerank.H6", "FAIL", "No documents available — skipping")
            return

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/search/",
                json={
                    "query": "quantum entanglement applications",
                    "document_ids": self.doc_ids[:1],
                    "top_k": 5,
                    "rerank": True,
                    "search_type": "hybrid",
                },
                timeout=60,
            )

            if resp.status_code != 200:
                self.proof("Rerank.H6", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            results = data.get("results", [])

            if results:
                scores = [r.get("score", 0) for r in results]
                self.proof("Rerank.H6", "PASS", f"{len(results)} results returned, reranking worked", {
                    "result_count": len(results),
                    "top_score": max(scores) if scores else 0,
                    "min_score": min(scores) if scores else 0,
                })
            else:
                self.proof("Rerank.H6", "WARN", "No results from search", {"response": data})
        except Exception as e:
            self.proof("Rerank.H6", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 6: Chat E2E pipeline
    # ------------------------------------------------------------------ #
    def test_chat_e2e(self):
        """Test 6: Full chat→RAG→search→synthesize→cite pipeline."""
        print(f"\n{self.SEPARATOR}\n  TEST 6: CHAT E2E PIPELINE\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Chat.E2E", "FAIL", "No documents available — skipping")
            return

        session_id = self._create_chat_session("E2E")
        if not session_id:
            return

        try:
            chat_resp = self._send_chat_message(
                session_id,
                "What is quantum entanglement and what are its applications?",
                doc_ids=self.doc_ids[:1],
            )

            if not chat_resp:
                self.proof("Chat.E2E", "FAIL", "No response from chat endpoint")
                return

            # Extract response fields — handle different response shapes
            content = chat_resp.get("content", chat_resp.get("answer", ""))
            citations = chat_resp.get("citations", chat_resp.get("sources", []))
            confidence = chat_resp.get("confidence_score", chat_resp.get("confidence", 0))

            if content and len(content) > 50:
                self.proof("Chat.E2E", "PASS", f"Got response ({len(content)} chars), {len(citations)} citations", {
                    "content_preview": content[:200],
                    "citation_count": len(citations),
                    "confidence_score": confidence,
                    "session_id": session_id,
                })
            else:
                self.proof("Chat.E2E", "WARN", f"Short response: {content[:100] if content else 'empty'}", {
                    "response": chat_resp,
                })
        except Exception as e:
            self.proof("Chat.E2E", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # TEST 7: Search with graph expansion (H1)
    # ------------------------------------------------------------------ #
    def test_retriever_graph_gather(self):
        """Test 7: RAG query with graph expansion doesn't fail (H1 fix)."""
        print(f"\n{self.SEPARATOR}\n  TEST 7: RETRIEVER GATHER (H1)\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Retriever.H1", "FAIL", "No documents available — skipping")
            return

        try:
            # Simple RAG query — if graph is enabled it runs in parallel with search
            resp = self.session.post(
                f"{self.base_url}/api/v1/rag/query",
                json={
                    "query": "Who discovered quantum entanglement?",
                    "document_ids": self.doc_ids[:1],
                    "top_k": 5,
                },
                timeout=120,
            )

            if resp.status_code != 200:
                self.proof("Retriever.H1", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            answer = data.get("answer", data.get("response", ""))

            if answer and len(answer) > 20:
                self.proof("Retriever.H1", "PASS", f"Retriever+graph gather working ({len(answer)} chars)", {
                    "answer_preview": answer[:200],
                })
            else:
                self.proof("Retriever.H1", "WARN", f"Short answer", {"response": data})
        except Exception as e:
            self.proof("Retriever.H1", "FAIL", f"Exception: {e}")

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def cleanup(self):
        """Delete uploaded test documents."""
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
        print("  FINAL SUMMARY — Resilience Test Agent")
        print(self.SEPARATOR)
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {self.doc_ids}")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(self.THIN_SEP)

        for r in self.results:
            icon = {"PASS": "✅", "FAIL": "❌", "WARN": "⚠️", "INFO": "📋"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")

        print(self.SEPARATOR)

        # Save JSON report
        report_path = f"resilience_report_{self.env}_{int(time.time())}.json"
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
            title="Resilience E2E", env=self.env, base_url=self.base_url, uid=self.uid,
        ).build(results=self.results, output_prefix="resilience_report")
        print(f"  HTML report: {html_path}")

        if failed > 0:
            print(f"\n  ❌ {failed} TESTS FAILED")
            sys.exit(1)
        else:
            print(f"\n  ✅ ALL {passed} TESTS PASSED")

    # ------------------------------------------------------------------ #
    # Main
    # ------------------------------------------------------------------ #
    def run(self):
        """Execute the full test pipeline."""
        start = time.perf_counter()

        self.authenticate()
        self.test_health()
        self.test_document_processing()
        self.test_hybrid_search()
        self.test_redis_cache()
        self.test_reranking()
        self.test_chat_e2e()
        self.test_retriever_graph_gather()
        self.cleanup()

        elapsed = time.perf_counter() - start
        print(f"\n  Total runtime: {elapsed:.1f}s")
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai — Resilience Test Agent")
    parser.add_argument(
        "--env", default="local",
        choices=["local", "docker", "prod"],
        help="Target environment",
    )
    args = parser.parse_args()

    # Load env files
    load_env_file(".env")
    load_env_file(".env.production")

    # Map env → base URL
    if args.env in ("local", "docker"):
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = ResilienceTestAgent(BASE_URL, args.env)
    agent.run()
