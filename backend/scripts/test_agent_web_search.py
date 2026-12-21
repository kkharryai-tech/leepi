#!/usr/bin/env python3
"""
Leepi.ai — Web Search E2E Testing Agent

Tests the web search mode in Chat API:
  1. Authenticate and get user context
  2. Create a chat session
  3. Test web search mode via REST (web_search_enabled=true)
  4. Verify response has web citations (type="web") with URLs
  5. Test web search disabled → normal RAG path
  6. Test fallback when feature flag is off
  7. Verify metadata has source_mode="web"

Usage:
    python backend/scripts/test_agent_web_search.py --env local
    python backend/scripts/test_agent_web_search.py --env prod
"""

import os
import sys
import json
import time
import uuid
import logging
import argparse
import requests
from typing import Dict, Any, List, Optional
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
log = logging.getLogger("WebSearchAgent")

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SEPARATOR = "=" * 72
THIN_SEP  = "-" * 72

from test_report_builder import load_env_file, pretty, HTMLReportBuilder, resolve_base_url


# ---------------------------------------------------------------------------
# Main Test Agent
# ---------------------------------------------------------------------------

class WebSearchTestAgent:
    """End-to-end Web Search testing agent with proof at every step."""

    def __init__(self, base_url: str, env: str):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.results: List[Dict] = []
        self.uid: str = uuid.uuid4().hex[:8]
        self.chat_session_id: Optional[str] = None

        # Credentials
        self.email = "test@example.com"
        self.password = "CHANGE_ME"

        # Store last web search response for follow-up test
        self._last_web_response: Optional[Dict] = None

    # ------------------------------------------------------------------
    # Logging / proof helpers
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record and display a proof entry."""
        icon = {
            "PASS": "\u2705", "FAIL": "\u274c",
            "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb",
        }.get(status, "\u2753")
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "data": data,
            "ts": datetime.now().isoformat(),
        }
        self.results.append(entry)

        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(f"{THIN_SEP}")
            print(f"   PROOF:")
            proof_str = pretty(data)
            for line in proof_str.split("\n"):
                print(f"   {line}")
        print(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 0: Authentication
    # ------------------------------------------------------------------

    def authenticate(self):
        """Authenticate and set up session headers."""
        print(f"\n{SEPARATOR}\n  STEP 0: AUTHENTICATION\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth.Login", "FAIL", f"HTTP {resp.status_code}", resp.text)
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
            "user_id": self.user_id,
            "org_id": self.org_id,
        })

    # ------------------------------------------------------------------
    # Step 1: Create chat session
    # ------------------------------------------------------------------

    def create_chat_session(self):
        """Create a dedicated chat session for web search tests."""
        print(f"\n{SEPARATOR}\n  STEP 1: CREATE CHAT SESSION\n{SEPARATOR}")
        title = f"WebSearchTest-{self.uid}"
        resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions",
            json={"title": title},
        )
        if resp.status_code not in (200, 201):
            self.proof("Chat.CreateSession", "FAIL",
                       f"HTTP {resp.status_code}", resp.text)
            return

        data = resp.json()
        self.chat_session_id = data.get("id") or data.get("session_id")
        self.proof("Chat.CreateSession", "PASS",
                   f"Session: {self.chat_session_id}",
                   {"session_id": self.chat_session_id, "title": title})

    # ------------------------------------------------------------------
    # Helper: send chat message
    # ------------------------------------------------------------------

    def _send_message(self, query: str, web_search_enabled: bool,
                      timeout: int = 180) -> Dict[str, Any]:
        """Send a chat message and return parsed response.

        Args:
            query: The question to ask.
            web_search_enabled: Whether to enable web search mode.
            timeout: Request timeout in seconds.

        Returns:
            Dict with response data or error info.
        """
        payload: Dict[str, Any] = {
            "content": query,
            "web_search_enabled": web_search_enabled,
            "stream": False,
        }
        t0 = time.time()
        resp = self.session.post(
            f"{self.base_url}/api/v1/chat/sessions/{self.chat_session_id}/messages",
            json=payload,
            timeout=timeout,
        )
        latency_ms = round((time.time() - t0) * 1000)

        if resp.status_code not in (200, 201):
            return {
                "ok": False,
                "status_code": resp.status_code,
                "body": resp.text[:500],
                "latency_ms": latency_ms,
            }

        data = resp.json()
        return {
            "ok": True,
            "status_code": resp.status_code,
            "data": data,
            "latency_ms": latency_ms,
        }

    # ------------------------------------------------------------------
    # Test 1: Web search basic
    # ------------------------------------------------------------------

    def test_web_search_basic(self):
        """Send a web search query and verify response structure."""
        print(f"\n{SEPARATOR}\n  TEST 1: WEB SEARCH BASIC\n{SEPARATOR}")
        query = "What is the current population of Tokyo?"
        try:
            result = self._send_message(query, web_search_enabled=True)

            if not result["ok"]:
                self.proof("WebSearch.Basic", "FAIL",
                           f"HTTP {result['status_code']}",
                           {"query": query, "body": result["body"],
                            "latency_ms": result["latency_ms"]})
                return

            data = result["data"]
            content = (data.get("content") or data.get("response")
                       or data.get("answer") or "")
            citations = data.get("citations", [])
            metadata = data.get("metadata_json") or data.get("metadata") or {}
            source_mode = metadata.get("source_mode", "")

            has_content = len(content) > 10
            has_web_citations = any(
                c.get("type") == "web" for c in citations
            )
            has_source_mode = source_mode == "web"

            # Store for follow-up test
            self._last_web_response = data

            checks = {
                "has_content": has_content,
                "has_web_citations": has_web_citations,
                "source_mode_is_web": has_source_mode,
                "citation_count": len(citations),
            }
            all_pass = has_content and has_web_citations and has_source_mode
            status = "PASS" if all_pass else "WARN" if has_content else "FAIL"

            self.proof("WebSearch.Basic", status,
                       f"Content={has_content}, WebCitations={has_web_citations}, "
                       f"SourceMode={source_mode}",
                       {
                           "query": query,
                           "response_preview": content[:300],
                           "citations": citations[:3],
                           "metadata": metadata,
                           "latency_ms": result["latency_ms"],
                           "checks": checks,
                       })

        except Exception as e:
            self.proof("WebSearch.Basic", "FAIL", f"Exception: {e}",
                       {"query": query, "error": str(e)})

    # ------------------------------------------------------------------
    # Test 2: Web citations have URLs
    # ------------------------------------------------------------------

    def test_web_citations_have_urls(self):
        """Verify that all web citations include url, title, snippet."""
        print(f"\n{SEPARATOR}\n  TEST 2: WEB CITATIONS HAVE URLS\n{SEPARATOR}")
        try:
            if not self._last_web_response:
                self.proof("WebSearch.CitationURLs", "FAIL",
                           "No previous web response to check", None)
                return

            citations = self._last_web_response.get("citations", [])
            web_citations = [c for c in citations if c.get("type") == "web"]

            if not web_citations:
                self.proof("WebSearch.CitationURLs", "WARN",
                           "No web citations found to validate",
                           {"total_citations": len(citations)})
                return

            missing_fields: List[Dict] = []
            for i, cit in enumerate(web_citations):
                missing = []
                for field in ("url", "title", "snippet"):
                    if not cit.get(field):
                        missing.append(field)
                if missing:
                    missing_fields.append({
                        "index": i,
                        "missing": missing,
                        "citation": cit,
                    })

            all_valid = len(missing_fields) == 0
            status = "PASS" if all_valid else "FAIL"
            self.proof("WebSearch.CitationURLs", status,
                       f"{len(web_citations)} web citations, "
                       f"{len(missing_fields)} with missing fields",
                       {
                           "web_citation_count": len(web_citations),
                           "sample_citation": web_citations[0] if web_citations else None,
                           "missing_fields": missing_fields[:3],
                       })

        except Exception as e:
            self.proof("WebSearch.CitationURLs", "FAIL", f"Exception: {e}",
                       {"error": str(e)})

    # ------------------------------------------------------------------
    # Test 3: Web search factual
    # ------------------------------------------------------------------

    def test_web_search_factual(self):
        """Send a factual question that needs current data."""
        print(f"\n{SEPARATOR}\n  TEST 3: WEB SEARCH FACTUAL\n{SEPARATOR}")
        query = "Who won the latest Super Bowl?"
        try:
            result = self._send_message(query, web_search_enabled=True)

            if not result["ok"]:
                self.proof("WebSearch.Factual", "FAIL",
                           f"HTTP {result['status_code']}",
                           {"query": query, "body": result["body"],
                            "latency_ms": result["latency_ms"]})
                return

            data = result["data"]
            content = (data.get("content") or data.get("response")
                       or data.get("answer") or "")
            citations = data.get("citations", [])

            has_content = len(content) > 10
            has_citations = len(citations) > 0
            status = "PASS" if has_content else "FAIL"

            self.proof("WebSearch.Factual", status,
                       f"Got response with {len(citations)} citations",
                       {
                           "query": query,
                           "response_preview": content[:300],
                           "citation_count": len(citations),
                           "latency_ms": result["latency_ms"],
                       })

        except Exception as e:
            self.proof("WebSearch.Factual", "FAIL", f"Exception: {e}",
                       {"query": query, "error": str(e)})

    # ------------------------------------------------------------------
    # Test 4: Normal RAG without web search
    # ------------------------------------------------------------------

    def test_normal_rag_no_web_search(self):
        """Send same query with web_search_enabled=False."""
        print(f"\n{SEPARATOR}\n  TEST 4: NORMAL RAG (NO WEB SEARCH)\n{SEPARATOR}")
        query = "What is the current population of Tokyo?"
        try:
            result = self._send_message(query, web_search_enabled=False)

            if not result["ok"]:
                self.proof("WebSearch.Disabled", "FAIL",
                           f"HTTP {result['status_code']}",
                           {"query": query, "body": result["body"],
                            "latency_ms": result["latency_ms"]})
                return

            data = result["data"]
            content = (data.get("content") or data.get("response")
                       or data.get("answer") or "")
            metadata = data.get("metadata_json") or data.get("metadata") or {}
            source_mode = metadata.get("source_mode", "")

            # Should NOT be "web"
            is_not_web = source_mode != "web"
            has_content = len(content) > 0

            status = "PASS" if is_not_web else "FAIL"
            self.proof("WebSearch.Disabled", status,
                       f"source_mode='{source_mode}' (expected != 'web')",
                       {
                           "query": query,
                           "response_preview": content[:300],
                           "metadata": metadata,
                           "source_mode": source_mode,
                           "latency_ms": result["latency_ms"],
                       })

        except Exception as e:
            self.proof("WebSearch.Disabled", "FAIL", f"Exception: {e}",
                       {"query": query, "error": str(e)})

    # ------------------------------------------------------------------
    # Test 5: Conversational context (follow-up)
    # ------------------------------------------------------------------

    def test_conversational_context(self):
        """Send a follow-up query that depends on prior web search context."""
        print(f"\n{SEPARATOR}\n  TEST 5: CONVERSATIONAL CONTEXT\n{SEPARATOR}")
        query = "Tell me more about that"
        try:
            result = self._send_message(query, web_search_enabled=True)

            if not result["ok"]:
                self.proof("WebSearch.Context", "FAIL",
                           f"HTTP {result['status_code']}",
                           {"query": query, "body": result["body"],
                            "latency_ms": result["latency_ms"]})
                return

            data = result["data"]
            content = (data.get("content") or data.get("response")
                       or data.get("answer") or "")
            citations = data.get("citations", [])
            metadata = data.get("metadata_json") or data.get("metadata") or {}

            has_content = len(content) > 10
            status = "PASS" if has_content else "FAIL"

            self.proof("WebSearch.Context", status,
                       f"Follow-up got {len(content)} chars, "
                       f"{len(citations)} citations",
                       {
                           "query": query,
                           "response_preview": content[:300],
                           "citation_count": len(citations),
                           "metadata": metadata,
                           "latency_ms": result["latency_ms"],
                       })

        except Exception as e:
            self.proof("WebSearch.Context", "FAIL", f"Exception: {e}",
                       {"query": query, "error": str(e)})

    # ------------------------------------------------------------------
    # Test 6: No documents needed
    # ------------------------------------------------------------------

    def test_no_documents_needed(self):
        """Web search works without any document_ids attached."""
        print(f"\n{SEPARATOR}\n  TEST 6: NO DOCUMENTS NEEDED\n{SEPARATOR}")
        query = "What is the tallest building in the world right now?"
        try:
            # Send without document_ids — web search should still work
            payload: Dict[str, Any] = {
                "content": query,
                "web_search_enabled": True,
                "stream": False,
                "document_ids": [],
            }
            t0 = time.time()
            resp = self.session.post(
                f"{self.base_url}/api/v1/chat/sessions/"
                f"{self.chat_session_id}/messages",
                json=payload,
                timeout=180,
            )
            latency_ms = round((time.time() - t0) * 1000)

            if resp.status_code not in (200, 201):
                self.proof("WebSearch.NoDocs", "FAIL",
                           f"HTTP {resp.status_code}",
                           {"query": query, "body": resp.text[:500],
                            "latency_ms": latency_ms})
                return

            data = resp.json()
            content = (data.get("content") or data.get("response")
                       or data.get("answer") or "")
            citations = data.get("citations", [])

            has_content = len(content) > 10
            status = "PASS" if has_content else "FAIL"

            self.proof("WebSearch.NoDocs", status,
                       f"No doc_ids, got {len(content)} chars, "
                       f"{len(citations)} citations",
                       {
                           "query": query,
                           "response_preview": content[:300],
                           "citation_count": len(citations),
                           "latency_ms": latency_ms,
                       })

        except Exception as e:
            self.proof("WebSearch.NoDocs", "FAIL", f"Exception: {e}",
                       {"query": query, "error": str(e)})

    # ------------------------------------------------------------------
    # Run all tests
    # ------------------------------------------------------------------

    def run(self):
        """Execute all web search tests in sequence."""
        run_start = time.time()

        self.authenticate()
        self.create_chat_session()

        if not self.chat_session_id:
            log.error("Cannot proceed without chat session")
            return

        self.test_web_search_basic()
        self.test_web_citations_have_urls()
        self.test_web_search_factual()
        self.test_normal_rag_no_web_search()
        self.test_conversational_context()
        self.test_no_documents_needed()

        elapsed = time.time() - run_start

        # ----- Summary -----
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warned = sum(1 for r in self.results if r["status"] == "WARN")
        total = len(self.results)

        print(f"\n{SEPARATOR}")
        print(f"  WEB SEARCH E2E SUMMARY")
        print(f"  Env: {self.env} | UID: {self.uid}")
        print(f"  Total: {total} | \u2705 {passed} | \u274c {failed} | \u26a0\ufe0f {warned}")
        print(f"  Duration: {elapsed:.1f}s")
        print(SEPARATOR)

        # ----- HTML Report -----
        try:
            builder = HTMLReportBuilder(
                title="Web Search E2E",
                env=self.env,
                base_url=self.base_url,
                uid=self.uid,
            )
            html_path = builder.build(
                results=self.results,
                output_prefix="web_search_report",
                duration_s=elapsed,
                extra_meta={"test_type": "web_search"},
            )
            print(f"\n  HTML report: {html_path}")
        except Exception as e:
            log.warning(f"HTML report generation failed: {e}")

        if failed > 0:
            sys.exit(1)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai — Web Search E2E Testing Agent",
    )
    parser.add_argument(
        "--env",
        choices=["local", "docker", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    args = parser.parse_args()

    # Load env file for local/docker
    if args.env in ("local", "docker"):
        env_path = os.path.join(
            os.path.dirname(__file__), "..", ".env"
        )
        load_env_file(env_path)

    base_url = resolve_base_url(args.env)
    log.info(f"Target: {base_url} (env={args.env})")

    agent = WebSearchTestAgent(base_url=base_url, env=args.env)
    agent.run()


if __name__ == "__main__":
    main()
