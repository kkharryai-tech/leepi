#!/usr/bin/env python3
"""
Leepi.ai -- Presentation Agent Real E2E Test

Fires the full chain with a real YouTube video:
  Gemini video understanding → Groq per-slide generation → structured sections

Two modes:
  --env local   Full chain: auth → backend /api/v1/agents/presentation/run
                            → RemoteAgentClient → agent-service → Gemini + Groq
  --env prod    Same, against Railway production

  --direct      Bypass backend; POST directly to agent-service:9000
                (no auth needed; useful for agent-service isolation testing)

Usage:
    python backend/scripts/test_agent_presentation.py --env local
    python backend/scripts/test_agent_presentation.py --env prod
    python backend/scripts/test_agent_presentation.py --env local --direct
"""

import argparse
import logging
import os
import sys
import time
from typing import Any, Optional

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
log = logging.getLogger("PresentationAgentE2E")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
TEST_VIDEO_URL = "https://www.youtube.com/watch?v=_gCXmKjDecU"

VALID_SECTION_TYPES = {
    "header", "text", "key_value", "table", "metric",
    "list", "alert", "checklist", "timeline", "chart_bar", "chart_pie",
}

ENV_URLS = {
    "local": "http://localhost:8001",
    "prod": "https://api.example.com",
}

DIRECT_AGENT_URL = "http://localhost:9000"

CREDENTIALS = {
    "email": os.environ.get("TEST_EMAIL", "test@example.com"),
    "password": os.environ.get("TEST_PASSWORD", "CHANGE_ME"),
}

# Agent run payload — 8 slides, General audience, Professional style
RUN_PAYLOAD_SOURCES = [
    {
        "type": "youtube_url",
        "value": TEST_VIDEO_URL,
        "label": "Test Video",
    }
]
RUN_OPTIONS = {
    "slide_count": 8,
    "audience": "General",
    "style": "Professional",
}
RUN_PROMPT = "Create a concise but comprehensive presentation covering the key points"

# ---------------------------------------------------------------------------
# Agent under test
# ---------------------------------------------------------------------------


class PresentationAgentE2E:
    def __init__(self, base_url: str, env: str, direct: bool) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.direct = direct
        self.session = requests.Session()
        self.session.headers["Content-Type"] = "application/json"
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None
        self.results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Result recording (same pattern as other E2E scripts)
    # ------------------------------------------------------------------

    def _record(
        self,
        step: str,
        passed: bool,
        duration_ms: int,
        proof: Optional[dict[str, Any]] = None,
        error: Optional[str] = None,
    ) -> None:
        entry = {
            "step": step,
            "passed": passed,
            "duration_ms": duration_ms,
            "proof": proof or {},
            "error": error,
        }
        self.results.append(entry)

        icon = "✅" if passed else "❌"
        status = "PASS" if passed else "FAIL"
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}  ({duration_ms}ms)")
        if error:
            log.info(f"     ERROR: {error}")
        if proof:
            import json
            text = json.dumps(proof, indent=2, default=str)
            if len(text) > 800:
                text = text[:800] + "\n  ... (truncated)"
            log.info(f"{THIN_SEP}")
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Step 1: Auth (skipped in --direct mode)
    # ------------------------------------------------------------------

    def auth(self) -> bool:
        t0 = time.time()
        log.info(f"\n{'#' * 72}")
        log.info("STEP 1: Authenticate")
        log.info('#' * 72)

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json=CREDENTIALS,
                timeout=15,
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
        token = data.get("access_token")
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

        # Fetch /me for user_id / org_id
        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me", timeout=15)
        if me_resp.status_code != 200:
            self._record(
                "auth", False, int((time.time() - t0) * 1000),
                error=f"/me failed: HTTP {me_resp.status_code}: {me_resp.text[:200]}",
            )
            return False

        me = me_resp.json()
        self.user_id = me.get("id") or me.get("user_id")
        self.org_id = (
            me.get("organization_id") or me.get("org_id") or me.get("current_org_id")
        )
        if self.user_id:
            self.session.headers["X-User-Id"] = self.user_id
        if self.org_id:
            self.session.headers["X-Org-Id"] = self.org_id

        self._record("auth", True, int((time.time() - t0) * 1000), proof={
            "user_id": self.user_id,
            "org_id": self.org_id,
            "email": CREDENTIALS["email"],
        })
        return True

    # ------------------------------------------------------------------
    # Step 2: Run Presentation Agent
    # ------------------------------------------------------------------

    def run_agent(self) -> Optional[dict[str, Any]]:
        t0 = time.time()
        log.info(f"\n{'#' * 72}")
        log.info("STEP 2: Run Presentation Agent")
        log.info(f"  Video: {TEST_VIDEO_URL}")
        log.info(f"  Options: {RUN_OPTIONS}")
        log.info(f"  (may take 30–90s — Gemini + parallel Groq calls)")
        log.info('#' * 72)

        if self.direct:
            # Direct to agent-service — body includes user_id + org_id
            url = f"{DIRECT_AGENT_URL}/agents/presentation/run"
            payload = {
                "user_id": self.user_id or "test-user",
                "org_id": self.org_id or "test-org",
                "sources": RUN_PAYLOAD_SOURCES,
                "prompt": RUN_PROMPT,
                "options": RUN_OPTIONS,
            }
        else:
            # Through backend — auth headers already set on session
            url = f"{self.base_url}/api/v1/agents/presentation/run"
            payload = {
                "sources": RUN_PAYLOAD_SOURCES,
                "prompt": RUN_PROMPT,
                "options": RUN_OPTIONS,
            }

        try:
            resp = self.session.post(url, json=payload, timeout=180)
        except requests.Timeout:
            self._record(
                "run_agent", False, int((time.time() - t0) * 1000),
                error="Request timed out after 180s",
            )
            return None
        except requests.ConnectionError as e:
            self._record(
                "run_agent", False, int((time.time() - t0) * 1000),
                error=f"Connection error: {e}",
            )
            return None

        elapsed = int((time.time() - t0) * 1000)

        if resp.status_code not in (200, 202):
            self._record(
                "run_agent", False, elapsed,
                error=f"HTTP {resp.status_code}: {resp.text[:400]}",
            )
            return None

        try:
            result = resp.json()
        except Exception as e:
            self._record("run_agent", False, elapsed, error=f"Invalid JSON: {e}")
            return None

        # If 202 (async mode), poll GET /workflows/executions/{id} until done
        if resp.status_code == 202 and not result.get("sections"):
            execution_id = result.get("execution_id")
            if not execution_id:
                self._record("run_agent", False, elapsed, error="202 but no execution_id")
                return None

            poll_url = f"{self.base_url}/api/v1/workflows/executions/{execution_id}"
            log.info(f"  → 202 Accepted — polling {poll_url}")
            for attempt in range(120):
                time.sleep(2 if attempt < 5 else 5)
                try:
                    poll_resp = self.session.get(poll_url, timeout=15)
                except Exception as poll_err:
                    log.info(f"  Poll {attempt}: network error: {poll_err}")
                    continue
                if poll_resp.status_code != 200:
                    log.info(f"  Poll {attempt}: HTTP {poll_resp.status_code}")
                    continue
                poll_data = poll_resp.json()
                status = poll_data.get("status", "unknown")
                log.info(f"  Poll {attempt}: status={status}")
                if status == "completed":
                    sd = poll_data.get("structured_data") or {}
                    result["sections"] = sd.get("sections", [])
                    result["metadata"] = sd.get("metadata", {})
                    elapsed = int((time.time() - t0) * 1000)
                    break
                if status == "failed":
                    elapsed = int((time.time() - t0) * 1000)
                    self._record(
                        "run_agent", False, elapsed,
                        error=f"Agent failed: {poll_data.get('error_message', 'unknown')}",
                    )
                    return None
            else:
                elapsed = int((time.time() - t0) * 1000)
                self._record("run_agent", False, elapsed, error="Polling timed out after 120 attempts")
                return None

        sections = result.get("sections", [])
        metadata = result.get("metadata", {})

        self._record("run_agent", True, elapsed, proof={
            "execution_id": result.get("execution_id", "N/A (direct mode)"),
            "sections_count": len(sections),
            "metadata": metadata,
            "section_types": [s.get("type") for s in sections],
        })
        return result

    # ------------------------------------------------------------------
    # Step 3: Validate structure
    # ------------------------------------------------------------------

    def validate(self, result: dict[str, Any]) -> bool:
        t0 = time.time()
        log.info(f"\n{'#' * 72}")
        log.info("STEP 3: Validate result structure")
        log.info('#' * 72)

        failures: list[str] = []
        sections = result.get("sections", [])
        metadata = result.get("metadata", {})

        # execution_id present (full chain only)
        if not self.direct and not result.get("execution_id"):
            failures.append("Missing execution_id (backend did not persist the run)")

        # Sections non-empty
        if not sections:
            failures.append("No sections returned")
        elif len(sections) < 3:
            failures.append(f"Too few sections: {len(sections)} (expected ≥ 3)")

        # Per-section schema
        for i, section in enumerate(sections):
            s_type = section.get("type")
            s_title = section.get("title")
            s_data = section.get("data")

            if not s_type:
                failures.append(f"Section {i}: missing 'type'")
            elif s_type not in VALID_SECTION_TYPES:
                failures.append(f"Section {i}: unknown type '{s_type}'")

            if not s_title or not isinstance(s_title, str):
                failures.append(f"Section {i}: missing or empty 'title'")

            if s_data is None or not isinstance(s_data, dict):
                failures.append(f"Section {i}: 'data' must be a non-null dict")

        # At least one substantive section type
        section_types = {s.get("type") for s in sections}
        substantive = {"header", "text", "list", "key_value", "table", "metric"}
        if sections and not section_types.intersection(substantive):
            failures.append(
                f"No substantive sections found (got: {section_types}). "
                "Expected at least one of: header, text, list, key_value, table, metric"
            )

        # Metadata present and slide_count > 0
        if not metadata:
            failures.append("Missing metadata dict")
        elif not metadata.get("slide_count"):
            failures.append("metadata.slide_count is 0 or missing")

        elapsed = int((time.time() - t0) * 1000)
        passed = len(failures) == 0

        self._record(
            "validate_structure",
            passed,
            elapsed,
            proof={
                "sections_count": len(sections),
                "section_types": sorted(section_types),
                "metadata": metadata,
                "failures": failures,
            },
            error="\n".join(failures) if failures else None,
        )
        return passed

    # ------------------------------------------------------------------
    # Step 4: Print slide table
    # ------------------------------------------------------------------

    def print_slides(self, result: dict[str, Any]) -> None:
        sections = result.get("sections", [])
        log.info(f"\n{SEPARATOR}")
        log.info(f"  📊  GENERATED SLIDES ({len(sections)} total)")
        log.info(THIN_SEP)
        for i, s in enumerate(sections, 1):
            stype = s.get("type", "?")
            title = s.get("title", "")
            log.info(f"  {i:2d}.  [{stype:<12}]  {title}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Run all steps
    # ------------------------------------------------------------------

    def run(self) -> bool:
        log.info(f"\n{'#' * 72}")
        log.info("  🎬  Presentation Agent — Real E2E Test")
        log.info(f"  Video : {TEST_VIDEO_URL}")
        log.info(f"  Env   : {self.env}  ({'direct → agent-service:9000' if self.direct else f'full chain → {self.base_url}'})")
        log.info('#' * 72)

        # Auth (skip in direct mode)
        if not self.direct:
            if not self.auth():
                return False
        else:
            log.info("\n  [direct mode] Skipping auth — posting directly to agent-service")

        # Run agent
        result = self.run_agent()
        if result is None:
            return False

        # Validate
        passed = self.validate(result)

        # Print slides table regardless of pass/fail
        self.print_slides(result)

        # Summary
        total = len(self.results)
        passed_count = sum(1 for r in self.results if r["passed"])
        log.info(f"\n{SEPARATOR}")
        if passed_count == total:
            log.info(f"  ✅  ALL {total} CHECKS PASSED")
        else:
            failed_count = total - passed_count
            log.info(f"  ❌  {failed_count}/{total} CHECKS FAILED")
            for r in self.results:
                if not r["passed"]:
                    log.info(f"     - {r['step']}: {r.get('error', 'unknown error')}")
        log.info(SEPARATOR)

        return passed


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Presentation Agent real E2E test")
    parser.add_argument(
        "--env",
        default="local",
        choices=list(ENV_URLS.keys()),
        help="Environment: local (localhost:8001) or prod (Railway)",
    )
    parser.add_argument(
        "--direct",
        action="store_true",
        help="Skip backend; POST directly to agent-service on port 9000",
    )
    args = parser.parse_args()

    base_url = ENV_URLS[args.env]
    agent = PresentationAgentE2E(base_url=base_url, env=args.env, direct=args.direct)
    passed = agent.run()
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
