#!/usr/bin/env python3
"""
Leepi.ai — Load & Performance Test Agent (v2)

Multi-user load testing against Docker instance. Registers N test users,
then hammers all endpoints concurrently: uploads, RAG, chat, workflows,
downloads. Shows actual request/response payloads in proofs.

Measures: latency p50/p95/p99, throughput, error rates, Docker CPU/memory,
DB pool utilization, component health under load.

8 Scenarios:
  1. Baseline          — Single-user sequential: upload → RAG → chat → download → workflow
  2. Concurrent Uploads — 5 users uploading simultaneously
  3. Step-Load Mixed   — 10 → 20 → 30 concurrent (RAG + chat + downloads)
  4. Concurrent Chat   — 10 users × 3 messages each, simultaneously
  5. Concurrent Workflows — 3 users generating workflows (expect 429s)
  6. Mixed Workload    — 20 concurrent: 3 uploads + 6 RAG + 5 chat + 3 downloads + 3 workflows
  7. Sustained Mixed   — 40 mixed ops over 60s (detect resource creep)
  8. Spike Mixed       — 10s idle → 20 concurrent mixed burst

Usage:
    python3 backend/scripts/test_agent_load.py --env docker
    python3 backend/scripts/test_agent_load.py --env docker --users 5
    python3 backend/scripts/test_agent_load.py --env docker --scenarios baseline,spike_mixed
    python3 backend/scripts/test_agent_load.py --env docker --skip-workflows
"""

import argparse
import concurrent.futures
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import requests

from test_report_builder import load_env_file

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("LoadAgent")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RequestMetric:
    """Single request measurement."""
    scenario: str
    endpoint: str
    method: str
    status_code: int
    latency_ms: float
    response_bytes: int
    error: Optional[str]
    timestamp: float
    user_email: str = ""


@dataclass
class ResourceSnapshot:
    """Container + component health at a point in time."""
    timestamp: float
    cpu_percent: Optional[float] = None
    memory_mb: Optional[float] = None
    memory_limit_mb: Optional[float] = None
    memory_percent: Optional[float] = None
    net_io_rx_mb: Optional[float] = None
    net_io_tx_mb: Optional[float] = None
    db_pool_checked_out: Optional[int] = None
    db_pool_size: Optional[int] = None
    db_pool_overflow: Optional[int] = None
    db_latency_ms: Optional[int] = None
    redis_latency_ms: Optional[int] = None
    qdrant_latency_ms: Optional[int] = None
    llm_latency_ms: Optional[int] = None


@dataclass
class ScenarioResult:
    """Aggregated results for one scenario."""
    name: str
    concurrency: int
    total_requests: int
    successful: int
    failed: int
    error_rate: float
    duration_s: float
    throughput_rps: float
    latency_p50_ms: float
    latency_p95_ms: float
    latency_p99_ms: float
    latency_mean_ms: float
    latency_min_ms: float
    latency_max_ms: float
    latency_stddev_ms: float


@dataclass
class UserContext:
    """Authenticated user session for multi-user load testing."""
    email: str
    password: str
    user_id: str
    org_id: str
    session: requests.Session


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEPARATOR = "=" * 72
THIN_SEP = "-" * 72

ALL_SCENARIOS = [
    "baseline",
    "concurrent_uploads",
    "step_load_mixed",
    "concurrent_chat",
    "concurrent_workflows",
    "mixed_workload",
    "sustained_mixed",
    "spike_mixed",
]

WORKFLOW_SCENARIOS = {"concurrent_workflows", "mixed_workload"}

RAG_QUERIES = [
    "What is the Higgs boson?",
    "Who discovered the Higgs boson?",
    "What is the Higgs mechanism?",
    "When was the Higgs boson confirmed?",
    "What is the Large Hadron Collider?",
    "What is the Standard Model of physics?",
    "How does the Higgs field give mass to particles?",
    "What is CERN and what do they do?",
    "What was the 2013 Nobel Prize in Physics for?",
    "Who are Peter Higgs and Francois Englert?",
]

WORKFLOW_PROMPTS = [
    "Create a study guide summarizing key physics concepts about particle physics",
    "Generate a comparison of the major particle physics discoveries",
    "Build a timeline of important events in particle physics research",
]


# ---------------------------------------------------------------------------
# Load Test Agent
# ---------------------------------------------------------------------------

class LoadTestAgent:
    """Multi-user load & performance test agent."""

    def __init__(self, base_url: str, env: str, container_name: str,
                 scenarios: List[str], skip_workflows: bool, num_users: int):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.container_name = container_name
        self.requested_scenarios = scenarios
        self.skip_workflows = skip_workflows
        self.num_users = num_users

        # Primary session (user 0 / admin)
        self.session = requests.Session()
        self.session.timeout = 120
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        self.results: List[Dict] = []
        self.doc_ids: List[str] = []        # Primary user's docs
        self.user_doc_ids: Dict[str, List[str]] = {}  # email → [doc_ids]
        self.session_ids: List[str] = []
        self.uid = uuid.uuid4().hex[:12]

        self.email = "test@example.com"
        self.password = "CHANGE_ME"

        # Multi-user pool
        self.users: List[UserContext] = []

        # Metrics (thread-safe)
        self.metrics: List[RequestMetric] = []
        self.snapshots: List[ResourceSnapshot] = []
        self.scenario_results: List[ScenarioResult] = []
        self._metrics_lock = threading.Lock()
        self._snap_lock = threading.Lock()
        self._monitoring = False
        self._monitor_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------ #
    # Proof recording
    # ------------------------------------------------------------------ #
    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a PASS/FAIL/WARN/INFO proof entry."""
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "?")
        entry = {
            "step": step, "status": status, "summary": summary,
            "data": data, "ts": datetime.now().isoformat(),
        }
        self.results.append(entry)
        print(f"\n{SEPARATOR}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data is not None:
            print(THIN_SEP)
            print("   PROOF:")
            for line in json.dumps(data, indent=2, default=str).split("\n"):
                print(f"   {line}")
        print(SEPARATOR)

    # ------------------------------------------------------------------ #
    # Auth — primary user
    # ------------------------------------------------------------------ #
    def authenticate(self):
        """Login primary user."""
        print(f"\n{SEPARATOR}\n  AUTHENTICATION (primary)\n{SEPARATOR}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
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
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})
        self.proof("Auth.Login", "PASS", f"Logged in as {self.email}",
                   {"user_id": self.user_id, "org_id": self.org_id})

    # ------------------------------------------------------------------ #
    # Multi-user setup
    # ------------------------------------------------------------------ #
    def setup_users(self):
        """Register and authenticate N test users for concurrent load."""
        print(f"\n{SEPARATOR}\n  REGISTERING {self.num_users} LOAD TEST USERS\n{SEPARATOR}")

        for i in range(self.num_users):
            email = f"loadtest_{self.uid}_{i}@test.com"
            password = "LoadTest1234@"

            # Register
            resp = requests.post(f"{self.base_url}/api/v1/auth/register", json={
                "email": email, "password": password, "full_name": f"Load User {i}",
            }, timeout=15)
            if resp.status_code not in (200, 201):
                log.warning(f"Failed to register {email}: HTTP {resp.status_code}")
                continue

            # Login
            s = requests.Session()
            s.timeout = 120
            login_resp = s.post(f"{self.base_url}/api/v1/auth/login", json={
                "username": email, "email": email, "password": password,
            }, timeout=15)
            if login_resp.status_code != 200:
                log.warning(f"Failed to login {email}: HTTP {login_resp.status_code}")
                continue

            token = login_resp.json()["access_token"]
            s.headers.update({"Authorization": f"Bearer {token}"})
            me = s.get(f"{self.base_url}/api/v1/auth/me", timeout=15).json()
            uid = me["id"]
            oid = me.get("org_id") or me.get("current_org_id")
            s.headers.update({"X-User-Id": uid, "X-Org-Id": oid})

            self.users.append(UserContext(
                email=email, password=password, user_id=uid, org_id=oid, session=s,
            ))

        self.proof("Auth.Users", "PASS" if len(self.users) == self.num_users else "WARN",
                   f"Registered {len(self.users)}/{self.num_users} test users",
                   {"users": [u.email for u in self.users]})

        # Upload a test doc for each user (parallel) so they have their own content
        self._setup_user_docs()

    def _setup_user_docs(self):
        """Upload one test document per user concurrently."""
        if not self.users:
            return
        print(f"\n{SEPARATOR}\n  UPLOADING DOCS FOR {len(self.users)} USERS\n{SEPARATOR}")

        def _upload_for_user(idx: int) -> Optional[Tuple[str, str]]:
            """Upload a doc for user at idx. Returns (email, doc_id) or None."""
            user = self.users[idx]
            s = requests.Session()
            s.headers.update(dict(user.session.headers))
            s.timeout = 120
            content = self._make_test_content(idx + 100)
            fname = f"load_user_{self.uid}_{idx}.txt"
            try:
                resp = s.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (fname, content.encode("utf-8"), "text/plain")},
                    timeout=60,
                )
                if resp.status_code not in (200, 201):
                    log.warning(f"Upload HTTP {resp.status_code} for {user.email}: {resp.text[:200]}")
                    return None
                doc_id = resp.json().get("id")
                if not doc_id:
                    log.warning(f"No doc id in response for {user.email}: {resp.json()}")
                    return None
                # Poll for processing completion
                for _ in range(40):
                    time.sleep(3)
                    r = s.get(f"{self.base_url}/api/v1/documents/{doc_id}", timeout=15)
                    if r.status_code == 200:
                        st = r.json().get("status", "")
                        if st == "completed":
                            return (user.email, doc_id)
                        if st in ("failed", "error"):
                            return None
                return (user.email, doc_id)  # Timeout but doc may still be usable
            except Exception as e:
                log.warning(f"Doc upload failed for {user.email}: {e}")
                return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.users)) as pool:
            futures = [pool.submit(_upload_for_user, i) for i in range(len(self.users))]
            results = [f.result(timeout=180) for f in futures]

        for r in results:
            if r:
                email, doc_id = r
                self.user_doc_ids.setdefault(email, []).append(doc_id)

        ok = sum(1 for r in results if r)
        self.proof("Auth.UserDocs", "PASS" if ok == len(self.users) else "WARN",
                   f"Uploaded docs for {ok}/{len(self.users)} users",
                   {"user_docs": {k: v for k, v in self.user_doc_ids.items()}})

    def _get_user(self, idx: int) -> UserContext:
        """Get user by index (wraps around)."""
        if not self.users:
            # Fallback: wrap primary session as a UserContext
            return UserContext(
                email=self.email, password=self.password,
                user_id=self.user_id or "", org_id=self.org_id or "",
                session=self.session,
            )
        return self.users[idx % len(self.users)]

    def _get_user_docs(self, user_email: str) -> List[str]:
        """Get doc_ids for a specific user. Falls back to primary user's docs."""
        if user_email and user_email in self.user_doc_ids:
            return self.user_doc_ids[user_email]
        return self.doc_ids  # Fallback to primary user's docs

    def _make_user_thread_session(self, user_idx: int) -> Tuple[requests.Session, str]:
        """Create a thread-local session for a specific user. Returns (session, email)."""
        user = self._get_user(user_idx)
        s = requests.Session()
        s.headers.update(dict(user.session.headers))
        s.timeout = 120
        return s, user.email

    # ------------------------------------------------------------------ #
    # Timed request helper
    # ------------------------------------------------------------------ #
    def _timed_request(
        self, scenario: str, method: str, url: str,
        session: Optional[requests.Session] = None,
        user_email: str = "",
        **kwargs,
    ) -> Optional[requests.Response]:
        """Execute a request, record metrics, return response."""
        s = session or self.session
        endpoint = f"{method} {url.replace(self.base_url, '')}"
        t0 = time.perf_counter()
        try:
            resp = s.request(method, url, **kwargs)
            latency_ms = (time.perf_counter() - t0) * 1000
            metric = RequestMetric(
                scenario=scenario, endpoint=endpoint, method=method,
                status_code=resp.status_code, latency_ms=latency_ms,
                response_bytes=len(resp.content), error=None,
                timestamp=time.time(), user_email=user_email,
            )
            with self._metrics_lock:
                self.metrics.append(metric)
            return resp
        except Exception as e:
            latency_ms = (time.perf_counter() - t0) * 1000
            metric = RequestMetric(
                scenario=scenario, endpoint=endpoint, method=method,
                status_code=0, latency_ms=latency_ms,
                response_bytes=0, error=str(e),
                timestamp=time.time(), user_email=user_email,
            )
            with self._metrics_lock:
                self.metrics.append(metric)
            return None

    # ------------------------------------------------------------------ #
    # Background resource monitor
    # ------------------------------------------------------------------ #
    def _start_monitoring(self):
        self._monitoring = True
        self._monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._monitor_thread.start()

    def _stop_monitoring(self):
        self._monitoring = False
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            self._monitor_thread = None

    def _monitor_loop(self):
        while self._monitoring:
            snap = ResourceSnapshot(timestamp=time.time())
            try:
                result = subprocess.run(
                    ["docker", "stats", self.container_name, "--no-stream", "--format",
                     "{{.CPUPerc}}\t{{.MemUsage}}\t{{.MemPerc}}\t{{.NetIO}}"],
                    capture_output=True, text=True, timeout=5,
                )
                if result.returncode == 0 and result.stdout.strip():
                    self._parse_docker_stats(result.stdout.strip(), snap)
            except (subprocess.TimeoutExpired, FileNotFoundError, Exception):
                pass
            try:
                resp = requests.get(f"{self.base_url}/health/detailed", timeout=5)
                if resp.status_code == 200:
                    self._parse_health(resp.json(), snap)
            except Exception:
                pass
            with self._snap_lock:
                self.snapshots.append(snap)
            time.sleep(2)

    def _parse_docker_stats(self, line: str, snap: ResourceSnapshot):
        parts = line.split("\t")
        if len(parts) >= 3:
            try:
                snap.cpu_percent = float(parts[0].strip().rstrip("%"))
            except ValueError:
                pass
            try:
                mem_parts = parts[1].strip().split("/")
                snap.memory_mb = self._parse_mem_value(mem_parts[0].strip())
                snap.memory_limit_mb = self._parse_mem_value(mem_parts[1].strip())
            except (IndexError, ValueError):
                pass
            try:
                snap.memory_percent = float(parts[2].strip().rstrip("%"))
            except ValueError:
                pass
            if len(parts) >= 4:
                try:
                    net_parts = parts[3].strip().split("/")
                    snap.net_io_rx_mb = self._parse_mem_value(net_parts[0].strip())
                    snap.net_io_tx_mb = self._parse_mem_value(net_parts[1].strip())
                except (IndexError, ValueError):
                    pass

    @staticmethod
    def _parse_mem_value(s: str) -> float:
        s = s.strip()
        multipliers = {
            "gib": 1024, "gb": 1000, "mib": 1, "mb": 1,
            "kib": 1 / 1024, "kb": 1 / 1000, "b": 1 / (1024 * 1024),
        }
        s_lower = s.lower()
        for suffix, mult in multipliers.items():
            if s_lower.endswith(suffix):
                return float(s_lower[: -len(suffix)].strip()) * mult
        return float(s)

    def _parse_health(self, data: Dict, snap: ResourceSnapshot):
        for comp in data.get("components", []):
            name = comp.get("name", "")
            latency = comp.get("latency_ms")
            details = comp.get("details", {})
            if name == "database":
                snap.db_latency_ms = latency
                snap.db_pool_checked_out = details.get("checked_out")
                snap.db_pool_size = details.get("size")
                snap.db_pool_overflow = details.get("overflow")
            elif name == "redis":
                snap.redis_latency_ms = latency
            elif name == "vector_store":
                snap.qdrant_latency_ms = latency
            elif name == "llm_provider":
                snap.llm_latency_ms = latency

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    @staticmethod
    def _percentile(sorted_vals: List[float], p: float) -> float:
        if not sorted_vals:
            return 0.0
        k = (len(sorted_vals) - 1) * (p / 100.0)
        f = int(k)
        c = min(f + 1, len(sorted_vals) - 1)
        d = k - f
        return sorted_vals[f] + d * (sorted_vals[c] - sorted_vals[f])

    def _compute_scenario_result(self, name: str, concurrency: int, duration_s: float) -> ScenarioResult:
        with self._metrics_lock:
            scenario_metrics = [m for m in self.metrics if m.scenario == name]
        latencies = sorted([m.latency_ms for m in scenario_metrics])
        successful = sum(1 for m in scenario_metrics if 200 <= m.status_code < 400)
        failed = len(scenario_metrics) - successful
        total = len(scenario_metrics)
        stddev = statistics.stdev(latencies) if len(latencies) >= 2 else 0.0
        result = ScenarioResult(
            name=name, concurrency=concurrency, total_requests=total,
            successful=successful, failed=failed,
            error_rate=failed / total if total > 0 else 0.0,
            duration_s=round(duration_s, 2),
            throughput_rps=round(successful / duration_s, 2) if duration_s > 0 else 0.0,
            latency_p50_ms=round(self._percentile(latencies, 50), 1),
            latency_p95_ms=round(self._percentile(latencies, 95), 1),
            latency_p99_ms=round(self._percentile(latencies, 99), 1),
            latency_mean_ms=round(statistics.mean(latencies), 1) if latencies else 0.0,
            latency_min_ms=round(min(latencies), 1) if latencies else 0.0,
            latency_max_ms=round(max(latencies), 1) if latencies else 0.0,
            latency_stddev_ms=round(stddev, 1),
        )
        self.scenario_results.append(result)
        return result

    # ------------------------------------------------------------------ #
    # Helpers — return rich dicts for proof data
    # ------------------------------------------------------------------ #
    def _make_test_content(self, idx: int = 0) -> str:
        marker = f"LOAD_MARKER_{self.uid}_{idx}"
        return (
            f"The Higgs boson {marker} is an elementary particle in the Standard Model "
            "of particle physics. It was first theorized in 1964 by Peter Higgs, Francois "
            "Englert, and Robert Brout. The particle was experimentally confirmed at CERN "
            "in 2012 using the Large Hadron Collider. The Higgs field gives mass to "
            "fundamental particles through the Higgs mechanism, solving the mass problem "
            "in gauge theory. The discovery was awarded the 2013 Nobel Prize in Physics. "
            "The Standard Model describes twelve fundamental fermions and four fundamental "
            "forces: electromagnetic, weak nuclear, strong nuclear, and gravitational. "
            "Quarks and leptons make up all known matter, while gauge bosons mediate forces. "
            f"This document is test content for load testing. Marker: {marker}."
        )

    def _upload_and_poll(
        self, scenario: str, filename: str, content: str,
        session: Optional[requests.Session] = None,
        user_email: str = "", timeout_s: int = 120,
    ) -> Optional[str]:
        """Upload and poll. Returns doc_id or None."""
        s = session or self.session
        resp = self._timed_request(
            scenario, "POST", f"{self.base_url}/api/v1/documents/",
            session=s, user_email=user_email,
            files={"file": (filename, content.encode("utf-8"), "text/plain")},
        )
        if resp is None or resp.status_code not in (200, 201):
            return None
        doc_id = resp.json()["id"]
        self.doc_ids.append(doc_id)
        for _ in range(timeout_s):
            time.sleep(1)
            r = self._timed_request(
                scenario, "GET", f"{self.base_url}/api/v1/documents/{doc_id}",
                session=s, user_email=user_email,
            )
            if r is None or r.status_code != 200:
                continue
            status = r.json().get("status", "unknown")
            if status == "completed":
                return doc_id
            if status == "failed":
                return None
        return None

    def _rag_query(
        self, scenario: str, query: str, doc_ids: List[str],
        session: Optional[requests.Session] = None, user_email: str = "",
    ) -> Optional[Dict]:
        """RAG query. Returns dict with answer, sources, latency — or None."""
        t0 = time.perf_counter()
        resp = self._timed_request(
            scenario, "POST", f"{self.base_url}/api/v1/rag/query",
            session=session, user_email=user_email,
            json={"query": query, "document_ids": doc_ids[:1], "top_k": 5},
            timeout=120,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp is not None and resp.status_code == 200:
            data = resp.json()
            answer = data.get("answer", data.get("response", ""))
            sources = data.get("sources", data.get("citations", []))
            return {
                "query": query,
                "answer_preview": answer[:200] if answer else "",
                "answer_length": len(answer) if answer else 0,
                "source_count": len(sources) if isinstance(sources, list) else 0,
                "latency_ms": round(elapsed_ms, 1),
                "user": user_email,
            }
        return None

    def _chat_message(
        self, scenario: str, session_id: str, message: str, doc_ids: List[str],
        session: Optional[requests.Session] = None, user_email: str = "",
    ) -> Optional[Dict]:
        """Send one chat message. Returns dict with content, citations — or None."""
        s = session or self.session
        t0 = time.perf_counter()
        payload: Dict[str, Any] = {"content": message}
        if doc_ids:
            payload["document_ids"] = doc_ids[:1]
        resp = self._timed_request(
            scenario, "POST",
            f"{self.base_url}/api/v1/chat/sessions/{session_id}/messages",
            session=s, user_email=user_email, json=payload, timeout=120,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp is not None and resp.status_code in (200, 201):
            data = resp.json()
            content = data.get("content", data.get("answer", ""))
            citations = data.get("citations", data.get("sources", []))
            return {
                "request": {"message": message, "doc_ids": doc_ids[:1]},
                "response": {
                    "content_preview": content[:200] if content else "",
                    "content_length": len(content) if content else 0,
                    "citation_count": len(citations) if isinstance(citations, list) else 0,
                },
                "latency_ms": round(elapsed_ms, 1),
                "user": user_email,
            }
        return None

    def _chat_flow(
        self, scenario: str, label: str, messages: List[str],
        doc_ids: List[str], session: Optional[requests.Session] = None,
        user_email: str = "",
    ) -> Optional[Dict]:
        """Create session + send messages. Returns summary dict or None."""
        s = session or self.session
        resp = self._timed_request(
            scenario, "POST", f"{self.base_url}/api/v1/chat/sessions",
            session=s, user_email=user_email,
            json={"title": f"load-{self.uid}-{label}"},
        )
        if resp is None or resp.status_code not in (200, 201):
            return None
        session_id = resp.json()["id"]
        self.session_ids.append(session_id)

        msg_results = []
        for msg in messages:
            result = self._chat_message(scenario, session_id, msg, doc_ids, session=s, user_email=user_email)
            if result:
                msg_results.append(result)
            else:
                return None

        return {
            "session_id": session_id,
            "user": user_email,
            "messages_sent": len(messages),
            "messages_ok": len(msg_results),
            "exchanges": msg_results,
        }

    def _workflow_flow(
        self, scenario: str, prompt: str, doc_ids: List[str],
        session: Optional[requests.Session] = None, user_email: str = "",
    ) -> Optional[Dict]:
        """Generate-and-run workflow. Returns summary dict or None."""
        s = session or self.session
        payload: Dict[str, Any] = {"prompt": prompt}
        if doc_ids:
            payload["document_ids"] = doc_ids[:1]
        t0 = time.perf_counter()
        resp = self._timed_request(
            scenario, "POST", f"{self.base_url}/api/v1/workflows/generate-and-run",
            session=s, user_email=user_email, json=payload,
        )
        if resp is None:
            return {"status": "error", "error": "no_response", "user": user_email, "prompt": prompt}
        if resp.status_code == 429:
            return {"status": "rate_limited", "code": 429, "user": user_email, "prompt": prompt}
        if resp.status_code not in (200, 201, 202):
            return {"status": "error", "code": resp.status_code, "error": resp.text[:300],
                    "user": user_email, "prompt": prompt}

        data = resp.json()
        exec_id = data.get("execution_id")
        wf_name = data.get("workflow_name", "unknown")
        if not exec_id:
            return {"status": "error", "error": "no_execution_id", "response": str(data)[:300],
                    "user": user_email, "prompt": prompt}

        # Poll
        final_status = "timeout"
        for _ in range(60):
            time.sleep(3)
            r = self._timed_request(
                scenario, "GET",
                f"{self.base_url}/api/v1/workflows/executions/{exec_id}",
                session=s, user_email=user_email,
            )
            if r is None or r.status_code != 200:
                continue
            st = r.json().get("status", "unknown")
            if st == "completed":
                final_status = "completed"
                break
            if st in ("failed", "cancelled"):
                final_status = st
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return {
            "status": final_status,
            "execution_id": exec_id,
            "workflow_name": wf_name,
            "prompt": prompt,
            "latency_ms": round(elapsed_ms, 1),
            "user": user_email,
        }

    def _download_doc(
        self, scenario: str, doc_id: str,
        session: Optional[requests.Session] = None, user_email: str = "",
    ) -> Optional[Dict]:
        """Download a document. Returns summary dict or None."""
        t0 = time.perf_counter()
        resp = self._timed_request(
            scenario, "GET", f"{self.base_url}/api/v1/documents/{doc_id}/download",
            session=session, user_email=user_email, timeout=60,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        if resp is not None and resp.status_code == 200:
            return {
                "doc_id": doc_id,
                "size_bytes": len(resp.content),
                "latency_ms": round(elapsed_ms, 1),
                "user": user_email,
            }
        return None

    # ------------------------------------------------------------------ #
    # SCENARIO 1: Baseline (single-user sequential)
    # ------------------------------------------------------------------ #
    def scenario_baseline(self):
        """Single-user: upload → RAG × 3 → chat × 2 → download → workflow."""
        name = "baseline"
        print(f"\n{SEPARATOR}\n  SCENARIO 1: BASELINE (single-user sequential)\n{SEPARATOR}")

        self._start_monitoring()
        t0 = time.perf_counter()

        # Upload
        doc_id = self._upload_and_poll(name, f"load_base_{self.uid}.txt", self._make_test_content(0))
        if not doc_id:
            self.proof(f"S1.{name}", "FAIL", "Upload failed")
            self._stop_monitoring()
            return

        # 3 RAG queries
        rag_results = []
        for q in RAG_QUERIES[:3]:
            r = self._rag_query(name, q, [doc_id])
            if r:
                rag_results.append(r)

        # 2 chat messages
        chat_result = self._chat_flow(name, "baseline", RAG_QUERIES[3:5], [doc_id])

        # Download
        dl_result = self._download_doc(name, doc_id)

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        result = self._compute_scenario_result(name, 1, duration)

        self.proof(f"S1.{name}",
                   "PASS" if len(rag_results) == 3 and chat_result and dl_result else "WARN",
                   f"RAG {len(rag_results)}/3, Chat {'OK' if chat_result else 'FAIL'}, "
                   f"Download {'OK' if dl_result else 'FAIL'} | p50={result.latency_p50_ms}ms",
                   {
                       "stats": asdict(result),
                       "rag_samples": rag_results[:2],
                       "chat": chat_result,
                       "download": dl_result,
                   })

    # ------------------------------------------------------------------ #
    # SCENARIO 2: Concurrent Uploads (multi-user)
    # ------------------------------------------------------------------ #
    def scenario_concurrent_uploads(self):
        """5 users uploading simultaneously."""
        name = "concurrent_uploads"
        concurrency = min(5, len(self.users) or 5)
        print(f"\n{SEPARATOR}\n  SCENARIO 2: CONCURRENT UPLOADS (x{concurrency} users)\n{SEPARATOR}")

        self._start_monitoring()
        t0 = time.perf_counter()

        def _upload_task(idx: int) -> Optional[Dict]:
            s, email = self._make_user_thread_session(idx)
            content = self._make_test_content(idx + 10)
            doc_id = self._upload_and_poll(
                name, f"load_up_{self.uid}_{idx}.txt", content,
                session=s, user_email=email,
            )
            if doc_id:
                return {"doc_id": doc_id, "user": email, "status": "completed"}
            return None

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_upload_task, i) for i in range(concurrency)]
            results = [f.result(timeout=180) for f in futures]

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        success = sum(1 for r in results if r)
        result = self._compute_scenario_result(name, concurrency, duration)

        self.proof(f"S2.{name}", "PASS" if success == concurrency else "WARN",
                   f"{success}/{concurrency} uploads by {concurrency} users | p50={result.latency_p50_ms}ms",
                   {"stats": asdict(result), "upload_results": [r for r in results if r]})

    # ------------------------------------------------------------------ #
    # SCENARIO 3: Step-Load Mixed (multi-user)
    # ------------------------------------------------------------------ #
    def scenario_step_load_mixed(self):
        """Mixed ops (RAG + chat + downloads) at 10 → 20 → 30 concurrency, multi-user."""
        name = "step_load_mixed"
        print(f"\n{SEPARATOR}\n  SCENARIO 3: STEP-LOAD MIXED (10\u219220\u219230)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S3.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        wave_results = []

        for wave_idx, concurrency in enumerate([10, 20, 30]):
            wave_name = f"{name}_w{concurrency}"
            t0 = time.perf_counter()

            def _task(idx: int, _wn: str = wave_name) -> Optional[Dict]:
                s, email = self._make_user_thread_session(idx)
                docs = self._get_user_docs(email)
                if not docs:
                    return None
                op = idx % 10
                if op < 5:  # 50% RAG
                    return self._rag_query(_wn, RAG_QUERIES[idx % len(RAG_QUERIES)], docs, session=s, user_email=email)
                elif op < 8:  # 30% chat
                    return self._chat_flow(_wn, f"w{concurrency}_{idx}", [RAG_QUERIES[idx % len(RAG_QUERIES)]], docs, session=s, user_email=email)
                else:  # 20% downloads
                    return self._download_doc(_wn, docs[idx % len(docs)], session=s, user_email=email)

            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures = [pool.submit(_task, i) for i in range(concurrency)]
                results = [f.result(timeout=300) for f in futures]

            duration = time.perf_counter() - t0
            success = sum(1 for r in results if r)

            with self._metrics_lock:
                wave_latencies = sorted([m.latency_ms for m in self.metrics if m.scenario == wave_name])

            wave_results.append({
                "concurrency": concurrency, "success": success, "total": concurrency,
                "success_rate": round(success / concurrency, 2),
                "duration_s": round(duration, 2),
                "p50_ms": round(self._percentile(wave_latencies, 50), 1),
                "p95_ms": round(self._percentile(wave_latencies, 95), 1),
                "p99_ms": round(self._percentile(wave_latencies, 99), 1),
            })
            self.proof(f"S3.wave_{concurrency}", "PASS" if success / concurrency >= 0.9 else "WARN",
                       f"{success}/{concurrency} OK, p95={wave_results[-1]['p95_ms']}ms")
            if wave_idx < 2:
                time.sleep(5)

        self._stop_monitoring()
        all_pass = all(w["success_rate"] >= 0.9 for w in wave_results)
        self.proof(f"S3.{name}", "PASS" if all_pass else "WARN",
                   f"Step-load mixed complete", {"waves": wave_results})

    # ------------------------------------------------------------------ #
    # SCENARIO 4: Concurrent Chat (multi-user, 10 sessions × 3 msgs)
    # ------------------------------------------------------------------ #
    def scenario_concurrent_chat(self):
        """10 users each open a chat session and send 3 messages."""
        name = "concurrent_chat"
        concurrency = 10
        print(f"\n{SEPARATOR}\n  SCENARIO 4: CONCURRENT CHAT (x{concurrency} users)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S4.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        t0 = time.perf_counter()

        def _chat_task(idx: int) -> Optional[Dict]:
            s, email = self._make_user_thread_session(idx)
            docs = self._get_user_docs(email)
            msgs = [
                RAG_QUERIES[idx % len(RAG_QUERIES)],
                RAG_QUERIES[(idx + 3) % len(RAG_QUERIES)],
                RAG_QUERIES[(idx + 7) % len(RAG_QUERIES)],
            ]
            return self._chat_flow(name, f"c{idx}", msgs, docs, session=s, user_email=email)

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_chat_task, i) for i in range(concurrency)]
            results = [f.result(timeout=300) for f in futures]

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        success = sum(1 for r in results if r)
        result = self._compute_scenario_result(name, concurrency, duration)

        # Show a sample exchange
        sample = next((r for r in results if r), None)

        self.proof(f"S4.{name}", "PASS" if success >= concurrency * 0.9 else "WARN",
                   f"{success}/{concurrency} chat sessions OK ({concurrency * 3} total messages) | p50={result.latency_p50_ms}ms",
                   {"stats": asdict(result), "sample_exchange": sample})

    # ------------------------------------------------------------------ #
    # SCENARIO 5: Concurrent Workflows (multi-user)
    # ------------------------------------------------------------------ #
    def scenario_concurrent_workflows(self):
        """3 users run workflows concurrently (expect 429s on free tier)."""
        name = "concurrent_workflows"
        concurrency = 3
        print(f"\n{SEPARATOR}\n  SCENARIO 5: CONCURRENT WORKFLOWS (x{concurrency} users)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S5.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        t0 = time.perf_counter()

        def _wf_task(idx: int) -> Optional[Dict]:
            s, email = self._make_user_thread_session(idx)
            docs = self._get_user_docs(email)
            return self._workflow_flow(
                name, WORKFLOW_PROMPTS[idx % len(WORKFLOW_PROMPTS)],
                docs, session=s, user_email=email,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_wf_task, i) for i in range(concurrency)]
            results = [f.result(timeout=300) for f in futures]

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        completed = sum(1 for r in results if r and r.get("status") == "completed")
        rate_limited = sum(1 for r in results if r and r.get("status") == "rate_limited")
        server_errors = sum(1 for r in results if r and r.get("code") == 500)

        with self._metrics_lock:
            wf_metrics = [m for m in self.metrics if m.scenario == name]
        rate_limited_total = sum(1 for m in wf_metrics if m.status_code == 429)

        result = self._compute_scenario_result(name, concurrency, duration)

        if completed >= 1:
            wf_status = "PASS"
        elif rate_limited > 0 or rate_limited_total > 0 or server_errors > 0:
            # WARN: rate limiting (expected on free tier) or server errors (infra issue)
            wf_status = "WARN"
        else:
            wf_status = "FAIL"

        self.proof(f"S5.{name}", wf_status,
                   f"{completed}/{concurrency} completed, {rate_limited} rate-limited, {server_errors} server errors | p50={result.latency_p50_ms}ms",
                   {"stats": asdict(result), "workflow_results": [r for r in results if r]})

    # ------------------------------------------------------------------ #
    # SCENARIO 6: Mixed Workload (multi-user, 20 concurrent)
    # ------------------------------------------------------------------ #
    def scenario_mixed_workload(self):
        """20 concurrent: 3 uploads + 6 RAG + 5 chat + 3 downloads + 3 workflows."""
        name = "mixed_workload"
        print(f"\n{SEPARATOR}\n  SCENARIO 6: MIXED WORKLOAD (20 tasks, multi-user)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S6.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        t0 = time.perf_counter()
        task_labels: List[str] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
            futures = []

            # 3 uploads
            for i in range(3):
                def _up(idx: int = i) -> Optional[Dict]:
                    s, email = self._make_user_thread_session(idx)
                    doc_id = self._upload_and_poll(
                        name, f"load_mix_{self.uid}_{idx}.txt",
                        self._make_test_content(idx + 30), session=s, user_email=email,
                    )
                    return {"type": "upload", "doc_id": doc_id, "user": email} if doc_id else None
                futures.append(pool.submit(_up))
                task_labels.append("upload")

            # 6 RAG queries
            for i in range(6):
                def _rq(idx: int = i) -> Optional[Dict]:
                    s, email = self._make_user_thread_session(idx + 3)
                    docs = self._get_user_docs(email)
                    return self._rag_query(name, RAG_QUERIES[idx % len(RAG_QUERIES)], docs, session=s, user_email=email)
                futures.append(pool.submit(_rq))
                task_labels.append("rag")

            # 5 chat sessions
            for i in range(5):
                def _ch(idx: int = i) -> Optional[Dict]:
                    s, email = self._make_user_thread_session(idx + 9)
                    docs = self._get_user_docs(email)
                    return self._chat_flow(name, f"mix{idx}", [RAG_QUERIES[(idx + 5) % len(RAG_QUERIES)]], docs, session=s, user_email=email)
                futures.append(pool.submit(_ch))
                task_labels.append("chat")

            # 3 downloads
            for i in range(3):
                def _dl(idx: int = i) -> Optional[Dict]:
                    s, email = self._make_user_thread_session(idx + 14)
                    docs = self._get_user_docs(email)
                    return self._download_doc(name, docs[idx % len(docs)] if docs else "", session=s, user_email=email)
                futures.append(pool.submit(_dl))
                task_labels.append("download")

            # 3 workflows
            for i in range(3):
                def _wf(idx: int = i) -> Optional[Dict]:
                    s, email = self._make_user_thread_session(idx + 17)
                    docs = self._get_user_docs(email)
                    return self._workflow_flow(name, WORKFLOW_PROMPTS[idx % len(WORKFLOW_PROMPTS)], docs, session=s, user_email=email)
                futures.append(pool.submit(_wf))
                task_labels.append("workflow")

            results = [f.result(timeout=300) for f in futures]

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        # Breakdown by type
        breakdown = {}
        for label, r in zip(task_labels, results):
            if label not in breakdown:
                breakdown[label] = {"total": 0, "success": 0}
            breakdown[label]["total"] += 1
            if r:
                breakdown[label]["success"] += 1

        total = len(results)
        success = sum(1 for r in results if r)
        result = self._compute_scenario_result(name, 20, duration)

        self.proof(f"S6.{name}", "PASS" if success / total >= 0.8 else "WARN",
                   f"{success}/{total} OK | p50={result.latency_p50_ms}ms p95={result.latency_p95_ms}ms",
                   {"stats": asdict(result), "breakdown": breakdown})

    # ------------------------------------------------------------------ #
    # SCENARIO 7: Sustained Mixed (multi-user, 60s)
    # ------------------------------------------------------------------ #
    def scenario_sustained_mixed(self):
        """40 mixed ops over 60s — rotating RAG/chat/downloads across users."""
        name = "sustained_mixed"
        total_ops = 40
        interval_s = 1.5
        print(f"\n{SEPARATOR}\n  SCENARIO 7: SUSTAINED MIXED ({total_ops} ops / 60s)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S7.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        t0 = time.perf_counter()
        op_results: List[Optional[Dict]] = []

        for i in range(total_ops):
            s, email = self._make_user_thread_session(i)
            docs = self._get_user_docs(email)
            qt0 = time.perf_counter()

            op_type = i % 5
            if op_type < 2:  # 40% RAG
                r = self._rag_query(name, RAG_QUERIES[i % len(RAG_QUERIES)], docs, session=s, user_email=email)
            elif op_type < 4:  # 40% chat (single message)
                r = self._chat_flow(name, f"sus{i}", [RAG_QUERIES[i % len(RAG_QUERIES)]], docs, session=s, user_email=email)
            else:  # 20% downloads
                r = self._download_doc(name, docs[i % len(docs)] if docs else "", session=s, user_email=email)

            op_results.append(r)
            elapsed = time.perf_counter() - qt0
            remaining = interval_s - elapsed
            if remaining > 0 and i < total_ops - 1:
                time.sleep(remaining)

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        successes = sum(1 for r in op_results if r)

        # First half vs second half latency comparison
        with self._metrics_lock:
            all_latencies = [m.latency_ms for m in self.metrics if m.scenario == name]
        half = len(all_latencies) // 2
        first_half = sorted(all_latencies[:half]) if half > 0 else []
        second_half = sorted(all_latencies[half:]) if half > 0 else []
        first_p95 = self._percentile(first_half, 95)
        second_p95 = self._percentile(second_half, 95)
        degradation = ((second_p95 - first_p95) / first_p95 * 100) if first_p95 > 0 else 0

        with self._snap_lock:
            mem_values = [s.memory_mb for s in self.snapshots if s.memory_mb is not None]
        mem_creep_mb = (mem_values[-1] - mem_values[0]) if len(mem_values) >= 2 else 0

        result = self._compute_scenario_result(name, 1, duration)

        self.proof(f"S7.{name}", "PASS" if abs(degradation) < 50 else "WARN",
                   f"{successes}/{total_ops} OK | 1st-half p95={first_p95:.0f}ms, 2nd-half p95={second_p95:.0f}ms "
                   f"({degradation:+.0f}%) | mem creep={mem_creep_mb:+.1f}MB",
                   {
                       "stats": asdict(result),
                       "first_half_p95_ms": round(first_p95, 1),
                       "second_half_p95_ms": round(second_p95, 1),
                       "degradation_pct": round(degradation, 1),
                       "memory_creep_mb": round(mem_creep_mb, 1),
                   })

    # ------------------------------------------------------------------ #
    # SCENARIO 8: Spike Mixed (multi-user)
    # ------------------------------------------------------------------ #
    def scenario_spike_mixed(self):
        """10s idle → 20 concurrent mixed ops (RAG + chat + downloads) across users."""
        name = "spike_mixed"
        concurrency = 20
        print(f"\n{SEPARATOR}\n  SCENARIO 8: SPIKE MIXED (10s idle \u2192 {concurrency} concurrent)\n{SEPARATOR}")

        if not self.doc_ids and not self.user_doc_ids:
            self.proof(f"S8.{name}", "FAIL", "No documents available")
            return

        self._start_monitoring()
        log.info("Spike: 10s idle period...")
        time.sleep(10)

        t0 = time.perf_counter()

        def _spike_task(idx: int) -> Optional[Dict]:
            s, email = self._make_user_thread_session(idx)
            docs = self._get_user_docs(email)
            op = idx % 5
            if op < 2:  # 40% RAG
                return self._rag_query(name, RAG_QUERIES[idx % len(RAG_QUERIES)], docs, session=s, user_email=email)
            elif op < 4:  # 40% chat
                return self._chat_flow(name, f"spike{idx}", [RAG_QUERIES[idx % len(RAG_QUERIES)]], docs, session=s, user_email=email)
            else:  # 20% downloads
                return self._download_doc(name, docs[idx % len(docs)] if docs else "", session=s, user_email=email)

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [pool.submit(_spike_task, i) for i in range(concurrency)]
            results = [f.result(timeout=180) for f in futures]

        duration = time.perf_counter() - t0
        self._stop_monitoring()

        success = sum(1 for r in results if r)
        result = self._compute_scenario_result(name, concurrency, duration)

        baseline_p95 = 0.0
        for sr in self.scenario_results:
            if sr.name == "baseline":
                baseline_p95 = sr.latency_p95_ms
                break

        spike_vs = f" | spike/baseline p95 = {result.latency_p95_ms / baseline_p95:.1f}x" if baseline_p95 > 0 else ""

        self.proof(f"S8.{name}", "PASS" if success / concurrency >= 0.8 else "WARN",
                   f"{success}/{concurrency} OK | p50={result.latency_p50_ms}ms p95={result.latency_p95_ms}ms{spike_vs}",
                   {"stats": asdict(result), "baseline_p95_ms": baseline_p95,
                    "sample_results": [r for r in results[:3] if r]})

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def cleanup(self):
        print(f"\n{SEPARATOR}\n  CLEANUP\n{SEPARATOR}")
        # Clean up primary user's docs
        for doc_id in self.doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass
        # Clean up per-user docs
        user_doc_count = 0
        for user in self.users:
            for doc_id in self.user_doc_ids.get(user.email, []):
                try:
                    user.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                    user_doc_count += 1
                except Exception:
                    pass
        # Clean up chat sessions
        for sid in self.session_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/chat/sessions/{sid}")
            except Exception:
                pass
        total_docs = len(self.doc_ids) + user_doc_count
        log.info(f"Cleaned up {total_docs} docs, {len(self.session_ids)} sessions")

    # ------------------------------------------------------------------ #
    # Report: HTML
    # ------------------------------------------------------------------ #
    def _generate_html_report(self, total_duration: float) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"load_report_{self.env}_{ts}.html"

        total_requests = len(self.metrics)
        total_success = sum(1 for m in self.metrics if 200 <= m.status_code < 400)
        overall_err = (total_requests - total_success) / total_requests * 100 if total_requests > 0 else 0
        peak_cpu = max((s.cpu_percent for s in self.snapshots if s.cpu_percent is not None), default=0)
        peak_mem = max((s.memory_mb for s in self.snapshots if s.memory_mb is not None), default=0)
        peak_pool = max((s.db_pool_checked_out for s in self.snapshots if s.db_pool_checked_out is not None), default=0)
        peak_rps = max((sr.throughput_rps for sr in self.scenario_results), default=0)

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Leepi Load Test — {self.env}</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;background:#0f0f1a;color:#e0e0e0;padding:24px}}
.header{{text-align:center;margin-bottom:32px}}
.header h1{{color:#f97316;font-size:28px;margin-bottom:8px}}
.header p{{color:#888;font-size:14px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:16px;margin-bottom:32px}}
.card{{background:#1a1a2e;border-radius:12px;padding:20px;text-align:center;border:1px solid #2a2a4a}}
.card .value{{font-size:28px;font-weight:700;color:#f97316}}
.card .label{{font-size:11px;color:#888;margin-top:4px;text-transform:uppercase;letter-spacing:.5px}}
table{{width:100%;border-collapse:collapse;margin-bottom:32px}}
th{{background:#1a1a2e;color:#f97316;padding:12px 8px;text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.5px}}
td{{padding:10px 8px;border-bottom:1px solid #2a2a4a;font-size:13px}}
tr:hover{{background:#1a1a2e}}
.section{{margin-bottom:32px}}
.section h2{{color:#f97316;font-size:18px;margin-bottom:16px;padding-bottom:8px;border-bottom:1px solid #2a2a4a}}
.bar-container{{background:#2a2a4a;border-radius:4px;height:20px}}
.bar{{height:100%;border-radius:4px;min-width:2px}}
.bar-p50{{background:#22c55e}}.bar-p95{{background:#f97316}}.bar-p99{{background:#ef4444}}
.pass{{color:#22c55e}}.fail{{color:#ef4444}}.warn{{color:#f59e0b}}.info{{color:#60a5fa}}
.badge{{display:inline-block;padding:2px 8px;border-radius:4px;font-size:11px;font-weight:600}}
.badge-pass{{background:#22c55e22;color:#22c55e}}.badge-fail{{background:#ef444422;color:#ef4444}}.badge-warn{{background:#f59e0b22;color:#f59e0b}}
.mono{{font-family:'SF Mono',Consolas,monospace;font-size:12px}}
.scroll-x{{overflow-x:auto}}
pre{{background:#0d0d17;padding:12px;border-radius:8px;overflow-x:auto;font-size:11px;color:#aaa;max-height:300px;overflow-y:auto}}
</style></head><body>
<div class="header">
  <h1>Load Test Report</h1>
  <p>Leepi.ai | {self.env} ({self.base_url}) | {len(self.users)} users | UID: {self.uid} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
</div>
<div class="cards">
  <div class="card"><div class="value">{total_requests}</div><div class="label">Requests</div></div>
  <div class="card"><div class="value">{total_success/total_requests*100:.1f}%</div><div class="label">Success</div></div>
  <div class="card"><div class="value">{peak_rps:.1f}</div><div class="label">Peak RPS</div></div>
  <div class="card"><div class="value">{peak_cpu:.1f}%</div><div class="label">Peak CPU</div></div>
  <div class="card"><div class="value">{peak_mem:.0f}MB</div><div class="label">Peak Mem</div></div>
  <div class="card"><div class="value">{len(self.users)}</div><div class="label">Users</div></div>
  <div class="card"><div class="value">{total_duration:.0f}s</div><div class="label">Duration</div></div>
</div>
<div class="section"><h2>Scenario Comparison</h2><div class="scroll-x"><table>
<tr><th>Scenario</th><th>C</th><th>Reqs</th><th>OK%</th><th>p50</th><th>p95</th><th>p99</th><th>Mean</th><th>RPS</th></tr>
"""
        for sr in self.scenario_results:
            pct = (1 - sr.error_rate) * 100
            badge = "badge-pass" if pct >= 95 else ("badge-warn" if pct >= 80 else "badge-fail")
            html += f'<tr><td class="mono">{sr.name}</td><td>{sr.concurrency}</td><td>{sr.total_requests}</td>'
            html += f'<td><span class="badge {badge}">{pct:.0f}%</span></td>'
            html += f'<td class="mono">{sr.latency_p50_ms}</td><td class="mono">{sr.latency_p95_ms}</td>'
            html += f'<td class="mono">{sr.latency_p99_ms}</td><td class="mono">{sr.latency_mean_ms}</td>'
            html += f'<td class="mono">{sr.throughput_rps}</td></tr>\n'
        html += "</table></div></div>\n"

        # Latency bars
        max_p99 = max((sr.latency_p99_ms for sr in self.scenario_results), default=1) or 1
        html += '<div class="section"><h2>Latency Distribution</h2><table>'
        html += '<tr><th>Scenario</th><th style="width:60%">p50 / p95 / p99</th><th>ms</th></tr>\n'
        for sr in self.scenario_results:
            w50 = max(sr.latency_p50_ms / max_p99 * 100, 1)
            w95 = max(sr.latency_p95_ms / max_p99 * 100, 1)
            w99 = max(sr.latency_p99_ms / max_p99 * 100, 1)
            html += f'<tr><td class="mono">{sr.name}</td><td>'
            html += f'<div style="margin-bottom:3px"><div class="bar-container"><div class="bar bar-p50" style="width:{w50:.0f}%"></div></div></div>'
            html += f'<div style="margin-bottom:3px"><div class="bar-container"><div class="bar bar-p95" style="width:{w95:.0f}%"></div></div></div>'
            html += f'<div><div class="bar-container"><div class="bar bar-p99" style="width:{w99:.0f}%"></div></div></div>'
            html += f'</td><td class="mono"><span class="pass">{sr.latency_p50_ms}</span> / <span class="warn">{sr.latency_p95_ms}</span> / <span class="fail">{sr.latency_p99_ms}</span></td></tr>\n'
        html += '</table><p style="font-size:11px;color:#666;margin-top:4px"><span class="pass">\u25a0</span> p50 <span class="warn">\u25a0</span> p95 <span class="fail">\u25a0</span> p99</p></div>\n'

        # Resource timeline
        html += '<div class="section"><h2>Resource Timeline</h2><div class="scroll-x" style="max-height:400px;overflow-y:auto"><table>'
        html += '<tr><th>Time</th><th>CPU%</th><th>Mem MB</th><th>Mem%</th><th>DB Pool</th><th>Redis ms</th><th>Qdrant ms</th></tr>\n'
        start_ts = self.snapshots[0].timestamp if self.snapshots else 0
        for snap in self.snapshots:
            t_off = snap.timestamp - start_ts
            cpu = f"{snap.cpu_percent:.1f}" if snap.cpu_percent is not None else "-"
            mem = f"{snap.memory_mb:.0f}" if snap.memory_mb is not None else "-"
            memp = f"{snap.memory_percent:.1f}" if snap.memory_percent is not None else "-"
            pool = snap.db_pool_checked_out if snap.db_pool_checked_out is not None else "-"
            rms = snap.redis_latency_ms if snap.redis_latency_ms is not None else "-"
            qms = snap.qdrant_latency_ms if snap.qdrant_latency_ms is not None else "-"
            html += f'<tr><td class="mono">{t_off:.0f}s</td><td class="mono">{cpu}</td><td class="mono">{mem}</td>'
            html += f'<td class="mono">{memp}</td><td class="mono">{pool}</td><td class="mono">{rms}</td><td class="mono">{qms}</td></tr>\n'
        html += '</table></div></div>\n'

        # Detailed proof results with expandable data
        html += '<div class="section"><h2>Detailed Results</h2><table>'
        html += '<tr><th>Status</th><th>Step</th><th>Summary</th></tr>\n'
        for r in self.results:
            cls = {"PASS": "pass", "FAIL": "fail", "WARN": "warn"}.get(r["status"], "info")
            html += f'<tr><td><span class="badge badge-{cls}">{r["status"]}</span></td>'
            html += f'<td class="mono">{r["step"]}</td><td>{r["summary"][:150]}</td></tr>\n'
            if r.get("data"):
                html += f'<tr><td colspan="3"><pre>{json.dumps(r["data"], indent=2, default=str)[:3000]}</pre></td></tr>\n'
        html += '</table></div></body></html>'

        with open(path, "w") as f:
            f.write(html)
        return path

    # ------------------------------------------------------------------ #
    # Report: JSON
    # ------------------------------------------------------------------ #
    def _generate_json_report(self, total_duration: float) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"load_report_{self.env}_{ts}.json"
        total_requests = len(self.metrics)
        total_success = sum(1 for m in self.metrics if 200 <= m.status_code < 400)
        peak_cpu = max((s.cpu_percent for s in self.snapshots if s.cpu_percent is not None), default=0)
        peak_mem = max((s.memory_mb for s in self.snapshots if s.memory_mb is not None), default=0)
        peak_pool = max((s.db_pool_checked_out for s in self.snapshots if s.db_pool_checked_out is not None), default=0)

        report = {
            "uid": self.uid, "env": self.env, "base_url": self.base_url,
            "container": self.container_name,
            "num_users": len(self.users),
            "users": [u.email for u in self.users],
            "timestamp": datetime.now().isoformat(),
            "total_duration_s": round(total_duration, 2),
            "total_requests": total_requests,
            "total_success": total_success,
            "total_failed": total_requests - total_success,
            "overall_error_rate": round((total_requests - total_success) / total_requests, 4) if total_requests > 0 else 0,
            "scenarios": [asdict(sr) for sr in self.scenario_results],
            "peak_resources": {"cpu_percent": peak_cpu, "memory_mb": round(peak_mem, 1), "db_pool_checked_out": peak_pool},
            "raw_metrics": [asdict(m) for m in self.metrics],
            "resource_snapshots": [asdict(s) for s in self.snapshots],
            "proof_results": self.results,
        }
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return path

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    def print_summary(self, total_duration: float):
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")
        total_requests = len(self.metrics)
        total_success = sum(1 for m in self.metrics if 200 <= m.status_code < 400)

        print(f"\n\n{SEPARATOR}")
        print("  FINAL SUMMARY \u2014 Load Test Agent")
        print(SEPARATOR)
        print(f"  Run UID:       {self.uid}")
        print(f"  Env:           {self.env} ({self.base_url})")
        print(f"  Users:         {len(self.users)}")
        print(f"  Duration:      {total_duration:.1f}s")
        print(f"  API Requests:  {total_requests} ({total_success} OK, {total_requests - total_success} failed)")
        print(f"  Test Steps:    {len(self.results)}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}")
        print(THIN_SEP)
        print(f"\n  {'Scenario':<25} {'C':>3} {'Reqs':>5} {'OK%':>5} {'p50':>7} {'p95':>7} {'p99':>7} {'RPS':>6}")
        print(f"  {'-'*25} {'-'*3} {'-'*5} {'-'*5} {'-'*7} {'-'*7} {'-'*7} {'-'*6}")
        for sr in self.scenario_results:
            ok_pct = (1 - sr.error_rate) * 100
            print(f"  {sr.name:<25} {sr.concurrency:>3} {sr.total_requests:>5} {ok_pct:>4.0f}% "
                  f"{sr.latency_p50_ms:>6.0f} {sr.latency_p95_ms:>6.0f} {sr.latency_p99_ms:>6.0f} "
                  f"{sr.throughput_rps:>5.1f}")
        print(THIN_SEP)
        for r in self.results:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")
        print(SEPARATOR)

        json_path = self._generate_json_report(total_duration)
        html_path = self._generate_html_report(total_duration)
        print(f"\n  JSON report: {json_path}")
        print(f"  HTML report: {html_path}")

        if failed > 0:
            print(f"\n  \u274c {failed} STEPS FAILED")
            sys.exit(1)
        else:
            print(f"\n  \u2705 ALL {passed} STEPS PASSED ({warns} warnings)")

    # ------------------------------------------------------------------ #
    # Main
    # ------------------------------------------------------------------ #
    def run(self):
        start = time.perf_counter()
        scenarios_to_run = self.requested_scenarios
        if self.skip_workflows:
            scenarios_to_run = [s for s in scenarios_to_run if s not in WORKFLOW_SCENARIOS]

        scenario_map = {
            "baseline": self.scenario_baseline,
            "concurrent_uploads": self.scenario_concurrent_uploads,
            "step_load_mixed": self.scenario_step_load_mixed,
            "concurrent_chat": self.scenario_concurrent_chat,
            "concurrent_workflows": self.scenario_concurrent_workflows,
            "mixed_workload": self.scenario_mixed_workload,
            "sustained_mixed": self.scenario_sustained_mixed,
            "spike_mixed": self.scenario_spike_mixed,
        }

        try:
            self.authenticate()
            self.setup_users()

            # Health check
            print(f"\n{SEPARATOR}\n  HEALTH CHECK\n{SEPARATOR}")
            try:
                resp = self.session.get(f"{self.base_url}/health/detailed", timeout=15)
                if resp.status_code == 200:
                    data = resp.json()
                    self.proof("Health", "PASS", f"Status: {data.get('status')}",
                               {"components": [c.get("name") for c in data.get("components", [])]})
                else:
                    self.proof("Health", "WARN", f"HTTP {resp.status_code}")
            except Exception as e:
                self.proof("Health", "WARN", f"Health check failed: {e}")

            for scenario_name in scenarios_to_run:
                fn = scenario_map.get(scenario_name)
                if fn:
                    try:
                        fn()
                    except Exception as e:
                        self.proof(f"Scenario.{scenario_name}", "FAIL", f"Unhandled exception: {e}")
                        log.error(f"Scenario {scenario_name} crashed: {e}", exc_info=True)
        finally:
            self.cleanup()

        self.print_summary(time.perf_counter() - start)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai \u2014 Load & Performance Test Agent")
    parser.add_argument("--env", default="docker", choices=["local", "docker", "prod"])
    parser.add_argument("--container", default="leepi-backend", help="Docker container name for stats")
    parser.add_argument("--users", type=int, default=5, help="Number of test users to register (default: 5)")
    parser.add_argument("--scenarios", default=None, help=f"Comma-separated: {','.join(ALL_SCENARIOS)}")
    parser.add_argument("--skip-workflows", action="store_true", help="Skip workflow scenarios")
    args = parser.parse_args()

    load_env_file(".env")
    load_env_file(".env.production")

    if args.env in ("local", "docker"):
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    scenarios = ALL_SCENARIOS
    if args.scenarios:
        scenarios = [s.strip() for s in args.scenarios.split(",") if s.strip()]
        invalid = [s for s in scenarios if s not in ALL_SCENARIOS]
        if invalid:
            print(f"Unknown scenarios: {invalid}\nValid: {ALL_SCENARIOS}")
            sys.exit(1)

    agent = LoadTestAgent(
        base_url=BASE_URL, env=args.env, container_name=args.container,
        scenarios=scenarios, skip_workflows=args.skip_workflows,
        num_users=args.users,
    )
    agent.run()
