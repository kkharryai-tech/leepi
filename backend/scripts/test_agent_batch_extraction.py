#!/usr/bin/env python3
"""
Leepi.ai — Batched PDF Extraction Load Test Agent

Validates the batched DocLing extraction (page_range) against Railway.
Generates synthetic PDFs (10/50/100/150/200 pages) and TXTs (10/50/100/150/200 KB),
creates 5 test users, runs serial then concurrent uploads, verifies RAG responses.

Produces a detailed HTML report with per-document timing, processing metadata,
and chat verification results.

Usage:
    python3 backend/scripts/test_agent_batch_extraction.py --env prod
    python3 backend/scripts/test_agent_batch_extraction.py --env docker
    python3 backend/scripts/test_agent_batch_extraction.py --env prod --users 3
    python3 backend/scripts/test_agent_batch_extraction.py --env prod --skip-concurrent
"""

import argparse
import concurrent.futures
import io
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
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
log = logging.getLogger("BatchAgent")

SEP = "=" * 72
THIN = "-" * 72

# ---------------------------------------------------------------------------
# Synthetic file specs
# ---------------------------------------------------------------------------
PDF_PAGE_COUNTS = [10, 50, 100, 150, 200]
TXT_SIZES_KB = [10, 50, 100, 150, 200]

LOREM = (
    "Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod "
    "tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam, "
    "quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo "
    "consequat. Duis aute irure dolor in reprehenderit in voluptate velit esse "
    "cillum dolore eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat "
    "non proident, sunt in culpa qui officia deserunt mollit anim id est laborum. "
)

RAG_QUERIES = [
    "What is the Higgs boson?",
    "Summarize the main topics in this document",
    "What key concepts are discussed?",
]


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------
@dataclass
class UploadResult:
    """Detailed result for a single document upload."""
    user_email: str
    filename: str
    file_type: str  # "pdf" or "txt"
    file_size_bytes: int
    page_count: int  # 0 for txt
    doc_id: Optional[str] = None
    status: str = "pending"
    upload_latency_ms: float = 0
    processing_time_ms: float = 0
    total_time_ms: float = 0
    poll_count: int = 0
    word_count: int = 0
    chunk_count: int = 0
    processor: str = ""
    batch_count: int = 0
    batch_page_size: int = 0
    fallback_batches: List[int] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    phase: str = "serial"  # "serial" or "concurrent"


@dataclass
class ChatResult:
    """Result of a RAG chat query."""
    user_email: str
    query: str
    doc_ids: List[str]
    response_text: str = ""
    latency_ms: float = 0
    has_citations: bool = False
    citation_count: int = 0
    confidence: str = ""
    error: Optional[str] = None


@dataclass
class HealthSnapshot:
    """Server health at a point in time."""
    timestamp: str
    status: str = ""
    db_latency_ms: Optional[int] = None
    redis_latency_ms: Optional[int] = None
    qdrant_latency_ms: Optional[int] = None
    components: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Synthetic file generation
# ---------------------------------------------------------------------------
def generate_pdf(num_pages: int, marker: str) -> bytes:
    """Generate a synthetic PDF with num_pages pages using PyMuPDF."""
    import fitz

    doc = fitz.open()
    for i in range(num_pages):
        page = doc.new_page(width=612, height=792)
        # Header
        header = f"Page {i+1} of {num_pages} | Marker: {marker}"
        page.insert_text((72, 72), header, fontsize=14)
        # Body text — fill the page with searchable content
        y = 110
        para_idx = 0
        while y < 720:
            text = (
                f"[{marker}] Paragraph {para_idx+1} on page {i+1}. "
                f"The Higgs boson is an elementary particle in the Standard Model of "
                f"particle physics, first theorized in 1964. It was confirmed at CERN "
                f"in 2012 using the Large Hadron Collider. The discovery earned the "
                f"2013 Nobel Prize. {LOREM[:200]} "
                f"Document marker: {marker}."
            )
            # Wrap text into lines
            lines = [text[j:j+80] for j in range(0, len(text), 80)]
            for line in lines:
                if y >= 720:
                    break
                page.insert_text((72, y), line, fontsize=10)
                y += 14
            para_idx += 1
            y += 8
    buf = io.BytesIO()
    doc.save(buf)
    doc.close()
    return buf.getvalue()


def generate_txt(size_kb: int, marker: str) -> bytes:
    """Generate a text file of approximately size_kb kilobytes."""
    target_bytes = size_kb * 1024
    parts = []
    idx = 0
    current_size = 0
    while current_size < target_bytes:
        para = (
            f"[{marker}] Section {idx+1}. "
            f"The Higgs boson is an elementary particle confirmed at CERN in 2012. "
            f"Peter Higgs and Francois Englert received the 2013 Nobel Prize. "
            f"The Standard Model describes quarks, leptons, and gauge bosons. "
            f"{LOREM} Marker: {marker}.\n\n"
        )
        parts.append(para)
        current_size += len(para.encode("utf-8"))
        idx += 1
    content = "".join(parts)
    return content[:target_bytes].encode("utf-8")


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class BatchExtractionAgent:
    """Load test agent for batched PDF extraction validation."""

    def __init__(self, base_url: str, env: str, num_users: int,
                 skip_concurrent: bool):
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.num_users = num_users
        self.skip_concurrent = skip_concurrent
        self.uid = uuid.uuid4().hex[:8]
        self.session = requests.Session()
        self.session.timeout = 180

        self.email = "test@example.com"
        self.password = "CHANGE_ME"
        self.token: Optional[str] = None
        self.user_id: Optional[str] = None
        self.org_id: Optional[str] = None

        # Test users: list of (email, password, session, user_id, org_id)
        self.users: List[Dict] = []

        # Results
        self.upload_results: List[UploadResult] = []
        self.chat_results: List[ChatResult] = []
        self.health_snapshots: List[HealthSnapshot] = []
        self.proofs: List[Dict] = []

        # Temp files to clean up
        self._temp_files: List[str] = []

    # ------------------------------------------------------------------ #
    # Proof logging
    # ------------------------------------------------------------------ #
    def proof(self, step: str, status: str, summary: str, data: Any = None):
        entry = {
            "step": step, "status": status, "summary": summary,
            "data": data, "ts": datetime.now().isoformat(),
        }
        self.proofs.append(entry)
        icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(status, "?")
        print(f"\n{SEP}")
        print(f"{icon}  [{status}] {step}")
        print(f"   {summary}")
        if data and isinstance(data, dict):
            for k, v in list(data.items())[:10]:
                print(f"   {k}: {v}")
        print(SEP)

    # ------------------------------------------------------------------ #
    # Auth
    # ------------------------------------------------------------------ #
    def authenticate(self):
        print(f"\n{SEP}\n  AUTH: Primary user\n{SEP}")
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email, "email": self.email, "password": self.password,
        })
        if resp.status_code != 200:
            self.proof("Auth", "FAIL", f"Login failed: HTTP {resp.status_code}", {"body": resp.text[:300]})
            sys.exit(1)
        data = resp.json()
        self.token = data["access_token"]
        self.session.headers.update({"Authorization": f"Bearer {self.token}"})
        me = self.session.get(f"{self.base_url}/api/v1/auth/me").json()
        self.user_id = me["id"]
        self.org_id = me.get("org_id") or me.get("current_org_id")
        self.session.headers.update({"X-User-Id": self.user_id, "X-Org-Id": self.org_id})
        self.proof("Auth", "PASS", f"Logged in as {self.email}",
                   {"user_id": self.user_id, "org_id": self.org_id})

    def setup_users(self):
        print(f"\n{SEP}\n  Registering {self.num_users} test users\n{SEP}")
        for i in range(self.num_users):
            email = f"batchtest_{self.uid}_{i}@test.com"
            password = "BatchTest1234@"

            resp = requests.post(f"{self.base_url}/api/v1/auth/register", json={
                "email": email, "password": password, "full_name": f"Batch User {i}",
            }, timeout=15)
            if resp.status_code not in (200, 201):
                log.warning(f"Register failed for {email}: HTTP {resp.status_code}")
                continue

            s = requests.Session()
            s.timeout = 180
            login_resp = s.post(f"{self.base_url}/api/v1/auth/login", json={
                "username": email, "email": email, "password": password,
            }, timeout=15)
            if login_resp.status_code != 200:
                log.warning(f"Login failed for {email}: HTTP {login_resp.status_code}")
                continue

            token = login_resp.json()["access_token"]
            s.headers.update({"Authorization": f"Bearer {token}"})
            me = s.get(f"{self.base_url}/api/v1/auth/me", timeout=15).json()
            uid = me["id"]
            oid = me.get("org_id") or me.get("current_org_id")
            s.headers.update({"X-User-Id": uid, "X-Org-Id": oid})

            self.users.append({
                "email": email, "password": password, "session": s,
                "user_id": uid, "org_id": oid,
            })
            print(f"   Registered user {i}: {email}")

        self.proof("Users", "PASS" if len(self.users) == self.num_users else "WARN",
                   f"Registered {len(self.users)}/{self.num_users} users",
                   {"users": [u["email"] for u in self.users]})

    # ------------------------------------------------------------------ #
    # Health check
    # ------------------------------------------------------------------ #
    def health_check(self, label: str = "") -> HealthSnapshot:
        snap = HealthSnapshot(timestamp=datetime.now().isoformat())
        try:
            resp = self.session.get(f"{self.base_url}/health/detailed", timeout=10)
            if resp.status_code == 200:
                data = resp.json()
                snap.status = data.get("status", "unknown")
                snap.components = [c.get("name", "") for c in data.get("components", [])]
                for c in data.get("components", []):
                    name = c.get("name", "")
                    lat = c.get("latency_ms")
                    if "database" in name.lower() and lat:
                        snap.db_latency_ms = lat
                    elif "redis" in name.lower() and lat:
                        snap.redis_latency_ms = lat
                    elif "qdrant" in name.lower() and lat:
                        snap.qdrant_latency_ms = lat
        except Exception as e:
            snap.status = f"error: {e}"
        self.health_snapshots.append(snap)
        if label:
            print(f"   Health ({label}): {snap.status} | DB={snap.db_latency_ms}ms Redis={snap.redis_latency_ms}ms Qdrant={snap.qdrant_latency_ms}ms")
        return snap

    # ------------------------------------------------------------------ #
    # File generation
    # ------------------------------------------------------------------ #
    def generate_test_files(self) -> List[Dict]:
        """Generate all synthetic test files. Returns list of file specs."""
        specs = []
        print(f"\n{SEP}\n  Generating synthetic test files\n{SEP}")

        for pages in PDF_PAGE_COUNTS:
            marker = f"PDF_{pages}P_{self.uid}"
            t0 = time.perf_counter()
            pdf_bytes = generate_pdf(pages, marker)
            gen_ms = (time.perf_counter() - t0) * 1000
            fname = f"test_{pages}pg_{self.uid}.pdf"
            tmp_path = os.path.join(tempfile.gettempdir(), fname)
            with open(tmp_path, "wb") as f:
                f.write(pdf_bytes)
            self._temp_files.append(tmp_path)
            specs.append({
                "filename": fname, "path": tmp_path, "type": "pdf",
                "pages": pages, "size_bytes": len(pdf_bytes),
                "marker": marker, "mime": "application/pdf",
            })
            print(f"   Generated {fname}: {pages} pages, {len(pdf_bytes)/1024:.0f} KB, {gen_ms:.0f}ms")

        for size_kb in TXT_SIZES_KB:
            marker = f"TXT_{size_kb}KB_{self.uid}"
            t0 = time.perf_counter()
            txt_bytes = generate_txt(size_kb, marker)
            gen_ms = (time.perf_counter() - t0) * 1000
            fname = f"test_{size_kb}kb_{self.uid}.txt"
            tmp_path = os.path.join(tempfile.gettempdir(), fname)
            with open(tmp_path, "wb") as f:
                f.write(txt_bytes)
            self._temp_files.append(tmp_path)
            specs.append({
                "filename": fname, "path": tmp_path, "type": "txt",
                "pages": 0, "size_bytes": len(txt_bytes),
                "marker": marker, "mime": "text/plain",
            })
            print(f"   Generated {fname}: {size_kb} KB target, {len(txt_bytes)/1024:.1f} KB actual, {gen_ms:.0f}ms")

        self.proof("FileGen", "PASS", f"Generated {len(specs)} test files",
                   {"files": [f"{s['filename']} ({s['size_bytes']/1024:.0f}KB)" for s in specs]})
        return specs

    # ------------------------------------------------------------------ #
    # Upload + poll
    # ------------------------------------------------------------------ #
    def upload_and_poll(
        self, file_spec: Dict, session: requests.Session, user_email: str,
        phase: str, timeout_s: int = 300,
    ) -> UploadResult:
        """Upload a file and poll until completion. Returns detailed result."""
        result = UploadResult(
            user_email=user_email,
            filename=file_spec["filename"],
            file_type=file_spec["type"],
            file_size_bytes=file_spec["size_bytes"],
            page_count=file_spec["pages"],
            phase=phase,
        )

        t_total_start = time.perf_counter()

        # Upload
        try:
            with open(file_spec["path"], "rb") as f:
                t_upload_start = time.perf_counter()
                resp = session.post(
                    f"{self.base_url}/api/v1/documents/",
                    files={"file": (file_spec["filename"], f, file_spec["mime"])},
                    timeout=120,
                )
                result.upload_latency_ms = (time.perf_counter() - t_upload_start) * 1000
        except Exception as e:
            result.error = f"Upload exception: {e}"
            result.status = "upload_failed"
            result.total_time_ms = (time.perf_counter() - t_total_start) * 1000
            self.upload_results.append(result)
            return result

        if resp.status_code not in (200, 201):
            result.error = f"Upload HTTP {resp.status_code}: {resp.text[:200]}"
            result.status = "upload_failed"
            result.total_time_ms = (time.perf_counter() - t_total_start) * 1000
            self.upload_results.append(result)
            return result

        doc_data = resp.json()
        result.doc_id = doc_data.get("id")

        # Poll for processing
        t_proc_start = time.perf_counter()
        poll_count = 0
        while (time.perf_counter() - t_proc_start) < timeout_s:
            time.sleep(3)
            poll_count += 1
            try:
                r = session.get(
                    f"{self.base_url}/api/v1/documents/{result.doc_id}",
                    timeout=15,
                )
                if r.status_code != 200:
                    continue
                doc = r.json()
                doc_status = doc.get("status", "unknown")

                if doc_status == "completed":
                    result.status = "completed"
                    result.processing_time_ms = (time.perf_counter() - t_proc_start) * 1000
                    result.poll_count = poll_count
                    result.word_count = doc.get("word_count", 0)
                    result.chunk_count = doc.get("chunk_count", 0)

                    # Extract processing metadata
                    meta = doc.get("metadata") or {}
                    result.processor = meta.get("processor", "")
                    result.batch_count = meta.get("batch_count", 0)
                    result.batch_page_size = meta.get("batch_page_size", 0)
                    result.fallback_batches = meta.get("fallback_batches", [])
                    result.metadata = {
                        k: v for k, v in meta.items()
                        if k in (
                            "processor", "page_count", "word_count",
                            "docling_ocr_enabled", "docling_table_mode",
                            "table_count", "image_count", "convert_ms",
                            "export_ms", "batch_count", "batch_page_size",
                            "fallback_batches",
                        )
                    }
                    break

                if doc_status in ("failed", "error"):
                    result.status = "failed"
                    result.error = doc.get("error_message", "Processing failed")
                    result.processing_time_ms = (time.perf_counter() - t_proc_start) * 1000
                    result.poll_count = poll_count
                    break

            except Exception as e:
                log.debug(f"Poll error for {result.doc_id}: {e}")

        if result.status == "pending":
            result.status = "timeout"
            result.error = f"Processing did not complete within {timeout_s}s"
            result.processing_time_ms = (time.perf_counter() - t_proc_start) * 1000
            result.poll_count = poll_count

        result.total_time_ms = (time.perf_counter() - t_total_start) * 1000
        self.upload_results.append(result)
        return result

    # ------------------------------------------------------------------ #
    # Phase 1: Serial uploads
    # ------------------------------------------------------------------ #
    def phase_serial(self, file_specs: List[Dict]):
        """Upload all files serially with the primary user."""
        print(f"\n{SEP}\n  PHASE 1: Serial Uploads ({len(file_specs)} files)\n{SEP}")
        self.health_check("before_serial")

        for i, spec in enumerate(file_specs):
            print(f"\n   [{i+1}/{len(file_specs)}] Uploading {spec['filename']} "
                  f"({spec['size_bytes']/1024:.0f} KB, {spec['pages']} pages)...")

            result = self.upload_and_poll(
                spec, self.session, self.email, phase="serial",
            )

            status_icon = "\u2705" if result.status == "completed" else "\u274c"
            print(f"   {status_icon} {result.filename}: {result.status} | "
                  f"upload={result.upload_latency_ms:.0f}ms | "
                  f"processing={result.processing_time_ms:.0f}ms | "
                  f"total={result.total_time_ms:.0f}ms | "
                  f"polls={result.poll_count}")
            if result.metadata:
                print(f"      processor={result.processor} batch_count={result.batch_count} "
                      f"words={result.word_count} chunks={result.chunk_count}")
            if result.error:
                print(f"      ERROR: {result.error}")

            self.health_check(f"after_{spec['filename']}")

        serial_results = [r for r in self.upload_results if r.phase == "serial"]
        completed = sum(1 for r in serial_results if r.status == "completed")
        self.proof("Phase1.Serial", "PASS" if completed == len(file_specs) else "FAIL",
                   f"{completed}/{len(file_specs)} files processed successfully",
                   {"results": [
                       {
                           "file": r.filename, "status": r.status,
                           "upload_ms": round(r.upload_latency_ms),
                           "processing_ms": round(r.processing_time_ms),
                           "total_ms": round(r.total_time_ms),
                           "processor": r.processor, "batch_count": r.batch_count,
                           "words": r.word_count, "chunks": r.chunk_count,
                       }
                       for r in serial_results
                   ]})

    # ------------------------------------------------------------------ #
    # Phase 2: Concurrent uploads
    # ------------------------------------------------------------------ #
    def phase_concurrent(self, file_specs: List[Dict]):
        """Upload files concurrently across test users."""
        if not self.users:
            self.proof("Phase2.Concurrent", "WARN", "No test users available, skipping")
            return

        print(f"\n{SEP}\n  PHASE 2: Concurrent Uploads ({len(self.users)} users x {len(file_specs)} files)\n{SEP}")
        self.health_check("before_concurrent")

        # Build task list: each user uploads each file spec
        tasks: List[Tuple[Dict, Dict, str]] = []
        for user in self.users:
            for spec in file_specs:
                tasks.append((spec, user, "concurrent"))

        print(f"   Total concurrent tasks: {len(tasks)}")
        t_phase_start = time.perf_counter()

        def _upload_task(args: Tuple) -> UploadResult:
            spec, user, phase = args
            # Create a fresh session for the thread
            s = requests.Session()
            s.headers.update(dict(user["session"].headers))
            s.timeout = 180
            return self.upload_and_poll(spec, s, user["email"], phase=phase)

        # Use thread pool — match the number of users for controlled concurrency
        max_workers = min(len(self.users), 5)
        results: List[UploadResult] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_upload_task, t) for t in tasks]
            for f in concurrent.futures.as_completed(futures):
                try:
                    r = f.result(timeout=360)
                    results.append(r)
                    status_icon = "\u2705" if r.status == "completed" else "\u274c"
                    print(f"   {status_icon} {r.user_email} | {r.filename}: {r.status} | "
                          f"total={r.total_time_ms:.0f}ms batch={r.batch_count}")
                except Exception as e:
                    log.warning(f"Task exception: {e}")

        phase_duration = time.perf_counter() - t_phase_start
        self.health_check("after_concurrent")

        concurrent_results = [r for r in self.upload_results if r.phase == "concurrent"]
        completed = sum(1 for r in concurrent_results if r.status == "completed")
        self.proof("Phase2.Concurrent", "PASS" if completed > 0 else "FAIL",
                   f"{completed}/{len(tasks)} concurrent uploads completed in {phase_duration:.1f}s",
                   {
                       "total_tasks": len(tasks),
                       "completed": completed,
                       "failed": len(tasks) - completed,
                       "phase_duration_s": round(phase_duration, 1),
                       "max_workers": max_workers,
                   })

    # ------------------------------------------------------------------ #
    # Phase 3: Chat verification
    # ------------------------------------------------------------------ #
    def phase_chat_verification(self):
        """Send RAG queries to verify uploaded documents are searchable."""
        completed_docs = [r for r in self.upload_results
                          if r.status == "completed" and r.doc_id and r.phase == "serial"]
        if not completed_docs:
            self.proof("Phase3.Chat", "WARN", "No completed docs to query")
            return

        print(f"\n{SEP}\n  PHASE 3: Chat Verification ({len(RAG_QUERIES)} queries)\n{SEP}")
        doc_ids = [r.doc_id for r in completed_docs[:5]]

        for query in RAG_QUERIES:
            cr = ChatResult(user_email=self.email, query=query, doc_ids=doc_ids)
            t0 = time.perf_counter()
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": query,
                        "document_ids": doc_ids,
                        "strategy": "simple",
                    },
                    timeout=60,
                )
                cr.latency_ms = (time.perf_counter() - t0) * 1000
                if resp.status_code == 200:
                    data = resp.json()
                    cr.response_text = (data.get("answer") or data.get("response") or "")[:500]
                    citations = data.get("citations") or data.get("sources") or []
                    cr.has_citations = len(citations) > 0
                    cr.citation_count = len(citations)
                    cr.confidence = data.get("confidence", "")
                else:
                    cr.error = f"HTTP {resp.status_code}: {resp.text[:200]}"
            except Exception as e:
                cr.latency_ms = (time.perf_counter() - t0) * 1000
                cr.error = str(e)

            self.chat_results.append(cr)
            status_icon = "\u2705" if cr.response_text and not cr.error else "\u274c"
            print(f"   {status_icon} \"{query[:50]}...\" | {cr.latency_ms:.0f}ms | "
                  f"citations={cr.citation_count} | confidence={cr.confidence}")
            if cr.response_text:
                print(f"      Response: {cr.response_text[:120]}...")

        answered = sum(1 for c in self.chat_results if c.response_text and not c.error)
        self.proof("Phase3.Chat", "PASS" if answered > 0 else "FAIL",
                   f"{answered}/{len(RAG_QUERIES)} queries returned answers",
                   {"queries": [
                       {"query": c.query[:60], "latency_ms": round(c.latency_ms),
                        "citations": c.citation_count, "response": c.response_text[:100]}
                       for c in self.chat_results
                   ]})

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def cleanup(self):
        """Delete test documents and temp files."""
        print(f"\n{SEP}\n  CLEANUP\n{SEP}")

        # Delete uploaded docs
        doc_ids = [r.doc_id for r in self.upload_results if r.doc_id]
        deleted = 0
        for doc_id in doc_ids:
            try:
                resp = self.session.delete(
                    f"{self.base_url}/api/v1/documents/{doc_id}", timeout=10,
                )
                if resp.status_code in (200, 204):
                    deleted += 1
            except Exception:
                pass

        # Also delete docs uploaded by test users
        for user in self.users:
            user_doc_ids = [r.doc_id for r in self.upload_results
                           if r.doc_id and r.user_email == user["email"]]
            for doc_id in user_doc_ids:
                try:
                    user["session"].delete(
                        f"{self.base_url}/api/v1/documents/{doc_id}", timeout=10,
                    )
                    deleted += 1
                except Exception:
                    pass

        # Delete temp files
        for path in self._temp_files:
            try:
                os.unlink(path)
            except Exception:
                pass

        print(f"   Deleted {deleted} documents, {len(self._temp_files)} temp files")

    # ------------------------------------------------------------------ #
    # HTML report
    # ------------------------------------------------------------------ #
    def generate_html_report(self, total_duration: float) -> str:
        """Generate detailed HTML report with all results."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"batch_extraction_report_{self.env}_{ts}.html"

        serial_results = [r for r in self.upload_results if r.phase == "serial"]
        concurrent_results = [r for r in self.upload_results if r.phase == "concurrent"]
        all_completed = [r for r in self.upload_results if r.status == "completed"]

        # Compute stats
        serial_completed = [r for r in serial_results if r.status == "completed"]
        concurrent_completed = [r for r in concurrent_results if r.status == "completed"]

        def _stats(results: List[UploadResult], field: str) -> Dict:
            vals = [getattr(r, field) for r in results if getattr(r, field, 0) > 0]
            if not vals:
                return {"min": 0, "max": 0, "mean": 0, "p50": 0, "p95": 0}
            vals.sort()
            return {
                "min": round(min(vals)),
                "max": round(max(vals)),
                "mean": round(statistics.mean(vals)),
                "p50": round(statistics.median(vals)),
                "p95": round(vals[int(len(vals) * 0.95)] if len(vals) > 1 else vals[0]),
            }

        html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>Batch Extraction Load Test — {self.env} — {ts}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #f8f9fa; color: #1a1a2e; }}
h1 {{ color: #f97316; margin-bottom: 4px; }}
h2 {{ color: #1a1a2e; border-bottom: 2px solid #f97316; padding-bottom: 6px; margin-top: 32px; }}
h3 {{ color: #555; margin-top: 20px; }}
.subtitle {{ color: #666; font-size: 14px; margin-bottom: 24px; }}
.summary-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }}
.stat-card {{ background: white; border-radius: 8px; padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
.stat-card .label {{ font-size: 12px; color: #888; text-transform: uppercase; }}
.stat-card .value {{ font-size: 24px; font-weight: 700; color: #1a1a2e; }}
.stat-card .value.pass {{ color: #22c55e; }}
.stat-card .value.fail {{ color: #ef4444; }}
.stat-card .value.warn {{ color: #f59e0b; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th {{ background: #1a1a2e; color: white; padding: 10px 12px; text-align: left; font-size: 13px; font-weight: 600; }}
td {{ padding: 8px 12px; border-bottom: 1px solid #eee; font-size: 13px; }}
tr:hover {{ background: #fff7ed; }}
.mono {{ font-family: 'SF Mono', 'Fira Code', monospace; font-size: 12px; }}
.badge {{ padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 600; }}
.badge-pass {{ background: #dcfce7; color: #166534; }}
.badge-fail {{ background: #fee2e2; color: #991b1b; }}
.badge-warn {{ background: #fef3c7; color: #92400e; }}
.badge-info {{ background: #dbeafe; color: #1e40af; }}
.chat-response {{ background: #f1f5f9; padding: 8px 12px; border-radius: 6px; margin: 4px 0; font-size: 13px; max-height: 100px; overflow-y: auto; }}
.metadata {{ background: #f8fafc; padding: 6px 10px; border-radius: 4px; font-size: 12px; color: #64748b; }}
pre {{ background: #1a1a2e; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
.section {{ margin-bottom: 32px; }}
.bar {{ height: 20px; border-radius: 4px; display: inline-block; }}
.bar-pdf {{ background: #f97316; }}
.bar-txt {{ background: #3b82f6; }}
</style></head><body>
<h1>Batch Extraction Load Test Report</h1>
<div class="subtitle">
Environment: <strong>{self.env}</strong> | URL: {self.base_url} | UID: {self.uid}<br>
Run: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")} | Duration: {total_duration:.1f}s | Users: {len(self.users)}
</div>
"""
        # Summary cards
        total_uploads = len(self.upload_results)
        total_completed = len(all_completed)
        total_failed = total_uploads - total_completed
        serial_proc_stats = _stats(serial_completed, "processing_time_ms")
        batched_docs = [r for r in all_completed if r.batch_count > 0]

        html += '<div class="section"><h2>Summary</h2>'
        html += '<div class="summary-grid">'
        html += f'<div class="stat-card"><div class="label">Total Uploads</div><div class="value">{total_uploads}</div></div>'
        html += f'<div class="stat-card"><div class="label">Completed</div><div class="value pass">{total_completed}</div></div>'
        html += f'<div class="stat-card"><div class="label">Failed</div><div class="value {"fail" if total_failed > 0 else ""}">{total_failed}</div></div>'
        html += f'<div class="stat-card"><div class="label">Batched Docs</div><div class="value">{len(batched_docs)}</div></div>'
        html += f'<div class="stat-card"><div class="label">Serial p50 Processing</div><div class="value">{serial_proc_stats["p50"]}ms</div></div>'
        html += f'<div class="stat-card"><div class="label">Serial p95 Processing</div><div class="value">{serial_proc_stats["p95"]}ms</div></div>'
        html += f'<div class="stat-card"><div class="label">Chat Queries</div><div class="value">{len(self.chat_results)}</div></div>'
        html += f'<div class="stat-card"><div class="label">Chat Answered</div><div class="value pass">{sum(1 for c in self.chat_results if c.response_text)}</div></div>'
        html += '</div></div>'

        # Phase 1: Serial results table
        html += '<div class="section"><h2>Phase 1: Serial Uploads (Primary User)</h2>'
        html += '<table><tr><th>File</th><th>Type</th><th>Pages</th><th>Size</th><th>Status</th>'
        html += '<th>Upload (ms)</th><th>Processing (ms)</th><th>Total (ms)</th>'
        html += '<th>Processor</th><th>Batches</th><th>Words</th><th>Chunks</th><th>Metadata</th></tr>'
        for r in serial_results:
            cls = "pass" if r.status == "completed" else "fail"
            size_str = f"{r.file_size_bytes/1024:.0f} KB"
            meta_str = json.dumps(r.metadata, default=str)[:200] if r.metadata else ""
            fallback_str = f" (fallback: {r.fallback_batches})" if r.fallback_batches else ""
            html += f'<tr>'
            html += f'<td class="mono">{r.filename}</td>'
            html += f'<td><span class="badge badge-{"info" if r.file_type == "pdf" else "warn"}">{r.file_type.upper()}</span></td>'
            html += f'<td>{r.page_count or "-"}</td>'
            html += f'<td class="mono">{size_str}</td>'
            html += f'<td><span class="badge badge-{cls}">{r.status}</span></td>'
            html += f'<td class="mono">{r.upload_latency_ms:.0f}</td>'
            html += f'<td class="mono">{r.processing_time_ms:.0f}</td>'
            html += f'<td class="mono"><strong>{r.total_time_ms:.0f}</strong></td>'
            html += f'<td class="mono">{r.processor}</td>'
            html += f'<td class="mono">{r.batch_count or "-"}{fallback_str}</td>'
            html += f'<td class="mono">{r.word_count}</td>'
            html += f'<td class="mono">{r.chunk_count}</td>'
            html += f'<td class="metadata">{meta_str}</td>'
            html += '</tr>'
            if r.error:
                html += f'<tr><td colspan="13" style="color:#ef4444;font-size:12px">Error: {r.error}</td></tr>'
        html += '</table></div>'

        # Phase 2: Concurrent results table
        if concurrent_results:
            html += '<div class="section"><h2>Phase 2: Concurrent Uploads (Multi-User)</h2>'
            conc_stats = _stats(concurrent_completed, "total_time_ms")
            html += f'<p>Tasks: {len(concurrent_results)} | Completed: {len(concurrent_completed)} | '
            html += f'p50={conc_stats["p50"]}ms | p95={conc_stats["p95"]}ms | max={conc_stats["max"]}ms</p>'
            html += '<table><tr><th>User</th><th>File</th><th>Type</th><th>Pages</th><th>Status</th>'
            html += '<th>Upload (ms)</th><th>Processing (ms)</th><th>Total (ms)</th>'
            html += '<th>Batches</th><th>Words</th></tr>'
            for r in concurrent_results:
                cls = "pass" if r.status == "completed" else "fail"
                html += f'<tr>'
                html += f'<td class="mono">{r.user_email.split("@")[0]}</td>'
                html += f'<td class="mono">{r.filename}</td>'
                html += f'<td><span class="badge badge-{"info" if r.file_type == "pdf" else "warn"}">{r.file_type.upper()}</span></td>'
                html += f'<td>{r.page_count or "-"}</td>'
                html += f'<td><span class="badge badge-{cls}">{r.status}</span></td>'
                html += f'<td class="mono">{r.upload_latency_ms:.0f}</td>'
                html += f'<td class="mono">{r.processing_time_ms:.0f}</td>'
                html += f'<td class="mono"><strong>{r.total_time_ms:.0f}</strong></td>'
                html += f'<td class="mono">{r.batch_count or "-"}</td>'
                html += f'<td class="mono">{r.word_count}</td>'
                html += '</tr>'
                if r.error:
                    html += f'<tr><td colspan="10" style="color:#ef4444;font-size:12px">Error: {r.error}</td></tr>'
            html += '</table></div>'

        # Phase 3: Chat verification
        if self.chat_results:
            html += '<div class="section"><h2>Phase 3: Chat / RAG Verification</h2>'
            html += '<table><tr><th>Query</th><th>Latency (ms)</th><th>Citations</th><th>Confidence</th><th>Response</th></tr>'
            for c in self.chat_results:
                cls = "pass" if c.response_text and not c.error else "fail"
                resp_display = c.response_text[:200] if c.response_text else (c.error or "No response")
                html += f'<tr>'
                html += f'<td>{c.query}</td>'
                html += f'<td class="mono">{c.latency_ms:.0f}</td>'
                html += f'<td class="mono">{c.citation_count}</td>'
                html += f'<td><span class="badge badge-{cls}">{c.confidence or "n/a"}</span></td>'
                html += f'<td><div class="chat-response">{resp_display}</div></td>'
                html += '</tr>'
            html += '</table></div>'

        # Health snapshots
        if self.health_snapshots:
            html += '<div class="section"><h2>Health Snapshots</h2>'
            html += '<table><tr><th>Timestamp</th><th>Status</th><th>DB (ms)</th><th>Redis (ms)</th><th>Qdrant (ms)</th></tr>'
            for snap in self.health_snapshots:
                html += f'<tr>'
                html += f'<td class="mono">{snap.timestamp}</td>'
                html += f'<td>{snap.status}</td>'
                html += f'<td class="mono">{snap.db_latency_ms or "-"}</td>'
                html += f'<td class="mono">{snap.redis_latency_ms or "-"}</td>'
                html += f'<td class="mono">{snap.qdrant_latency_ms or "-"}</td>'
                html += '</tr>'
            html += '</table></div>'

        # Proof log
        html += '<div class="section"><h2>Proof Log</h2>'
        html += '<table><tr><th>Status</th><th>Step</th><th>Summary</th><th>Timestamp</th></tr>'
        for p in self.proofs:
            cls = {"PASS": "pass", "FAIL": "fail", "WARN": "warn"}.get(p["status"], "info")
            html += f'<tr>'
            html += f'<td><span class="badge badge-{cls}">{p["status"]}</span></td>'
            html += f'<td class="mono">{p["step"]}</td>'
            html += f'<td>{p["summary"][:150]}</td>'
            html += f'<td class="mono">{p["ts"]}</td>'
            html += '</tr>'
            if p.get("data"):
                data_str = json.dumps(p["data"], indent=2, default=str)[:2000]
                html += f'<tr><td colspan="4"><pre>{data_str}</pre></td></tr>'
        html += '</table></div>'

        html += '</body></html>'

        with open(path, "w") as f:
            f.write(html)
        return path

    # ------------------------------------------------------------------ #
    # JSON report
    # ------------------------------------------------------------------ #
    def generate_json_report(self, total_duration: float) -> str:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"batch_extraction_report_{self.env}_{ts}.json"
        report = {
            "uid": self.uid, "env": self.env, "base_url": self.base_url,
            "timestamp": datetime.now().isoformat(),
            "total_duration_s": round(total_duration, 2),
            "num_users": len(self.users),
            "upload_results": [
                {
                    "filename": r.filename, "file_type": r.file_type,
                    "page_count": r.page_count, "size_bytes": r.file_size_bytes,
                    "status": r.status, "phase": r.phase, "user": r.user_email,
                    "upload_ms": round(r.upload_latency_ms),
                    "processing_ms": round(r.processing_time_ms),
                    "total_ms": round(r.total_time_ms),
                    "processor": r.processor, "batch_count": r.batch_count,
                    "batch_page_size": r.batch_page_size,
                    "fallback_batches": r.fallback_batches,
                    "words": r.word_count, "chunks": r.chunk_count,
                    "metadata": r.metadata, "error": r.error,
                }
                for r in self.upload_results
            ],
            "chat_results": [
                {
                    "query": c.query, "latency_ms": round(c.latency_ms),
                    "citations": c.citation_count, "confidence": c.confidence,
                    "response": c.response_text[:300], "error": c.error,
                }
                for c in self.chat_results
            ],
            "health_snapshots": [
                {
                    "timestamp": s.timestamp, "status": s.status,
                    "db_ms": s.db_latency_ms, "redis_ms": s.redis_latency_ms,
                    "qdrant_ms": s.qdrant_latency_ms,
                }
                for s in self.health_snapshots
            ],
            "proofs": self.proofs,
        }
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        return path

    # ------------------------------------------------------------------ #
    # Print summary
    # ------------------------------------------------------------------ #
    def print_summary(self, total_duration: float):
        passed = sum(1 for p in self.proofs if p["status"] == "PASS")
        failed = sum(1 for p in self.proofs if p["status"] == "FAIL")
        warns = sum(1 for p in self.proofs if p["status"] == "WARN")

        print(f"\n\n{SEP}")
        print("  FINAL SUMMARY — Batch Extraction Load Test")
        print(SEP)
        print(f"  UID:           {self.uid}")
        print(f"  Env:           {self.env} ({self.base_url})")
        print(f"  Users:         {len(self.users)}")
        print(f"  Duration:      {total_duration:.1f}s")
        print(f"  Total uploads: {len(self.upload_results)}")
        print(f"  Completed:     {sum(1 for r in self.upload_results if r.status == 'completed')}")
        print(f"  Failed:        {sum(1 for r in self.upload_results if r.status != 'completed')}")
        print(f"  Chat queries:  {len(self.chat_results)}")
        print(f"  Steps:         {len(self.proofs)}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}")
        print(THIN)

        # Per-file type breakdown
        for ft in ["pdf", "txt"]:
            completed = [r for r in self.upload_results if r.file_type == ft and r.status == "completed" and r.phase == "serial"]
            if completed:
                times = [r.total_time_ms for r in completed]
                print(f"\n  {ft.upper()} Serial (n={len(completed)}):")
                print(f"    min={min(times):.0f}ms  p50={statistics.median(times):.0f}ms  "
                      f"max={max(times):.0f}ms  mean={statistics.mean(times):.0f}ms")

        print(THIN)
        for p in self.proofs:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f"}.get(p["status"], "\U0001f4cb")
            print(f"  {icon} [{p['status']:<4}] {p['step']:<35} {p['summary'][:60]}")
        print(SEP)

        json_path = self.generate_json_report(total_duration)
        html_path = self.generate_html_report(total_duration)
        print(f"\n  JSON report: {json_path}")
        print(f"  HTML report: {html_path}")

        # Open HTML in browser
        abs_html = os.path.abspath(html_path)
        print(f"\n  Opening report in browser...")
        try:
            if platform.system() == "Darwin":
                subprocess.run(["open", abs_html], check=False)
            elif platform.system() == "Linux":
                subprocess.run(["xdg-open", abs_html], check=False)
            else:
                subprocess.run(["start", abs_html], check=False, shell=True)
        except Exception as e:
            print(f"  Could not open browser: {e}")
            print(f"  Open manually: file://{abs_html}")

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
        try:
            self.authenticate()
            self.setup_users()
            self.health_check("initial")

            file_specs = self.generate_test_files()

            self.phase_serial(file_specs)

            if not self.skip_concurrent:
                self.phase_concurrent(file_specs)

            self.phase_chat_verification()

            self.health_check("final")
        finally:
            self.cleanup()

        self.print_summary(time.perf_counter() - start)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Extraction Load Test Agent")
    parser.add_argument("--env", default="prod", choices=["local", "docker", "prod"])
    parser.add_argument("--users", type=int, default=5, help="Number of test users")
    parser.add_argument("--skip-concurrent", action="store_true", help="Skip concurrent phase")
    args = parser.parse_args()

    load_env_file(".env")
    load_env_file(".env.production")

    if args.env == "local":
        BASE_URL = "http://localhost:3000"
    elif args.env == "docker":
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = BatchExtractionAgent(
        base_url=BASE_URL, env=args.env, num_users=args.users,
        skip_concurrent=args.skip_concurrent,
    )
    agent.run()
