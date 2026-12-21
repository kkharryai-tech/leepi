#!/usr/bin/env python3
"""
Leepi.ai — NER Safety Test Agent

Live API E2E tests verifying the 4-layer scispaCy segfault defense:
  T1: Health check (gunicorn serving, backend alive)
  T2: Document upload + NER enrichment produces entities
  T3: Concurrent document uploads (thread-safety stress test)
  T4: Concurrent RAG queries during enrichment (mixed load)
  T5: Backend survives all concurrent operations (no crash/restart)
  T6: Chunk metadata has NER entities (enrichment pipeline working)

Usage:
    python3 backend/scripts/test_agent_ner_safety.py --env local
    python3 backend/scripts/test_agent_ner_safety.py --env docker
    python3 backend/scripts/test_agent_ner_safety.py --env prod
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
from test_report_builder import load_env_file, pretty

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("NERSafetyAgent")

# ---------------------------------------------------------------------------
# NER-rich test content
# ---------------------------------------------------------------------------

def make_ner_rich_document(marker: str, idx: int = 0) -> str:
    """Generate a document rich in named entities for NER testing."""
    # Mix of PERSON, ORG, GPE, DATE, MONEY, DISEASE, CHEMICAL entities
    return f"""NER Safety Verification Document
ID: {marker}
Index: {idx}
Date: {datetime.now().isoformat()}

Dr. Sarah Chen, Chief Medical Officer at Mayo Clinic, published a landmark study
on January 15, 2025 about Type 2 Diabetes treatment outcomes. The research,
funded by a $4.2 million grant from the National Institutes of Health, found that
Metformin combined with Aspirin reduced cardiovascular risk by 23%.

The study enrolled 1,500 patients across three cities: New York, Boston, and
San Francisco. Pfizer Inc. and Johnson & Johnson provided supplementary funding.
Dr. James Wilson from Harvard Medical School served as co-investigator.

Key findings from the Mayo Clinic study:
- Metformin dosage of 500mg twice daily showed optimal results
- Blood glucose levels (HbA1c) improved from 8.2% to 6.5% over 12 months
- The European Medicines Agency approved the combination therapy in March 2025
- Total treatment cost was approximately $12,500 per patient annually

Additional researchers included Dr. Maria Garcia from Stanford University and
Professor Robert Kim from MIT. The World Health Organization cited this study
in their 2025 Global Diabetes Report.

Verification marker: {marker}
"""


# ---------------------------------------------------------------------------
# Test Agent
# ---------------------------------------------------------------------------

class NERSafetyTestAgent:
    """Live API E2E test agent for NER segfault defense verification."""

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

        # Credentials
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
        """Register (if fresh DB) then login and extract token + user/org IDs."""
        print(f"\n{self.SEPARATOR}\n  STEP 0: AUTHENTICATION\n{self.SEPARATOR}")

        # Try login first
        resp = self.session.post(f"{self.base_url}/api/v1/auth/login", json={
            "username": self.email,
            "email": self.email,
            "password": self.password,
        })

        # If login fails (fresh DB), register then retry
        if resp.status_code == 401:
            ts = int(time.time())
            self.email = f"test_ner_{ts}@test.leepi.ai"
            reg = self.session.post(f"{self.base_url}/api/v1/auth/register", json={
                "email": self.email,
                "password": self.password,
                "full_name": "NER Safety Test User",
            })
            if reg.status_code not in (200, 201):
                self.proof("Auth.Register", "FAIL", f"HTTP {reg.status_code}", reg.text[:500])
                sys.exit(1)
            self.proof("Auth.Register", "PASS", f"Registered {self.email}")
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
    def _upload_text(self, filename: str, content: str, label: str, timeout_s: int = 120) -> Optional[str]:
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
        log.info(f"  Uploaded {label} -> {doc_id}")

        # Poll for completion
        for attempt in range(1, timeout_s + 1):
            time.sleep(1)
            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = r.json().get("status", "unknown")
            if status == "completed":
                log.info(f"  {label} completed in {attempt}s")
                self.doc_ids.append(doc_id)
                return doc_id
            if status == "failed":
                self.proof(f"Processing.{label}", "FAIL", "Processing failed", r.json())
                return None

        self.proof(f"Processing.{label}", "FAIL", f"Timed out ({timeout_s}s), status={status}")
        return None

    def _upload_text_silent(self, filename: str, content: str, timeout_s: int = 120) -> Optional[str]:
        """Upload without proof recording (for concurrent uploads)."""
        # Append unique suffix to avoid SHA-256 content hash dedup on re-upload
        content = content + f"\n\n[Test Run: {uuid.uuid4()}]"
        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/documents/",
                files={"file": (filename, content.encode("utf-8"), "text/plain")},
            )
            if resp.status_code not in (200, 201):
                return None

            doc_id = resp.json()["id"]

            for _ in range(timeout_s):
                time.sleep(1)
                r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
                if r.status_code != 200:
                    continue
                status = r.json().get("status", "unknown")
                if status == "completed":
                    self.doc_ids.append(doc_id)
                    return doc_id
                if status == "failed":
                    return None

            return None
        except Exception as e:
            log.warning(f"  Silent upload failed: {e}")
            return None

    def _check_backend_alive(self) -> bool:
        """Quick health check — returns True if backend is responding."""
        try:
            resp = requests.get(f"{self.base_url}/health", timeout=10)
            return resp.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    # TEST 1: Health check (gunicorn serving)
    # ------------------------------------------------------------------ #
    def test_health(self):
        """T1: Health endpoint confirms backend is alive (gunicorn serving)."""
        print(f"\n{self.SEPARATOR}\n  TEST 1: HEALTH CHECK (Gunicorn)\n{self.SEPARATOR}")
        try:
            resp = self.session.get(f"{self.base_url}/health/detailed", timeout=15)
            if resp.status_code == 404:
                resp = self.session.get(f"{self.base_url}/api/v1/health/detailed", timeout=15)
            if resp.status_code != 200:
                self.proof("Health.Gunicorn", "FAIL", f"HTTP {resp.status_code}", resp.text[:500])
                return

            data = resp.json()
            self.proof("Health.Gunicorn", "PASS", "Backend alive and serving", {
                "status": data.get("status"),
                "version": data.get("version"),
            })
        except Exception as e:
            self.proof("Health.Gunicorn", "FAIL", f"Backend unreachable: {e}")

    # ------------------------------------------------------------------ #
    # TEST 2: Single doc upload + NER enrichment
    # ------------------------------------------------------------------ #
    def test_single_upload_ner(self):
        """T2: Upload NER-rich document, verify entities extracted."""
        print(f"\n{self.SEPARATOR}\n  TEST 2: SINGLE UPLOAD + NER ENRICHMENT\n{self.SEPARATOR}")

        marker = f"NER_SAFETY_{self.uid}"
        content = make_ner_rich_document(marker)

        doc_id = self._upload_text(f"ner_safety_{self.uid}.txt", content, "NER_Single")
        if not doc_id:
            return

        # Check chunks for NER metadata
        resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/chunks")
        if resp.status_code != 200:
            self.proof("NER.Single", "WARN", f"Chunks endpoint HTTP {resp.status_code}")
            return

        chunks = resp.json()
        chunk_list = chunks if isinstance(chunks, list) else chunks.get("items", chunks.get("chunks", []))

        if not chunk_list:
            self.proof("NER.Single", "FAIL", "No chunks found after processing")
            return

        # Check first chunk for enrichment metadata
        chunk = chunk_list[0]
        metadata = chunk.get("metadata_json", chunk.get("metadata", {}))
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except (json.JSONDecodeError, TypeError):
                metadata = {}

        entity_count = metadata.get("entity_count", 0)
        has_people = metadata.get("has_people", False)
        has_orgs = metadata.get("has_organizations", False)
        keywords = metadata.get("meta_keywords", [])

        proof_data = {
            "doc_id": doc_id,
            "chunk_count": len(chunk_list),
            "entity_count": entity_count,
            "has_people": has_people,
            "has_organizations": has_orgs,
            "keyword_count": len(keywords),
            "sample_keywords": keywords[:5] if keywords else [],
            "metadata_keys": list(metadata.keys())[:15],
        }

        # Collect entity type details
        entity_types = [k for k in metadata.keys() if k.startswith("entities_")]
        for et in entity_types[:5]:
            proof_data[et] = metadata[et][:3] if isinstance(metadata[et], list) else metadata[et]

        if entity_count > 0 or has_people or has_orgs:
            self.proof("NER.Single", "PASS",
                       f"NER enrichment working: {entity_count} entities, "
                       f"{len(chunk_list)} chunks, {len(keywords)} keywords",
                       proof_data)
        else:
            self.proof("NER.Single", "WARN",
                       f"No NER entities found (may be disabled or model not loaded)",
                       proof_data)

    # ------------------------------------------------------------------ #
    # TEST 3: Concurrent document uploads (thread-safety stress test)
    # ------------------------------------------------------------------ #
    def test_concurrent_uploads(self):
        """T3: Upload 3 documents concurrently — tests thread-safe NER."""
        print(f"\n{self.SEPARATOR}\n  TEST 3: CONCURRENT UPLOADS (Thread Safety)\n{self.SEPARATOR}")

        marker_base = f"NER_CONCURRENT_{self.uid}"
        num_docs = 3

        log.info(f"  Uploading {num_docs} documents concurrently...")
        start = time.perf_counter()

        results = []
        errors = []

        def upload_one(idx):
            content = make_ner_rich_document(f"{marker_base}_{idx}", idx)
            filename = f"ner_concurrent_{self.uid}_{idx}.txt"
            doc_id = self._upload_text_silent(filename, content, timeout_s=180)
            return (idx, doc_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {pool.submit(upload_one, i): i for i in range(num_docs)}
            for future in concurrent.futures.as_completed(futures, timeout=300):
                idx = futures[future]
                try:
                    _, doc_id = future.result()
                    if doc_id:
                        results.append(doc_id)
                    else:
                        errors.append(f"Doc {idx}: processing failed or timed out")
                except Exception as e:
                    errors.append(f"Doc {idx}: {e}")

        elapsed = time.perf_counter() - start

        if len(results) == num_docs:
            self.proof("NER.Concurrent", "PASS",
                       f"All {num_docs} docs uploaded+processed concurrently in {elapsed:.1f}s "
                       f"(no segfault, no crash)",
                       {"doc_ids": results, "elapsed_s": round(elapsed, 1)})
        elif len(results) > 0:
            self.proof("NER.Concurrent", "WARN",
                       f"{len(results)}/{num_docs} succeeded in {elapsed:.1f}s",
                       {"doc_ids": results, "errors": errors, "elapsed_s": round(elapsed, 1)})
        else:
            self.proof("NER.Concurrent", "FAIL",
                       f"All {num_docs} concurrent uploads failed",
                       {"errors": errors, "elapsed_s": round(elapsed, 1)})

    # ------------------------------------------------------------------ #
    # TEST 4: Concurrent RAG queries during enrichment
    # ------------------------------------------------------------------ #
    def test_concurrent_rag_queries(self):
        """T4: Fire 4 RAG queries concurrently — tests NER lock under read load."""
        print(f"\n{self.SEPARATOR}\n  TEST 4: CONCURRENT RAG QUERIES\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("RAG.Concurrent", "FAIL", "No documents available")
            return

        queries = [
            "Who is Dr. Sarah Chen and what did she study?",
            "What is the treatment for Type 2 Diabetes mentioned in the documents?",
            "Which organizations funded the medical research?",
            "What were the key findings about Metformin?",
        ]

        log.info(f"  Firing {len(queries)} RAG queries concurrently...")
        start = time.perf_counter()

        results = []
        errors = []

        def run_query(query):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/rag/query",
                    json={
                        "query": query,
                        "document_ids": self.doc_ids[:3],
                        "top_k": 5,
                    },
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data.get("answer", data.get("response", ""))
                    return {"query": query[:50], "status": resp.status_code, "answer_len": len(answer)}
                else:
                    return {"query": query[:50], "status": resp.status_code, "error": resp.text[:200]}
            except Exception as e:
                return {"query": query[:50], "status": "error", "error": str(e)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(run_query, q) for q in queries]
            for future in concurrent.futures.as_completed(futures, timeout=300):
                try:
                    result = future.result()
                    if result.get("status") == 200:
                        results.append(result)
                    else:
                        errors.append(result)
                except Exception as e:
                    errors.append({"error": str(e)})

        elapsed = time.perf_counter() - start

        if len(results) == len(queries):
            self.proof("RAG.Concurrent", "PASS",
                       f"All {len(queries)} concurrent RAG queries succeeded in {elapsed:.1f}s",
                       {"results": results, "elapsed_s": round(elapsed, 1)})
        elif len(results) > 0:
            self.proof("RAG.Concurrent", "WARN",
                       f"{len(results)}/{len(queries)} queries succeeded in {elapsed:.1f}s",
                       {"results": results, "errors": errors})
        else:
            self.proof("RAG.Concurrent", "FAIL",
                       f"All {len(queries)} concurrent RAG queries failed",
                       {"errors": errors})

    # ------------------------------------------------------------------ #
    # TEST 5: Backend survived (no crash/restart)
    # ------------------------------------------------------------------ #
    def test_backend_survived(self):
        """T5: After all concurrent load, backend is still alive."""
        print(f"\n{self.SEPARATOR}\n  TEST 5: BACKEND SURVIVED (No Crash)\n{self.SEPARATOR}")

        alive = self._check_backend_alive()
        if alive:
            # Double-check with an authenticated endpoint
            try:
                resp = self.session.get(f"{self.base_url}/api/v1/auth/me", timeout=10)
                if resp.status_code == 200:
                    self.proof("Survived.NoCrash", "PASS",
                               "Backend alive after all concurrent NER + RAG load "
                               "(no SIGSEGV, no restart)",
                               {"health": "ok", "auth": "ok"})
                else:
                    self.proof("Survived.NoCrash", "WARN",
                               f"Health OK but auth returned {resp.status_code}")
            except Exception as e:
                self.proof("Survived.NoCrash", "WARN", f"Health OK but auth check failed: {e}")
        else:
            self.proof("Survived.NoCrash", "FAIL",
                       "Backend is NOT responding after concurrent load — "
                       "possible SIGSEGV crash (exit 139)")

    # ------------------------------------------------------------------ #
    # TEST 6: Chunk metadata has NER entities
    # ------------------------------------------------------------------ #
    def test_chunk_metadata_entities(self):
        """T6: Verify NER entities in chunk metadata across all uploaded docs."""
        print(f"\n{self.SEPARATOR}\n  TEST 6: CHUNK METADATA ENTITY VERIFICATION\n{self.SEPARATOR}")

        if not self.doc_ids:
            self.proof("Metadata.Entities", "FAIL", "No documents available")
            return

        total_chunks = 0
        chunks_with_entities = 0
        entity_type_counts: Dict[str, int] = {}

        for doc_id in self.doc_ids[:4]:  # Check up to 4 docs
            try:
                resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}/chunks")
                if resp.status_code != 200:
                    continue

                chunks = resp.json()
                chunk_list = chunks if isinstance(chunks, list) else chunks.get("items", chunks.get("chunks", []))

                for chunk in chunk_list:
                    total_chunks += 1
                    metadata = chunk.get("metadata_json", chunk.get("metadata", {}))
                    if isinstance(metadata, str):
                        try:
                            metadata = json.loads(metadata)
                        except (json.JSONDecodeError, TypeError):
                            metadata = {}

                    ec = metadata.get("entity_count", 0)
                    if ec > 0:
                        chunks_with_entities += 1

                    for key in metadata:
                        if key.startswith("entities_"):
                            etype = key.replace("entities_", "")
                            vals = metadata[key]
                            if isinstance(vals, list) and vals:
                                entity_type_counts[etype] = entity_type_counts.get(etype, 0) + len(vals)
            except Exception as e:
                log.warning(f"  Error checking chunks for {doc_id}: {e}")

        proof_data = {
            "total_chunks": total_chunks,
            "chunks_with_entities": chunks_with_entities,
            "entity_types_found": len(entity_type_counts),
            "entity_type_breakdown": dict(sorted(
                entity_type_counts.items(), key=lambda x: -x[1]
            )[:10]),
            "docs_checked": min(len(self.doc_ids), 4),
        }

        if chunks_with_entities > 0 and len(entity_type_counts) >= 2:
            self.proof("Metadata.Entities", "PASS",
                       f"{chunks_with_entities}/{total_chunks} chunks have NER entities, "
                       f"{len(entity_type_counts)} entity types detected",
                       proof_data)
        elif chunks_with_entities > 0:
            self.proof("Metadata.Entities", "WARN",
                       f"Only {len(entity_type_counts)} entity type(s) found",
                       proof_data)
        else:
            self.proof("Metadata.Entities", "WARN",
                       "No NER entities in chunk metadata (NER may be disabled)",
                       proof_data)

    # ------------------------------------------------------------------ #
    # Cleanup
    # ------------------------------------------------------------------ #
    def cleanup(self):
        """Delete uploaded test documents."""
        print(f"\n{self.SEPARATOR}\n  CLEANUP\n{self.SEPARATOR}")
        for doc_id in self.doc_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
                log.info(f"  Deleted doc {doc_id}: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Cleanup failed for {doc_id}: {e}")

        for sid in self.session_ids:
            try:
                resp = self.session.delete(f"{self.base_url}/api/v1/chat/sessions/{sid}")
                log.info(f"  Deleted session {sid}: HTTP {resp.status_code}")
            except Exception as e:
                log.warning(f"  Cleanup failed for session {sid}: {e}")

    # ------------------------------------------------------------------ #
    # Summary + Report
    # ------------------------------------------------------------------ #
    def print_summary(self):
        """Print final PASS/FAIL summary and save reports."""
        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")
        infos = sum(1 for r in self.results if r["status"] == "INFO")
        total = len(self.results)

        print(f"\n\n{self.SEPARATOR}")
        print("  FINAL SUMMARY — NER Safety Test Agent")
        print(self.SEPARATOR)
        print(f"  Run UID:  {self.uid}")
        print(f"  Env:      {self.env} ({self.base_url})")
        print(f"  Docs:     {len(self.doc_ids)} uploaded")
        print(f"  Total:    {total}  |  PASS: {passed}  |  FAIL: {failed}  |  WARN: {warns}  |  INFO: {infos}")
        print(self.THIN_SEP)

        for r in self.results:
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            print(f"  {icon} [{r['status']:<4}] {r['step']:<40} {r['summary'][:60]}")

        print(self.SEPARATOR)

        # Save JSON report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_base = f"ner_safety_report_{self.env}_{ts}"

        with open(f"{report_base}.json", "w") as f:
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
        print(f"\n  JSON report saved: {report_base}.json")

        # Save HTML report
        self._save_html_report(f"{report_base}.html")
        print(f"  HTML report saved: {report_base}.html")

        if failed > 0:
            print(f"\n  \u274c {failed} TESTS FAILED")
            sys.exit(1)
        else:
            print(f"\n  \u2705 ALL {passed} TESTS PASSED")

    def _save_html_report(self, path: str):
        """Generate an HTML report with styled results."""
        rows = ""
        for r in self.results:
            color = {"PASS": "#22c55e", "FAIL": "#ef4444", "WARN": "#f59e0b", "INFO": "#3b82f6"}.get(r["status"], "#6b7280")
            icon = {"PASS": "\u2705", "FAIL": "\u274c", "WARN": "\u26a0\ufe0f", "INFO": "\U0001f4cb"}.get(r["status"], "?")
            data_html = ""
            if r.get("data"):
                data_html = f'<pre style="background:#f3f4f6;padding:8px;border-radius:4px;font-size:12px;overflow-x:auto">{json.dumps(r["data"], indent=2, default=str)}</pre>'
            rows += f"""
            <tr>
                <td style="color:{color};font-weight:bold">{icon} {r['status']}</td>
                <td><strong>{r['step']}</strong></td>
                <td>{r['summary']}</td>
                <td style="font-size:12px;color:#6b7280">{r['ts']}</td>
            </tr>
            <tr><td colspan="4">{data_html}</td></tr>
            """

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        warns = sum(1 for r in self.results if r["status"] == "WARN")

        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>NER Safety Report — {self.uid}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 1100px; margin: 0 auto; padding: 20px; background: #fafafa; }}
h1 {{ color: #1a1a2e; }}
.summary {{ display: flex; gap: 16px; margin: 16px 0; }}
.badge {{ padding: 8px 16px; border-radius: 8px; font-weight: bold; color: white; }}
.badge.pass {{ background: #22c55e; }}
.badge.fail {{ background: #ef4444; }}
.badge.warn {{ background: #f59e0b; }}
table {{ width: 100%; border-collapse: collapse; background: white; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
th {{ background: #1a1a2e; color: white; padding: 12px; text-align: left; }}
td {{ padding: 10px 12px; border-bottom: 1px solid #e5e7eb; }}
tr:hover {{ background: #f9fafb; }}
</style></head><body>
<h1>\U0001f6e1\ufe0f NER Safety Test Report</h1>
<p>UID: <code>{self.uid}</code> | Env: <code>{self.env}</code> | URL: <code>{self.base_url}</code></p>
<div class="summary">
    <span class="badge pass">\u2705 {passed} PASS</span>
    <span class="badge fail">\u274c {failed} FAIL</span>
    <span class="badge warn">\u26a0\ufe0f {warns} WARN</span>
</div>
<h2>4-Layer Defense Verification</h2>
<p>Layer 1: <code>threading.Lock</code> on NER adapters | Layer 2: Gunicorn multi-worker |
Layer 3: faulthandler | Layer 4: Docker restart</p>
<table>
<tr><th>Status</th><th>Test</th><th>Summary</th><th>Time</th></tr>
{rows}
</table>
<p style="color:#6b7280;margin-top:20px">Generated by NER Safety Test Agent</p>
</body></html>"""

        with open(path, "w") as f:
            f.write(html)

    # ------------------------------------------------------------------ #
    # Main
    # ------------------------------------------------------------------ #
    def run(self):
        """Execute the full NER safety test pipeline."""
        start = time.perf_counter()

        self.authenticate()
        self.test_health()
        self.test_single_upload_ner()
        self.test_concurrent_uploads()
        self.test_concurrent_rag_queries()
        self.test_backend_survived()
        self.test_chunk_metadata_entities()
        self.cleanup()

        elapsed = time.perf_counter() - start
        print(f"\n  Total runtime: {elapsed:.1f}s")
        self.print_summary()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leepi.ai — NER Safety Test Agent")
    parser.add_argument(
        "--env", default="local",
        choices=["local", "docker", "prod"],
        help="Target environment",
    )
    args = parser.parse_args()

    # Load env files
    load_env_file(".env")
    load_env_file(".env.production")

    # Map env -> base URL
    if args.env in ("local", "docker"):
        BASE_URL = "http://localhost:8001"
    else:
        BASE_URL = "https://api.example.com"

    agent = NERSafetyTestAgent(BASE_URL, args.env)
    agent.run()
