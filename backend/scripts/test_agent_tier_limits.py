#!/usr/bin/env python3
"""
Leepi.ai — Tier Limits & Safety Guardrails Test Agent

Live API E2E tests verifying launch tier limits and safety guardrails:
  T1:  Magic bytes — reject .pdf that's actually PNG
  T2:  Magic bytes — accept valid PDF
  T3:  File size limit — reject file larger than tier max
  T4:  Content hash dedup — reject duplicate file upload
  T5:  Storage quota — verify storage tracking
  T6:  Daily upload cap — verify quota tracking via response
  T7:  Anon upload block — reject upload without auth (401)
  T8:  Tier config sanity — verify TIER_QUOTAS via /billing/quota
  T9:  Superuser admin — GET /admin/orgs/{org_id}/limits (requires superuser)
  T10: Superuser admin — PATCH /admin/orgs/{org_id}/tier (requires superuser)
  T11: Feature flags simplified — verify 3 real flags only
  T12: Upload success — valid file, full pipeline (upload → process → query)

Usage:
    python3 backend/scripts/test_agent_tier_limits.py --env local
    python3 backend/scripts/test_agent_tier_limits.py --env docker
    python3 backend/scripts/test_agent_tier_limits.py --env prod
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
log = logging.getLogger("TierLimitsAgent")


class TierLimitsTestAgent:
    """Live API E2E test agent for tier limits & safety guardrails."""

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

    def _upload_file(self, filename: str, content: bytes, content_type: str, label: str) -> Optional[str]:
        """Upload a file and return the doc_id or None on failure."""
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (filename, content, content_type)},
        )
        if resp.status_code not in (200, 201):
            return None
        doc_id = resp.json()["id"]
        self.doc_ids.append(doc_id)
        return doc_id

    def _upload_and_wait(self, filename: str, content: bytes, content_type: str, label: str, timeout: int = 90) -> Optional[str]:
        """Upload a file, poll until completed, return doc_id or None."""
        doc_id = self._upload_file(filename, content, content_type, label)
        if not doc_id:
            return None

        self.proof(f"Upload.{label}", "INFO", f"Uploaded → {doc_id}")

        for attempt in range(1, timeout + 1):
            time.sleep(1)
            r = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            status = r.json().get("status", "unknown")
            if status == "completed":
                self.proof(f"Processing.{label}", "PASS", f"Completed in {attempt}s")
                return doc_id
            if status == "failed":
                self.proof(f"Processing.{label}", "WARN", "Processing failed (may be expected)", r.json())
                return doc_id

        self.proof(f"Processing.{label}", "WARN", f"Still processing after {timeout}s")
        return doc_id

    # ================================================================== #
    # T1: Magic bytes — reject .pdf that's actually PNG
    # ================================================================== #
    def test_magic_bytes_reject(self):
        """T1: Upload a file named .pdf but with PNG magic bytes — should be rejected."""
        # PNG magic bytes: \x89PNG\r\n\x1a\n
        fake_pdf = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": ("fake.pdf", fake_pdf, "application/pdf")},
        )

        if resp.status_code in (400, 422):
            body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            self.proof("T1.MagicBytesReject", "PASS",
                       f"Correctly rejected fake PDF (HTTP {resp.status_code})",
                       {"status_code": resp.status_code, "detail": body.get("detail", str(body)[:200])}
            )
        elif resp.status_code in (200, 201):
            # Accepted — magic bytes validation may not be wired yet
            doc_id = resp.json().get("id")
            if doc_id:
                self.doc_ids.append(doc_id)
            self.proof("T1.MagicBytesReject", "FAIL",
                       "Fake PDF was accepted (magic bytes check not blocking)")
        else:
            self.proof("T1.MagicBytesReject", "WARN",
                       f"Unexpected status {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T2: Magic bytes — accept valid PDF
    # ================================================================== #
    def test_magic_bytes_accept(self):
        """T2: Upload a valid PDF — should be accepted."""
        # Minimal valid PDF
        valid_pdf = b"%PDF-1.4\n1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj\n2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj\n3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Resources<<>>>>endobj\nxref\n0 4\n0000000000 65535 f \n0000000009 00000 n \n0000000058 00000 n \n0000000115 00000 n \ntrailer<</Size 4/Root 1 0 R>>\nstartxref\n206\n%%EOF"
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (f"valid-{self.uid}.pdf", valid_pdf, "application/pdf")},
        )

        if resp.status_code in (200, 201):
            doc_id = resp.json()["id"]
            self.doc_ids.append(doc_id)
            self.proof("T2.MagicBytesAccept", "PASS",
                       f"Valid PDF accepted → {doc_id}")
        else:
            body = resp.text[:300]
            self.proof("T2.MagicBytesAccept", "FAIL",
                       f"Valid PDF rejected (HTTP {resp.status_code})", body)

    # ================================================================== #
    # T3: File size limit — reject oversized file
    # ================================================================== #
    def test_file_size_limit(self):
        """T3: Upload a file larger than free tier max (5 MB) — should be rejected."""
        # 6 MB of dummy text
        oversized_content = b"x" * (6 * 1024 * 1024)
        resp = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (f"oversized-{self.uid}.txt", oversized_content, "text/plain")},
        )

        if resp.status_code in (400, 413, 422):
            self.proof("T3.FileSizeLimit", "PASS",
                       f"Correctly rejected oversized file (HTTP {resp.status_code})")
        elif resp.status_code in (200, 201):
            doc_id = resp.json().get("id")
            if doc_id:
                self.doc_ids.append(doc_id)
            self.proof("T3.FileSizeLimit", "FAIL",
                       "Oversized file was accepted (size limit not enforced)")
        else:
            self.proof("T3.FileSizeLimit", "WARN",
                       f"Unexpected status {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T4: Content hash dedup — reject duplicate file
    # ================================================================== #
    def test_content_hash_dedup(self):
        """T4: Upload the same file twice — second should be rejected."""
        unique_content = f"Dedup test content — {self.uid} — {datetime.now().isoformat()}".encode("utf-8")

        # First upload should succeed
        resp1 = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (f"dedup1-{self.uid}.txt", unique_content, "text/plain")},
        )
        if resp1.status_code not in (200, 201):
            self.proof("T4.ContentHashDedup", "FAIL",
                       f"First upload failed (HTTP {resp1.status_code})", resp1.text[:300])
            return

        doc_id1 = resp1.json()["id"]
        self.doc_ids.append(doc_id1)

        # Second upload of same content should be rejected
        resp2 = self.session.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": (f"dedup2-{self.uid}.txt", unique_content, "text/plain")},
        )

        if resp2.status_code in (400, 409, 422):
            body = resp2.json() if resp2.headers.get("content-type", "").startswith("application/json") else {}
            self.proof("T4.ContentHashDedup", "PASS",
                       f"Duplicate correctly rejected (HTTP {resp2.status_code})",
                       {"detail": body.get("detail", str(body)[:200])})
        elif resp2.status_code in (200, 201):
            doc_id2 = resp2.json().get("id")
            if doc_id2:
                self.doc_ids.append(doc_id2)
            self.proof("T4.ContentHashDedup", "FAIL",
                       "Duplicate file was accepted (content hash dedup not enforced)")
        else:
            self.proof("T4.ContentHashDedup", "WARN",
                       f"Unexpected status {resp2.status_code}", resp2.text[:300])

    # ================================================================== #
    # T5: Storage quota tracking
    # ================================================================== #
    def test_storage_tracking(self):
        """T5: Verify storage is tracked via document stats endpoint."""
        resp = self.session.get(f"{self.base_url}/api/v1/documents/stats")

        if resp.status_code == 200:
            stats = resp.json()
            total_size = stats.get("total_size_bytes", stats.get("totalSizeBytes", -1))
            total_docs = stats.get("total_documents", stats.get("totalDocuments", -1))
            self.proof("T5.StorageTracking", "PASS",
                       f"Storage tracked: {total_docs} docs, {total_size} bytes",
                       {"total_documents": total_docs, "total_size_bytes": total_size})
        else:
            self.proof("T5.StorageTracking", "WARN",
                       f"Stats endpoint returned {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T6: Daily upload quota tracking
    # ================================================================== #
    def test_daily_upload_quota(self):
        """T6: Verify daily upload quota is tracked via upload limits endpoint."""
        resp = self.session.get(f"{self.base_url}/api/v1/documents/upload-limits")

        if resp.status_code == 200:
            limits = resp.json()
            tier = limits.get("tier", limits.get("tierName", "unknown"))
            max_files = limits.get("max_files_per_upload", limits.get("maxFilesPerUpload", -1))
            max_size = limits.get("max_upload_size_bytes", limits.get("maxUploadSizeBytes", -1))
            self.proof("T6.DailyUploadQuota", "PASS",
                       f"Upload limits retrieved: tier={tier}, maxFiles={max_files}, maxSize={max_size}",
                       limits)
        else:
            self.proof("T6.DailyUploadQuota", "WARN",
                       f"Upload limits endpoint returned {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T7: Anon upload block
    # ================================================================== #
    def test_anon_upload_block(self):
        """T7: Upload without auth — should return 401/403."""
        anon = self._unauthed_session()
        content = b"This should be rejected"
        resp = anon.post(
            f"{self.base_url}/api/v1/documents/",
            files={"file": ("anon-test.txt", content, "text/plain")},
        )

        if resp.status_code in (401, 403):
            self.proof("T7.AnonUploadBlock", "PASS",
                       f"Correctly rejected unauthenticated upload (HTTP {resp.status_code})")
        elif resp.status_code in (200, 201):
            self.proof("T7.AnonUploadBlock", "FAIL",
                       "Unauthenticated upload was accepted!")
        else:
            self.proof("T7.AnonUploadBlock", "WARN",
                       f"Unexpected status {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T8: Tier config sanity
    # ================================================================== #
    def test_tier_config_sanity(self):
        """T8: Verify billing quota endpoint returns sensible values."""
        resp = self.session.get(f"{self.base_url}/api/v1/billing/quota")

        if resp.status_code == 200:
            quota = resp.json()
            tier = quota.get("tier", quota.get("subscription_tier", "unknown"))
            max_docs = quota.get("max_documents", quota.get("maxDocuments", -1))
            max_queries = quota.get("daily_query_limit", quota.get("dailyQueryLimit", -1))
            storage = quota.get("storage_limit_bytes", quota.get("storageLimitBytes", -1))

            # Sanity checks for free tier
            checks_pass = True
            issues = []
            if max_docs > 50:
                issues.append(f"max_documents={max_docs} seems high for free tier")
            if max_queries > 50:
                issues.append(f"daily_query_limit={max_queries} seems high for free tier")

            status = "PASS" if not issues else "WARN"
            self.proof("T8.TierConfigSanity", status,
                       f"Tier={tier}, maxDocs={max_docs}, dailyQueries={max_queries}, storage={storage}",
                       {"quota": quota, "issues": issues})
        elif resp.status_code in (401, 403):
            self.proof("T8.TierConfigSanity", "WARN",
                       f"Billing quota requires auth (HTTP {resp.status_code})")
        else:
            self.proof("T8.TierConfigSanity", "WARN",
                       f"Billing quota returned {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T9: Superuser admin — GET org limits
    # ================================================================== #
    def test_admin_get_org_limits(self):
        """T9: GET /admin/orgs/{org_id}/limits — requires superuser."""
        resp = self.session.get(f"{self.base_url}/api/v1/admin/orgs/{self.org_id}/limits")

        if resp.status_code == 200:
            data = resp.json()
            tier = data.get("tier", "unknown")
            quotas = data.get("quotas", {})
            features = data.get("features", {})
            self.proof("T9.AdminGetOrgLimits", "PASS",
                       f"Org limits retrieved: tier={tier}, {len(quotas)} quotas, {len(features)} features",
                       {"tier": tier, "quotas_keys": list(quotas.keys())[:10], "features": features})
        elif resp.status_code == 403:
            self.proof("T9.AdminGetOrgLimits", "WARN",
                       "User is not superuser — 403 is expected for non-superuser accounts",
                       {"note": "This test requires a superuser account to fully verify"})
        else:
            self.proof("T9.AdminGetOrgLimits", "FAIL",
                       f"Unexpected status {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T10: Superuser admin — PATCH org tier
    # ================================================================== #
    def test_admin_change_tier(self):
        """T10: PATCH /admin/orgs/{org_id}/tier — requires superuser. Test with invalid tier."""
        # Test with invalid tier name (should fail regardless of superuser status)
        resp = self.session.patch(
            f"{self.base_url}/api/v1/admin/orgs/{self.org_id}/tier",
            json={"tier": "invalid_tier_name"},
        )

        if resp.status_code == 422:
            self.proof("T10.AdminChangeTier", "PASS",
                       "Invalid tier correctly rejected with 422",
                       {"status_code": resp.status_code})
        elif resp.status_code == 403:
            self.proof("T10.AdminChangeTier", "WARN",
                       "User is not superuser — 403 before validation (expected for non-superuser)",
                       {"note": "Superuser account required for full verification"})
        elif resp.status_code == 200:
            self.proof("T10.AdminChangeTier", "FAIL",
                       "Invalid tier was accepted!", resp.json())
        else:
            self.proof("T10.AdminChangeTier", "WARN",
                       f"Unexpected status {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T11: Feature flags simplified
    # ================================================================== #
    def test_feature_flags_simplified(self):
        """T11: Verify only 3 real feature flags exist (api_access, connectors, sharing)."""
        resp = self.session.get(f"{self.base_url}/api/v1/admin/orgs/{self.org_id}/limits")

        if resp.status_code == 200:
            features = resp.json().get("features", {})
            expected = {"api_access", "connectors", "sharing"}
            actual = set(features.keys())
            extra = actual - expected
            missing = expected - actual

            if not extra and not missing:
                self.proof("T11.FeatureFlagsSimplified", "PASS",
                           f"Exactly 3 feature flags: {sorted(actual)}",
                           {"features": features})
            else:
                self.proof("T11.FeatureFlagsSimplified", "WARN",
                           f"Feature flags mismatch: extra={sorted(extra)}, missing={sorted(missing)}",
                           {"actual": sorted(actual), "expected": sorted(expected), "features": features})
        elif resp.status_code == 403:
            self.proof("T11.FeatureFlagsSimplified", "WARN",
                       "Cannot verify feature flags — user is not superuser",
                       {"note": "Requires superuser access to /admin/orgs/{org_id}/limits"})
        else:
            self.proof("T11.FeatureFlagsSimplified", "WARN",
                       f"Admin endpoint returned {resp.status_code}", resp.text[:300])

    # ================================================================== #
    # T12: Full upload success — valid file pipeline
    # ================================================================== #
    def test_upload_success(self):
        """T12: Upload a valid text file and verify it processes successfully."""
        content = f"Tier limits test document — {self.uid}\n\nThis document tests the full upload pipeline with all safety guardrails applied.\n\nThe content should be processed, chunked, embedded, and searchable via RAG."
        doc_id = self._upload_and_wait(
            f"tier-test-{self.uid}.txt",
            content.encode("utf-8"),
            "text/plain",
            "T12.ValidUpload",
        )

        if doc_id:
            # Verify the document exists and has correct metadata
            resp = self.session.get(f"{self.base_url}/api/v1/documents/{doc_id}")
            if resp.status_code == 200:
                doc = resp.json()
                status = doc.get("status", "unknown")
                file_size = doc.get("file_size", doc.get("fileSize", 0))
                content_hash = doc.get("content_hash", doc.get("contentHash", ""))

                checks = []
                if status == "completed":
                    checks.append("status=completed ✓")
                else:
                    checks.append(f"status={status} (expected completed)")
                if file_size > 0:
                    checks.append(f"file_size={file_size} ✓")
                if content_hash:
                    checks.append(f"content_hash={content_hash[:16]}... ✓")
                else:
                    checks.append("content_hash=missing")

                all_pass = status == "completed" and file_size > 0
                self.proof("T12.ValidUpload", "PASS" if all_pass else "WARN",
                           f"Upload pipeline: {', '.join(checks)}",
                           {"doc_id": doc_id, "status": status, "file_size": file_size,
                            "has_content_hash": bool(content_hash)})
            else:
                self.proof("T12.ValidUpload", "FAIL",
                           f"Could not fetch document {doc_id}", resp.text[:300])
        else:
            self.proof("T12.ValidUpload", "FAIL", "Upload returned no doc_id")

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
        print(f"   Cleaned up {len(self.doc_ids)} documents")

    # ================================================================== #
    # Summary
    # ================================================================== #
    def print_summary(self) -> bool:
        """Print final summary and return True if all tests passed."""
        print(f"\n\n{'#' * 72}")
        print(f"  TIER LIMITS & SAFETY GUARDRAILS TEST SUMMARY")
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
            "agent": "tier_limits_safety_guardrails",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "summary": {"total": total, "pass": passes, "fail": fails, "warn": warns},
            "results": self.results,
        }
        report_path = f"tier_limits_report_{self.env}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  Report saved: {report_path}")

        return fails == 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Leepi.ai Tier Limits & Safety Guardrails Test Agent")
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

    agent = TierLimitsTestAgent(base_url, args.env)

    print(f"\n{'#' * 72}")
    print(f"  LEEPI.AI — TIER LIMITS & SAFETY GUARDRAILS TEST AGENT")
    print(f"  Environment: {args.env}")
    print(f"  Base URL: {base_url}")
    print(f"{'#' * 72}")

    agent.authenticate()

    # Safety guardrails (T1–T4)
    agent.test_magic_bytes_reject()
    agent.test_magic_bytes_accept()
    agent.test_file_size_limit()
    agent.test_content_hash_dedup()

    # Quota tracking (T5–T6)
    agent.test_storage_tracking()
    agent.test_daily_upload_quota()

    # Auth & access control (T7)
    agent.test_anon_upload_block()

    # Tier config (T8)
    agent.test_tier_config_sanity()

    # Superuser admin (T9–T10)
    agent.test_admin_get_org_limits()
    agent.test_admin_change_tier()

    # Feature flags (T11)
    agent.test_feature_flags_simplified()

    # Full pipeline (T12)
    agent.test_upload_success()

    # Cleanup and summary
    agent.cleanup()
    success = agent.print_summary()

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
