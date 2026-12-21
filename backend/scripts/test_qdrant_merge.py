#!/usr/bin/env python3
"""
Prove/disprove: Is the Qdrant 404 caused by test script cleanup or real ID mismatch?

Uploads a small doc, waits for enrichment to fully complete (up to 10 min),
does NOT delete the doc, then checks Railway celery-worker logs for
qdrant_batch_merge_failed vs HTTP 200.

Usage:
    python3 backend/scripts/test_qdrant_merge.py --env prod
"""

import io
import os
import sys
import time
import logging
import argparse
import requests
import subprocess

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("QdrantMergeTest")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file, resolve_base_url

# Credentials
EMAIL = "test@example.com"
PASSWORD = "CHANGE_ME"


def login(base_url: str) -> dict:
    session = requests.Session()
    resp = session.post(
        f"{base_url}/api/v1/auth/login",
        json={"email": EMAIL, "password": PASSWORD},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    session.headers.update({"Authorization": f"Bearer {data['access_token']}"})
    me = session.get(f"{base_url}/api/v1/auth/me", timeout=30).json()
    return {
        "access_token": data["access_token"],
        "user_id": me["id"],
        "org_id": me.get("org_id") or me.get("current_org_id"),
    }


def upload_small_text(base_url: str, headers: dict) -> str:
    """Upload a tiny text file — should produce 1-3 chunks max."""
    content = """
    Albert Einstein (14 March 1879 – 18 April 1955) was a German-born theoretical physicist.
    He developed the theory of relativity, one of the two pillars of modern physics.
    His work is also known for its influence on the philosophy of science.
    He received the Nobel Prize in Physics in 1921 for his explanation of the photoelectric effect.
    Einstein published more than 300 scientific papers and more than 150 non-scientific works.
    He was born in Ulm, in the Kingdom of Württemberg in the German Empire.
    """

    # Create a small PDF-like text file
    resp = requests.post(
        f"{base_url}/api/v1/documents",
        headers=headers,
        files={"file": ("einstein_test.txt", io.BytesIO(content.encode()), "text/plain")},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    if isinstance(data, list):
        doc_id = data[0]["id"]
    else:
        doc_id = data["id"]
    return doc_id


def wait_for_indexing(base_url: str, headers: dict, doc_id: str, timeout: int = 60) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        resp = requests.get(
            f"{base_url}/api/v1/documents/{doc_id}",
            headers=headers,
            timeout=30,
        )
        if resp.status_code == 200:
            doc = resp.json()
            status = doc.get("status", "")
            if status in ("COMPLETED", "completed"):
                return True
        time.sleep(3)
    return False


def check_celery_logs(doc_id: str) -> dict:
    """Check Railway celery-worker logs for this doc's Qdrant merge result."""
    try:
        result = subprocess.run(
            ["railway", "logs", "--service", "celery-worker"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        lines = result.stdout.split("\n")

        doc_lines = [l for l in lines if doc_id in l]

        qdrant_404 = any("qdrant_batch_merge_failed" in l for l in doc_lines)
        qdrant_200 = any("200 OK" in l and "points/batch" in l for l in doc_lines)
        enrichment_done = any("deferred_enrichment_completed" in l for l in doc_lines)
        pipeline_done = any("enrichment_step_pipeline_completed" in l for l in doc_lines)
        pg_done = any("enrichment_step_pg_completed" in l for l in doc_lines)
        qdrant_step = any("enrichment_step_qdrant_completed" in l for l in doc_lines)

        # Extract entity count
        entity_count = 0
        for l in doc_lines:
            if "entity_count=" in l:
                try:
                    entity_count = int(l.split("entity_count=")[1].split()[0])
                except (ValueError, IndexError):
                    pass

        # Extract chunk count
        chunk_count = 0
        for l in doc_lines:
            if "chunk_count=" in l and "deferred_enrichment_completed" in l:
                try:
                    chunk_count = int(l.split("chunk_count=")[1].split()[0])
                except (ValueError, IndexError):
                    pass

        return {
            "doc_lines": len(doc_lines),
            "enrichment_done": enrichment_done,
            "pipeline_done": pipeline_done,
            "pg_done": pg_done,
            "qdrant_step": qdrant_step,
            "qdrant_404": qdrant_404,
            "qdrant_200": qdrant_200,
            "entity_count": entity_count,
            "chunk_count": chunk_count,
            "raw_lines": doc_lines,
        }
    except Exception as e:
        log.error(f"Failed to check logs: {e}")
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="prod", choices=["prod", "local"])
    args = parser.parse_args()

    load_env_file(args.env)
    base_url = resolve_base_url(args.env)

    log.info(f"=== Qdrant Merge Test ({args.env}) ===")
    log.info(f"Base URL: {base_url}")
    log.info(f"IMPORTANT: This test does NOT delete the doc")

    # 1. Login
    log.info("Step 1: Login")
    auth = login(base_url)
    token = auth.get("access_token")
    user_id = auth.get("user_id")
    org_id = auth.get("org_id")
    headers = {
        "Authorization": f"Bearer {token}",
        "X-User-Id": user_id,
        "X-Org-Id": org_id,
    }
    log.info(f"  Logged in as {EMAIL}")

    # 2. Upload small text file
    log.info("Step 2: Upload small text file (should be 1-3 chunks)")
    doc_id = upload_small_text(base_url, headers)
    log.info(f"  doc_id = {doc_id}")

    # 3. Wait for indexing
    log.info("Step 3: Wait for indexing (Phase 1)")
    indexed = wait_for_indexing(base_url, headers, doc_id, timeout=60)
    log.info(f"  Indexed: {indexed}")

    # 4. Wait for enrichment (up to 5 min — NO DELETION)
    log.info("Step 4: Wait for enrichment (up to 5 min) — NOT deleting doc")
    enrichment_timeout = 300
    start = time.time()
    result = {}

    while time.time() - start < enrichment_timeout:
        result = check_celery_logs(doc_id)
        if result.get("enrichment_done"):
            break
        elapsed = int(time.time() - start)
        log.info(f"  ... waiting for enrichment ({elapsed}s / {enrichment_timeout}s)")
        time.sleep(10)

    # 5. Report results
    log.info("")
    log.info("=" * 60)
    log.info("RESULTS")
    log.info("=" * 60)
    log.info(f"  doc_id:           {doc_id}")
    log.info(f"  enrichment_done:  {result.get('enrichment_done', False)}")
    log.info(f"  pipeline_done:    {result.get('pipeline_done', False)}")
    log.info(f"  pg_update_done:   {result.get('pg_done', False)}")
    log.info(f"  qdrant_step_done: {result.get('qdrant_step', False)}")
    log.info(f"  chunk_count:      {result.get('chunk_count', '?')}")
    log.info(f"  entity_count:     {result.get('entity_count', '?')}")
    log.info("")

    if result.get("qdrant_404"):
        log.error("  QDRANT MERGE: *** 404 FAILED ***")
        log.error("  BUG CONFIRMED: 404 happens even WITHOUT test script deleting the doc")
    elif result.get("qdrant_200"):
        log.info("  QDRANT MERGE: 200 OK (succeeded)")
        log.info("  The 404 was caused by test script cleanup — NOT a real bug")
    else:
        log.warning("  QDRANT MERGE: Unknown (no merge log found)")
        log.warning("  Enrichment may still be running or produced empty results")

    log.info("")
    log.info(f"  Doc NOT deleted — you can check it at:")
    log.info(f"  {base_url}/api/v1/documents/{doc_id}")

    # Print relevant log lines
    if result.get("raw_lines"):
        log.info("")
        log.info("Relevant Celery worker log lines:")
        for line in result["raw_lines"]:
            if any(k in line for k in ["qdrant", "merge", "404", "200 OK", "enrichment_step", "deferred_enrichment"]):
                log.info(f"  {line.strip()[:200]}")


if __name__ == "__main__":
    main()
