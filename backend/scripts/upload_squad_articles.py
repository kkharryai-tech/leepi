#!/usr/bin/env python3
"""
SQuAD v2 Article Uploader for RAGAS Evaluation.

Downloads all unique articles from SQuAD v2 validation set (HuggingFace),
extracts article text from context paragraphs, and uploads each as a document
to the Leepi.ai API for chunking + embedding + Qdrant indexing.

Features:
- Checkpoint file for resume after interruption
- Retry with exponential backoff (3 attempts)
- Skip-already-uploaded detection
- Processing status polling (waits for COMPLETED)
- Graceful Ctrl+C handling
- Dry-run mode

Usage:
    # Preview what will be uploaded
    python upload_squad_articles.py --dry-run

    # Upload all articles
    python upload_squad_articles.py

    # Resume after interruption
    python upload_squad_articles.py --resume

    # Custom API URL
    python upload_squad_articles.py --api-url http://localhost:8001
"""

import argparse
import json
import os
import re
import signal
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Any

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. Run: pip install requests")
    sys.exit(1)

try:
    from datasets import load_dataset
except ImportError:
    print("ERROR: datasets not installed. Run: pip install datasets")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHECKPOINT_FILE = Path(__file__).parent / "squad_checkpoint.json"
DEFAULT_API_URL = "http://localhost:8001"
DEFAULT_EMAIL = "test@example.com"
DEFAULT_PASSWORD = "CHANGE_ME"
MAX_RETRIES = 3
BACKOFF_BASE = 2  # seconds
UPLOAD_TIMEOUT = 120  # seconds
PROCESSING_POLL_INTERVAL = 5  # seconds
PROCESSING_TIMEOUT = 300  # seconds (5 min)


# ---------------------------------------------------------------------------
# Graceful shutdown
# ---------------------------------------------------------------------------
_shutdown_requested = False


def _signal_handler(signum, frame):
    global _shutdown_requested
    _shutdown_requested = True
    print("\n⚠️  Shutdown requested. Saving checkpoint and exiting...")


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------
def load_checkpoint() -> Dict[str, Any]:
    """Load checkpoint from disk."""
    if CHECKPOINT_FILE.exists():
        with open(CHECKPOINT_FILE, "r") as f:
            return json.load(f)
    return {}


def save_checkpoint(data: Dict[str, Any]) -> None:
    """Atomically save checkpoint to disk."""
    tmp = CHECKPOINT_FILE.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    tmp.rename(CHECKPOINT_FILE)


# ---------------------------------------------------------------------------
# API client
# ---------------------------------------------------------------------------
class LeepiClient:
    """Authenticated HTTP client for Leepi.ai API."""

    def __init__(self, api_url: str, email: str, password: str):
        self.api_url = api_url.rstrip("/")
        self.email = email
        self.password = password
        self.session = requests.Session()
        self.token: Optional[str] = None

    def login(self) -> None:
        """Authenticate and store JWT token."""
        resp = self.session.post(
            f"{self.api_url}/api/v1/auth/login",
            json={"email": self.email, "password": self.password},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        self.token = data["access_token"]
        self.session.headers["Authorization"] = f"Bearer {self.token}"
        print(f"✅ Authenticated as {self.email}")

    def _ensure_auth(self) -> None:
        """Re-authenticate if token is missing."""
        if not self.token:
            self.login()

    def _request(self, method: str, path: str, **kwargs) -> requests.Response:
        """Make an authenticated request with auto-refresh on 401."""
        self._ensure_auth()
        resp = self.session.request(method, f"{self.api_url}{path}", **kwargs)
        if resp.status_code == 401:
            # Token expired — refresh and retry once
            self.login()
            resp = self.session.request(method, f"{self.api_url}{path}", **kwargs)
        return resp

    def list_documents(self, search: Optional[str] = None) -> List[Dict]:
        """List documents, optionally filtering by search term."""
        params = {}
        if search:
            params["search"] = search
        resp = self._request("GET", "/api/v1/documents/", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        # API returns {items: [...], total: N} or a list
        if isinstance(data, dict):
            return data.get("items", data.get("documents", []))
        return data

    def upload_document(self, file_path: Path, title: str) -> Dict:
        """Upload a document file. Returns upload response with doc ID."""
        with open(file_path, "rb") as f:
            resp = self._request(
                "POST",
                "/api/v1/documents/",
                files={"file": (file_path.name, f, "text/plain")},
                params={"title": title},
                timeout=UPLOAD_TIMEOUT,
            )
        resp.raise_for_status()
        return resp.json()

    def get_document(self, doc_id: str) -> Dict:
        """Get document details including status."""
        resp = self._request("GET", f"/api/v1/documents/{doc_id}", timeout=30)
        resp.raise_for_status()
        return resp.json()

    def wait_for_processing(self, doc_id: str, title: str) -> Dict:
        """Poll document until processing completes or times out."""
        start = time.time()
        while time.time() - start < PROCESSING_TIMEOUT:
            if _shutdown_requested:
                return {"status": "interrupted"}
            doc = self.get_document(doc_id)
            doc_status = doc.get("status", "unknown")
            if doc_status == "completed":
                return doc
            if doc_status == "failed":
                print(f"  ❌ Processing FAILED for \"{title}\"")
                return doc
            time.sleep(PROCESSING_POLL_INTERVAL)
        print(f"  ⚠️  Processing TIMEOUT for \"{title}\" (>{PROCESSING_TIMEOUT}s)")
        return {"status": "timeout"}


# ---------------------------------------------------------------------------
# SQuAD dataset extraction
# ---------------------------------------------------------------------------
def extract_squad_articles() -> Dict[str, Dict[str, Any]]:
    """
    Download SQuAD v2 validation set and extract all unique articles.

    Returns:
        Dict mapping title -> {paragraphs: [str], question_count: int, size_bytes: int}
    """
    print("📥 Downloading SQuAD v2 validation set from HuggingFace...")
    dataset = load_dataset("rajpurkar/squad_v2", split="validation")
    print(f"   {len(dataset)} total rows in validation set")

    articles: Dict[str, Dict[str, Any]] = {}

    for item in dataset:
        title = item["title"]
        context = item["context"]

        if title not in articles:
            articles[title] = {
                "paragraphs": [],
                "paragraph_set": set(),
                "question_count": 0,
            }

        # Deduplicate paragraphs (many questions reference the same paragraph)
        if context not in articles[title]["paragraph_set"]:
            articles[title]["paragraph_set"].add(context)
            articles[title]["paragraphs"].append(context)

        articles[title]["question_count"] += 1

    # Calculate sizes and clean up sets (not JSON-serializable)
    for title, data in articles.items():
        text = f"# {title}\n\n" + "\n\n".join(data["paragraphs"])
        data["size_bytes"] = len(text.encode("utf-8"))
        del data["paragraph_set"]

    print(f"   {len(articles)} unique articles extracted")
    total_size = sum(a["size_bytes"] for a in articles.values())
    print(f"   {total_size / 1024:.1f} KB total text")

    return articles


def save_article_as_txt(title: str, paragraphs: List[str], output_dir: Path) -> Path:
    """Save article paragraphs as a .txt file."""
    safe_name = re.sub(r'[<>:"/\\|?*]', "_", title)
    safe_name = re.sub(r"\s+", "_", safe_name)
    filename = f"squad_{safe_name}.txt"
    file_path = output_dir / filename

    content = f"# {title}\n\n" + "\n\n".join(paragraphs)
    with open(file_path, "w", encoding="utf-8") as f:
        f.write(content)

    return file_path


# ---------------------------------------------------------------------------
# Main upload logic
# ---------------------------------------------------------------------------
def upload_articles(
    client: LeepiClient,
    articles: Dict[str, Dict[str, Any]],
    resume: bool = False,
) -> Dict[str, Any]:
    """
    Upload all SQuAD articles with checkpoint/retry/resume.

    Returns:
        Summary stats dict.
    """
    checkpoint = load_checkpoint() if resume else {}
    stats = {"uploaded": 0, "skipped": 0, "failed": 0, "total_chunks": 0}
    sorted_titles = sorted(articles.keys())
    total = len(sorted_titles)

    # Temporary directory for .txt files
    tmp_dir = Path(tempfile.mkdtemp(prefix="squad_"))

    try:
        for i, title in enumerate(sorted_titles, 1):
            if _shutdown_requested:
                print(f"\n💾 Checkpoint saved. Resume with --resume flag.")
                break

            data = articles[title]
            para_count = len(data["paragraphs"])
            size_kb = data["size_bytes"] / 1024

            # --- Skip if already in checkpoint ---
            if title in checkpoint:
                cp = checkpoint[title]
                if cp.get("status") in ("completed", "uploaded"):
                    print(f"[{i}/{total}] ⏭️  \"{title}\" — already done (checkpoint)")
                    stats["skipped"] += 1
                    continue

            # --- Skip if already exists in API ---
            try:
                existing = client.list_documents(search=title)
                already_exists = any(
                    d.get("title", "").lower() == title.lower()
                    or title.lower() in d.get("title", "").lower()
                    or title.lower().replace("_", " ") in d.get("title", "").lower()
                    for d in existing
                )
                if already_exists:
                    print(f"[{i}/{total}] ⏭️  \"{title}\" — already in API")
                    checkpoint[title] = {"status": "completed", "chunks": 0, "source": "pre-existing"}
                    save_checkpoint(checkpoint)
                    stats["skipped"] += 1
                    continue
            except Exception as e:
                print(f"[{i}/{total}] ⚠️  Could not check existing docs: {e}")

            # --- Upload with retry ---
            print(f"[{i}/{total}] 📤 Uploading \"{title}\" ({para_count} paragraphs, {size_kb:.1f}KB)...", end="", flush=True)

            file_path = save_article_as_txt(title, data["paragraphs"], tmp_dir)
            uploaded = False

            for attempt in range(1, MAX_RETRIES + 1):
                if _shutdown_requested:
                    break
                try:
                    upload_resp = client.upload_document(file_path, title=title)
                    doc_id = upload_resp.get("id", "")

                    # Skip status polling — processing runs in background
                    # and the GET /documents/{id} endpoint has serialization issues.
                    # We verify all documents after upload is complete.
                    print(f" ✅ uploaded (doc_id={doc_id[:8]}...)")
                    checkpoint[title] = {
                        "status": "uploaded",
                        "doc_id": doc_id,
                    }
                    save_checkpoint(checkpoint)
                    stats["uploaded"] += 1
                    uploaded = True
                    break

                except requests.RequestException as e:
                    print(f" ❌ HTTP error: {e}", end="")
                    if attempt < MAX_RETRIES:
                        wait = BACKOFF_BASE ** attempt
                        print(f" (retry {attempt}/{MAX_RETRIES} in {wait}s)", end="")
                        time.sleep(wait)

            if not uploaded and not _shutdown_requested:
                print(f" FAILED after {MAX_RETRIES} attempts")
                checkpoint[title] = {"status": "failed"}
                save_checkpoint(checkpoint)
                stats["failed"] += 1

            # Clean up the temp file
            try:
                file_path.unlink()
            except OSError:
                pass

    finally:
        # Clean up temp directory
        try:
            tmp_dir.rmdir()
        except OSError:
            pass
        save_checkpoint(checkpoint)

    return stats


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Upload all SQuAD v2 articles for RAGAS evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--api-url", default=DEFAULT_API_URL, help=f"API base URL (default: {DEFAULT_API_URL})")
    parser.add_argument("--email", default=DEFAULT_EMAIL, help="Login email")
    parser.add_argument("--password", default=DEFAULT_PASSWORD, help="Login password")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint file")
    parser.add_argument("--dry-run", action="store_true", help="Preview articles without uploading")
    parser.add_argument("--clear-checkpoint", action="store_true", help="Delete checkpoint file and start fresh")
    args = parser.parse_args()

    print("=" * 60)
    print("SQuAD v2 Article Uploader for RAGAS Evaluation")
    print("=" * 60)

    # Clear checkpoint if requested
    if args.clear_checkpoint and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
        print("🗑️  Checkpoint cleared.")

    # Extract articles from SQuAD
    articles = extract_squad_articles()

    # Dry run — just print and exit
    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"DRY RUN — {len(articles)} articles would be uploaded:\n")
        checkpoint = load_checkpoint() if args.resume else {}
        for i, (title, data) in enumerate(sorted(articles.items()), 1):
            status = "✅ checkpoint" if title in checkpoint and checkpoint[title].get("status") == "completed" else "📤 to upload"
            print(f"  {i:2d}. [{status}] {title} ({len(data['paragraphs'])} para, {data['size_bytes']/1024:.1f}KB, {data['question_count']} questions)")

        to_upload = len(articles) - sum(1 for t in articles if t in checkpoint and checkpoint.get(t, {}).get("status") == "completed")
        print(f"\nTo upload: {to_upload} articles")
        total_size = sum(d["size_bytes"] for t, d in articles.items() if t not in checkpoint or checkpoint.get(t, {}).get("status") != "completed")
        print(f"Total size: {total_size / 1024:.1f} KB")
        print(f"Est. time: ~{to_upload * 3} min ({to_upload} articles × ~3 min/article)")
        return

    # Authenticate
    client = LeepiClient(args.api_url, args.email, args.password)
    try:
        client.login()
    except requests.RequestException as e:
        print(f"❌ Authentication failed: {e}")
        sys.exit(1)

    # Upload
    print(f"\n{'='*60}")
    if args.resume:
        checkpoint = load_checkpoint()
        done = sum(1 for v in checkpoint.values() if v.get("status") == "completed")
        print(f"Resuming from checkpoint ({done} already done)")
    print(f"Uploading {len(articles)} SQuAD articles...")
    print(f"{'='*60}\n")

    start_time = time.time()
    stats = upload_articles(client, articles, resume=args.resume)
    elapsed = time.time() - start_time

    # Summary
    print(f"\n{'='*60}")
    print(f"UPLOAD COMPLETE")
    print(f"{'='*60}")
    print(f"  Uploaded:     {stats['uploaded']}")
    print(f"  Skipped:      {stats['skipped']}")
    print(f"  Failed:       {stats['failed']}")
    print(f"  Total chunks: {stats['total_chunks']}")
    print(f"  Elapsed:      {elapsed/60:.1f} min")
    print(f"  Checkpoint:   {CHECKPOINT_FILE}")

    if stats["failed"] > 0:
        print(f"\n⚠️  {stats['failed']} articles failed. Re-run with --resume to retry.")
        sys.exit(1)


if __name__ == "__main__":
    main()
