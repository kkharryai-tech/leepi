#!/usr/bin/env python3
"""
Delete all SQuAD v2 articles from the Leepi.ai API.

Finds SQuAD documents by title search (from checkpoint file),
collects their IDs, and bulk-deletes them.

Usage:
    # Preview what will be deleted
    python delete_squad_docs.py --dry-run

    # Delete from production
    python delete_squad_docs.py --api-url https://api.example.com

    # Delete from local
    python delete_squad_docs.py
"""

import argparse
import json
import sys
from pathlib import Path

try:
    import requests
except ImportError:
    print("ERROR: requests not installed. Run: pip install requests")
    sys.exit(1)

CHECKPOINT_FILE = Path(__file__).parent / "squad_checkpoint.json"
DEFAULT_API_URL = "http://localhost:8001"
DEFAULT_EMAIL = "test@example.com"
DEFAULT_PASSWORD = "CHANGE_ME"


def get_squad_titles() -> list[str]:
    """Load SQuAD article titles from checkpoint file."""
    if not CHECKPOINT_FILE.exists():
        print("No checkpoint file found. Using hardcoded titles.")
        return []
    with open(CHECKPOINT_FILE) as f:
        data = json.load(f)
    return list(data.keys())


def main():
    parser = argparse.ArgumentParser(description="Delete all SQuAD v2 articles from the API")
    parser.add_argument("--api-url", default=DEFAULT_API_URL)
    parser.add_argument("--email", default=DEFAULT_EMAIL)
    parser.add_argument("--password", default=DEFAULT_PASSWORD)
    parser.add_argument("--dry-run", action="store_true", help="Preview without deleting")
    args = parser.parse_args()

    base_url = args.api_url.rstrip("/")

    # Authenticate
    print(f"Authenticating to {base_url}...")
    session = requests.Session()
    resp = session.post(
        f"{base_url}/api/v1/auth/login",
        json={"email": args.email, "password": args.password},
        timeout=30,
    )
    resp.raise_for_status()
    token = resp.json()["access_token"]
    session.headers["Authorization"] = f"Bearer {token}"
    print(f"  Authenticated as {args.email}")

    # Get SQuAD titles
    titles = get_squad_titles()
    if not titles:
        print("No SQuAD titles found. Nothing to delete.")
        return

    print(f"\nSearching for {len(titles)} SQuAD articles...")

    # Find doc IDs by title search
    doc_ids = []
    found_titles = []
    for title in titles:
        try:
            resp = session.get(
                f"{base_url}/api/v1/documents/",
                params={"search": title, "limit": 10},
                timeout=30,
            )
            resp.raise_for_status()
            data = resp.json()
            items = data.get("items", data) if isinstance(data, dict) else data

            for doc in items:
                doc_title = doc.get("title", "")
                # Strict matching: title must be exact or underscore-to-space equivalent
                title_normalized = title.lower().replace("_", " ").replace(",", "").strip()
                doc_normalized = doc_title.lower().replace("_", " ").replace(",", "").strip()
                is_match = (
                    title_normalized == doc_normalized
                    or title.lower() == doc_title.lower()
                    # SQuAD upload script prefixes with "squad_"
                    or doc_title.lower() == f"squad_{title.lower()}"
                )
                if is_match:
                    doc_id = doc["id"]
                    if doc_id not in doc_ids:
                        doc_ids.append(doc_id)
                        found_titles.append(doc_title)
                        print(f"  Found: {doc_title} ({doc_id[:8]}...)")
        except Exception as e:
            print(f"  Warning: search for '{title}' failed: {e}")

    print(f"\nFound {len(doc_ids)} SQuAD documents to delete.")

    if not doc_ids:
        print("Nothing to delete.")
        return

    if args.dry_run:
        print("\n[DRY RUN] Would delete:")
        for i, (doc_id, title) in enumerate(zip(doc_ids, found_titles), 1):
            print(f"  {i}. {title} ({doc_id[:8]}...)")
        return

    # Delete one by one (bulk times out on prod with many chunks)
    total_deleted = 0
    for i, (doc_id, title) in enumerate(zip(doc_ids, found_titles), 1):
        print(f"  [{i}/{len(doc_ids)}] Deleting {title}...", end="", flush=True)
        try:
            resp = session.delete(
                f"{base_url}/api/v1/documents/{doc_id}",
                timeout=60,
            )
            if resp.status_code in (200, 204):
                total_deleted += 1
                print(" OK")
            else:
                print(f" HTTP {resp.status_code}")
        except Exception as e:
            print(f" FAILED: {e}")

    print(f"\n{'=' * 50}")
    print(f"DELETION COMPLETE: {total_deleted}/{len(doc_ids)} documents deleted")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    main()
