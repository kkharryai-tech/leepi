#!/usr/bin/env python3
"""
Project Gutenberg Bulk Ingester

Downloads the full Project Gutenberg collection and uploads to the RAG chatbot.

Usage:
    # Full download via rsync (recommended)
    python ingest_gutenberg_bulk.py --method rsync

    # Download via wget (slower but more control)
    python ingest_gutenberg_bulk.py --method wget --language en

    # Resume interrupted download/upload
    python ingest_gutenberg_bulk.py --resume

    # Download only (no upload)
    python ingest_gutenberg_bulk.py --download-only
"""

import argparse
import csv
import os
import re
import subprocess
import json
from pathlib import Path
from typing import List, Optional, Dict, Set
from datetime import datetime
from base_ingester import BaseIngester, add_common_args

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    exit(1)


class GutenbergBulkIngester(BaseIngester):
    """Bulk ingester for the full Project Gutenberg collection."""

    CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
    BOOK_URL_TEMPLATE = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    RSYNC_MIRROR = "aleph.gutenberg.org::gutenberg"

    # Gutenberg header/footer patterns to remove
    HEADER_PATTERNS = [
        r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK .+? \*\*\*",
        r"\*\*\* START OF THIS PROJECT GUTENBERG EBOOK .+? \*\*\*",
        r"The Project Gutenberg eBook of .+?\n",
    ]
    FOOTER_PATTERNS = [
        r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK .+? \*\*\*",
        r"\*\*\* END OF THIS PROJECT GUTENBERG EBOOK .+? \*\*\*",
        r"End of the Project Gutenberg EBook.+",
        r"End of Project Gutenberg's .+",
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._catalog = None
        self.progress_file = self.download_dir / "gutenberg_progress.json"
        self.processed_ids: Set[int] = set()
        self._load_progress()

    def _load_progress(self):
        """Load progress from previous run."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r") as f:
                    data = json.load(f)
                    self.processed_ids = set(data.get("processed_ids", []))
                    self.log(f"Loaded progress: {len(self.processed_ids)} books already processed")
            except Exception as e:
                self.log(f"Error loading progress: {e}")

    def _save_progress(self):
        """Save progress for resume capability."""
        try:
            with open(self.progress_file, "w") as f:
                json.dump({
                    "processed_ids": list(self.processed_ids),
                    "last_updated": datetime.now().isoformat(),
                }, f)
        except Exception as e:
            self.log(f"Error saving progress: {e}")

    def get_catalog(self) -> List[Dict[str, str]]:
        """Fetch and parse the Gutenberg catalog CSV."""
        if self._catalog is not None:
            return self._catalog

        catalog_file = self.download_dir / "pg_catalog.csv"

        # Download catalog if not exists
        if not catalog_file.exists():
            self.log("Downloading Gutenberg catalog...", force=True)
            response = requests.get(self.CATALOG_URL, timeout=120)
            response.raise_for_status()
            with open(catalog_file, "w", encoding="utf-8") as f:
                f.write(response.text)

        # Parse catalog
        self._catalog = []
        with open(catalog_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self._catalog.append(row)

        self.log(f"Loaded {len(self._catalog)} books from catalog", force=True)
        return self._catalog

    def filter_catalog(
        self,
        language: str = "en",
        min_downloads: int = 0,
    ) -> List[Dict[str, str]]:
        """Filter catalog by language and other criteria."""
        catalog = self.get_catalog()
        filtered = []

        for book in catalog:
            # Filter by language
            if language and book.get("Language", "").lower() != language.lower():
                continue

            # Skip already processed
            try:
                book_id = int(book.get("Text#", 0))
                if book_id in self.processed_ids:
                    continue
            except ValueError:
                continue

            filtered.append(book)

        self.log(f"Filtered to {len(filtered)} books (language={language})", force=True)
        return filtered

    def download_via_rsync(self, output_dir: Path) -> bool:
        """Download collection using rsync."""
        self.log("Starting rsync download (this may take 1-2 hours)...", force=True)

        cmd = [
            "rsync",
            "-av",
            "--include=*/",
            "--include=*.txt",
            "--exclude=*",
            self.RSYNC_MIRROR,
            str(output_dir),
        ]

        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                self.log("rsync completed successfully", force=True)
                return True
            else:
                self.log(f"rsync failed: {result.stderr}", force=True)
                return False
        except FileNotFoundError:
            self.log("rsync not found. Install it or use --method wget", force=True)
            return False

    def download_book(self, book_id: int) -> Optional[Path]:
        """Download a single book by ID."""
        url = self.BOOK_URL_TEMPLATE.format(book_id=book_id)
        filename = f"gutenberg_{book_id}.txt"

        try:
            response = requests.get(url, timeout=60)
            if response.status_code == 404:
                # Try alternate URL format
                alt_url = f"https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"
                response = requests.get(alt_url, timeout=60)

            if response.status_code != 200:
                return None

            # Clean content
            content = self.clean_gutenberg_text(response.text)
            if not content or len(content) < 1000:  # Skip very short texts
                return None

            file_path = self.download_dir / filename
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(content)

            self.downloaded_files.append(file_path)
            return file_path

        except Exception as e:
            self.log(f"Error downloading book {book_id}: {e}")
            return None

    def clean_gutenberg_text(self, text: str) -> str:
        """Remove Gutenberg headers, footers, and license text."""
        # Find start marker
        start_match = None
        for pattern in self.HEADER_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                start_match = match
                break

        # Find end marker
        end_match = None
        for pattern in self.FOOTER_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
            if match:
                end_match = match
                break

        # Extract content between markers
        if start_match:
            text = text[start_match.end():]
        if end_match:
            text = text[:end_match.start()]

        # Clean up extra whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    def check_disk_space(self, required_gb: float = 20) -> bool:
        """Check if there's enough disk space."""
        import shutil
        total, used, free = shutil.disk_usage(self.download_dir)
        free_gb = free / (1024 ** 3)
        self.log(f"Available disk space: {free_gb:.1f} GB", force=True)
        return free_gb >= required_gb

    def download(
        self,
        method: str = "wget",
        language: str = "en",
        limit: Optional[int] = None,
        resume: bool = False,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download books from Project Gutenberg.

        Args:
            method: Download method ('rsync' or 'wget')
            language: Language filter (default: 'en' for English)
            limit: Maximum number of books to download
            resume: Resume from previous progress
            dry_run: Show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        if not self.check_disk_space(20):
            self.log("Not enough disk space! Need at least 20 GB free.", force=True)
            return []

        downloaded = []

        if method == "rsync":
            # Use rsync for bulk download
            output_dir = self.download_dir / "gutenberg_rsync"
            output_dir.mkdir(exist_ok=True)

            if dry_run:
                print("\nDry run - would download entire Gutenberg collection via rsync")
                print(f"Output directory: {output_dir}")
                return []

            success = self.download_via_rsync(output_dir)
            if success:
                # Find all downloaded .txt files
                for txt_file in output_dir.rglob("*.txt"):
                    downloaded.append(txt_file)
                    self.downloaded_files.append(txt_file)
        else:
            # Use wget/requests for individual downloads
            catalog = self.filter_catalog(language=language)

            if limit:
                catalog = catalog[:limit]

            if dry_run:
                print(f"\nDry run - would download {len(catalog)} books:")
                for book in catalog[:10]:
                    print(f"  - [{book.get('Text#')}] {book.get('Title', 'Unknown')[:50]}")
                if len(catalog) > 10:
                    print(f"  ... and {len(catalog) - 10} more")
                return []

            total = len(catalog)
            batch_size = 10  # Upload in smaller batches to avoid timeout

            self.log(f"Downloading {total} books...", force=True)

            for i, book in enumerate(catalog, 1):
                try:
                    book_id = int(book.get("Text#", 0))
                except ValueError:
                    continue

                self.log_progress(i, total, f"Book {book_id}")

                path = self.download_book(book_id)
                if path:
                    downloaded.append(path)
                    self.processed_ids.add(book_id)

                # Rate limiting
                self.rate_limit(0.5)

                # Save progress periodically
                if i % 100 == 0:
                    self._save_progress()

                # Batch upload
                if len(downloaded) >= batch_size and self.auto_upload:
                    self.log(f"\nUploading batch of {len(downloaded)} files...", force=True)
                    self.upload_batch(downloaded)
                    if self.cleanup_after_upload:
                        self.cleanup()
                    downloaded = []
                    self.downloaded_files = []

            print()  # New line after progress

        self._save_progress()
        self.log(f"Downloaded {len(downloaded)} books", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download full Project Gutenberg collection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --method rsync              # Full collection via rsync
  %(prog)s --method wget --limit 1000  # First 1000 books
  %(prog)s --resume                    # Resume previous download
        """,
    )

    # Gutenberg-specific arguments
    parser.add_argument(
        "--method",
        choices=["rsync", "wget"],
        default="wget",
        help="Download method (default: wget)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="en",
        help="Language filter (default: en)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous progress",
    )

    # Add common arguments
    add_common_args(parser)

    args = parser.parse_args()

    # Create ingester
    ingester = GutenbergBulkIngester(
        api_url=args.api_url,
        download_dir=Path(args.output) if args.output else None,
        auto_upload=not args.no_upload,
        cleanup_after_upload=not args.no_cleanup,
        verbose=args.verbose,
    )

    # Check API health if uploading
    if not args.no_upload and not args.dry_run:
        if not ingester.check_api_health():
            print(f"Warning: Cannot connect to API at {args.api_url}")
            print("Files will be downloaded but not uploaded.")
            ingester.auto_upload = False

    # Run ingester
    result = ingester.run(
        method=args.method,
        language=args.language,
        limit=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
    )

    # Print summary
    if result.get("success"):
        print(f"\nSuccess! Downloaded {result.get('files_downloaded', 0)} books.")
        if "upload_result" in result:
            upload = result["upload_result"]
            print(f"Uploaded: {upload.get('files_processed', 0)} files, {upload.get('total_chunks', 0)} chunks")
    else:
        print(f"\nFailed: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
