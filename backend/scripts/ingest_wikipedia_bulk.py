#!/usr/bin/env python3
"""
Wikipedia Bulk Ingester

Downloads the full Wikipedia dump and uploads to the RAG chatbot.
Uses WikiExtractor to parse the XML dump into plain text or HTML.
Docling handles both formats with structure-aware chunking.

Usage:
    # Full download and ingest
    python ingest_wikipedia_bulk.py --full

    # Resume from where you left off
    python ingest_wikipedia_bulk.py --resume

    # Download only (no processing)
    python ingest_wikipedia_bulk.py --download-only

    # Use HTML output (better for Docling structure parsing)
    python ingest_wikipedia_bulk.py --format html
"""

import argparse
import bz2
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Set, Generator
from base_ingester import BaseIngester, add_common_args

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    exit(1)


class WikipediaBulkIngester(BaseIngester):
    """Bulk ingester for the full Wikipedia dump."""

    DUMP_URL = "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2"
    DUMP_INDEX_URL = "https://dumps.wikimedia.org/enwiki/latest/"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.progress_file = self.download_dir / "wikipedia_progress.json"
        self.processed_articles: Set[str] = set()
        self.stats = {
            "downloaded": False,
            "extracted": False,
            "articles_processed": 0,
            "articles_uploaded": 0,
        }
        self._load_progress()

    def _load_progress(self):
        """Load progress from previous run."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r") as f:
                    data = json.load(f)
                    self.processed_articles = set(data.get("processed_articles", []))
                    self.stats = data.get("stats", self.stats)
                    self.log(f"Loaded progress: {len(self.processed_articles)} articles processed")
            except Exception as e:
                self.log(f"Error loading progress: {e}")

    def _save_progress(self):
        """Save progress for resume capability."""
        try:
            with open(self.progress_file, "w") as f:
                json.dump({
                    "processed_articles": list(self.processed_articles)[-10000:],  # Keep last 10k
                    "stats": self.stats,
                    "last_updated": datetime.now().isoformat(),
                }, f)
        except Exception as e:
            self.log(f"Error saving progress: {e}")

    def check_disk_space(self, required_gb: float = 120) -> bool:
        """Check if there's enough disk space."""
        import shutil
        total, used, free = shutil.disk_usage(self.download_dir)
        free_gb = free / (1024 ** 3)
        self.log(f"Available disk space: {free_gb:.1f} GB", force=True)
        return free_gb >= required_gb

    def check_wikiextractor(self) -> bool:
        """Check if WikiExtractor is installed."""
        try:
            # Try direct import since -m wikiextractor doesn't work in some versions
            from wikiextractor.WikiExtractor import main  # noqa: F401
            return True
        except Exception:
            return False

    def install_wikiextractor(self) -> bool:
        """Install WikiExtractor."""
        self.log("Installing WikiExtractor...", force=True)
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pip", "install", "wikiextractor"],
                capture_output=True,
                text=True,
            )
            return result.returncode == 0
        except Exception as e:
            self.log(f"Error installing WikiExtractor: {e}", force=True)
            return False

    def download_dump(self) -> Optional[Path]:
        """Download the Wikipedia dump file."""
        dump_file = self.download_dir / "enwiki-latest-pages-articles.xml.bz2"

        if dump_file.exists():
            size_gb = dump_file.stat().st_size / (1024 ** 3)
            if size_gb > 15:  # Valid dump should be > 15 GB
                self.log(f"Dump file already exists ({size_gb:.1f} GB)", force=True)
                return dump_file

        self.log("Downloading Wikipedia dump (~22 GB, this will take 2-4 hours)...", force=True)
        self.log(f"URL: {self.DUMP_URL}", force=True)

        try:
            # Use wget for better resume capability
            result = subprocess.run(
                ["wget", "-c", "-O", str(dump_file), self.DUMP_URL],
                capture_output=False,
            )

            if result.returncode == 0 and dump_file.exists():
                self.stats["downloaded"] = True
                self._save_progress()
                return dump_file

        except FileNotFoundError:
            self.log("wget not found, using requests (no resume capability)...", force=True)

            # Fallback to requests
            response = requests.get(self.DUMP_URL, stream=True, timeout=3600)
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0

            with open(dump_file, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_size:
                            pct = downloaded / total_size * 100
                            print(f"\rDownloading: {pct:.1f}% ({downloaded / (1024**3):.1f} GB)", end="")

            print()
            self.stats["downloaded"] = True
            self._save_progress()
            return dump_file

        return None

    def extract_articles(
        self,
        dump_file: Path,
        output_dir: Path,
        output_format: str = "txt",
    ) -> bool:
        """Extract articles from dump using WikiExtractor."""
        if not self.check_wikiextractor():
            if not self.install_wikiextractor():
                self.log("Failed to install WikiExtractor", force=True)
                return False

        output_dir.mkdir(parents=True, exist_ok=True)

        self.log(f"Extracting articles to {output_dir}...", force=True)
        self.log("This will take 3-4 hours...", force=True)

        # Use direct Python call since -m wikiextractor doesn't work in some versions
        extract_script = f'''
import sys
sys.argv = [
    "wikiextractor",
    "{dump_file}",
    "-o", "{output_dir}",
    "--processes", "4",
    "--json",
    {"'--html'," if output_format == "html" else ""}
]
from wikiextractor.WikiExtractor import main
main()
'''
        try:
            result = subprocess.run(
                [sys.executable, "-c", extract_script],
                capture_output=False,
            )
            if result.returncode == 0:
                self.stats["extracted"] = True
                self._save_progress()
                return True
        except Exception as e:
            self.log(f"Error extracting: {e}", force=True)

        return False

    def iter_articles(self, extracted_dir: Path) -> Generator[Dict[str, Any], None, None]:
        """Iterate over extracted articles."""
        # WikiExtractor creates subdirectories like AA, AB, etc.
        for subdir in sorted(extracted_dir.iterdir()):
            if not subdir.is_dir():
                continue

            for json_file in sorted(subdir.glob("wiki_*")):
                try:
                    with open(json_file, "r", encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                article = json.loads(line)
                                yield article
                except Exception as e:
                    self.log(f"Error reading {json_file}: {e}")

    def save_article(self, article: Dict[str, Any], output_format: str = "txt") -> Optional[Path]:
        """Save an article to a file."""
        title = article.get("title", "untitled")
        text = article.get("text", "")

        if not text or len(text) < 100:  # Skip very short articles
            return None

        # Create safe filename
        safe_title = re.sub(r'[<>:"/\\|?*]', "_", title)
        safe_title = re.sub(r"\s+", "_", safe_title)[:100]

        ext = ".html" if output_format == "html" else ".txt"
        filename = f"wikipedia_{safe_title}{ext}"

        file_path = self.download_dir / "articles" / filename
        file_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                if output_format == "html":
                    f.write(f"<html><head><title>{title}</title></head><body>")
                    f.write(f"<h1>{title}</h1>")
                    f.write(text)
                    f.write("</body></html>")
                else:
                    f.write(f"# {title}\n\n")
                    f.write(text)

            return file_path
        except Exception as e:
            self.log(f"Error saving article {title}: {e}")
            return None

    def download(
        self,
        full: bool = False,
        output_format: str = "txt",
        limit: Optional[int] = None,
        resume: bool = False,
        download_only: bool = False,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download and process Wikipedia dump.

        Args:
            full: Download and process full dump
            output_format: Output format ('txt' or 'html')
            limit: Maximum number of articles to process
            resume: Resume from previous progress
            download_only: Only download, don't extract/upload
            dry_run: Show what would be done

        Returns:
            List of processed file paths
        """
        if not self.check_disk_space(120):
            self.log("Not enough disk space! Need at least 120 GB free.", force=True)
            self.log("Wikipedia dump: 22 GB, extracted: 90 GB", force=True)
            return []

        if dry_run:
            print("\nDry run - would perform:")
            print("  1. Download Wikipedia dump (~22 GB)")
            print("  2. Extract articles with WikiExtractor (~90 GB)")
            print("  3. Upload articles to chatbot API")
            print(f"  Output format: {output_format}")
            if limit:
                print(f"  Limit: {limit} articles")
            return []

        downloaded = []

        # Step 1: Download dump
        dump_file = self.download_dir / "enwiki-latest-pages-articles.xml.bz2"
        if not dump_file.exists() or not self.stats.get("downloaded"):
            dump_file = self.download_dump()
            if not dump_file:
                self.log("Failed to download dump", force=True)
                return []

        if download_only:
            self.log("Download complete. Use --full to extract and upload.", force=True)
            return []

        # Step 2: Extract articles
        extracted_dir = self.download_dir / "extracted"
        if not self.stats.get("extracted"):
            success = self.extract_articles(dump_file, extracted_dir, output_format)
            if not success:
                self.log("Failed to extract articles", force=True)
                return []

        # Step 3: Process and upload articles
        self.log("Processing articles...", force=True)

        articles_dir = self.download_dir / "articles"
        articles_dir.mkdir(exist_ok=True)

        batch_size = 50
        batch = []
        total_processed = 0

        for article in self.iter_articles(extracted_dir):
            title = article.get("title", "")

            # Skip if already processed
            if title in self.processed_articles:
                continue

            # Save article
            file_path = self.save_article(article, output_format)
            if file_path:
                batch.append(file_path)
                self.downloaded_files.append(file_path)
                self.processed_articles.add(title)
                total_processed += 1

            # Progress
            if total_processed % 1000 == 0:
                self.log(f"Processed {total_processed} articles...", force=True)
                self._save_progress()

            # Batch upload
            if len(batch) >= batch_size and self.auto_upload:
                self.log(f"Uploading batch of {len(batch)} articles...", force=True)
                self.upload_batch(batch)
                downloaded.extend(batch)
                if self.cleanup_after_upload:
                    self.cleanup()
                batch = []
                self.downloaded_files = []

            # Check limit
            if limit and total_processed >= limit:
                break

        # Upload remaining
        if batch and self.auto_upload:
            self.log(f"Uploading final batch of {len(batch)} articles...", force=True)
            self.upload_batch(batch)
            downloaded.extend(batch)

        self.stats["articles_processed"] = total_processed
        self._save_progress()

        self.log(f"Processed {total_processed} articles", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download and process full Wikipedia dump",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --full                    # Full download and process
  %(prog)s --download-only           # Just download the dump
  %(prog)s --resume                  # Resume previous run
  %(prog)s --format html --limit 1000 # Process 1000 articles as HTML
        """,
    )

    # Wikipedia-specific arguments
    parser.add_argument(
        "--full",
        action="store_true",
        help="Download and process full dump",
    )
    parser.add_argument(
        "--format",
        choices=["txt", "html"],
        default="txt",
        help="Output format (default: txt)",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="Only download dump, don't process",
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
    ingester = WikipediaBulkIngester(
        api_url=args.api_url,
        download_dir=Path(args.output) if args.output else None,
        auto_upload=not args.no_upload,
        cleanup_after_upload=not args.no_cleanup,
        verbose=args.verbose,
    )

    # Check API health if uploading
    if not args.no_upload and not args.dry_run and not args.download_only:
        if not ingester.check_api_health():
            print(f"Warning: Cannot connect to API at {args.api_url}")
            print("Files will be downloaded but not uploaded.")
            ingester.auto_upload = False

    # Run ingester
    result = ingester.run(
        full=args.full,
        output_format=args.format,
        limit=args.limit,
        resume=args.resume,
        download_only=args.download_only,
        dry_run=args.dry_run,
    )

    # Print summary
    if result.get("success"):
        print(f"\nSuccess! Processed {result.get('files_downloaded', 0)} articles.")
        if "upload_result" in result:
            upload = result["upload_result"]
            print(f"Uploaded: {upload.get('files_processed', 0)} files, {upload.get('total_chunks', 0)} chunks")
    else:
        print(f"\nFailed: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
