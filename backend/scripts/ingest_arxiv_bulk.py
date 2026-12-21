#!/usr/bin/env python3
"""
arXiv Bulk Ingester

Downloads AI/ML papers from arXiv (last 1 year) and uploads to the RAG chatbot.
Docling provides layout-aware PDF parsing with table extraction.

Usage:
    # Download AI/ML papers from last year
    python ingest_arxiv_bulk.py --categories cs.AI cs.LG cs.CL --since 2025-01-01

    # Download specific category only
    python ingest_arxiv_bulk.py --category cs.AI --since 2025-01-01

    # Resume interrupted download
    python ingest_arxiv_bulk.py --resume

    # Download only (no upload)
    python ingest_arxiv_bulk.py --download-only
"""

import argparse
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional, Dict, Any, Set
from base_ingester import BaseIngester, add_common_args

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    exit(1)


class ArxivBulkIngester(BaseIngester):
    """Bulk ingester for arXiv papers."""

    API_URL = "http://export.arxiv.org/api/query"
    PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"

    # AI/ML categories
    CATEGORIES = {
        "cs.AI": "Artificial Intelligence",
        "cs.LG": "Machine Learning",
        "cs.CL": "Computation and Language (NLP)",
        "cs.CV": "Computer Vision",
        "cs.NE": "Neural and Evolutionary Computing",
        "stat.ML": "Machine Learning (Stats)",
    }

    # XML namespaces
    NAMESPACES = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    # arXiv rate limit: 3 seconds between requests
    RATE_LIMIT_SECONDS = 3.0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.progress_file = self.download_dir / "arxiv_progress.json"
        self.processed_ids: Set[str] = set()
        self.failed_ids: Set[str] = set()
        self._load_progress()

    def _load_progress(self):
        """Load progress from previous run."""
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r") as f:
                    data = json.load(f)
                    self.processed_ids = set(data.get("processed_ids", []))
                    self.failed_ids = set(data.get("failed_ids", []))
                    self.log(f"Loaded progress: {len(self.processed_ids)} papers processed, {len(self.failed_ids)} failed")
            except Exception as e:
                self.log(f"Error loading progress: {e}")

    def _save_progress(self):
        """Save progress for resume capability."""
        try:
            with open(self.progress_file, "w") as f:
                json.dump({
                    "processed_ids": list(self.processed_ids),
                    "failed_ids": list(self.failed_ids),
                    "last_updated": datetime.now().isoformat(),
                }, f)
        except Exception as e:
            self.log(f"Error saving progress: {e}")

    def search_papers(
        self,
        categories: List[str],
        since_date: str,
        max_results: int = 1000,
        start: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Search arXiv for papers in given categories since a date.

        Args:
            categories: List of arXiv categories (e.g., ['cs.AI', 'cs.LG'])
            since_date: Date string in YYYY-MM-DD format
            max_results: Maximum results per query (max 2000)
            start: Starting index for pagination

        Returns:
            List of paper metadata dictionaries
        """
        # Build category query
        cat_query = " OR ".join([f"cat:{cat}" for cat in categories])

        # Build date filter (submittedDate)
        # arXiv date format: YYYYMMDDHHMMSS
        since_dt = datetime.strptime(since_date, "%Y-%m-%d")
        date_str = since_dt.strftime("%Y%m%d") + "0000"
        now_str = datetime.now().strftime("%Y%m%d") + "2359"

        # Combine query
        search_query = f"({cat_query}) AND submittedDate:[{date_str} TO {now_str}]"

        params = {
            "search_query": search_query,
            "start": start,
            "max_results": min(max_results, 2000),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        try:
            self.log(f"Querying arXiv: categories={categories}, since={since_date}, start={start}")
            response = requests.get(self.API_URL, params=params, timeout=120)
            response.raise_for_status()

            papers = self._parse_atom_feed(response.text)
            self.log(f"Found {len(papers)} papers in this batch")
            return papers

        except Exception as e:
            self.log(f"Error searching arXiv: {e}", force=True)
            return []

    def _parse_atom_feed(self, xml_content: str) -> List[Dict[str, Any]]:
        """Parse arXiv Atom feed XML."""
        papers = []

        try:
            root = ET.fromstring(xml_content)

            for entry in root.findall("atom:entry", self.NAMESPACES):
                paper = {}

                # Get ID
                id_elem = entry.find("atom:id", self.NAMESPACES)
                if id_elem is not None:
                    arxiv_url = id_elem.text
                    match = re.search(r"arxiv.org/abs/([^v]+)", arxiv_url)
                    if match:
                        paper["id"] = match.group(1)

                # Get title
                title_elem = entry.find("atom:title", self.NAMESPACES)
                if title_elem is not None:
                    paper["title"] = " ".join(title_elem.text.split())

                # Get abstract
                summary_elem = entry.find("atom:summary", self.NAMESPACES)
                if summary_elem is not None:
                    paper["abstract"] = " ".join(summary_elem.text.split())

                # Get authors
                authors = []
                for author in entry.findall("atom:author", self.NAMESPACES):
                    name_elem = author.find("atom:name", self.NAMESPACES)
                    if name_elem is not None:
                        authors.append(name_elem.text)
                paper["authors"] = authors

                # Get published date
                published_elem = entry.find("atom:published", self.NAMESPACES)
                if published_elem is not None:
                    paper["published"] = published_elem.text[:10]

                # Get categories
                categories = []
                for cat in entry.findall("atom:category", self.NAMESPACES):
                    term = cat.get("term")
                    if term:
                        categories.append(term)
                paper["categories"] = categories

                if paper.get("id"):
                    papers.append(paper)

        except ET.ParseError as e:
            self.log(f"Error parsing XML: {e}", force=True)

        return papers

    def get_all_papers(
        self,
        categories: List[str],
        since_date: str,
        limit: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Get all papers matching criteria with pagination."""
        all_papers = []
        start = 0
        batch_size = 1000

        while True:
            # Respect rate limit
            self.rate_limit(self.RATE_LIMIT_SECONDS)

            papers = self.search_papers(
                categories=categories,
                since_date=since_date,
                max_results=batch_size,
                start=start,
            )

            if not papers:
                break

            # Filter out already processed
            new_papers = [p for p in papers if p.get("id") not in self.processed_ids]
            all_papers.extend(new_papers)

            self.log(f"Total papers found: {len(all_papers)}", force=True)

            if limit and len(all_papers) >= limit:
                all_papers = all_papers[:limit]
                break

            if len(papers) < batch_size:
                break

            start += batch_size

        return all_papers

    def download_paper(self, paper: Dict[str, Any]) -> Optional[Path]:
        """Download a paper's PDF."""
        arxiv_id = paper.get("id", "")
        if not arxiv_id:
            return None

        pdf_url = self.PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id)

        # Create safe filename
        title = paper.get("title", "")[:50]
        safe_title = re.sub(r'[<>:"/\\|?*]', "_", title)
        safe_title = re.sub(r"\s+", "_", safe_title)
        safe_id = arxiv_id.replace("/", "_")
        filename = f"arxiv_{safe_id}_{safe_title}.pdf"

        try:
            response = requests.get(pdf_url, timeout=120)
            response.raise_for_status()

            file_path = self.download_dir / filename
            with open(file_path, "wb") as f:
                f.write(response.content)

            self.downloaded_files.append(file_path)
            return file_path

        except Exception as e:
            self.log(f"Error downloading {arxiv_id}: {e}")
            self.failed_ids.add(arxiv_id)
            return None

    def check_disk_space(self, required_gb: float = 30) -> bool:
        """Check if there's enough disk space."""
        import shutil
        total, used, free = shutil.disk_usage(self.download_dir)
        free_gb = free / (1024 ** 3)
        self.log(f"Available disk space: {free_gb:.1f} GB", force=True)
        return free_gb >= required_gb

    def download(
        self,
        categories: Optional[List[str]] = None,
        since_date: Optional[str] = None,
        limit: Optional[int] = None,
        resume: bool = False,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download papers from arXiv.

        Args:
            categories: List of arXiv categories
            since_date: Download papers since this date (YYYY-MM-DD)
            limit: Maximum number of papers to download
            resume: Resume from previous progress
            dry_run: Show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        if not self.check_disk_space(30):
            self.log("Not enough disk space! Need at least 30 GB free.", force=True)
            return []

        # Default categories
        if not categories:
            categories = list(self.CATEGORIES.keys())

        # Default date: 1 year ago
        if not since_date:
            one_year_ago = datetime.now() - timedelta(days=365)
            since_date = one_year_ago.strftime("%Y-%m-%d")

        self.log(f"Searching for papers in {categories} since {since_date}", force=True)

        # Get all papers
        papers = self.get_all_papers(
            categories=categories,
            since_date=since_date,
            limit=limit,
        )

        if not papers:
            self.log("No papers found matching criteria", force=True)
            return []

        if dry_run:
            print(f"\nDry run - would download {len(papers)} papers:")
            for paper in papers[:10]:
                print(f"  - [{paper.get('id')}] {paper.get('title', 'Unknown')[:60]}...")
            if len(papers) > 10:
                print(f"  ... and {len(papers) - 10} more")
            return []

        # Download papers
        downloaded = []
        total = len(papers)
        batch_size = 20  # Upload in smaller batches (PDFs are larger)

        self.log(f"Downloading {total} papers...", force=True)

        for i, paper in enumerate(papers, 1):
            arxiv_id = paper.get("id", "")
            self.log_progress(i, total, arxiv_id)

            path = self.download_paper(paper)
            if path:
                downloaded.append(path)
                self.processed_ids.add(arxiv_id)

            # arXiv rate limit: 3 seconds
            self.rate_limit(self.RATE_LIMIT_SECONDS)

            # Save progress periodically
            if i % 50 == 0:
                self._save_progress()

            # Batch upload
            if len(downloaded) >= batch_size and self.auto_upload:
                self.log(f"\nUploading batch of {len(downloaded)} PDFs...", force=True)
                self.upload_batch(downloaded)
                if self.cleanup_after_upload:
                    self.cleanup()
                downloaded = []
                self.downloaded_files = []

        print()  # New line after progress

        self._save_progress()
        self.log(f"Downloaded {len(downloaded)} papers", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download arXiv papers in bulk",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Categories:
  cs.AI    - Artificial Intelligence
  cs.LG    - Machine Learning
  cs.CL    - Computation and Language (NLP)
  cs.CV    - Computer Vision
  cs.NE    - Neural and Evolutionary Computing
  stat.ML  - Machine Learning (Stats)

Examples:
  %(prog)s --categories cs.AI cs.LG --since 2025-01-01
  %(prog)s --category cs.AI --limit 100
  %(prog)s --resume
        """,
    )

    # arXiv-specific arguments
    parser.add_argument(
        "--categories",
        type=str,
        nargs="+",
        help="arXiv categories to download",
    )
    parser.add_argument(
        "--category",
        type=str,
        help="Single arXiv category to download",
    )
    parser.add_argument(
        "--since",
        type=str,
        help="Download papers since this date (YYYY-MM-DD)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from previous progress",
    )
    parser.add_argument(
        "--list-categories",
        action="store_true",
        help="List available categories and exit",
    )

    # Add common arguments
    add_common_args(parser)

    args = parser.parse_args()

    # List categories if requested
    if args.list_categories:
        print("\nAvailable arXiv categories:\n")
        for cat, desc in ArxivBulkIngester.CATEGORIES.items():
            print(f"  {cat:12} - {desc}")
        print()
        return

    # Combine categories
    categories = args.categories or []
    if args.category:
        categories.append(args.category)

    # Create ingester
    ingester = ArxivBulkIngester(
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
        categories=categories if categories else None,
        since_date=args.since,
        limit=args.limit,
        resume=args.resume,
        dry_run=args.dry_run,
    )

    # Print summary
    if result.get("success"):
        print(f"\nSuccess! Downloaded {result.get('files_downloaded', 0)} papers.")
        if "upload_result" in result:
            upload = result["upload_result"]
            print(f"Uploaded: {upload.get('files_processed', 0)} files, {upload.get('total_chunks', 0)} chunks")
    else:
        print(f"\nFailed: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
