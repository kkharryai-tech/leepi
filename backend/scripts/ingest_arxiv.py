#!/usr/bin/env python3
"""
arXiv Data Ingester

Downloads academic papers from arXiv and uploads them to the RAG chatbot.

Usage:
    # Download recent AI papers
    python ingest_arxiv.py --category cs.AI --limit 20

    # Search specific topic
    python ingest_arxiv.py --search "large language models" --limit 30

    # Download by date range
    python ingest_arxiv.py --category cs.LG --from-date 2024-01-01 --limit 50

    # Download specific papers by ID
    python ingest_arxiv.py --ids 2301.00001 2301.00002
"""

import argparse
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple
from base_ingester import BaseIngester, add_common_args

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    exit(1)


class ArxivIngester(BaseIngester):
    """Ingester for arXiv academic papers."""

    API_URL = "http://export.arxiv.org/api/query"
    PDF_URL_TEMPLATE = "https://arxiv.org/pdf/{arxiv_id}.pdf"

    # Common arXiv categories
    CATEGORIES = {
        # Computer Science
        "cs.AI": "Artificial Intelligence",
        "cs.CL": "Computation and Language (NLP)",
        "cs.CV": "Computer Vision",
        "cs.LG": "Machine Learning",
        "cs.NE": "Neural and Evolutionary Computing",
        "cs.IR": "Information Retrieval",
        "cs.SE": "Software Engineering",
        "cs.PL": "Programming Languages",
        "cs.DB": "Databases",
        "cs.DC": "Distributed Computing",
        "cs.CR": "Cryptography and Security",
        # Statistics
        "stat.ML": "Machine Learning (Stats)",
        # Mathematics
        "math.OC": "Optimization and Control",
        # Physics
        "quant-ph": "Quantum Physics",
        # Electrical Engineering
        "eess.SP": "Signal Processing",
    }

    # Namespaces for XML parsing
    NAMESPACES = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
    }

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "RAGChatbotIngester/1.0 (Educational purposes)"
        })

    def search_papers(
        self,
        query: Optional[str] = None,
        category: Optional[str] = None,
        max_results: int = 10,
        start: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Search arXiv for papers.

        Returns list of paper metadata dictionaries.
        """
        # Build search query
        search_parts = []

        if query:
            # Search in title and abstract
            search_parts.append(f"all:{query}")

        if category:
            search_parts.append(f"cat:{category}")

        search_query = " AND ".join(search_parts) if search_parts else "all:machine learning"

        params = {
            "search_query": search_query,
            "start": start,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        try:
            self.log(f"Searching arXiv: {search_query}")
            response = self.session.get(self.API_URL, params=params, timeout=60)
            response.raise_for_status()

            return self._parse_atom_feed(response.text)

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

                # Get ID (extract arxiv ID from URL)
                id_elem = entry.find("atom:id", self.NAMESPACES)
                if id_elem is not None:
                    arxiv_url = id_elem.text
                    # Extract ID like "2301.00001" from "http://arxiv.org/abs/2301.00001v1"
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
                    paper["published"] = published_elem.text[:10]  # YYYY-MM-DD

                # Get categories
                categories = []
                for cat in entry.findall("arxiv:primary_category", self.NAMESPACES):
                    term = cat.get("term")
                    if term:
                        categories.append(term)
                for cat in entry.findall("atom:category", self.NAMESPACES):
                    term = cat.get("term")
                    if term and term not in categories:
                        categories.append(term)
                paper["categories"] = categories

                # Get PDF link
                for link in entry.findall("atom:link", self.NAMESPACES):
                    if link.get("title") == "pdf":
                        paper["pdf_url"] = link.get("href")
                        break

                if paper.get("id"):
                    papers.append(paper)

        except ET.ParseError as e:
            self.log(f"Error parsing XML: {e}", force=True)

        return papers

    def get_paper_by_id(self, arxiv_id: str) -> Optional[Dict[str, Any]]:
        """Get paper metadata by arXiv ID."""
        # Clean the ID
        arxiv_id = arxiv_id.strip()
        if arxiv_id.startswith("arXiv:"):
            arxiv_id = arxiv_id[6:]

        params = {
            "id_list": arxiv_id,
            "max_results": 1,
        }

        try:
            response = self.session.get(self.API_URL, params=params, timeout=30)
            response.raise_for_status()

            papers = self._parse_atom_feed(response.text)
            return papers[0] if papers else None

        except Exception as e:
            self.log(f"Error fetching paper {arxiv_id}: {e}", force=True)
            return None

    def download_paper_pdf(self, arxiv_id: str, title: str = "") -> Optional[Path]:
        """Download a paper's PDF."""
        # Clean the ID
        arxiv_id = arxiv_id.strip()
        if arxiv_id.startswith("arXiv:"):
            arxiv_id = arxiv_id[6:]

        pdf_url = self.PDF_URL_TEMPLATE.format(arxiv_id=arxiv_id)

        # Create safe filename
        safe_title = re.sub(r'[<>:"/\\|?*]', "_", title)[:50] if title else ""
        safe_title = re.sub(r"\s+", "_", safe_title)
        filename = f"arxiv_{arxiv_id.replace('/', '_')}_{safe_title}.pdf"

        return self.download_file(pdf_url, filename)

    def download(
        self,
        ids: Optional[List[str]] = None,
        search: Optional[str] = None,
        category: Optional[str] = None,
        from_date: Optional[str] = None,
        limit: int = 10,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download papers from arXiv.

        Args:
            ids: List of specific arXiv IDs to download
            search: Search query to find papers
            category: arXiv category (e.g., cs.AI, cs.LG)
            from_date: Only papers from this date onwards (YYYY-MM-DD)
            limit: Maximum number of papers to download
            dry_run: If True, only show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        downloaded = []
        papers_to_download = []

        # Determine which papers to download
        if ids:
            self.log(f"Fetching {len(ids)} papers by ID...")
            for arxiv_id in ids[:limit]:
                paper = self.get_paper_by_id(arxiv_id)
                if paper:
                    papers_to_download.append(paper)
                self.rate_limit(3.0)  # arXiv requires 3 sec between requests
        else:
            # Search for papers
            papers_to_download = self.search_papers(
                query=search,
                category=category,
                max_results=limit,
            )

        # Filter by date if specified
        if from_date:
            try:
                from_dt = datetime.strptime(from_date, "%Y-%m-%d")
                papers_to_download = [
                    p for p in papers_to_download
                    if datetime.strptime(p.get("published", "1900-01-01"), "%Y-%m-%d") >= from_dt
                ]
            except ValueError:
                self.log(f"Invalid date format: {from_date}", force=True)

        if not papers_to_download:
            self.log("No papers found to download", force=True)
            return []

        if dry_run:
            print(f"\nDry run - would download {len(papers_to_download)} papers:")
            for paper in papers_to_download:
                print(f"  - [{paper.get('id')}] {paper.get('title', 'Unknown')[:60]}...")
            return []

        # Download each paper
        total = len(papers_to_download)
        for i, paper in enumerate(papers_to_download, 1):
            paper_id = paper.get("id", "unknown")
            title = paper.get("title", "")[:40]
            self.log_progress(i, total, f"{paper_id}")

            path = self.download_paper_pdf(paper_id, paper.get("title", ""))
            if path:
                downloaded.append(path)

            # arXiv requires 3 seconds between requests
            if i < total:
                self.rate_limit(3.0)

        print()  # New line after progress
        self.log(f"Downloaded {len(downloaded)} papers", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download papers from arXiv",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Categories:
  cs.AI    - Artificial Intelligence
  cs.CL    - Computation and Language (NLP)
  cs.CV    - Computer Vision
  cs.LG    - Machine Learning
  cs.NE    - Neural and Evolutionary Computing
  cs.SE    - Software Engineering
  stat.ML  - Machine Learning (Stats)

Examples:
  %(prog)s --category cs.AI --limit 20
  %(prog)s --search "large language models" --limit 10
  %(prog)s --ids 2301.00001 2301.00002
  %(prog)s --category cs.LG --from-date 2024-01-01
        """,
    )

    # arXiv-specific arguments
    parser.add_argument(
        "--ids",
        type=str,
        nargs="+",
        help="Specific arXiv IDs to download (e.g., 2301.00001)",
    )
    parser.add_argument(
        "--search",
        type=str,
        help="Search query to find papers",
    )
    parser.add_argument(
        "--category",
        type=str,
        help="arXiv category (e.g., cs.AI, cs.LG, cs.CL)",
    )
    parser.add_argument(
        "--from-date",
        type=str,
        help="Only papers from this date onwards (YYYY-MM-DD)",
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
        for cat, desc in ArxivIngester.CATEGORIES.items():
            print(f"  {cat:12} - {desc}")
        print()
        return

    # Create ingester
    ingester = ArxivIngester(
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
        ids=args.ids,
        search=args.search,
        category=args.category,
        from_date=args.from_date,
        limit=args.limit,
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
