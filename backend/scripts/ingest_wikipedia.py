#!/usr/bin/env python3
"""
Wikipedia Data Ingester

Downloads articles from Wikipedia and uploads them to the RAG chatbot.

Usage:
    # Download by search query
    python ingest_wikipedia.py --search "machine learning" --limit 30

    # Download entire category
    python ingest_wikipedia.py --category "Python (programming language)" --limit 50

    # Download specific articles
    python ingest_wikipedia.py --articles "Neural network" "Deep learning"

    # Download featured articles (high quality)
    python ingest_wikipedia.py --featured --limit 20
"""

import argparse
import re
import html
from pathlib import Path
from typing import List, Optional, Dict, Any
from base_ingester import BaseIngester, add_common_args

try:
    import requests
except ImportError:
    print("Please install requests: pip install requests")
    exit(1)


class WikipediaIngester(BaseIngester):
    """Ingester for Wikipedia articles."""

    API_URL = "https://en.wikipedia.org/w/api.php"

    # Curated list of high-quality articles for general knowledge
    FEATURED_ARTICLES = [
        "Artificial intelligence",
        "Machine learning",
        "Neural network",
        "Deep learning",
        "Python (programming language)",
        "Computer science",
        "Algorithm",
        "Data structure",
        "Database",
        "World Wide Web",
        "Internet",
        "Computer",
        "Software engineering",
        "Programming language",
        "Operating system",
        "Linux",
        "Open source",
        "Cloud computing",
        "Cryptocurrency",
        "Blockchain",
        "Natural language processing",
        "Computer vision",
        "Robotics",
        "Quantum computing",
        "Cybersecurity",
        "Big data",
        "Data science",
        "Statistics",
        "Mathematics",
        "Physics",
        "Chemistry",
        "Biology",
        "History of science",
        "Scientific method",
        "Philosophy",
        "Logic",
        "Ethics",
        "Economics",
        "Psychology",
        "Sociology",
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "RAGChatbotIngester/1.0 (Educational purposes)"
        })

    def search_articles(self, query: str, limit: int = 10) -> List[str]:
        """Search Wikipedia for articles matching query."""
        params = {
            "action": "opensearch",
            "search": query,
            "limit": limit,
            "namespace": 0,
            "format": "json",
        }

        try:
            response = self.session.get(self.API_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            # opensearch returns [query, [titles], [descriptions], [urls]]
            if len(data) >= 2:
                return data[1]
            return []

        except Exception as e:
            self.log(f"Error searching: {e}", force=True)
            return []

    def get_category_members(
        self,
        category: str,
        limit: int = 50,
        depth: int = 0,
    ) -> List[str]:
        """Get articles in a category."""
        # Ensure category has proper prefix
        if not category.startswith("Category:"):
            category = f"Category:{category}"

        params = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "page",
            "cmlimit": min(limit, 500),
            "format": "json",
        }

        try:
            response = self.session.get(self.API_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            members = data.get("query", {}).get("categorymembers", [])
            return [m["title"] for m in members][:limit]

        except Exception as e:
            self.log(f"Error getting category members: {e}", force=True)
            return []

    def get_article_content(self, title: str) -> Optional[str]:
        """Get the plain text content of an article."""
        params = {
            "action": "query",
            "titles": title,
            "prop": "extracts",
            "explaintext": True,  # Get plain text
            "exsectionformat": "plain",
            "format": "json",
        }

        try:
            response = self.session.get(self.API_URL, params=params, timeout=30)
            response.raise_for_status()
            data = response.json()

            pages = data.get("query", {}).get("pages", {})
            for page_id, page in pages.items():
                if page_id == "-1":  # Page not found
                    return None
                content = page.get("extract", "")
                if content:
                    return self._clean_content(title, content)

            return None

        except Exception as e:
            self.log(f"Error getting article {title}: {e}", force=True)
            return None

    def _clean_content(self, title: str, content: str) -> str:
        """Clean and format article content."""
        # Unescape HTML entities
        content = html.unescape(content)

        # Add title header
        cleaned = f"# {title}\n\n"

        # Remove multiple newlines
        content = re.sub(r"\n{3,}", "\n\n", content)

        # Remove edit section markers
        content = re.sub(r"\[edit\]", "", content)

        cleaned += content.strip()

        return cleaned

    def _sanitize_filename(self, title: str) -> str:
        """Convert title to safe filename."""
        # Replace problematic characters
        safe = re.sub(r'[<>:"/\\|?*]', "_", title)
        safe = re.sub(r"\s+", "_", safe)
        safe = safe.strip("_")
        return f"wikipedia_{safe}.txt"

    def download_article(self, title: str) -> Optional[Path]:
        """Download a single article."""
        content = self.get_article_content(title)
        if not content:
            return None

        filename = self._sanitize_filename(title)
        return self.save_text(content, filename)

    def download(
        self,
        articles: Optional[List[str]] = None,
        search: Optional[str] = None,
        category: Optional[str] = None,
        featured: bool = False,
        limit: int = 10,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download articles from Wikipedia.

        Args:
            articles: List of specific article titles to download
            search: Search query to find articles
            category: Category name to get articles from
            featured: Download from curated featured articles list
            limit: Maximum number of articles to download
            dry_run: If True, only show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        downloaded = []
        titles_to_download = []

        # Determine which articles to download
        if articles:
            titles_to_download = articles[:limit]
        elif search:
            self.log(f"Searching for: {search}")
            titles_to_download = self.search_articles(search, limit)
        elif category:
            self.log(f"Getting articles from category: {category}")
            titles_to_download = self.get_category_members(category, limit)
        elif featured:
            titles_to_download = self.FEATURED_ARTICLES[:limit]
        else:
            # Default: featured articles
            titles_to_download = self.FEATURED_ARTICLES[:limit]

        if not titles_to_download:
            self.log("No articles found to download", force=True)
            return []

        if dry_run:
            print(f"\nDry run - would download {len(titles_to_download)} articles:")
            for title in titles_to_download:
                print(f"  - {title}")
            return []

        # Download each article
        total = len(titles_to_download)
        for i, title in enumerate(titles_to_download, 1):
            self.log_progress(i, total, title[:40])

            path = self.download_article(title)
            if path:
                downloaded.append(path)

            # Rate limiting: 1 request per second
            if i < total:
                self.rate_limit(1.0)

        print()  # New line after progress
        self.log(f"Downloaded {len(downloaded)} articles", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download articles from Wikipedia",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --search "machine learning" --limit 20
  %(prog)s --category "Python (programming language)"
  %(prog)s --articles "Neural network" "Deep learning"
  %(prog)s --featured --limit 30
        """,
    )

    # Wikipedia-specific arguments
    parser.add_argument(
        "--articles",
        type=str,
        nargs="+",
        help="Specific article titles to download",
    )
    parser.add_argument(
        "--search",
        type=str,
        help="Search query to find articles",
    )
    parser.add_argument(
        "--category",
        type=str,
        help="Category name to get articles from",
    )
    parser.add_argument(
        "--featured",
        action="store_true",
        help="Download from curated list of featured articles",
    )

    # Add common arguments
    add_common_args(parser)

    args = parser.parse_args()

    # Create ingester
    ingester = WikipediaIngester(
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
        articles=args.articles,
        search=args.search,
        category=args.category,
        featured=args.featured,
        limit=args.limit,
        dry_run=args.dry_run,
    )

    # Print summary
    if result.get("success"):
        print(f"\nSuccess! Downloaded {result.get('files_downloaded', 0)} articles.")
        if "upload_result" in result:
            upload = result["upload_result"]
            print(f"Uploaded: {upload.get('files_processed', 0)} files, {upload.get('total_chunks', 0)} chunks")
    else:
        print(f"\nFailed: {result.get('error', 'Unknown error')}")


if __name__ == "__main__":
    main()
