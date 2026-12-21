#!/usr/bin/env python3
"""
Project Gutenberg Data Ingester

Downloads free ebooks from Project Gutenberg and uploads them to the RAG chatbot.

Usage:
    # Download specific book by ID
    python ingest_gutenberg.py --book-id 1342

    # Download top N popular books
    python ingest_gutenberg.py --top 50

    # Download by subject
    python ingest_gutenberg.py --subject "Science Fiction" --limit 20

    # Download by author
    python ingest_gutenberg.py --author "Mark Twain" --limit 10
"""

import argparse
import csv
import io
import re
from pathlib import Path
from typing import List, Optional, Dict, Any
from base_ingester import BaseIngester, add_common_args


class GutenbergIngester(BaseIngester):
    """Ingester for Project Gutenberg ebooks."""

    CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"
    BOOK_URL_TEMPLATE = "https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    BOOK_URL_ALT_TEMPLATE = "https://www.gutenberg.org/files/{book_id}/{book_id}-0.txt"

    # Popular books (curated list of well-known titles)
    POPULAR_BOOKS = [
        1342,   # Pride and Prejudice
        84,     # Frankenstein
        1661,   # Sherlock Holmes
        2701,   # Moby Dick
        11,     # Alice's Adventures in Wonderland
        1952,   # The Yellow Wallpaper
        345,    # Dracula
        74,     # Tom Sawyer
        76,     # Adventures of Huckleberry Finn
        1232,   # The Prince (Machiavelli)
        98,     # A Tale of Two Cities
        2542,   # A Doll's House
        1400,   # Great Expectations
        46,     # A Christmas Carol
        174,    # The Picture of Dorian Gray
        844,    # The Importance of Being Earnest
        1080,   # A Modest Proposal
        5200,   # Metamorphosis
        2000,   # Don Quixote
        1260,   # Jane Eyre
        16328,  # Beowulf
        2591,   # Grimm's Fairy Tales
        135,    # Les Miserables
        730,    # Oliver Twist
        768,    # Wuthering Heights
        1497,   # Republic (Plato)
        4300,   # Ulysses
        219,    # Heart of Darkness
        2500,   # Siddhartha
        3207,   # Leviathan
        100,    # Complete Works of Shakespeare
        55,     # Wizard of Oz
        1184,   # Count of Monte Cristo
        6130,   # The Iliad
        1727,   # The Odyssey
        158,    # Emma
        36,     # War of the Worlds
        35,     # Time Machine
        43,     # Jekyll and Hyde
        120,    # Treasure Island
        27827,  # The Kama Sutra
        2852,   # The Hound of the Baskervilles
        244,    # A Study in Scarlet
        45,     # Anne of Green Gables
        1998,   # Thus Spoke Zarathustra
        3600,   # Essays (Emerson)
        28054,  # Brothers Karamazov
        2554,   # Crime and Punishment
        600,    # Notes from Underground
        7370,   # Second Treatise of Government
    ]

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._catalog = None

    def get_catalog(self) -> List[Dict[str, str]]:
        """Fetch and parse the Gutenberg catalog CSV."""
        if self._catalog is not None:
            return self._catalog

        self.log("Fetching Gutenberg catalog...")
        try:
            import requests
            response = requests.get(self.CATALOG_URL, timeout=60)
            response.raise_for_status()

            # Parse CSV
            self._catalog = []
            reader = csv.DictReader(io.StringIO(response.text))
            for row in reader:
                self._catalog.append(row)

            self.log(f"Loaded {len(self._catalog)} books from catalog")
            return self._catalog

        except Exception as e:
            self.log(f"Error fetching catalog: {e}", force=True)
            return []

    def search_catalog(
        self,
        subject: Optional[str] = None,
        author: Optional[str] = None,
        title: Optional[str] = None,
        language: str = "en",
    ) -> List[Dict[str, str]]:
        """Search the catalog by various criteria."""
        catalog = self.get_catalog()
        results = []

        for book in catalog:
            # Filter by language
            if language and book.get("Language", "").lower() != language.lower():
                continue

            # Filter by subject
            if subject:
                book_subjects = book.get("Subjects", "").lower()
                if subject.lower() not in book_subjects:
                    continue

            # Filter by author
            if author:
                book_authors = book.get("Authors", "").lower()
                if author.lower() not in book_authors:
                    continue

            # Filter by title
            if title:
                book_title = book.get("Title", "").lower()
                if title.lower() not in book_title:
                    continue

            results.append(book)

        return results

    def download_book(self, book_id: int) -> Optional[Path]:
        """Download a single book by ID."""
        # Try primary URL first
        url = self.BOOK_URL_TEMPLATE.format(book_id=book_id)
        filename = f"gutenberg_{book_id}.txt"

        result = self.download_text(url, filename)
        if result:
            return result

        # Try alternate URL
        url = self.BOOK_URL_ALT_TEMPLATE.format(book_id=book_id)
        result = self.download_text(url, filename)
        return result

    def download(
        self,
        book_ids: Optional[List[int]] = None,
        subject: Optional[str] = None,
        author: Optional[str] = None,
        title: Optional[str] = None,
        top: Optional[int] = None,
        limit: int = 10,
        dry_run: bool = False,
        **kwargs,
    ) -> List[Path]:
        """
        Download books from Project Gutenberg.

        Args:
            book_ids: List of specific book IDs to download
            subject: Filter by subject/genre
            author: Filter by author name
            title: Filter by title
            top: Download top N popular books
            limit: Maximum number of books to download
            dry_run: If True, only show what would be downloaded

        Returns:
            List of downloaded file paths
        """
        downloaded = []
        ids_to_download = []

        # Determine which books to download
        if book_ids:
            ids_to_download = book_ids[:limit]
        elif top:
            ids_to_download = self.POPULAR_BOOKS[:top]
        elif subject or author or title:
            results = self.search_catalog(
                subject=subject,
                author=author,
                title=title,
            )
            # Extract book IDs from results
            for book in results[:limit]:
                try:
                    book_id = int(book.get("Text#", 0))
                    if book_id > 0:
                        ids_to_download.append(book_id)
                except ValueError:
                    continue
        else:
            # Default: top 10 popular books
            ids_to_download = self.POPULAR_BOOKS[:limit]

        if dry_run:
            print(f"\nDry run - would download {len(ids_to_download)} books:")
            for book_id in ids_to_download:
                print(f"  - Book ID: {book_id}")
            return []

        # Download each book
        total = len(ids_to_download)
        for i, book_id in enumerate(ids_to_download, 1):
            self.log_progress(i, total, f"Book {book_id}")

            path = self.download_book(book_id)
            if path:
                downloaded.append(path)

            # Rate limiting: 1 request per second
            if i < total:
                self.rate_limit(1.0)

        print()  # New line after progress
        self.log(f"Downloaded {len(downloaded)} books", force=True)
        return downloaded


def main():
    parser = argparse.ArgumentParser(
        description="Download ebooks from Project Gutenberg",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --book-id 1342              # Download Pride and Prejudice
  %(prog)s --top 20                    # Download top 20 popular books
  %(prog)s --subject "Science Fiction" # Download sci-fi books
  %(prog)s --author "Mark Twain"       # Download books by Mark Twain
        """,
    )

    # Gutenberg-specific arguments
    parser.add_argument(
        "--book-id",
        type=int,
        nargs="+",
        help="Specific book ID(s) to download",
    )
    parser.add_argument(
        "--top",
        type=int,
        help="Download top N popular/classic books",
    )
    parser.add_argument(
        "--subject",
        type=str,
        help="Filter by subject (e.g., 'Science Fiction', 'Romance')",
    )
    parser.add_argument(
        "--author",
        type=str,
        help="Filter by author name",
    )
    parser.add_argument(
        "--title",
        type=str,
        help="Filter by title (partial match)",
    )

    # Add common arguments
    add_common_args(parser)

    args = parser.parse_args()

    # Create ingester
    ingester = GutenbergIngester(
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
        book_ids=args.book_id,
        subject=args.subject,
        author=args.author,
        title=args.title,
        top=args.top,
        limit=args.limit,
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
