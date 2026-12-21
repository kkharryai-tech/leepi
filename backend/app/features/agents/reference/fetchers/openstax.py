"""OpenStax textbook fetcher — reads from static JSON data file.

Loads OpenStax textbook chapter/section metadata from a curated JSON file.
Content is structured per chapter and section for educational reference data.

Typical usage:
    fetcher = OpenStaxFetcher()
    records = await fetcher.fetch()
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

# Default path to static OpenStax data (curated book/chapter/section metadata)
DEFAULT_DATA_FILE = Path(__file__).parent.parent / "data" / "openstax_books.json"


class OpenStaxFetcher(BaseFetcher):
    """Fetches textbook content metadata from static JSON.

    Reads pre-curated OpenStax book/chapter/section data and creates
    one record per chapter + one per section within each chapter.

    Attributes:
        _data_file: Path to the static OpenStax JSON data file.
        _target_books: Optional list of book slugs to filter.
    """

    def __init__(
        self,
        data_file: Path = None,
        target_books: list = None,
    ) -> None:
        """Initialize OpenStax fetcher.

        Args:
            data_file: Path to OpenStax JSON data file.
            target_books: Optional list of book slugs to include.
                If None, all books in the data file are used.
        """
        super().__init__("openstax")
        self._data_file = data_file or DEFAULT_DATA_FILE
        self._target_books = target_books

    async def fetch(self) -> list[dict[str, Any]]:
        """Load and parse OpenStax book/chapter/section data.

        Returns:
            List of records. Returns empty list on failure.
        """
        try:
            if not self._data_file.exists():
                logger.warning(f"openstax_data_file_missing path={self._data_file}")
                return []

            with open(self._data_file, "r") as f:
                books = json.load(f)
        except Exception as e:
            logger.warning(f"openstax_load_failed error={e}")
            return []

        records = []
        for book in books:
            book_slug = book.get("slug", "")
            book_title = book.get("title", "")

            # Filter by target books if specified
            if self._target_books and book_slug not in self._target_books:
                continue

            for chapter in book.get("chapters", []):
                chapter_num = chapter.get("number", 0)
                chapter_title = chapter.get("title", "")

                if chapter_title:
                    # Chapter-level record
                    content = f"{book_title} > Chapter {chapter_num}: {chapter_title}"
                    records.append({
                        "content": content,
                        "metadata": {
                            "pack_name": self.pack_name,
                            "book_slug": book_slug,
                            "book_title": book_title,
                            "chapter_number": chapter_num,
                        },
                    })

                    # Section-level records
                    for section_title in chapter.get("sections", []):
                        if section_title:
                            section_content = f"{book_title} > {chapter_title} > {section_title}"
                            records.append({
                                "content": section_content,
                                "metadata": {
                                    "pack_name": self.pack_name,
                                    "book_slug": book_slug,
                                    "book_title": book_title,
                                    "chapter_number": chapter_num,
                                },
                            })

            logger.info(f"openstax_book_loaded book={book_slug}")

        logger.info(f"openstax_fetch_completed records={len(records)}")
        return records
