"""US Tax Code fetcher — reads curated IRC sections from embedded JSON.

Key Internal Revenue Code sections curated for tax preparation workflows.
Uses a static JSON file with section number, title, and summary text.

Typical usage:
    fetcher = USTaxCodeFetcher()
    records = await fetcher.fetch()
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent.parent / "data" / "us_tax_code.json"


class USTaxCodeFetcher(BaseFetcher):
    """Reads curated IRC sections from embedded JSON file.

    Contains key tax code sections relevant to individual and business
    tax preparation (deductions, credits, income types, etc.).

    Attributes:
        _data_file: Path to the JSON data file.
    """

    def __init__(self, data_file: Path = DATA_FILE) -> None:
        """Initialize US tax code fetcher.

        Args:
            data_file: Path to the JSON data file.
        """
        super().__init__("us_tax_code")
        self._data_file = data_file

    async def fetch(self) -> list[dict[str, Any]]:
        """Read and parse IRC sections from embedded JSON.

        Returns:
            List of records. Returns empty list on failure.
        """
        try:
            with open(self._data_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"us_tax_code_read_failed path={self._data_file} error={e}")
            return []

        records = []
        for item in data:
            section = item.get("section", "")
            title = item.get("title", "")
            text = item.get("text", "")

            if not text:
                continue

            content = f"IRC Section {section}: {title} — {text}" if title else f"IRC Section {section}: {text}"
            records.append({
                "content": content,
                "metadata": {
                    "pack_name": self.pack_name,
                    "section_number": section,
                    "subtitle": item.get("subtitle", ""),
                },
            })

        logger.info(f"us_tax_code_fetch_completed records={len(records)}")
        return records
