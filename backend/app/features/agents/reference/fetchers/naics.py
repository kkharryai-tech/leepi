"""NAICS industry codes fetcher — reads from static JSON data file.

Loads NAICS (North American Industry Classification System) 2022 codes
from a pre-downloaded JSON file. Each code has a title and sector grouping.

Typical usage:
    fetcher = NAICSFetcher()
    records = await fetcher.fetch()
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

# Default path to static NAICS data (2122 codes, 2-6 digit)
DEFAULT_DATA_FILE = Path(__file__).parent.parent / "data" / "naics_codes.json"


class NAICSFetcher(BaseFetcher):
    """Fetches NAICS industry classification codes from static JSON.

    Reads pre-downloaded 2022 NAICS codes (sourced from Census.gov XLSX)
    and formats each code with title and sector grouping.

    Attributes:
        _data_file: Path to the static NAICS JSON data file.
    """

    def __init__(self, data_file: Path = None) -> None:
        """Initialize NAICS fetcher.

        Args:
            data_file: Path to NAICS JSON data file.
                Defaults to reference/data/naics_codes.json.
        """
        super().__init__("naics")
        self._data_file = data_file or DEFAULT_DATA_FILE

    async def fetch(self) -> list[dict[str, Any]]:
        """Load and parse NAICS codes from static JSON.

        Returns:
            List of records. Returns empty list on failure.
        """
        try:
            if not self._data_file.exists():
                logger.warning(f"naics_data_file_missing path={self._data_file}")
                return []

            with open(self._data_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"naics_load_failed error={e}")
            return []

        records = []
        for entry in data:
            code = entry.get("code", "").strip()
            title = entry.get("title", "").strip()

            if not code or not title:
                continue

            content = f"{code} - {title}"
            sector = code[:2] if len(code) >= 2 else code

            records.append({
                "content": content,
                "metadata": {
                    "pack_name": self.pack_name,
                    "code": code,
                    "sector": sector,
                    "title": title,
                },
            })

        logger.info(f"naics_fetch_completed records={len(records)}")
        return records
