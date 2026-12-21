"""LOINC reference pack fetcher.

Fetches LOINC lab observation codes from a curated CSV data file.
Uses the top 2000 most-ordered LOINC codes (covers ~95% of US lab orders).

Data source: Regenstrief Institute (loinc.org, free registration)
Expected records: ~2,000 lab codes
Pack name: "loinc"
"""

import csv
import json
from pathlib import Path
from typing import Any, Optional

from app.platform.logging import get_logger
from app.features.agents.reference.fetchers.base import BaseFetcher

logger = get_logger(__name__)

# Default data file location (curated subset)
DEFAULT_DATA_FILE = (
    Path(__file__).parent.parent / "data" / "loinc_top_2000.json"
)

# Max content length per record (characters)
MAX_CONTENT_LEN = 500


class LOINCFetcher(BaseFetcher):
    """Fetches LOINC lab observation codes from a local JSON data file.

    Uses a curated subset of the top 2000 most-ordered LOINC codes.
    Each code includes the LOINC number, component (analyte), system
    (specimen type), property, and long common name.

    Graceful degradation: returns [] if data file is missing or malformed.

    Args:
        data_file: Path to the LOINC JSON data file.
    """

    def __init__(self, data_file: Optional[Path] = None) -> None:
        """Initialize LOINC fetcher.

        Args:
            data_file: Path to LOINC JSON data file. Defaults to
                data/loinc_top_2000.json in the reference pack directory.
        """
        super().__init__("loinc")
        self._data_file = data_file or DEFAULT_DATA_FILE

    async def fetch(self) -> list[dict[str, Any]]:
        """Load and parse LOINC codes from JSON data file.

        Returns:
            List of record dicts. Returns [] on file not found or parse error.
        """
        try:
            if not self._data_file.exists():
                logger.warning(
                    f"loinc_data_file_missing path={self._data_file}"
                )
                return []

            with open(self._data_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"loinc_load_failed error={e}")
            return []

        records: list[dict[str, Any]] = []

        for entry in data:
            record = self._parse_entry(entry)
            if record:
                records.append(record)

        logger.info(f"loinc_fetch_completed records={len(records)}")
        return records

    def _parse_entry(self, entry: dict) -> Optional[dict[str, Any]]:
        """Parse a single LOINC entry from JSON data.

        Expected JSON structure:
            {
                "loinc_num": "2345-7",
                "component": "Glucose",
                "property": "MCnc",
                "system": "Ser/Plas",
                "long_common_name": "Glucose [Mass/volume] in Serum or Plasma"
            }

        Args:
            entry: Dict from the JSON data file.

        Returns:
            Record dict or None if entry is invalid.
        """
        loinc_num = str(entry.get("loinc_num", "")).strip()
        component = str(entry.get("component", "")).strip()
        long_name = str(entry.get("long_common_name", "")).strip()

        if not loinc_num or not long_name:
            return None

        # Build embeddable content: "2345-7 Glucose [Mass/volume] in Serum or Plasma"
        content = f"{loinc_num} {long_name}"[:MAX_CONTENT_LEN]

        system = str(entry.get("system", "")).strip()
        prop = str(entry.get("property", "")).strip()

        return {
            "content": content,
            "metadata": {
                "pack_name": self.pack_name,
                "loinc_num": loinc_num,
                "component": component,
                "system": system,
                "property": prop,
                "long_common_name": long_name[:255],
            },
        }
