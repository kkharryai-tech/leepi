"""CFR Real Estate fetcher — reads Title 24 from static JSON data file.

Loads Code of Federal Regulations Title 24 (Housing and Urban Development)
sections from a pre-downloaded JSON file. Each record has a section identifier,
label, and description.

Typical usage:
    fetcher = CFRRealEstateFetcher()
    records = await fetcher.fetch()
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

# Default path to static CFR Title 24 data (sourced from eCFR structure API)
DEFAULT_DATA_FILE = Path(__file__).parent.parent / "data" / "cfr_title24.json"


class CFRRealEstateFetcher(BaseFetcher):
    """Fetches CFR Title 24 sections from static JSON.

    Reads pre-downloaded section metadata from eCFR and formats each
    section with identifier, label, and description.

    Attributes:
        _data_file: Path to the static CFR JSON data file.
    """

    def __init__(self, data_file: Path = None) -> None:
        """Initialize CFR real estate fetcher.

        Args:
            data_file: Path to CFR JSON data file.
                Defaults to reference/data/cfr_title24.json.
        """
        super().__init__("cfr_real_estate")
        self._data_file = data_file or DEFAULT_DATA_FILE

    async def fetch(self) -> list[dict[str, Any]]:
        """Load and parse CFR Title 24 sections from static JSON.

        Returns:
            List of records. Returns empty list on failure.
        """
        try:
            if not self._data_file.exists():
                logger.warning(f"cfr_data_file_missing path={self._data_file}")
                return []

            with open(self._data_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"cfr_load_failed error={e}")
            return []

        records = []
        for entry in data:
            entry_type = entry.get("type", "")
            identifier = entry.get("identifier", "").strip()
            label = entry.get("label", "").strip()
            description = entry.get("description", "").strip()

            if not identifier or not label:
                continue

            content = label
            if description and description != label:
                content += f" — {description}"

            # Extract part number from identifier for sections (e.g. "0.1" → part "0")
            part = identifier.split(".")[0] if "." in identifier else identifier

            records.append({
                "content": content,
                "metadata": {
                    "pack_name": self.pack_name,
                    "title": "24",
                    "part": part,
                    "section": identifier,
                    "type": entry_type,
                },
            })

        logger.info(f"cfr_fetch_completed records={len(records)}")
        return records
