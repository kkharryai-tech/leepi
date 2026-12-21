"""State disclosure requirements fetcher — reads from static JSON file.

Curated disclosure requirements for all 50 US states, embedded in the repo.
No HTTP calls — reads directly from data/state_disclosures.json.

Typical usage:
    fetcher = StateDisclosuresFetcher()
    records = await fetcher.fetch()
"""

import json
import logging
from pathlib import Path
from typing import Any

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

DATA_FILE = Path(__file__).parent.parent / "data" / "state_disclosures.json"


class StateDisclosuresFetcher(BaseFetcher):
    """Reads state disclosure requirements from embedded JSON file.

    No external HTTP calls. Data is curated and committed to the repo.

    Attributes:
        _data_file: Path to the JSON data file.
    """

    def __init__(self, data_file: Path = DATA_FILE) -> None:
        """Initialize state disclosures fetcher.

        Args:
            data_file: Path to the JSON data file.
        """
        super().__init__("state_disclosures")
        self._data_file = data_file

    async def fetch(self) -> list[dict[str, Any]]:
        """Read and parse state disclosures from embedded JSON.

        Returns:
            List of records. Returns empty list on failure.
        """
        try:
            with open(self._data_file, "r") as f:
                data = json.load(f)
        except Exception as e:
            logger.warning(f"state_disclosures_read_failed path={self._data_file} error={e}")
            return []

        records = []
        for item in data:
            state = item.get("state", "")
            disclosure_type = item.get("disclosure_type", "")
            requirement = item.get("requirement", "")

            if not requirement:
                continue

            content = f"{state}: {disclosure_type} - {requirement}"
            records.append({
                "content": content,
                "metadata": {
                    "pack_name": self.pack_name,
                    "state": state,
                    "disclosure_type": disclosure_type,
                    "mandatory": item.get("mandatory", True),
                },
            })

        logger.info(f"state_disclosures_fetch_completed records={len(records)}")
        return records
