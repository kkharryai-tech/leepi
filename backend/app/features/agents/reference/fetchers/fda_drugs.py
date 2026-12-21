"""FDA drug labels fetcher — downloads from openFDA API.

Fetches drug label data from the openFDA API, extracts brand name,
indications, and warnings, and returns one record per drug label.
Content is capped at 1200 characters to maintain embedding quality.

Typical usage:
    fetcher = FDADrugsFetcher()
    records = await fetcher.fetch()
"""

import logging
from typing import Any, Optional

import httpx

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

OPENFDA_URL = "https://api.fda.gov/drug/label.json"
MAX_CONTENT_LEN = 1200
PAGE_SIZE = 100
MAX_PAGES = 350  # ~35K records


class FDADrugsFetcher(BaseFetcher):
    """Fetches and parses FDA drug label data from openFDA API.

    Paginates through the API using skip/limit, extracts brand name,
    generic name, indications, and warnings for each label.

    Attributes:
        _base_url: openFDA API endpoint URL.
        _max_pages: Maximum pages to fetch.
    """

    def __init__(
        self,
        base_url: str = OPENFDA_URL,
        max_pages: int = MAX_PAGES,
    ) -> None:
        """Initialize FDA drugs fetcher.

        Args:
            base_url: openFDA API endpoint URL.
            max_pages: Maximum pages to fetch (PAGE_SIZE records each).
        """
        super().__init__("fda_drugs")
        self._base_url = base_url
        self._max_pages = max_pages

    async def fetch(self) -> list[dict[str, Any]]:
        """Fetch drug labels from openFDA API with pagination.

        Returns:
            List of records. Returns empty list on failure.
        """
        records = []
        try:
            for page in range(self._max_pages):
                skip = page * PAGE_SIZE
                url = f"{self._base_url}?limit={PAGE_SIZE}&skip={skip}"

                response = httpx.get(url, timeout=60)
                if response.status_code != 200:
                    break

                data = response.json()
                results = data.get("results", [])
                if not results:
                    break

                for item in results:
                    record = self._parse_label(item)
                    if record:
                        records.append(record)

                logger.info(f"fda_drugs_page_fetched page={page + 1} records_so_far={len(records)}")

        except Exception as e:
            logger.warning(f"fda_drugs_fetch_failed error={e}")
            if not records:
                return []

        logger.info(f"fda_drugs_fetch_completed records={len(records)}")
        return records

    def _parse_label(self, item: dict) -> Optional[dict[str, Any]]:
        """Parse one drug label into a record.

        Args:
            item: Raw JSON object from openFDA API.

        Returns:
            Record dict, or None if insufficient data.
        """
        openfda = item.get("openfda", {})
        brand_name = (openfda.get("brand_name") or [""])[0]
        generic_name = (openfda.get("generic_name") or [""])[0]

        if not brand_name and not generic_name:
            return None

        indications = (item.get("indications_and_usage") or [""])[0][:500]
        warnings = (item.get("warnings") or [""])[0][:300]

        name = brand_name or generic_name
        content_parts = [f"{name}:"]
        if indications:
            content_parts.append(indications)
        if warnings:
            content_parts.append(warnings)

        content = " ".join(content_parts)[:MAX_CONTENT_LEN]

        return {
            "content": content,
            "metadata": {
                "pack_name": self.pack_name,
                "brand_name": brand_name,
                "generic_name": generic_name,
                "application_number": (openfda.get("application_number") or [""])[0],
            },
        }
