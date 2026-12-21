"""RxNorm reference pack fetcher.

Fetches drug concepts from NLM's RxNav REST API. Paginates through
term types (SBD, SCD, GPCK, BPCK) to retrieve drug names with
ingredients, dose forms, and strengths.

Data source: NLM RxNav API (public, no API key required)
Expected records: ~50K drug concepts
Pack name: "rxnorm"
"""

from typing import Any, Optional

import httpx

from app.platform.logging import get_logger
from app.features.agents.reference.fetchers.base import BaseFetcher

logger = get_logger(__name__)

# RxNav REST API — public, no auth required
RXNAV_BASE_URL = "https://rxnav.nlm.nih.gov/REST"

# Term types to fetch:
#   SBD = Semantic Branded Drug ("Metformin 500mg [Glucophage]")
#   SCD = Semantic Clinical Drug ("Metformin 500mg Oral Tablet")
#   GPCK = Generic Pack
#   BPCK = Branded Pack
TERM_TYPES = ["SBD", "SCD", "GPCK", "BPCK"]

# Max content length per record (characters)
MAX_CONTENT_LEN = 500


class RxNormFetcher(BaseFetcher):
    """Fetches RxNorm drug concepts from NLM RxNav REST API.

    Uses the /allconcepts endpoint for each term type. Each call returns
    all concepts of that type (no pagination needed — the API returns
    the full list per term type).

    Graceful degradation: returns partial results on API failure.
    Logs progress after each term type.

    Args:
        base_url: RxNav API base URL.
    """

    def __init__(self, base_url: str = RXNAV_BASE_URL) -> None:
        """Initialize RxNorm fetcher.

        Args:
            base_url: RxNav REST API base URL.
        """
        super().__init__("rxnorm")
        self._base_url = base_url

    async def fetch(self) -> list[dict[str, Any]]:
        """Fetch drug concepts for all term types.

        Iterates through TERM_TYPES, fetching all concepts for each.
        Continues on failure for any single type (graceful degradation).

        Returns:
            List of record dicts. Returns partial results on error.
        """
        records: list[dict[str, Any]] = []

        for tty in TERM_TYPES:
            try:
                url = f"{self._base_url}/allconcepts.json?tty={tty}"
                logger.info(f"rxnorm_fetch_term_type tty={tty}")

                response = httpx.get(url, timeout=120, follow_redirects=True)
                if response.status_code != 200:
                    logger.warning(
                        f"rxnorm_api_error tty={tty} status={response.status_code}"
                    )
                    continue

                data = response.json()
                concepts = (
                    data.get("minConceptGroup", {})
                    .get("minConcept", [])
                )

                if not concepts:
                    logger.info(f"rxnorm_no_concepts tty={tty}")
                    continue

                for item in concepts:
                    record = self._parse_concept(item, tty)
                    if record:
                        records.append(record)

                logger.info(
                    f"rxnorm_term_type_done tty={tty} "
                    f"concepts={len(concepts)} total={len(records)}"
                )

            except Exception as e:
                logger.warning(f"rxnorm_fetch_failed tty={tty} error={e}")
                continue

        logger.info(f"rxnorm_fetch_completed records={len(records)}")
        return records

    def _parse_concept(
        self, item: dict, term_type: str
    ) -> Optional[dict[str, Any]]:
        """Parse a single RxNorm concept from API response.

        Args:
            item: Concept dict from API (keys: rxcui, name).
            term_type: Term type (SBD, SCD, GPCK, BPCK).

        Returns:
            Record dict or None if invalid.
        """
        rxcui = item.get("rxcui", "").strip()
        name = item.get("name", "").strip()

        if not rxcui or not name:
            return None

        content = f"{name}"[:MAX_CONTENT_LEN]

        return {
            "content": content,
            "metadata": {
                "pack_name": self.pack_name,
                "rxcui": rxcui,
                "term_type": term_type,
                "name": name[:255],
            },
        }
