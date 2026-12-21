"""BaseFetcher ABC — contract for all reference pack data fetchers.

Each fetcher downloads/reads data from one public source and returns
a list of records ready for embedding and Qdrant ingestion.

Typical usage:
    class ICD10Fetcher(BaseFetcher):
        async def fetch(self) -> list[dict]:
            ...
    fetcher = ICD10Fetcher("icd10")
    records = await fetcher.fetch()
"""

from abc import ABC, abstractmethod
from typing import Any


class BaseFetcher(ABC):
    """Abstract base class for reference pack data fetchers.

    Each concrete fetcher implements fetch() to return records from
    a specific public data source. Records are dicts with 'content'
    (text to embed) and 'metadata' (pack_name + source-specific fields).

    Attributes:
        _pack_name: Reference pack identifier (e.g., "icd10").
    """

    def __init__(self, pack_name: str) -> None:
        """Initialize fetcher with pack name.

        Args:
            pack_name: Reference pack identifier used in metadata.
        """
        self._pack_name = pack_name

    @property
    def pack_name(self) -> str:
        """Reference pack name for this fetcher."""
        return self._pack_name

    @abstractmethod
    async def fetch(self) -> list[dict[str, Any]]:
        """Fetch and parse records from the data source.

        Returns:
            List of dicts, each with:
                - content: str — text to embed (non-empty)
                - metadata: dict — must include pack_name + source-specific fields
        """
        ...
