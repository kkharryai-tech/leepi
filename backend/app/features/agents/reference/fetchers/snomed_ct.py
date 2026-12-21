"""SNOMED CT reference pack fetcher.

Downloads SNOMED CT clinical terminology from NLM's RF2 release format.
Parses the Description file to extract active concepts with their
fully specified names and semantic tags.

Data source: NLM UMLS (public US edition, free for US use)
Expected records: ~350K active concepts
Pack name: "snomed_ct"
"""

import io
import zipfile
from typing import Any, Optional

import httpx

from app.platform.logging import get_logger
from app.features.agents.reference.fetchers.base import BaseFetcher

logger = get_logger(__name__)

# NLM SNOMED CT US Edition RF2 release — public download
DEFAULT_SNOMED_URL = (
    "https://download.nlm.nih.gov/mlb/utsauth/USExt/"
    "SnomedCT_USEditionRF2_PRODUCTION.zip"
)

# Max concepts to ingest (safety limit)
DEFAULT_MAX_CONCEPTS = 500_000

# Max content length per record (characters)
MAX_CONTENT_LEN = 1000


class SNOMEDCTFetcher(BaseFetcher):
    """Fetches SNOMED CT concepts from NLM RF2 release ZIP.

    Downloads the US Edition RF2 release, extracts the Description file
    (sct2_Description_Full-en), and parses each line to build embeddable
    records with concept IDs, fully specified names, and semantic tags.

    Graceful degradation: returns [] on download failure or parse error.
    Logs progress every 50K records.

    Args:
        url: URL to the RF2 ZIP file. Defaults to NLM US Edition.
        max_concepts: Safety cap on total concepts to ingest.
    """

    def __init__(
        self,
        url: str = DEFAULT_SNOMED_URL,
        max_concepts: int = DEFAULT_MAX_CONCEPTS,
    ) -> None:
        """Initialize SNOMED CT fetcher.

        Args:
            url: URL to the RF2 ZIP file.
            max_concepts: Maximum concepts to parse (safety limit).
        """
        super().__init__("snomed_ct")
        self._url = url
        self._max_concepts = max_concepts

    async def fetch(self) -> list[dict[str, Any]]:
        """Download RF2 ZIP and parse Description file.

        Returns:
            List of record dicts with content and metadata.
            Returns [] on download or parse failure.
        """
        try:
            logger.info(f"snomed_ct_download_started url={self._url}")
            response = httpx.get(self._url, timeout=300, follow_redirects=True)
            response.raise_for_status()
        except Exception as e:
            logger.warning(f"snomed_ct_download_failed url={self._url} error={e}")
            return []

        try:
            records = self._parse_rf2_zip(response.content)
            logger.info(f"snomed_ct_fetch_completed records={len(records)}")
            return records
        except Exception as e:
            logger.warning(f"snomed_ct_parse_failed error={e}")
            return []

    def _parse_rf2_zip(self, zip_bytes: bytes) -> list[dict[str, Any]]:
        """Parse RF2 ZIP to extract Description records.

        Finds the Description file (sct2_Description_Full-en*) inside the ZIP,
        then parses each tab-delimited line for active Fully Specified Names.

        Args:
            zip_bytes: Raw ZIP file content.

        Returns:
            List of parsed record dicts.
        """
        records: list[dict[str, Any]] = []

        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            desc_file = self._find_description_file(zf)
            if not desc_file:
                logger.warning("snomed_ct_description_file_not_found")
                return []

            with zf.open(desc_file) as f:
                text = io.TextIOWrapper(f, encoding="utf-8")
                header = next(text, None)  # skip header
                if not header:
                    return []

                for line in text:
                    if len(records) >= self._max_concepts:
                        break
                    record = self._parse_description_line(line.strip())
                    if record:
                        records.append(record)

                    if len(records) % 50_000 == 0 and len(records) > 0:
                        logger.info(f"snomed_ct_parse_progress records={len(records)}")

        return records

    def _find_description_file(self, zf: zipfile.ZipFile) -> Optional[str]:
        """Find the Description file inside the RF2 ZIP.

        Looks for a file matching sct2_Description_Full-en* pattern.

        Args:
            zf: Opened ZipFile.

        Returns:
            File path within ZIP, or None if not found.
        """
        for name in zf.namelist():
            if "sct2_Description_Full-en" in name and name.endswith(".txt"):
                return name
        # Fallback: any Description file
        for name in zf.namelist():
            if "Description" in name and name.endswith(".txt"):
                return name
        return None

    def _parse_description_line(self, line: str) -> Optional[dict[str, Any]]:
        """Parse a single tab-delimited Description line.

        RF2 Description format (tab-separated):
            id  effectiveTime  active  moduleId  conceptId  languageCode
            typeId  term  caseSignificanceId

        We only keep active (1) Fully Specified Names (typeId=900000000000003001).

        Args:
            line: Tab-delimited line from Description file.

        Returns:
            Record dict or None if line should be skipped.
        """
        if not line:
            return None

        parts = line.split("\t")
        if len(parts) < 9:
            return None

        active = parts[2]
        concept_id = parts[4]
        type_id = parts[6]
        term = parts[7]

        # Only active Fully Specified Names
        if active != "1":
            return None
        if type_id != "900000000000003001":
            return None

        # Extract semantic tag from FSN: "Diabetes mellitus (disorder)"
        semantic_tag = ""
        if "(" in term and term.endswith(")"):
            tag_start = term.rfind("(")
            semantic_tag = term[tag_start + 1:-1].strip()

        content = term[:MAX_CONTENT_LEN]

        return {
            "content": content,
            "metadata": {
                "pack_name": self.pack_name,
                "concept_id": concept_id,
                "semantic_tag": semantic_tag,
                "term_type": "fully_specified_name",
            },
        }
