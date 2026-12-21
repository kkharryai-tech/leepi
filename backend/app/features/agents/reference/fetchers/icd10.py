"""ICD-10-CM data fetcher — downloads and parses CMS code descriptions.

Fetches the ICD-10-CM Code Descriptions in Tabular Order ZIP file from CMS.gov,
extracts the fixed-width order file, and returns one record per valid code.
Header rows (category-level entries) are excluded.

Fixed-width format (per CDC spec):
    Position 1-5:   Order number (right-justified, zero-filled)
    Position 6:     Blank
    Position 7-13:  ICD-10-CM code (no dots, left-justified)
    Position 14:    Blank
    Position 15:    Header flag (0=valid code, 1=header/category)
    Position 16:    Blank
    Position 17-77: Short description (60 chars)
    Position 78+:   Long description

Typical usage:
    fetcher = ICD10Fetcher()
    records = await fetcher.fetch()
    # [{"content": "A00.0 - Cholera due to ...", "metadata": {"pack_name": "icd10", ...}}]
"""

import io
import logging
import zipfile
from typing import Any, Optional

import httpx

from app.features.agents.reference.fetchers.base import BaseFetcher

logger = logging.getLogger(__name__)

# CMS.gov download URL for ICD-10-CM Code Descriptions in Tabular Order
DEFAULT_ICD10_URL = (
    "https://www.cms.gov/files/zip/2026-code-descriptions-tabular-order.zip"
)
# Filename pattern inside the ZIP
ORDER_FILE_PREFIX = "icd10cm_order"


class ICD10Fetcher(BaseFetcher):
    """Fetches and parses ICD-10-CM codes from CMS.gov.

    Downloads the ZIP file, extracts the order file, parses fixed-width
    columns, and returns one record per valid code (excludes headers).

    Attributes:
        _url: Download URL for the CMS ZIP file.
    """

    def __init__(self, url: str = DEFAULT_ICD10_URL) -> None:
        """Initialize ICD-10-CM fetcher.

        Args:
            url: Download URL for the CMS ZIP file.
        """
        super().__init__("icd10")
        self._url = url

    async def fetch(self) -> list[dict[str, Any]]:
        """Download and parse ICD-10-CM codes from CMS.gov.

        Returns:
            List of records with content and metadata for each valid code.
            Returns empty list on download or parse failure.
        """
        try:
            response = httpx.get(self._url, timeout=120)
            response.raise_for_status()
        except Exception as e:
            logger.warning(f"icd10_download_failed url={self._url} error={e}")
            return []

        try:
            return self._parse_zip(response.content)
        except Exception as e:
            logger.warning(f"icd10_parse_failed error={e}")
            return []

    def _parse_zip(self, zip_bytes: bytes) -> list[dict[str, Any]]:
        """Extract and parse the order file from the ZIP archive.

        Args:
            zip_bytes: Raw ZIP file bytes.

        Returns:
            Parsed records.
        """
        buf = io.BytesIO(zip_bytes)
        records = []

        with zipfile.ZipFile(buf) as zf:
            order_file = self._find_order_file(zf)
            if not order_file:
                logger.warning("icd10_order_file_not_found_in_zip")
                return []

            with zf.open(order_file) as f:
                for line_bytes in f:
                    line = line_bytes.decode("utf-8", errors="replace")
                    record = self._parse_line(line)
                    if record:
                        records.append(record)

        logger.info(f"icd10_fetch_completed records={len(records)}")
        return records

    def _find_order_file(self, zf: zipfile.ZipFile) -> Optional[str]:
        """Find the order file inside the ZIP.

        Args:
            zf: Opened ZIP file.

        Returns:
            Filename of the order file, or None if not found.
        """
        for name in zf.namelist():
            if ORDER_FILE_PREFIX in name.lower() and name.endswith(".txt"):
                return name
        # Fallback: any .txt file
        txt_files = [n for n in zf.namelist() if n.endswith(".txt")]
        return txt_files[0] if txt_files else None

    def _parse_line(self, line: str) -> Optional[dict[str, Any]]:
        """Parse one fixed-width line from the order file.

        Args:
            line: Raw line from the order file.

        Returns:
            Record dict with content and metadata, or None for headers/invalid lines.
        """
        if len(line) < 17:
            return None

        # Position 15 (0-indexed: 14): header flag
        header_flag = line[14:15].strip()
        if header_flag == "1":
            return None  # Skip category headers

        # Position 7-13 (0-indexed: 6-12): code without dots
        raw_code = line[6:13].strip()
        if not raw_code:
            return None

        # Insert dot after 3rd character for codes > 3 chars
        if len(raw_code) > 3:
            code = f"{raw_code[:3]}.{raw_code[3:]}"
        else:
            code = raw_code

        # Position 78+ (0-indexed: 77+): long description
        long_desc = line[77:].strip() if len(line) > 77 else ""
        # Fallback to short description (position 17-77)
        if not long_desc:
            long_desc = line[16:77].strip()

        if not long_desc:
            return None

        category = code[:3]
        content = f"{code} - {long_desc}"

        return {
            "content": content,
            "metadata": {
                "pack_name": self.pack_name,
                "code": code,
                "category": category,
            },
        }
