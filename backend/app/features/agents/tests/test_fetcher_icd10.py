"""Tests for ICD-10-CM data fetcher.

Verifies parsing of CMS fixed-width order file format, content formatting,
metadata structure, and error handling. All HTTP calls are mocked.
"""

import io
import zipfile
import pytest
from unittest.mock import AsyncMock, patch, MagicMock

from app.features.agents.reference.fetchers.icd10 import ICD10Fetcher


# Sample ICD-10-CM order file lines (fixed-width format per CDC spec)
# Positions: 1-5=order_num, 6=blank, 7-13=code, 14=blank, 15=header_flag, 16=blank, 17-77=short_desc, 78+=long_desc
SAMPLE_ORDER_LINES = [
    "00001 A000    0 Cholera due to Vibrio cholerae 01, biovar cholerae                 Cholera due to Vibrio cholerae 01, biovar cholerae\n",
    "00002 A001    0 Cholera due to Vibrio cholerae 01, biovar eltor                    Cholera due to Vibrio cholerae 01, biovar eltor\n",
    "00003 A009    0 Cholera, unspecified                                                Cholera, unspecified\n",
    "00004 A01     1 Typhoid and paratyphoid fevers                                      Typhoid and paratyphoid fevers\n",
    "00005 R059    0 Cough, unspecified                                                  Cough, unspecified\n",
]


def _build_mock_zip(lines: list[str]) -> bytes:
    """Create an in-memory ZIP file containing icd10cm_order_2026.txt."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        content = "".join(lines)
        zf.writestr("icd10cm_order_2026.txt", content)
    return buf.getvalue()


@pytest.fixture
def mock_httpx_response():
    """Mock httpx response with sample ICD-10 ZIP data."""
    zip_bytes = _build_mock_zip(SAMPLE_ORDER_LINES)
    response = MagicMock()
    response.status_code = 200
    response.content = zip_bytes
    response.raise_for_status = MagicMock()
    return response


class TestICD10Fetcher:
    """ICD-10-CM fetcher parses CMS fixed-width order file."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, mock_httpx_response):
        """fetch() returns a list of dicts."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        assert isinstance(result, list)
        assert all(isinstance(item, dict) for item in result)

    @pytest.mark.asyncio
    async def test_fetch_skips_header_rows(self, mock_httpx_response):
        """Header rows (header_flag=1) are excluded from results."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        # Line 4 is a header (flag=1), so only 4 records returned
        assert len(result) == 4
        codes = [r["metadata"]["code"] for r in result]
        assert "A01" not in codes  # header excluded

    @pytest.mark.asyncio
    async def test_fetch_content_format(self, mock_httpx_response):
        """Content is formatted as 'CODE - Long Description'."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        first = result[0]
        assert first["content"].startswith("A00.0 - ")
        assert "Cholera due to Vibrio cholerae 01, biovar cholerae" in first["content"]

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_required_fields(self, mock_httpx_response):
        """Each record has pack_name, code, and category in metadata."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "icd10"
            assert "code" in record["metadata"]
            assert "category" in record["metadata"]

    @pytest.mark.asyncio
    async def test_fetch_handles_download_error_gracefully(self):
        """Returns empty list on HTTP error."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=Exception("Network error"))
            result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_code_has_dot_format(self, mock_httpx_response):
        """Codes longer than 3 chars have a dot after position 3."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        # A000 becomes A00.0, A009 becomes A00.9, R059 becomes R05.9
        codes = [r["metadata"]["code"] for r in result]
        assert "A00.0" in codes
        assert "A00.9" in codes
        assert "R05.9" in codes

    @pytest.mark.asyncio
    async def test_fetch_category_is_first_three_chars(self, mock_httpx_response):
        """Category is the first 3 characters of the code."""
        fetcher = ICD10Fetcher()
        with patch("app.features.agents.reference.fetchers.icd10.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        for record in result:
            code = record["metadata"]["code"]
            category = record["metadata"]["category"]
            assert category == code[:3]
