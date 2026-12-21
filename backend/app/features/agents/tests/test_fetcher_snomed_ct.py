"""Tests for SNOMED CT reference pack fetcher.

Verifies RF2 ZIP parsing, Description file detection, line-level parsing,
content/metadata structure, and graceful degradation. All HTTP calls mocked.
"""

import io
import zipfile
import pytest
from unittest.mock import MagicMock, patch

from app.features.agents.reference.fetchers.snomed_ct import SNOMEDCTFetcher


# =============================================================================
# Sample RF2 data — tab-separated Description file format
# Columns: id  effectiveTime  active  moduleId  conceptId  languageCode
#          typeId  term  caseSignificanceId
# =============================================================================

# Fully Specified Name type ID
FSN_TYPE = "900000000000003001"
# Synonym type ID (should be skipped)
SYN_TYPE = "900000000000013009"

SAMPLE_HEADER = (
    "id\teffectiveTime\tactive\tmoduleId\tconceptId\t"
    "languageCode\ttypeId\tterm\tcaseSignificanceId\n"
)

SAMPLE_LINES = [
    # Active FSN — disorder
    f"101\t20240101\t1\t900000000000207008\t44054006\ten\t{FSN_TYPE}\t"
    f"Diabetes mellitus type 2 (disorder)\t900000000000448009\n",
    # Active FSN — substance
    f"102\t20240101\t1\t900000000000207008\t387362001\ten\t{FSN_TYPE}\t"
    f"Metformin (substance)\t900000000000448009\n",
    # Active FSN — procedure
    f"103\t20240101\t1\t900000000000207008\t71388002\ten\t{FSN_TYPE}\t"
    f"Endoscopy (procedure)\t900000000000448009\n",
    # Inactive FSN (active=0) — should be skipped
    f"104\t20240101\t0\t900000000000207008\t99999999\ten\t{FSN_TYPE}\t"
    f"Retired concept (disorder)\t900000000000448009\n",
    # Active synonym (not FSN) — should be skipped
    f"105\t20240101\t1\t900000000000207008\t44054006\ten\t{SYN_TYPE}\t"
    f"Type 2 diabetes\t900000000000448009\n",
    # Active FSN — no semantic tag (no parentheses)
    f"106\t20240101\t1\t900000000000207008\t12345678\ten\t{FSN_TYPE}\t"
    f"Plain concept without tag\t900000000000448009\n",
]


def _build_mock_zip(
    desc_filename: str = "SnomedCT_USEdition/sct2_Description_Full-en_US1000124_20240301.txt",
    lines: list[str] | None = None,
) -> bytes:
    """Create an in-memory ZIP containing a Description file."""
    buf = io.BytesIO()
    content = SAMPLE_HEADER + "".join(lines or SAMPLE_LINES)
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(desc_filename, content)
    return buf.getvalue()


@pytest.fixture
def mock_httpx_response():
    """Mock httpx response with sample RF2 ZIP data."""
    zip_bytes = _build_mock_zip()
    response = MagicMock()
    response.status_code = 200
    response.content = zip_bytes
    response.raise_for_status = MagicMock()
    return response


# =============================================================================
# Init Tests
# =============================================================================


class TestSNOMEDCTFetcherInit:
    """Initialization and configuration."""

    def test_pack_name_is_snomed_ct(self):
        """Pack name is 'snomed_ct'."""
        fetcher = SNOMEDCTFetcher()
        assert fetcher.pack_name == "snomed_ct"

    def test_custom_url_accepted(self):
        """Custom URL overrides default."""
        fetcher = SNOMEDCTFetcher(url="https://example.com/custom.zip")
        assert fetcher._url == "https://example.com/custom.zip"

    def test_custom_max_concepts(self):
        """Max concepts is configurable."""
        fetcher = SNOMEDCTFetcher(max_concepts=100)
        assert fetcher._max_concepts == 100


# =============================================================================
# Fetch Tests
# =============================================================================


class TestSNOMEDCTFetcherFetch:
    """End-to-end fetch with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, mock_httpx_response):
        """fetch() returns a list of dicts."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        assert isinstance(result, list)
        assert all(isinstance(item, dict) for item in result)

    @pytest.mark.asyncio
    async def test_fetch_returns_only_active_fsn(self, mock_httpx_response):
        """Only active Fully Specified Names are returned."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        # 3 active FSNs with tags + 1 FSN without tag = 4 records
        # Inactive FSN (line 4) and synonym (line 5) skipped
        assert len(result) == 4

    @pytest.mark.asyncio
    async def test_each_record_has_content_and_metadata(self, mock_httpx_response):
        """Each record has 'content' and 'metadata' keys."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        for record in result:
            assert "content" in record
            assert "metadata" in record
            assert isinstance(record["content"], str)
            assert isinstance(record["metadata"], dict)

    @pytest.mark.asyncio
    async def test_metadata_has_pack_name(self, mock_httpx_response):
        """Metadata includes pack_name='snomed_ct'."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "snomed_ct"

    @pytest.mark.asyncio
    async def test_metadata_has_concept_id(self, mock_httpx_response):
        """Metadata includes SNOMED CT concept_id."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        concept_ids = [r["metadata"]["concept_id"] for r in result]
        assert "44054006" in concept_ids
        assert "387362001" in concept_ids

    @pytest.mark.asyncio
    async def test_metadata_has_semantic_tag(self, mock_httpx_response):
        """Metadata includes semantic_tag extracted from FSN parentheses."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        tags = {r["metadata"]["concept_id"]: r["metadata"]["semantic_tag"] for r in result}
        assert tags["44054006"] == "disorder"
        assert tags["387362001"] == "substance"
        assert tags["71388002"] == "procedure"

    @pytest.mark.asyncio
    async def test_content_includes_full_term(self, mock_httpx_response):
        """Content includes the full FSN term text."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_httpx_response)
            result = await fetcher.fetch()
        contents = [r["content"] for r in result]
        assert any("Diabetes mellitus type 2 (disorder)" in c for c in contents)
        assert any("Metformin (substance)" in c for c in contents)

    @pytest.mark.asyncio
    async def test_network_error_returns_empty_list(self):
        """Returns [] on HTTP download failure."""
        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=Exception("Network error"))
            result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_empty_zip_returns_empty_list(self):
        """Returns [] if ZIP has no Description file."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("README.txt", "nothing useful here")
        response = MagicMock()
        response.content = buf.getvalue()
        response.raise_for_status = MagicMock()

        fetcher = SNOMEDCTFetcher()
        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=response)
            result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_max_concepts_limits_output(self):
        """max_concepts parameter caps the number of records."""
        fetcher = SNOMEDCTFetcher(max_concepts=2)
        zip_bytes = _build_mock_zip()
        response = MagicMock()
        response.content = zip_bytes
        response.raise_for_status = MagicMock()

        with patch("app.features.agents.reference.fetchers.snomed_ct.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=response)
            result = await fetcher.fetch()
        assert len(result) == 2


# =============================================================================
# Parsing Tests
# =============================================================================


class TestSNOMEDCTFetcherParsing:
    """Direct parsing method tests."""

    def test_parse_description_line_active_fsn(self):
        """Active FSN line is parsed correctly."""
        fetcher = SNOMEDCTFetcher()
        line = (
            f"101\t20240101\t1\t900000000000207008\t44054006\t"
            f"en\t{FSN_TYPE}\tDiabetes mellitus type 2 (disorder)\t"
            f"900000000000448009"
        )
        result = fetcher._parse_description_line(line)
        assert result is not None
        assert result["metadata"]["concept_id"] == "44054006"
        assert result["metadata"]["semantic_tag"] == "disorder"
        assert "Diabetes mellitus type 2" in result["content"]

    def test_parse_skips_inactive_concepts(self):
        """Inactive concepts (active=0) return None."""
        fetcher = SNOMEDCTFetcher()
        line = (
            f"104\t20240101\t0\t900000000000207008\t99999999\t"
            f"en\t{FSN_TYPE}\tRetired concept (disorder)\t"
            f"900000000000448009"
        )
        assert fetcher._parse_description_line(line) is None

    def test_parse_skips_synonyms(self):
        """Synonyms (non-FSN typeId) return None."""
        fetcher = SNOMEDCTFetcher()
        line = (
            f"105\t20240101\t1\t900000000000207008\t44054006\t"
            f"en\t{SYN_TYPE}\tType 2 diabetes\t"
            f"900000000000448009"
        )
        assert fetcher._parse_description_line(line) is None

    def test_parse_handles_no_semantic_tag(self):
        """FSN without parentheses gets empty semantic_tag."""
        fetcher = SNOMEDCTFetcher()
        line = (
            f"106\t20240101\t1\t900000000000207008\t12345678\t"
            f"en\t{FSN_TYPE}\tPlain concept without tag\t"
            f"900000000000448009"
        )
        result = fetcher._parse_description_line(line)
        assert result is not None
        assert result["metadata"]["semantic_tag"] == ""

    def test_parse_empty_line_returns_none(self):
        """Empty line returns None."""
        fetcher = SNOMEDCTFetcher()
        assert fetcher._parse_description_line("") is None

    def test_parse_malformed_line_returns_none(self):
        """Line with too few columns returns None."""
        fetcher = SNOMEDCTFetcher()
        assert fetcher._parse_description_line("col1\tcol2\tcol3") is None

    def test_find_description_file_full_path(self):
        """Finds Description file by sct2_Description_Full-en pattern."""
        fetcher = SNOMEDCTFetcher()
        zip_bytes = _build_mock_zip()
        with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
            found = fetcher._find_description_file(zf)
        assert found is not None
        assert "Description" in found

    def test_find_description_file_fallback(self):
        """Falls back to any file with 'Description' in name."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("SomePrefix/Description_alt.txt", SAMPLE_HEADER)
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
            fetcher = SNOMEDCTFetcher()
            found = fetcher._find_description_file(zf)
        assert found is not None

    def test_find_description_file_not_found(self):
        """Returns None if no Description file in ZIP."""
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("README.txt", "nothing")
        with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as zf:
            fetcher = SNOMEDCTFetcher()
            found = fetcher._find_description_file(zf)
        assert found is None

    def test_parse_handles_utf8_descriptions(self):
        """UTF-8 characters in terms are preserved."""
        fetcher = SNOMEDCTFetcher()
        line = (
            f"201\t20240101\t1\t900000000000207008\t55555555\t"
            f"en\t{FSN_TYPE}\tSjögren syndrome (disorder)\t"
            f"900000000000448009"
        )
        result = fetcher._parse_description_line(line)
        assert result is not None
        assert "Sjögren" in result["content"]
