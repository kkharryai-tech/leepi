"""Tests for LOINC reference pack fetcher.

Verifies JSON data file parsing, content formatting, metadata structure,
and graceful degradation. No external calls needed — reads local file.
"""

import json
import pytest
from pathlib import Path
from unittest.mock import patch

from app.features.agents.reference.fetchers.loinc import LOINCFetcher


# =============================================================================
# Sample LOINC data
# =============================================================================

SAMPLE_LOINC_DATA = [
    {
        "loinc_num": "2345-7",
        "component": "Glucose",
        "property": "MCnc",
        "system": "Ser/Plas",
        "long_common_name": "Glucose [Mass/volume] in Serum or Plasma",
    },
    {
        "loinc_num": "2160-0",
        "component": "Creatinine",
        "property": "MCnc",
        "system": "Ser/Plas",
        "long_common_name": "Creatinine [Mass/volume] in Serum or Plasma",
    },
    {
        "loinc_num": "718-7",
        "component": "Hemoglobin",
        "property": "MCnc",
        "system": "Bld",
        "long_common_name": "Hemoglobin [Mass/volume] in Blood",
    },
    {
        "loinc_num": "4548-4",
        "component": "Hemoglobin A1c",
        "property": "MFr",
        "system": "Bld",
        "long_common_name": "Hemoglobin A1c/Hemoglobin.total in Blood",
    },
]


@pytest.fixture
def tmp_loinc_file(tmp_path):
    """Create a temporary LOINC JSON data file."""
    data_file = tmp_path / "loinc_test.json"
    data_file.write_text(json.dumps(SAMPLE_LOINC_DATA), encoding="utf-8")
    return data_file


@pytest.fixture
def tmp_empty_file(tmp_path):
    """Create a temporary empty JSON file."""
    data_file = tmp_path / "loinc_empty.json"
    data_file.write_text("[]", encoding="utf-8")
    return data_file


@pytest.fixture
def tmp_malformed_file(tmp_path):
    """Create a temporary malformed JSON file."""
    data_file = tmp_path / "loinc_bad.json"
    data_file.write_text("{not valid json!!!", encoding="utf-8")
    return data_file


# =============================================================================
# Init Tests
# =============================================================================


class TestLOINCFetcherInit:
    """Initialization and configuration."""

    def test_pack_name_is_loinc(self):
        """Pack name is 'loinc'."""
        fetcher = LOINCFetcher()
        assert fetcher.pack_name == "loinc"

    def test_custom_data_file_accepted(self, tmp_loinc_file):
        """Custom data file path overrides default."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        assert fetcher._data_file == tmp_loinc_file

    def test_default_data_file_is_path(self):
        """Default data file is a Path object."""
        fetcher = LOINCFetcher()
        assert isinstance(fetcher._data_file, Path)


# =============================================================================
# Fetch Tests
# =============================================================================


class TestLOINCFetcherFetch:
    """End-to-end fetch with temporary data files."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_loinc_file):
        """fetch() returns a list of dicts."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert all(isinstance(item, dict) for item in result)

    @pytest.mark.asyncio
    async def test_fetch_returns_correct_count(self, tmp_loinc_file):
        """fetch() returns one record per valid JSON entry."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        assert len(result) == 4

    @pytest.mark.asyncio
    async def test_each_record_has_content_and_metadata(self, tmp_loinc_file):
        """Each record has 'content' and 'metadata' keys."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        for record in result:
            assert "content" in record
            assert "metadata" in record
            assert isinstance(record["content"], str)
            assert isinstance(record["metadata"], dict)

    @pytest.mark.asyncio
    async def test_metadata_has_pack_name(self, tmp_loinc_file):
        """Metadata includes pack_name='loinc'."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "loinc"

    @pytest.mark.asyncio
    async def test_metadata_has_loinc_num(self, tmp_loinc_file):
        """Metadata includes loinc_num."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        loinc_nums = [r["metadata"]["loinc_num"] for r in result]
        assert "2345-7" in loinc_nums
        assert "2160-0" in loinc_nums
        assert "718-7" in loinc_nums

    @pytest.mark.asyncio
    async def test_metadata_has_component(self, tmp_loinc_file):
        """Metadata includes component (analyte name)."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        components = [r["metadata"]["component"] for r in result]
        assert "Glucose" in components
        assert "Creatinine" in components
        assert "Hemoglobin" in components

    @pytest.mark.asyncio
    async def test_metadata_has_system(self, tmp_loinc_file):
        """Metadata includes system (specimen type)."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        systems = {r["metadata"]["system"] for r in result}
        assert "Ser/Plas" in systems
        assert "Bld" in systems

    @pytest.mark.asyncio
    async def test_metadata_has_property(self, tmp_loinc_file):
        """Metadata includes property (measurement type)."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        properties = {r["metadata"]["property"] for r in result}
        assert "MCnc" in properties
        assert "MFr" in properties

    @pytest.mark.asyncio
    async def test_content_includes_loinc_num_and_name(self, tmp_loinc_file):
        """Content includes both LOINC number and long common name."""
        fetcher = LOINCFetcher(data_file=tmp_loinc_file)
        result = await fetcher.fetch()
        first = result[0]
        assert "2345-7" in first["content"]
        assert "Glucose [Mass/volume] in Serum or Plasma" in first["content"]

    @pytest.mark.asyncio
    async def test_missing_file_returns_empty_list(self, tmp_path):
        """Returns [] if data file does not exist."""
        fetcher = LOINCFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_malformed_json_returns_empty_list(self, tmp_malformed_file):
        """Returns [] if JSON is invalid."""
        fetcher = LOINCFetcher(data_file=tmp_malformed_file)
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_empty_data_returns_empty_list(self, tmp_empty_file):
        """Returns [] if JSON array is empty."""
        fetcher = LOINCFetcher(data_file=tmp_empty_file)
        result = await fetcher.fetch()
        assert result == []


# =============================================================================
# Parsing Tests
# =============================================================================


class TestLOINCFetcherParsing:
    """Direct parsing method tests."""

    def test_parse_entry_valid(self):
        """Valid LOINC entry is parsed correctly."""
        fetcher = LOINCFetcher()
        entry = SAMPLE_LOINC_DATA[0]
        result = fetcher._parse_entry(entry)
        assert result is not None
        assert result["metadata"]["loinc_num"] == "2345-7"
        assert result["metadata"]["component"] == "Glucose"
        assert result["metadata"]["system"] == "Ser/Plas"
        assert result["metadata"]["property"] == "MCnc"
        assert "Glucose [Mass/volume]" in result["metadata"]["long_common_name"]

    def test_parse_entry_missing_loinc_num(self):
        """Entry without loinc_num returns None."""
        fetcher = LOINCFetcher()
        entry = {"component": "Glucose", "long_common_name": "Test"}
        assert fetcher._parse_entry(entry) is None

    def test_parse_entry_missing_long_name(self):
        """Entry without long_common_name returns None."""
        fetcher = LOINCFetcher()
        entry = {"loinc_num": "2345-7", "component": "Glucose"}
        assert fetcher._parse_entry(entry) is None

    def test_parse_entry_empty_loinc_num(self):
        """Entry with empty loinc_num returns None."""
        fetcher = LOINCFetcher()
        entry = {"loinc_num": "", "component": "Glucose", "long_common_name": "Test"}
        assert fetcher._parse_entry(entry) is None

    def test_parse_entry_optional_fields_default_empty(self):
        """Missing optional fields default to empty string."""
        fetcher = LOINCFetcher()
        entry = {
            "loinc_num": "9999-9",
            "long_common_name": "Test lab code",
        }
        result = fetcher._parse_entry(entry)
        assert result is not None
        assert result["metadata"]["component"] == ""
        assert result["metadata"]["system"] == ""
        assert result["metadata"]["property"] == ""

    def test_parse_entry_long_name_truncated(self):
        """Long names in metadata are truncated to 255 chars."""
        fetcher = LOINCFetcher()
        entry = {
            "loinc_num": "9999-9",
            "component": "Test",
            "long_common_name": "A" * 300,
        }
        result = fetcher._parse_entry(entry)
        assert len(result["metadata"]["long_common_name"]) == 255


# =============================================================================
# Integration with actual data file
# =============================================================================


class TestLOINCFetcherWithDataFile:
    """Test with the actual loinc_top_2000.json data file."""

    @pytest.mark.asyncio
    async def test_actual_data_file_parses_successfully(self):
        """The shipped loinc_top_2000.json file parses without error."""
        fetcher = LOINCFetcher()  # uses default data file
        if not fetcher._data_file.exists():
            pytest.skip("loinc_top_2000.json not found")
        result = await fetcher.fetch()
        assert len(result) > 0
        # All records should have required metadata
        for record in result:
            assert record["metadata"]["pack_name"] == "loinc"
            assert record["metadata"]["loinc_num"]
            assert record["content"]
