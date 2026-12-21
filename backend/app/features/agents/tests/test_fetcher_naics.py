"""Tests for NAICS fetcher — reads from static JSON data file."""

import json
import pytest

from app.features.agents.reference.fetchers.naics import NAICSFetcher


SAMPLE_DATA = [
    {"code": "11", "title": "Agriculture, Forestry, Fishing and Hunting"},
    {"code": "111", "title": "Crop Production"},
    {"code": "1111", "title": "Oilseed and Grain Farming"},
]


@pytest.fixture
def tmp_data_file(tmp_path):
    data_file = tmp_path / "naics_codes.json"
    data_file.write_text(json.dumps(SAMPLE_DATA))
    return data_file


class TestNAICSFetcher:
    """NAICS fetcher reads from static JSON."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_data_file):
        fetcher = NAICSFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, tmp_data_file):
        fetcher = NAICSFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "naics"

    @pytest.mark.asyncio
    async def test_fetch_content_format(self, tmp_data_file):
        fetcher = NAICSFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert result[0]["content"].startswith("11 - Agriculture")

    @pytest.mark.asyncio
    async def test_fetch_handles_missing_file(self, tmp_path):
        fetcher = NAICSFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_code_and_sector(self, tmp_data_file):
        fetcher = NAICSFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert result[0]["metadata"]["code"] == "11"
        assert result[0]["metadata"]["sector"] == "11"
