"""Tests for CFR Real Estate fetcher — reads from static JSON data file."""

import json
import pytest

from app.features.agents.reference.fetchers.cfr_real_estate import CFRRealEstateFetcher


SAMPLE_DATA = [
    {"type": "part", "identifier": "100", "label": "Part 100—Discriminatory Conduct Under the Fair Housing Act", "description": "Discriminatory Conduct Under the Fair Housing Act"},
    {"type": "section", "identifier": "100.1", "label": "§ 100.1 Purpose.", "description": "Purpose."},
    {"type": "section", "identifier": "100.5", "label": "§ 100.5 Definitions.", "description": "Definitions."},
]


@pytest.fixture
def tmp_data_file(tmp_path):
    data_file = tmp_path / "cfr_title24.json"
    data_file.write_text(json.dumps(SAMPLE_DATA))
    return data_file


class TestCFRRealEstateFetcher:
    """CFR fetcher reads from static JSON."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_data_file):
        fetcher = CFRRealEstateFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, tmp_data_file):
        fetcher = CFRRealEstateFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "cfr_real_estate"

    @pytest.mark.asyncio
    async def test_fetch_content_includes_section_text(self, tmp_data_file):
        fetcher = CFRRealEstateFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert "Fair Housing Act" in result[0]["content"]

    @pytest.mark.asyncio
    async def test_fetch_handles_missing_file(self, tmp_path):
        fetcher = CFRRealEstateFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_part_and_section(self, tmp_data_file):
        fetcher = CFRRealEstateFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        # Section "100.1" → part="100"
        section_record = [r for r in result if r["metadata"]["section"] == "100.1"][0]
        assert section_record["metadata"]["part"] == "100"
