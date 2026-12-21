"""Tests for State Disclosures fetcher."""

import json
import pytest
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.features.agents.reference.fetchers.state_disclosures import StateDisclosuresFetcher


SAMPLE_DATA = [
    {"state": "California", "disclosure_type": "Natural Hazard", "requirement": "Must disclose flood zones.", "mandatory": True},
    {"state": "Texas", "disclosure_type": "Property Condition", "requirement": "Must disclose known defects.", "mandatory": True},
]


@pytest.fixture
def tmp_data_file(tmp_path):
    data_file = tmp_path / "state_disclosures.json"
    data_file.write_text(json.dumps(SAMPLE_DATA))
    return data_file


class TestStateDisclosuresFetcher:
    """State disclosures fetcher reads from static JSON."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_data_file):
        fetcher = StateDisclosuresFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, tmp_data_file):
        fetcher = StateDisclosuresFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "state_disclosures"

    @pytest.mark.asyncio
    async def test_fetch_content_format(self, tmp_data_file):
        fetcher = StateDisclosuresFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert "California: Natural Hazard" in result[0]["content"]

    @pytest.mark.asyncio
    async def test_fetch_handles_missing_file(self, tmp_path):
        fetcher = StateDisclosuresFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_state_and_type(self, tmp_data_file):
        fetcher = StateDisclosuresFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert result[0]["metadata"]["state"] == "California"
        assert result[0]["metadata"]["disclosure_type"] == "Natural Hazard"
