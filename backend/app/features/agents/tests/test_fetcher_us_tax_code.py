"""Tests for US Tax Code fetcher."""

import json
import pytest
from pathlib import Path

from app.features.agents.reference.fetchers.us_tax_code import USTaxCodeFetcher


SAMPLE_DATA = [
    {"section": "61", "subtitle": "A", "title": "Gross Income Defined", "text": "Gross income means all income from whatever source derived."},
    {"section": "162", "subtitle": "A", "title": "Trade or Business Expenses", "text": "There shall be allowed as a deduction all ordinary and necessary expenses."},
]


@pytest.fixture
def tmp_data_file(tmp_path):
    data_file = tmp_path / "us_tax_code.json"
    data_file.write_text(json.dumps(SAMPLE_DATA))
    return data_file


class TestUSTaxCodeFetcher:
    """US Tax Code fetcher reads from static JSON."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_data_file):
        fetcher = USTaxCodeFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, tmp_data_file):
        fetcher = USTaxCodeFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "us_tax_code"

    @pytest.mark.asyncio
    async def test_fetch_content_includes_section_and_title(self, tmp_data_file):
        fetcher = USTaxCodeFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert "IRC Section 61" in result[0]["content"]
        assert "Gross Income Defined" in result[0]["content"]

    @pytest.mark.asyncio
    async def test_fetch_handles_missing_file(self, tmp_path):
        fetcher = USTaxCodeFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_section_number(self, tmp_data_file):
        fetcher = USTaxCodeFetcher(data_file=tmp_data_file)
        result = await fetcher.fetch()
        assert result[0]["metadata"]["section_number"] == "61"
