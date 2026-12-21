"""Tests for OpenStax fetcher — reads from static JSON data file."""

import json
import pytest

from app.features.agents.reference.fetchers.openstax import OpenStaxFetcher


SAMPLE_DATA = [
    {
        "slug": "biology-2e",
        "title": "Biology 2e",
        "chapters": [
            {
                "number": 1,
                "title": "The Study of Life",
                "sections": [
                    "The Science of Biology",
                    "Themes and Concepts of Biology",
                ],
            },
        ],
    }
]


@pytest.fixture
def tmp_data_file(tmp_path):
    data_file = tmp_path / "openstax_books.json"
    data_file.write_text(json.dumps(SAMPLE_DATA))
    return data_file


class TestOpenStaxFetcher:
    """OpenStax fetcher reads from static JSON."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, tmp_data_file):
        fetcher = OpenStaxFetcher(data_file=tmp_data_file, target_books=["biology-2e"])
        result = await fetcher.fetch()
        assert isinstance(result, list)
        # 1 chapter + 2 sections = 3 records
        assert len(result) == 3

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, tmp_data_file):
        fetcher = OpenStaxFetcher(data_file=tmp_data_file, target_books=["biology-2e"])
        result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "openstax"

    @pytest.mark.asyncio
    async def test_fetch_content_includes_book_and_chapter(self, tmp_data_file):
        fetcher = OpenStaxFetcher(data_file=tmp_data_file, target_books=["biology-2e"])
        result = await fetcher.fetch()
        assert any("Biology 2e" in r["content"] for r in result)

    @pytest.mark.asyncio
    async def test_fetch_handles_missing_file(self, tmp_path):
        fetcher = OpenStaxFetcher(data_file=tmp_path / "nonexistent.json")
        result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_book_slug(self, tmp_data_file):
        fetcher = OpenStaxFetcher(data_file=tmp_data_file, target_books=["biology-2e"])
        result = await fetcher.fetch()
        assert result[0]["metadata"]["book_slug"] == "biology-2e"
