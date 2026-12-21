"""Tests for FDA drugs fetcher."""

import pytest
from unittest.mock import MagicMock, patch

from app.features.agents.reference.fetchers.fda_drugs import FDADrugsFetcher


SAMPLE_FDA_RESPONSE = {
    "results": [
        {
            "openfda": {
                "brand_name": ["Aspirin"],
                "generic_name": ["aspirin"],
                "application_number": ["NDA012345"],
            },
            "indications_and_usage": ["For temporary relief of minor aches and pains."],
            "warnings": ["Reye's syndrome warning for children."],
        },
        {
            "openfda": {
                "brand_name": ["Tylenol"],
                "generic_name": ["acetaminophen"],
                "application_number": ["NDA067890"],
            },
            "indications_and_usage": ["Temporary relief of minor aches and pains."],
            "warnings": ["Liver warning: This product contains acetaminophen."],
        },
    ]
}


@pytest.fixture
def mock_response():
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = SAMPLE_FDA_RESPONSE
    return resp


class TestFDADrugsFetcher:
    """FDA drugs fetcher parses openFDA API responses."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self, mock_response):
        fetcher = FDADrugsFetcher(max_pages=1)
        with patch("app.features.agents.reference.fetchers.fda_drugs.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_response)
            result = await fetcher.fetch()
        assert isinstance(result, list)
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_pack_name(self, mock_response):
        fetcher = FDADrugsFetcher(max_pages=1)
        with patch("app.features.agents.reference.fetchers.fda_drugs.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_response)
            result = await fetcher.fetch()
        for record in result:
            assert record["metadata"]["pack_name"] == "fda_drugs"

    @pytest.mark.asyncio
    async def test_fetch_content_includes_brand_name(self, mock_response):
        fetcher = FDADrugsFetcher(max_pages=1)
        with patch("app.features.agents.reference.fetchers.fda_drugs.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_response)
            result = await fetcher.fetch()
        assert "Aspirin" in result[0]["content"]

    @pytest.mark.asyncio
    async def test_fetch_handles_error_gracefully(self):
        fetcher = FDADrugsFetcher(max_pages=1)
        with patch("app.features.agents.reference.fetchers.fda_drugs.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=Exception("Network error"))
            result = await fetcher.fetch()
        assert result == []

    @pytest.mark.asyncio
    async def test_fetch_metadata_has_brand_and_generic(self, mock_response):
        fetcher = FDADrugsFetcher(max_pages=1)
        with patch("app.features.agents.reference.fetchers.fda_drugs.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(return_value=mock_response)
            result = await fetcher.fetch()
        assert result[0]["metadata"]["brand_name"] == "Aspirin"
        assert result[0]["metadata"]["generic_name"] == "aspirin"
