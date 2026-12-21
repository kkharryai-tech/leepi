"""Tests for RxNorm reference pack fetcher.

Verifies RxNav REST API consumption, concept parsing, term type iteration,
content/metadata structure, and graceful degradation. All HTTP calls mocked.
"""

import pytest
from unittest.mock import MagicMock, patch

from app.features.agents.reference.fetchers.rxnorm import RxNormFetcher, TERM_TYPES


# =============================================================================
# Sample RxNav API responses
# =============================================================================

SAMPLE_SBD_RESPONSE = {
    "minConceptGroup": {
        "minConcept": [
            {"rxcui": "861004", "name": "Metformin 500 MG Oral Tablet [Glucophage]"},
            {"rxcui": "197361", "name": "Amoxicillin 500 MG Oral Capsule [Amoxil]"},
        ]
    }
}

SAMPLE_SCD_RESPONSE = {
    "minConceptGroup": {
        "minConcept": [
            {"rxcui": "860975", "name": "Metformin 500 MG Oral Tablet"},
            {"rxcui": "308182", "name": "Amoxicillin 500 MG Oral Capsule"},
            {"rxcui": "312961", "name": "Lisinopril 10 MG Oral Tablet"},
        ]
    }
}

SAMPLE_EMPTY_RESPONSE = {"minConceptGroup": {"minConcept": []}}

SAMPLE_MISSING_KEY_RESPONSE = {"minConceptGroup": {}}


def _make_httpx_response(json_data: dict, status_code: int = 200) -> MagicMock:
    """Create a mock httpx response with JSON data."""
    response = MagicMock()
    response.status_code = status_code
    response.json.return_value = json_data
    return response


# =============================================================================
# Init Tests
# =============================================================================


class TestRxNormFetcherInit:
    """Initialization and configuration."""

    def test_pack_name_is_rxnorm(self):
        """Pack name is 'rxnorm'."""
        fetcher = RxNormFetcher()
        assert fetcher.pack_name == "rxnorm"

    def test_custom_base_url_accepted(self):
        """Custom base URL overrides default."""
        fetcher = RxNormFetcher(base_url="https://custom.api.com/REST")
        assert fetcher._base_url == "https://custom.api.com/REST"

    def test_term_types_defined(self):
        """Module-level TERM_TYPES has expected values."""
        assert "SBD" in TERM_TYPES
        assert "SCD" in TERM_TYPES
        assert "GPCK" in TERM_TYPES
        assert "BPCK" in TERM_TYPES


# =============================================================================
# Fetch Tests
# =============================================================================


class TestRxNormFetcherFetch:
    """End-to-end fetch with mocked HTTP."""

    @pytest.mark.asyncio
    async def test_fetch_returns_list_of_dicts(self):
        """fetch() returns a list of dicts."""
        fetcher = RxNormFetcher()
        responses = {
            "SBD": _make_httpx_response(SAMPLE_SBD_RESPONSE),
            "SCD": _make_httpx_response(SAMPLE_SCD_RESPONSE),
            "GPCK": _make_httpx_response(SAMPLE_EMPTY_RESPONSE),
            "BPCK": _make_httpx_response(SAMPLE_EMPTY_RESPONSE),
        }

        def side_effect(url, **kwargs):
            for tty, resp in responses.items():
                if f"tty={tty}" in url:
                    return resp
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        assert isinstance(result, list)
        assert all(isinstance(item, dict) for item in result)

    @pytest.mark.asyncio
    async def test_fetch_merges_all_term_types(self):
        """Results from all term types are merged into one list."""
        fetcher = RxNormFetcher()
        responses = {
            "SBD": _make_httpx_response(SAMPLE_SBD_RESPONSE),
            "SCD": _make_httpx_response(SAMPLE_SCD_RESPONSE),
            "GPCK": _make_httpx_response(SAMPLE_EMPTY_RESPONSE),
            "BPCK": _make_httpx_response(SAMPLE_EMPTY_RESPONSE),
        }

        def side_effect(url, **kwargs):
            for tty, resp in responses.items():
                if f"tty={tty}" in url:
                    return resp
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        # 2 SBD + 3 SCD + 0 GPCK + 0 BPCK = 5 total
        assert len(result) == 5

    @pytest.mark.asyncio
    async def test_each_record_has_content_and_metadata(self):
        """Each record has 'content' and 'metadata' keys."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        for record in result:
            assert "content" in record
            assert "metadata" in record

    @pytest.mark.asyncio
    async def test_metadata_has_pack_name(self):
        """Metadata includes pack_name='rxnorm'."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        for record in result:
            assert record["metadata"]["pack_name"] == "rxnorm"

    @pytest.mark.asyncio
    async def test_metadata_has_rxcui(self):
        """Metadata includes rxcui from API response."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        rxcuis = [r["metadata"]["rxcui"] for r in result]
        assert "861004" in rxcuis
        assert "197361" in rxcuis

    @pytest.mark.asyncio
    async def test_metadata_has_term_type(self):
        """Metadata includes term_type (SBD, SCD, etc.)."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            if "tty=SCD" in url:
                return _make_httpx_response(SAMPLE_SCD_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        term_types = {r["metadata"]["term_type"] for r in result}
        assert "SBD" in term_types
        assert "SCD" in term_types

    @pytest.mark.asyncio
    async def test_content_includes_drug_name(self):
        """Content includes the full drug name."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        contents = [r["content"] for r in result]
        assert any("Metformin 500 MG" in c for c in contents)
        assert any("Glucophage" in c for c in contents)

    @pytest.mark.asyncio
    async def test_api_error_returns_partial_results(self):
        """HTTP error for one term type doesn't block others."""
        fetcher = RxNormFetcher()
        call_count = 0

        def side_effect(url, **kwargs):
            nonlocal call_count
            call_count += 1
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            if "tty=SCD" in url:
                raise Exception("Connection timeout")
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        # SBD succeeds (2 records), SCD fails, GPCK/BPCK empty
        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_all_term_types_fail_returns_empty(self):
        """Returns [] when all API calls fail."""
        fetcher = RxNormFetcher()

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=Exception("Server down"))
            result = await fetcher.fetch()

        assert result == []

    @pytest.mark.asyncio
    async def test_non_200_status_skips_term_type(self):
        """Non-200 status code for a term type skips it gracefully."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_SBD_RESPONSE)
            if "tty=SCD" in url:
                return _make_httpx_response({}, status_code=500)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        assert len(result) == 2  # Only SBD results

    @pytest.mark.asyncio
    async def test_missing_minconcept_key_handled(self):
        """Missing minConcept key in response is handled gracefully."""
        fetcher = RxNormFetcher()

        def side_effect(url, **kwargs):
            if "tty=SBD" in url:
                return _make_httpx_response(SAMPLE_MISSING_KEY_RESPONSE)
            return _make_httpx_response(SAMPLE_EMPTY_RESPONSE)

        with patch("app.features.agents.reference.fetchers.rxnorm.httpx") as mock_httpx:
            mock_httpx.get = MagicMock(side_effect=side_effect)
            result = await fetcher.fetch()

        assert result == []


# =============================================================================
# Parsing Tests
# =============================================================================


class TestRxNormFetcherParsing:
    """Direct parsing method tests."""

    def test_parse_concept_valid(self):
        """Valid concept is parsed correctly."""
        fetcher = RxNormFetcher()
        item = {"rxcui": "861004", "name": "Metformin 500 MG Oral Tablet [Glucophage]"}
        result = fetcher._parse_concept(item, "SBD")
        assert result is not None
        assert result["metadata"]["rxcui"] == "861004"
        assert result["metadata"]["term_type"] == "SBD"
        assert "Metformin" in result["content"]

    def test_parse_concept_missing_rxcui(self):
        """Concept without rxcui returns None."""
        fetcher = RxNormFetcher()
        item = {"rxcui": "", "name": "Some Drug"}
        assert fetcher._parse_concept(item, "SBD") is None

    def test_parse_concept_missing_name(self):
        """Concept without name returns None."""
        fetcher = RxNormFetcher()
        item = {"rxcui": "12345", "name": ""}
        assert fetcher._parse_concept(item, "SCD") is None

    def test_parse_concept_missing_keys(self):
        """Concept with missing keys returns None."""
        fetcher = RxNormFetcher()
        assert fetcher._parse_concept({}, "SBD") is None

    def test_parse_concept_strips_whitespace(self):
        """Whitespace in rxcui and name is stripped."""
        fetcher = RxNormFetcher()
        item = {"rxcui": "  861004  ", "name": "  Metformin 500 MG  "}
        result = fetcher._parse_concept(item, "SBD")
        assert result["metadata"]["rxcui"] == "861004"
        assert result["content"].strip() == "Metformin 500 MG"

    def test_parse_concept_name_truncated_in_metadata(self):
        """Long drug names are truncated to 255 chars in metadata."""
        fetcher = RxNormFetcher()
        long_name = "A" * 300
        item = {"rxcui": "99999", "name": long_name}
        result = fetcher._parse_concept(item, "SCD")
        assert len(result["metadata"]["name"]) == 255
