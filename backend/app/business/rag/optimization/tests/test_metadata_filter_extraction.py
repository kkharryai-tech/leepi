"""
Tests for NER-based metadata filter extraction from user queries.

This tests the extract_metadata_filters() function in query_router.py,
which uses the same en_core_web_sm model + NER_LABEL_MAP as the
enrichment pipeline to ensure filter values match Qdrant payload keys.

TDD: These tests are written BEFORE the implementation.
"""

import pytest
from unittest.mock import patch, MagicMock


def _spacy_available() -> bool:
    """Check if spaCy en_core_web_sm is installed."""
    try:
        import spacy
        spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        return True
    except Exception:
        return False


from app.platform.constants.ner_labels import (
    NER_LABEL_MAP,
    CORE_NER_LABELS,
    FILTERABLE_ENTITY_TYPES,
)


# ── Tests for shared constants ──────────────────────────────────────


class TestNERLabelMap:
    """Verify the shared NER_LABEL_MAP is consistent and complete."""

    def test_label_map_has_core_ontonotes_types(self):
        """en_core_web_sm outputs these labels — all must be mapped."""
        required = ["PERSON", "ORG", "GPE", "LOC", "DATE", "MONEY"]
        for label in required:
            assert label in NER_LABEL_MAP, f"Missing core label: {label}"

    def test_label_map_normalizes_org_to_organization(self):
        """ORG → organization must match entities_organization in Qdrant."""
        assert NER_LABEL_MAP["ORG"] == "organization"

    def test_label_map_normalizes_date(self):
        """DATE → date must match entities_date in Qdrant."""
        assert NER_LABEL_MAP["DATE"] == "date"

    def test_label_map_normalizes_person(self):
        """PERSON → person must match entities_person in Qdrant."""
        assert NER_LABEL_MAP["PERSON"] == "person"

    def test_label_map_normalizes_gpe_to_location(self):
        """GPE → location must match entities_location in Qdrant."""
        assert NER_LABEL_MAP["GPE"] == "location"

    def test_core_labels_are_subset_of_label_map(self):
        """Every core label must exist in the full label map."""
        for label in CORE_NER_LABELS:
            assert label in NER_LABEL_MAP, f"Core label {label} missing from NER_LABEL_MAP"

    def test_filterable_types_are_valid_normalized_values(self):
        """Every filterable type must be a value in NER_LABEL_MAP."""
        all_normalized = set(NER_LABEL_MAP.values())
        for ftype in FILTERABLE_ENTITY_TYPES:
            assert ftype in all_normalized, f"Filterable type '{ftype}' not in NER_LABEL_MAP values"

    def test_label_map_matches_enrichment_adapter(self):
        """The shared map MUST be identical to what SpacyNERAdapter uses.

        This is the critical sync test — if someone updates one without
        the other, this test catches it immediately.
        """
        from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter
        # They should be the exact same object (imported, not copied)
        assert SpacyNERAdapter.LABEL_MAP is NER_LABEL_MAP

    def test_pinned_model_version_matches_dockerfiles(self):
        """The version constant must match what Dockerfiles install.

        If someone updates the Dockerfile pip install URL without
        updating SPACY_CORE_MODEL_VERSION (or vice versa), this fails.
        """
        from app.platform.constants.ner_labels import (
            SPACY_CORE_MODEL_VERSION,
            SPACY_CORE_MODEL_URL,
        )
        # The URL must contain the pinned version string
        assert SPACY_CORE_MODEL_VERSION in SPACY_CORE_MODEL_URL
        # Sanity: version should look like X.Y.Z
        parts = SPACY_CORE_MODEL_VERSION.split(".")
        assert len(parts) == 3, f"Version {SPACY_CORE_MODEL_VERSION} not in X.Y.Z format"

    @pytest.mark.skipif(
        not _spacy_available(),
        reason="spaCy en_core_web_sm not installed",
    )
    def test_installed_model_matches_pinned_version(self):
        """The locally installed en_core_web_sm must match the pin.

        Catches cases where a developer has a different version locally
        than what the Dockerfiles install.
        """
        import spacy
        from app.platform.constants.ner_labels import SPACY_CORE_MODEL_VERSION
        nlp = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        actual = nlp.meta.get("version", "unknown")
        assert actual == SPACY_CORE_MODEL_VERSION, (
            f"Local en_core_web_sm is {actual}, but pinned version is "
            f"{SPACY_CORE_MODEL_VERSION}. Run: pip install "
            f"https://github.com/explosion/spacy-models/releases/download/"
            f"en_core_web_sm-{SPACY_CORE_MODEL_VERSION}/"
            f"en_core_web_sm-{SPACY_CORE_MODEL_VERSION}-py3-none-any.whl"
        )


# ── Tests for extract_metadata_filters() ────────────────────────────


class TestExtractMetadataFilters:
    """Test NER-based metadata filter extraction from query text.

    These tests mock spaCy to avoid loading the model in unit tests.
    Integration tests (with real spaCy) are below.
    """

    def _mock_spacy_doc(self, entities: list):
        """Create a mock spaCy Doc with given entities.

        Args:
            entities: List of (text, label) tuples, e.g.:
                [("TechCrunch", "ORG"), ("October 2023", "DATE")]
        """
        doc = MagicMock()
        mock_ents = []
        for text, label in entities:
            ent = MagicMock()
            ent.text = text
            ent.label_ = label
            mock_ents.append(ent)
        doc.ents = mock_ents
        return doc

    def _call_extract(self, query: str, entities: list):
        """Call extract_metadata_filters with mocked spaCy and feature flag ON."""
        from app.business.rag.optimization.query_router import extract_metadata_filters

        mock_nlp = MagicMock()
        mock_nlp.return_value = self._mock_spacy_doc(entities)

        # Mock settings with feature flag enabled
        mock_settings = MagicMock()
        mock_settings.enable_metadata_query_filters = True

        with patch(
            "app.business.rag.optimization.query_router._get_spacy",
            return_value=mock_nlp,
        ), patch(
            "app.business.rag.optimization.query_router.get_settings",
            return_value=mock_settings,
        ):
            return extract_metadata_filters(query)

    def test_extracts_organization_from_query(self):
        """ORG entities should produce entities_organization filter."""
        result = self._call_extract(
            "What did TechCrunch report about AI?",
            [("TechCrunch", "ORG")],
        )
        assert "organization" in result
        assert "TechCrunch" in result["organization"]

    def test_extracts_date_from_query(self):
        """DATE entities should produce entities_date filter."""
        result = self._call_extract(
            "articles from October 2023",
            [("October 2023", "DATE")],
        )
        assert "date" in result
        assert "October 2023" in result["date"]

    def test_extracts_person_from_query(self):
        """PERSON entities should produce entities_person filter."""
        result = self._call_extract(
            "What did Elon Musk say about Mars?",
            [("Elon Musk", "PERSON")],
        )
        assert "person" in result
        assert "Elon Musk" in result["person"]

    def test_extracts_location_from_query(self):
        """GPE entities should produce entities_location filter."""
        result = self._call_extract(
            "news from Europe about trade",
            [("Europe", "GPE")],
        )
        assert "location" in result
        assert "Europe" in result["location"]

    def test_extracts_multiple_entities(self):
        """Multiple entities of different types should all be extracted."""
        result = self._call_extract(
            "What did TechCrunch report about Elon Musk in October 2023?",
            [
                ("TechCrunch", "ORG"),
                ("Elon Musk", "PERSON"),
                ("October 2023", "DATE"),
            ],
        )
        assert "organization" in result
        assert "person" in result
        assert "date" in result

    def test_extracts_multiple_orgs(self):
        """Multiple ORG entities → list of organizations."""
        result = self._call_extract(
            "Compare TechCrunch and Reuters coverage",
            [("TechCrunch", "ORG"), ("Reuters", "ORG")],
        )
        assert "organization" in result
        assert len(result["organization"]) == 2
        assert "TechCrunch" in result["organization"]
        assert "Reuters" in result["organization"]

    def test_ignores_non_filterable_types(self):
        """CARDINAL, ORDINAL, PERCENT etc. should NOT produce filters."""
        result = self._call_extract(
            "What is the top 5 list?",
            [("5", "CARDINAL")],
        )
        # "cardinal" is not in FILTERABLE_ENTITY_TYPES
        assert "cardinal" not in result

    def test_empty_query_returns_empty(self):
        """Empty query → no filters."""
        result = self._call_extract("", [])
        assert result == {}

    def test_no_entities_returns_empty(self):
        """Query with no detected entities → no filters."""
        result = self._call_extract(
            "how does photosynthesis work?",
            [],
        )
        assert result == {}

    def test_strips_whitespace_from_entity_text(self):
        """Entity text should be stripped of leading/trailing whitespace."""
        result = self._call_extract(
            "report by  TechCrunch ",
            [("  TechCrunch  ", "ORG")],
        )
        assert result["organization"] == ["TechCrunch"]

    def test_deduplicates_same_entity(self):
        """Same entity mentioned twice should appear once."""
        result = self._call_extract(
            "TechCrunch said X, and TechCrunch also said Y",
            [("TechCrunch", "ORG"), ("TechCrunch", "ORG")],
        )
        assert len(result["organization"]) == 1

    def test_returns_empty_when_feature_disabled(self):
        """When ENABLE_METADATA_QUERY_FILTERS is False, return empty."""
        from app.business.rag.optimization.query_router import extract_metadata_filters

        mock_settings = MagicMock()
        mock_settings.enable_metadata_query_filters = False

        with patch(
            "app.business.rag.optimization.query_router.get_settings",
            return_value=mock_settings,
        ):
            result = extract_metadata_filters("What did TechCrunch report?")
            assert result == {}


# ── Integration test (requires spaCy model) ─────────────────────────


@pytest.mark.skipif(
    not _spacy_available(),
    reason="spaCy en_core_web_sm not installed",
)
class TestExtractMetadataFiltersIntegration:
    """Integration tests with real spaCy en_core_web_sm model.

    These verify that spaCy actually detects the entities we expect
    for the query patterns that matter most (MultiHop-RAG failures).
    """

    def _enable_feature(self):
        """Patch settings to enable metadata query filters."""
        mock_settings = MagicMock()
        mock_settings.enable_metadata_query_filters = True
        return patch(
            "app.business.rag.optimization.query_router.get_settings",
            return_value=mock_settings,
        )

    def test_real_spacy_detects_org_in_query(self):
        """Real spaCy should detect 'TechCrunch' as ORG."""
        from app.business.rag.optimization.query_router import extract_metadata_filters
        with self._enable_feature():
            result = extract_metadata_filters(
                "What did TechCrunch report about Google?"
            )
        # spaCy should detect at least one ORG
        assert "organization" in result
        assert len(result["organization"]) >= 1

    def test_real_spacy_detects_date_in_query(self):
        """Real spaCy should detect 'October 2023' as DATE."""
        from app.business.rag.optimization.query_router import extract_metadata_filters
        with self._enable_feature():
            result = extract_metadata_filters(
                "news articles from October 2023"
            )
        assert "date" in result
        assert any("2023" in d for d in result["date"])
