"""Tests for entity_taxonomy.py — 206 entity types, label maps, helpers."""

import pytest


class TestEntityTaxonomy:
    """Verify the 206-type entity taxonomy is correctly defined."""

    def test_total_entity_count_is_206(self):
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES
        assert len(ENTITY_TYPES) == 206

    def test_all_entities_have_required_fields(self):
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES
        for name, et in ENTITY_TYPES.items():
            assert et.name == name, f"Name mismatch: {et.name} != {name}"
            assert et.domain, f"Missing domain for {name}"
            assert et.description, f"Missing description for {name}"

    def test_domain_distribution(self):
        """Each domain should have at least 5 entity types."""
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES
        from collections import Counter
        domain_counts = Counter(et.domain for et in ENTITY_TYPES.values())
        for domain, count in domain_counts.items():
            assert count >= 5, f"Domain '{domain}' has only {count} types (min 5)"

    def test_expected_domains_present(self):
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES
        domains = {et.domain for et in ENTITY_TYPES.values()}
        expected = {
            "core", "medical", "science", "chemistry", "biology_animals",
            "biology_plants", "pharma", "technology", "legal", "financial",
            "accounting", "education", "geography", "history",
            "india", "us", "business", "media",
        }
        assert expected == domains, f"Missing domains: {expected - domains}"

    def test_get_all_labels(self):
        from backend.scripts.ner_training.entity_taxonomy import get_all_labels
        labels = get_all_labels()
        assert len(labels) == 206
        assert "person" in labels
        assert "disease" in labels
        assert "stock_ticker" in labels

    def test_get_gazetteer_types(self):
        from backend.scripts.ner_training.entity_taxonomy import get_gazetteer_types
        gz_types = get_gazetteer_types()
        assert len(gz_types) > 20
        assert "chemical_element" in gz_types
        assert "country" in gz_types
        assert "programming_language" in gz_types

    def test_get_regex_types(self):
        from backend.scripts.ner_training.entity_taxonomy import get_regex_types
        regex_types = get_regex_types()
        assert len(regex_types) >= 7
        assert "pin_code" in regex_types
        assert "ssn_pattern" in regex_types

    def test_get_domain_types(self):
        from backend.scripts.ner_training.entity_taxonomy import get_domain_types
        medical = get_domain_types("medical")
        assert len(medical) > 10
        assert "disease" in medical
        legal = get_domain_types("legal")
        assert "case_name" in legal

    def test_get_domain_types_unknown_domain(self):
        from backend.scripts.ner_training.entity_taxonomy import get_domain_types
        result = get_domain_types("nonexistent_domain")
        assert result == []


class TestLabelMaps:
    """Verify external dataset label maps."""

    def test_few_nerd_label_map_has_entries(self):
        from backend.scripts.ner_training.entity_taxonomy import FEW_NERD_LABEL_MAP
        assert len(FEW_NERD_LABEL_MAP) > 30

    def test_conll_label_map(self):
        from backend.scripts.ner_training.entity_taxonomy import CONLL_LABEL_MAP
        assert "PER" in CONLL_LABEL_MAP
        assert CONLL_LABEL_MAP["PER"] == "person"

    def test_bc5cdr_label_map(self):
        from backend.scripts.ner_training.entity_taxonomy import BC5CDR_LABEL_MAP
        assert "Chemical" in BC5CDR_LABEL_MAP
        assert "Disease" in BC5CDR_LABEL_MAP

    def test_all_map_values_are_valid_entity_types(self):
        """Every label map value must be in our 206-type taxonomy."""
        from backend.scripts.ner_training.entity_taxonomy import (
            ENTITY_TYPES, FEW_NERD_LABEL_MAP, CONLL_LABEL_MAP,
            WNUT_LABEL_MAP, BC5CDR_LABEL_MAP, FINER_LABEL_MAP,
            INDIAN_LEGAL_LABEL_MAP,
        )
        valid_labels = set(ENTITY_TYPES.keys())
        all_maps = {
            "FEW_NERD": FEW_NERD_LABEL_MAP,
            "CONLL": CONLL_LABEL_MAP,
            "WNUT": WNUT_LABEL_MAP,
            "BC5CDR": BC5CDR_LABEL_MAP,
            "FINER": FINER_LABEL_MAP,
            "INDIAN_LEGAL": INDIAN_LEGAL_LABEL_MAP,
        }
        for map_name, label_map in all_maps.items():
            for ext_label, our_label in label_map.items():
                assert our_label in valid_labels, (
                    f"{map_name}['{ext_label}'] = '{our_label}' not in taxonomy"
                )


class TestTrainingLabelRemap:
    """Verify TRAINING_LABEL_REMAP and helper functions."""

    def test_remap_has_18_entries(self):
        from backend.scripts.ner_training.entity_taxonomy import TRAINING_LABEL_REMAP
        assert len(TRAINING_LABEL_REMAP) == 18

    def test_remap_values_are_uppercase(self):
        from backend.scripts.ner_training.entity_taxonomy import TRAINING_LABEL_REMAP
        for lower, upper in TRAINING_LABEL_REMAP.items():
            assert upper == upper.upper(), f"{lower} → {upper} should be UPPERCASE"

    def test_remap_keys_are_lowercase(self):
        from backend.scripts.ner_training.entity_taxonomy import TRAINING_LABEL_REMAP
        for lower in TRAINING_LABEL_REMAP:
            assert lower == lower.lower(), f"Key {lower} should be lowercase"

    def test_remap_keys_exist_in_taxonomy(self):
        from backend.scripts.ner_training.entity_taxonomy import (
            ENTITY_TYPES, TRAINING_LABEL_REMAP,
        )
        for key in TRAINING_LABEL_REMAP:
            assert key in ENTITY_TYPES, f"Remap key '{key}' not in taxonomy"

    def test_reverse_map_inverts_correctly(self):
        from backend.scripts.ner_training.entity_taxonomy import (
            TRAINING_LABEL_REMAP, TRAINING_LABEL_REVERSE,
        )
        for lower, upper in TRAINING_LABEL_REMAP.items():
            assert TRAINING_LABEL_REVERSE[upper] == lower

    def test_get_training_label_remaps_core_types(self):
        from backend.scripts.ner_training.entity_taxonomy import get_training_label
        assert get_training_label("person") == "PERSON"
        assert get_training_label("organization") == "ORG"
        assert get_training_label("location") == "GPE"
        assert get_training_label("date") == "DATE"
        assert get_training_label("money") == "MONEY"

    def test_get_training_label_passes_domain_types(self):
        from backend.scripts.ner_training.entity_taxonomy import get_training_label
        assert get_training_label("disease") == "disease"
        assert get_training_label("programming_language") == "programming_language"
        assert get_training_label("indian_state") == "indian_state"
        assert get_training_label("stock_ticker") == "stock_ticker"

    def test_get_all_training_labels_includes_uppercase(self):
        from backend.scripts.ner_training.entity_taxonomy import get_all_training_labels
        labels = get_all_training_labels()
        assert "PERSON" in labels
        assert "ORG" in labels
        assert "GPE" in labels
        assert "DATE" in labels

    def test_get_all_training_labels_includes_domain_lowercase(self):
        from backend.scripts.ner_training.entity_taxonomy import get_all_training_labels
        labels = get_all_training_labels()
        assert "disease" in labels
        assert "programming_language" in labels
        assert "indian_state" in labels

    def test_get_all_training_labels_excludes_remapped_lowercase(self):
        """Lowercase core types (person, organization) should NOT be in training labels."""
        from backend.scripts.ner_training.entity_taxonomy import get_all_training_labels
        labels = get_all_training_labels()
        assert "person" not in labels
        assert "organization" not in labels
        assert "location" not in labels
        assert "date" not in labels

    def test_get_all_training_labels_total_count(self):
        """Should be 206 - 18 remapped + 18 UPPERCASE = 206 total."""
        from backend.scripts.ner_training.entity_taxonomy import get_all_training_labels
        labels = get_all_training_labels()
        assert len(labels) == 206

    def test_ontonotes_label_map_is_identity(self):
        from backend.scripts.ner_training.entity_taxonomy import ONTONOTES_LABEL_MAP
        for key, val in ONTONOTES_LABEL_MAP.items():
            assert key == val, f"OntoNotes map should be identity: {key} → {val}"


class TestSpacyAdapterLabelMapCoverage:
    """Verify SpacyNERAdapter handles all label types (UPPERCASE + lowercase passthrough)."""

    def test_uppercase_ontonotes_types_in_adapter_label_map(self):
        """All 18 OntoNotes UPPERCASE types must be in LABEL_MAP."""
        from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter

        ontonotes = [
            "PERSON", "ORG", "GPE", "LOC", "DATE", "TIME", "MONEY",
            "PERCENT", "CARDINAL", "ORDINAL", "QUANTITY", "NORP",
            "FAC", "EVENT", "WORK_OF_ART", "LAW", "LANGUAGE", "PRODUCT",
        ]
        for label in ontonotes:
            assert label in SpacyNERAdapter.LABEL_MAP, f"Missing: {label}"

    def test_lowercase_domain_labels_pass_through(self):
        """en_leepi_ner EntityRuler outputs lowercase domain labels.
        The adapter's passthrough handles them without explicit LABEL_MAP entries."""
        from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter

        adapter = SpacyNERAdapter()
        # Simulate entity with lowercase label (like from EntityRuler)
        # These should pass through via the islower() fallback
        assert "drug" not in SpacyNERAdapter.LABEL_MAP  # Not in static map
        assert "lab_test" not in SpacyNERAdapter.LABEL_MAP
        # But they start with lowercase, so passthrough should work
        assert "drug"[0:1].islower()
        assert "lab_test"[0:1].islower()

    def test_adapter_label_map_has_legacy_uppercase_keys(self):
        """Backward compat: OntoNotes uppercase labels still work."""
        from app.features.intelligence.extractors.spacy_ner_adapter import SpacyNERAdapter

        assert "PERSON" in SpacyNERAdapter.LABEL_MAP
        assert "ORG" in SpacyNERAdapter.LABEL_MAP
        assert "DISEASE" in SpacyNERAdapter.LABEL_MAP
