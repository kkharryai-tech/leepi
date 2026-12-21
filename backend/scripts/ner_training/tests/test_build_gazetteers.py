"""Tests for build_gazetteers.py — gazetteer pattern generation."""

import json
import re
import pytest
from pathlib import Path


class TestBuildPatterns:
    """Test gazetteer pattern building logic."""

    def test_build_patterns_creates_valid_spacy_format(self):
        from backend.scripts.ner_training.build_gazetteers import _build_patterns

        entries = ["Mumbai", "Delhi"]
        patterns = _build_patterns(entries, "indian_city")

        assert len(patterns) == 2  # One pattern per entry (phrase_matcher_attr=LOWER handles case)
        for p in patterns:
            assert "label" in p
            assert "pattern" in p
            assert p["label"] == "indian_city"  # Labels stay lowercase to match taxonomy

    def test_build_patterns_preserves_original_text(self):
        from backend.scripts.ner_training.build_gazetteers import _build_patterns

        entries = ["New York"]
        patterns = _build_patterns(entries, "us_city")

        # phrase_matcher_attr=LOWER handles case-insensitive matching,
        # so we only need the original text, not a lowercase variant
        assert len(patterns) == 1
        assert patterns[0]["pattern"] == "New York"
        assert patterns[0]["label"] == "us_city"

    def test_build_patterns_empty_input(self):
        from backend.scripts.ner_training.build_gazetteers import _build_patterns
        patterns = _build_patterns([], "test_type")
        assert patterns == []


class TestGazetteerData:
    """Verify gazetteer data quality."""

    def test_indian_states_count(self):
        from backend.scripts.ner_training.build_gazetteers import INDIAN_STATES
        assert len(INDIAN_STATES) >= 28  # 28 states + UTs

    def test_us_states_count(self):
        from backend.scripts.ner_training.build_gazetteers import US_STATES
        assert len(US_STATES) >= 50  # 50 states + DC + territories

    def test_chemical_elements_count(self):
        from backend.scripts.ner_training.build_gazetteers import CHEMICAL_ELEMENTS
        # 118 natural elements + aluminium variant
        assert len(CHEMICAL_ELEMENTS) >= 118

    def test_countries_count(self):
        from backend.scripts.ner_training.build_gazetteers import COUNTRIES
        assert len(COUNTRIES) >= 150

    def test_programming_languages_present(self):
        from backend.scripts.ner_training.build_gazetteers import PROGRAMMING_LANGUAGES
        assert "Python" in PROGRAMMING_LANGUAGES
        assert "JavaScript" in PROGRAMMING_LANGUAGES

    def test_regex_patterns_valid(self):
        """Regex patterns should be valid Python regexes."""
        from backend.scripts.ner_training.build_gazetteers import REGEX_PATTERNS

        assert len(REGEX_PATTERNS) >= 7
        for name, pattern_str in REGEX_PATTERNS.items():
            try:
                re.compile(pattern_str)
            except re.error as e:
                pytest.fail(f"Invalid regex for {name}: {e}")


class TestChemicalGazetteers:
    """Verify chemical compound and formula gazetteer data."""

    def test_chemical_compounds_present(self):
        from backend.scripts.ner_training.build_gazetteers import CHEMICAL_COMPOUNDS
        assert len(CHEMICAL_COMPOUNDS) >= 25
        # Key compounds from benchmark sentences
        lower_compounds = [c.lower() for c in CHEMICAL_COMPOUNDS]
        assert "sodium chloride" in lower_compounds
        assert "hydrochloric acid" in lower_compounds
        assert "carbon dioxide" in lower_compounds
        assert "glucose" in lower_compounds

    def test_chemical_formulas_present(self):
        from backend.scripts.ner_training.build_gazetteers import CHEMICAL_FORMULAS
        assert len(CHEMICAL_FORMULAS) >= 20
        # Key formulas from benchmark sentences
        assert "CO2" in CHEMICAL_FORMULAS
        assert "H2O" in CHEMICAL_FORMULAS
        assert "NaCl" in CHEMICAL_FORMULAS
        assert "HCl" in CHEMICAL_FORMULAS
        assert "C6H12O6" in CHEMICAL_FORMULAS

    def test_chemical_compounds_in_build_all(self, tmp_path):
        from backend.scripts.ner_training.build_gazetteers import build_all_gazetteers
        result = build_all_gazetteers(tmp_path)
        assert "chemical_compound" in result
        assert result["chemical_compound"] >= 25
        assert "chemical_formula" in result
        assert result["chemical_formula"] >= 20


class TestIndiaGazetteers:
    """Verify India-specific gazetteer data (courts, laws, districts)."""

    def test_indian_courts_present(self):
        from backend.scripts.ner_training.build_gazetteers import INDIAN_COURTS
        assert len(INDIAN_COURTS) >= 25
        lower_courts = [c.lower() for c in INDIAN_COURTS]
        assert "supreme court of india" in lower_courts
        assert "delhi high court" in lower_courts
        assert "bombay high court" in lower_courts

    def test_indian_laws_present(self):
        from backend.scripts.ner_training.build_gazetteers import INDIAN_LAWS
        assert len(INDIAN_LAWS) >= 20
        lower_laws = [l.lower() for l in INDIAN_LAWS]
        assert "indian penal code" in lower_laws
        assert "right to information act" in lower_laws or "rti act" in lower_laws

    def test_indian_districts_present(self):
        from backend.scripts.ner_training.build_gazetteers import INDIAN_DISTRICTS
        assert len(INDIAN_DISTRICTS) >= 40
        assert "Pune" in INDIAN_DISTRICTS
        assert "Ernakulam" in INDIAN_DISTRICTS

    def test_india_gazetteers_in_build_all(self, tmp_path):
        from backend.scripts.ner_training.build_gazetteers import build_all_gazetteers
        result = build_all_gazetteers(tmp_path)
        assert "indian_court" in result
        assert "indian_law" in result
        assert "indian_district" in result


class TestBuildAll:
    """Test the full gazetteer build pipeline."""

    def test_build_all_creates_files(self, tmp_path):
        from backend.scripts.ner_training.build_gazetteers import build_all_gazetteers

        result = build_all_gazetteers(tmp_path)

        # Should create files
        assert (tmp_path / "all_patterns.jsonl").exists()
        assert sum(result.values()) > 500  # ~940 patterns from 19 gazetteers + 8 regex

        # all_patterns.jsonl should be valid JSONL
        with open(tmp_path / "all_patterns.jsonl") as f:
            for line in f:
                data = json.loads(line.strip())
                assert "label" in data
                assert "pattern" in data

    def test_build_all_individual_files(self, tmp_path):
        from backend.scripts.ner_training.build_gazetteers import build_all_gazetteers

        build_all_gazetteers(tmp_path)

        # Check some individual files exist
        assert (tmp_path / "indian_states.jsonl").exists()
        assert (tmp_path / "chemical_elements.jsonl").exists()
        assert (tmp_path / "countries.jsonl").exists()
