"""Tests for medical domain terms spell corrector protection.

Verifies the curated medical term set, integration with QuerySpellCorrector,
and the factory function for conditional loading based on settings.
"""

import pytest
from unittest.mock import patch, MagicMock

from app.business.rag.optimization.domain_terms_medical import (
    MEDICAL_DOMAIN_TERMS,
    get_medical_domain_terms,
)
from app.business.rag.optimization.query_spell_corrector import QuerySpellCorrector


# =============================================================================
# Term Set Quality Tests
# =============================================================================


class TestMedicalDomainTermsSet:
    """Verify the curated medical term set meets quality standards."""

    def test_medical_terms_is_set_of_strings(self):
        """MEDICAL_DOMAIN_TERMS is a set of strings."""
        assert isinstance(MEDICAL_DOMAIN_TERMS, (set, frozenset))
        for term in list(MEDICAL_DOMAIN_TERMS)[:20]:
            assert isinstance(term, str)

    def test_medical_terms_not_empty(self):
        """Term set is non-empty."""
        assert len(MEDICAL_DOMAIN_TERMS) > 0

    def test_contains_common_drugs(self):
        """Contains well-known drug names that pyspellchecker might miscorrect."""
        expected_drugs = {"metformin", "amoxicillin", "lisinopril", "atorvastatin"}
        for drug in expected_drugs:
            assert drug in MEDICAL_DOMAIN_TERMS, f"Missing drug: {drug}"

    def test_contains_common_diseases(self):
        """Contains common disease names."""
        expected_diseases = {"diabetes", "hypertension", "pneumonia", "asthma"}
        for disease in expected_diseases:
            assert disease in MEDICAL_DOMAIN_TERMS, f"Missing disease: {disease}"

    def test_contains_lab_terms(self):
        """Contains common lab test terms."""
        expected_lab = {"hba1c", "creatinine", "hemoglobin", "bilirubin"}
        for term in expected_lab:
            assert term in MEDICAL_DOMAIN_TERMS, f"Missing lab term: {term}"

    def test_contains_medical_abbreviations(self):
        """Contains common medical abbreviations."""
        expected_abbrevs = {"mri", "ecg", "cbc", "icu"}
        for abbrev in expected_abbrevs:
            assert abbrev in MEDICAL_DOMAIN_TERMS, f"Missing abbreviation: {abbrev}"

    def test_contains_anatomy_terms(self):
        """Contains anatomy terms that might be miscorrected."""
        expected_anatomy = {"thorax", "abdomen", "femur", "cerebellum"}
        for term in expected_anatomy:
            assert term in MEDICAL_DOMAIN_TERMS, f"Missing anatomy term: {term}"

    def test_all_terms_are_lowercase(self):
        """All terms in the set are lowercase (consistency for matching)."""
        for term in MEDICAL_DOMAIN_TERMS:
            assert term == term.lower(), f"Non-lowercase term: {term}"

    def test_no_empty_strings(self):
        """No empty strings in the term set."""
        assert "" not in MEDICAL_DOMAIN_TERMS

    def test_no_whitespace_only_strings(self):
        """No whitespace-only strings."""
        for term in MEDICAL_DOMAIN_TERMS:
            assert term.strip() == term, f"Whitespace in term: '{term}'"

    def test_minimum_term_count(self):
        """At least 1500 unique terms for meaningful coverage."""
        assert len(MEDICAL_DOMAIN_TERMS) >= 1500


# =============================================================================
# Factory Function Tests
# =============================================================================


class TestGetMedicalDomainTerms:
    """Verify the factory function returns a proper copy."""

    def test_returns_set(self):
        """get_medical_domain_terms() returns a set."""
        result = get_medical_domain_terms()
        assert isinstance(result, set)

    def test_returns_copy_not_reference(self):
        """Returned set is a copy — mutations don't affect the module-level constant."""
        copy1 = get_medical_domain_terms()
        original_len = len(MEDICAL_DOMAIN_TERMS)
        copy1.add("test_fake_term_12345")
        assert len(MEDICAL_DOMAIN_TERMS) == original_len

    def test_returned_set_has_same_contents(self):
        """Returned set has same contents as module-level constant."""
        result = get_medical_domain_terms()
        assert result == MEDICAL_DOMAIN_TERMS


# =============================================================================
# Spell Corrector Integration Tests
# =============================================================================


class TestMedicalTermsIntegration:
    """Integration with QuerySpellCorrector — medical terms are protected."""

    @pytest.fixture
    def medical_corrector(self):
        """QuerySpellCorrector with medical domain terms loaded."""
        return QuerySpellCorrector(
            domain_terms=get_medical_domain_terms(),
        )

    def test_spell_corrector_protects_metformin(self, medical_corrector):
        """'metformin' is NOT corrected to 'metaphor' or similar."""
        result = medical_corrector.correct("metformin dosage")
        assert "metformin" in result.lower()

    def test_spell_corrector_protects_hba1c(self, medical_corrector):
        """'hba1c' is NOT corrected."""
        result = medical_corrector.correct("check hba1c levels")
        assert "hba1c" in result.lower()

    def test_spell_corrector_protects_creatinine(self, medical_corrector):
        """'creatinine' is NOT corrected to something else."""
        result = medical_corrector.correct("creatinine clearance")
        assert "creatinine" in result.lower()

    def test_spell_corrector_protects_lisinopril(self, medical_corrector):
        """'lisinopril' drug name preserved."""
        result = medical_corrector.correct("lisinopril side effects")
        assert "lisinopril" in result.lower()

    def test_spell_corrector_still_fixes_typos(self, medical_corrector):
        """Non-medical typos are still corrected."""
        result = medical_corrector.correct("teh patient")
        assert "the" in result.lower()

    def test_spell_corrector_protects_case_insensitive(self, medical_corrector):
        """Capitalized medical terms are also protected."""
        result = medical_corrector.correct("Metformin dosage")
        # Original casing preserved or at least not mangled
        assert "metformin" in result.lower()


# =============================================================================
# Factory Wiring Tests
# =============================================================================


class TestMedicalTermsFactory:
    """Test factory function conditional loading via settings."""

    def test_factory_loads_terms_when_enabled(self):
        """When rag_spell_corrector_medical_terms=True, terms are loaded."""
        mock_settings = MagicMock()
        mock_settings.rag_spell_corrector_enabled = True
        mock_settings.rag_spell_corrector_distance = 2
        mock_settings.rag_spell_corrector_medical_terms = True

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            from app.business.rag.dependencies import get_query_spell_corrector
            corrector = get_query_spell_corrector()

        assert corrector is not None
        # Medical terms should be loaded into the corrector
        assert "metformin" in corrector._domain_terms

    def test_factory_skips_terms_when_disabled(self):
        """When rag_spell_corrector_medical_terms=False, no terms loaded."""
        mock_settings = MagicMock()
        mock_settings.rag_spell_corrector_enabled = True
        mock_settings.rag_spell_corrector_distance = 2
        mock_settings.rag_spell_corrector_medical_terms = False

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            from app.business.rag.dependencies import get_query_spell_corrector
            corrector = get_query_spell_corrector()

        assert corrector is not None
        # No medical terms loaded
        assert "metformin" not in corrector._domain_terms

    def test_factory_returns_none_when_corrector_disabled(self):
        """When rag_spell_corrector_enabled=False, returns None."""
        mock_settings = MagicMock()
        mock_settings.rag_spell_corrector_enabled = False

        with patch("app.platform.config.get_settings", return_value=mock_settings):
            from app.business.rag.dependencies import get_query_spell_corrector
            corrector = get_query_spell_corrector()

        assert corrector is None
