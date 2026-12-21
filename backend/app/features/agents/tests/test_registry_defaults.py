"""Tests for registry defaults — verifies build_default_registry() populates all 10 packs.

Each pack must have description, source, and est_vectors metadata keys.
"""

import pytest

from app.features.agents.reference.registry_defaults import build_default_registry


EXPECTED_PACKS = [
    "icd10",
    "fda_drugs",
    "cfr_real_estate",
    "state_disclosures",
    "openstax",
    "us_tax_code",
    "naics",
    "snomed_ct",
    "rxnorm",
    "loinc",
]


class TestBuildDefaultRegistry:
    """build_default_registry() returns a fully populated PackRegistry."""

    def test_returns_registry_with_all_10_packs(self):
        """Registry contains exactly the 10 expected packs."""
        registry = build_default_registry()
        packs = registry.list_packs()
        assert sorted(packs) == sorted(EXPECTED_PACKS)

    def test_each_pack_has_description(self):
        """Every pack has a non-empty description string."""
        registry = build_default_registry()
        for pack_name in EXPECTED_PACKS:
            metadata = registry.get(pack_name)
            assert "description" in metadata
            assert isinstance(metadata["description"], str)
            assert len(metadata["description"]) > 0

    def test_each_pack_has_source(self):
        """Every pack has a non-empty source string."""
        registry = build_default_registry()
        for pack_name in EXPECTED_PACKS:
            metadata = registry.get(pack_name)
            assert "source" in metadata
            assert isinstance(metadata["source"], str)
            assert len(metadata["source"]) > 0

    def test_each_pack_has_est_vectors(self):
        """Every pack has a positive est_vectors count."""
        registry = build_default_registry()
        for pack_name in EXPECTED_PACKS:
            metadata = registry.get(pack_name)
            assert "est_vectors" in metadata
            assert isinstance(metadata["est_vectors"], int)
            assert metadata["est_vectors"] > 0

    def test_icd10_metadata_values(self):
        """Spot check icd10 metadata for correctness."""
        registry = build_default_registry()
        metadata = registry.get("icd10")
        assert "ICD-10" in metadata["description"]
        assert "CMS" in metadata["source"] or "cms.gov" in metadata["source"].lower()
        assert metadata["est_vectors"] >= 70000
