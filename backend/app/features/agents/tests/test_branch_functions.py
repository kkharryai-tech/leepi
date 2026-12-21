"""Tests for Python branch functions — healthcare, real_estate, common.

Domain-specific routing logic registered via BranchRegistry.
"""

import pytest

from app.features.agents.branches.healthcare import medical_document_router
from app.features.agents.branches.real_estate import real_estate_contract_router
from app.features.agents.branches.common import confidence_gate, entity_count_gate


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def medical_lab_result():
    return {"category": "lab_report", "confidence": 0.94, "sub_type": "cbc"}


@pytest.fixture
def medical_clinical_result():
    return {"category": "clinical_note", "confidence": 0.88}


@pytest.fixture
def medical_discharge_result():
    return {"category": "discharge_summary", "confidence": 0.91}


@pytest.fixture
def low_confidence_result():
    return {"category": "unknown", "confidence": 0.3}


@pytest.fixture
def real_estate_short():
    return {"category": "contract", "sub_type": "purchase_agreement", "pages": 5}


@pytest.fixture
def real_estate_long():
    return {"category": "contract", "sub_type": "purchase_agreement", "pages": 42}


# ---------------------------------------------------------------------------
# Healthcare branches
# ---------------------------------------------------------------------------

class TestMedicalDocumentRouter:
    """Verify healthcare document routing logic."""

    def test_medical_document_router_lab_report_routes_to_extract_lab(
        self, medical_lab_result
    ):
        target = medical_document_router(medical_lab_result, {})
        assert target == "extract_lab_values"

    def test_medical_document_router_clinical_note_routes_to_extract_clinical(
        self, medical_clinical_result
    ):
        target = medical_document_router(medical_clinical_result, {})
        assert target == "extract_findings"

    def test_medical_document_router_discharge_routes_to_extract_clinical(
        self, medical_discharge_result
    ):
        target = medical_document_router(medical_discharge_result, {})
        assert target == "extract_findings"

    def test_medical_document_router_unknown_routes_to_extract_generic(self):
        result = {"category": "other", "confidence": 0.7}
        target = medical_document_router(result, {})
        assert target == "extract_generic"

    def test_medical_document_router_low_confidence_routes_to_manual_review(
        self, low_confidence_result
    ):
        target = medical_document_router(low_confidence_result, {})
        assert target == "manual_review"


# ---------------------------------------------------------------------------
# Real estate branches
# ---------------------------------------------------------------------------

class TestRealEstateRouter:
    """Verify real estate contract routing logic — returns YAML step names."""

    def test_real_estate_contract_router_short_routes_to_extract_terms_simple(
        self, real_estate_short
    ):
        target = real_estate_contract_router(real_estate_short, {})
        assert target == "extract_terms_simple"

    def test_real_estate_contract_router_long_routes_to_extract_terms_detailed(
        self, real_estate_long
    ):
        target = real_estate_contract_router(real_estate_long, {})
        assert target == "extract_terms_detailed"

    def test_real_estate_contract_router_no_pages_defaults_to_simple(self):
        """Classifier result without 'pages' key defaults to 0 → simple path."""
        result = {"type": "unknown", "confidence": 0.0}
        target = real_estate_contract_router(result, {})
        assert target == "extract_terms_simple"


# ---------------------------------------------------------------------------
# Common branches
# ---------------------------------------------------------------------------

class TestCommonBranches:
    """Verify reusable branch functions."""

    def test_confidence_gate_high_continues(self):
        result = {"confidence": 0.85}
        target = confidence_gate(result, {})
        assert target == "continue"

    def test_confidence_gate_low_routes_to_fallback(self):
        result = {"confidence": 0.3}
        target = confidence_gate(result, {})
        assert target == "fallback"

    def test_entity_count_gate_zero_skips_cross_reference(self):
        result = {"entity_count": 0}
        target = entity_count_gate(result, {})
        assert target == "skip_cross_reference"
