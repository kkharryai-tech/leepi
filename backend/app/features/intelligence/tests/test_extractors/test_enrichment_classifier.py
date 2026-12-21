"""Tests for enrichment-based document classifier (Phase 2)."""

import pytest

from app.features.intelligence.extractors.enrichment_classifier import (
    EnrichmentClassificationResult,
    EnrichmentClassifier,
)
from app.features.intelligence.models import DocumentCategory


class TestEnrichmentClassifierClassify:
    """Tests for EnrichmentClassifier.classify()."""

    def test_medical_document_classified_correctly(self):
        """Document with disease + drug entities → MEDICAL."""
        clf = EnrichmentClassifier()
        metadata = {
            "entities_disease": ["pneumonia", "COPD", "diabetes"],
            "entities_drug": ["metformin", "lisinopril"],
            "entities_gene": ["BRCA1"],
            "entity_count": 10,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.MEDICAL
        assert result.confidence > 0.4

    def test_financial_document_classified_correctly(self):
        """Document with money + statistics + percentages → FINANCIAL.

        Uses min_confidence=0.2 because money entities naturally score across
        multiple categories (INVOICE, RECEIPT, CONTRACT), diluting confidence.
        The key assertion is that FINANCIAL is the top-scoring category.
        """
        clf = EnrichmentClassifier(min_confidence=0.2)
        metadata = {
            "entities_money": [
                "$45,000", "$120,000", "$3.5M", "$890K", "$12.7M",
                "$500,000", "$78,900", "$2.1B",
            ],
            "entities_percent": ["18%", "42%", "7.5%"],
            "has_money": True,
            "meta_has_statistics": True,
            "meta_has_percentages": True,
            "meta_numerical_density": 0.35,
            "entity_count": 15,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.FINANCIAL
        assert result.confidence > 0.2

    def test_legal_document_classified_correctly(self):
        """Document with law entities → LEGAL."""
        clf = EnrichmentClassifier()
        metadata = {
            "entities_law": ["GDPR", "SOX", "HIPAA"],
            "entities_legal_term": ["liability", "indemnification"],
            "entities_court": ["Supreme Court"],
            "entities_organization": ["DOJ"],
            "entity_count": 10,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.LEGAL
        assert result.confidence > 0.4

    def test_contract_document_classified_correctly(self):
        """Document with many organizations + money + dates → CONTRACT.

        Uses min_confidence=0.2 because organization entities also score for
        LEGAL and RESUME categories, naturally diluting confidence.
        """
        clf = EnrichmentClassifier(min_confidence=0.2)
        metadata = {
            "entities_organization": [
                "Acme Corp", "Smith LLC", "BigCo Inc", "Legal Associates LLP",
                "TechVentures Ltd", "Global Partners",
            ],
            "entities_person": ["John Doe"],
            "entities_money": ["$50,000", "$100,000"],
            "has_dates": True,
            "has_organizations": True,
            "has_money": True,
            "entity_count": 15,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.CONTRACT
        assert result.confidence > 0.2

    def test_resume_document_classified_correctly(self):
        """Document with person + skills → RESUME."""
        clf = EnrichmentClassifier()
        metadata = {
            "entities_person": ["John Smith"],
            "entities_skill": ["Python", "Machine Learning", "AWS", "Docker"],
            "entities_organization": ["Google", "Microsoft"],
            "has_people": True,
            "entities_education": ["MIT", "Stanford"],
            "entity_count": 10,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.RESUME
        assert result.confidence > 0.3

    def test_report_document_classified_correctly(self):
        """Document with statistics + trends → REPORT."""
        clf = EnrichmentClassifier()
        metadata = {
            "meta_has_statistics": True,
            "meta_has_percentages": True,
            "meta_has_trends": True,
            "meta_has_comparisons": True,
            "meta_numerical_density": 0.3,
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.REPORT
        assert result.confidence > 0.3

    def test_returns_none_below_min_confidence(self):
        """Low-scoring metadata → returns None (falls through to next tier)."""
        clf = EnrichmentClassifier(min_confidence=0.9)
        metadata = {
            "entities_person": ["John"],
            "has_dates": True,
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is None

    def test_returns_none_below_min_entity_count(self):
        """Too few entities → returns None."""
        clf = EnrichmentClassifier(min_entity_count=10)
        metadata = {
            "entities_disease": ["flu"],
            "entity_count": 2,
        }
        result = clf.classify(metadata)
        assert result is None

    def test_returns_none_for_empty_metadata(self):
        """Empty metadata → returns None."""
        clf = EnrichmentClassifier()
        assert clf.classify({}) is None
        assert clf.classify(None) is None

    def test_confidence_is_normalized_ratio(self):
        """Confidence = top_score / sum_of_all_scores."""
        clf = EnrichmentClassifier(min_confidence=0.0, min_entity_count=0)
        metadata = {
            "entities_disease": ["pneumonia"],
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is not None
        # Confidence should be between 0 and 1
        assert 0.0 < result.confidence <= 1.0
        # Verify it equals top / sum
        top = max(result.scores.values())
        total = sum(result.scores.values())
        assert abs(result.confidence - top / total) < 0.001

    def test_custom_scoring_matrix_accepted(self):
        """Custom matrix overrides defaults."""
        custom_matrix = {
            DocumentCategory.OTHER: [
                ("entities_person", 10.0),
            ],
        }
        clf = EnrichmentClassifier(
            scoring_matrix=custom_matrix,
            min_confidence=0.0,
            min_entity_count=0,
        )
        metadata = {
            "entities_person": ["Alice"],
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert result.category == DocumentCategory.OTHER

    def test_numerical_density_high_derived_signal(self):
        """meta_numerical_density > 0.1 triggers the derived signal."""
        clf = EnrichmentClassifier(min_confidence=0.0, min_entity_count=0)
        metadata = {
            "meta_numerical_density": 0.25,
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is not None
        # Should score for categories that use meta_numerical_density_high
        assert result.scores.get("financial", 0) > 0 or result.scores.get("report", 0) > 0

    def test_entity_count_capped_to_prevent_skew(self):
        """50 entities of one type shouldn't score 50× more than 5."""
        clf = EnrichmentClassifier(min_confidence=0.0, min_entity_count=0)
        # 50 diseases — should be capped to 10 in scoring
        metadata_50 = {
            "entities_disease": [f"disease_{i}" for i in range(50)],
            "entity_count": 50,
        }
        metadata_10 = {
            "entities_disease": [f"disease_{i}" for i in range(10)],
            "entity_count": 10,
        }
        result_50 = clf.classify(metadata_50)
        result_10 = clf.classify(metadata_10)
        assert result_50 is not None and result_10 is not None
        # Scores should be equal since count is capped at 10
        assert result_50.scores["medical"] == result_10.scores["medical"]

    def test_result_includes_reasoning(self):
        """Result reasoning contains category and top signals."""
        clf = EnrichmentClassifier()
        metadata = {
            "entities_disease": ["pneumonia"],
            "entities_drug": ["metformin"],
            "entity_count": 5,
        }
        result = clf.classify(metadata)
        assert result is not None
        assert "medical" in result.reasoning.lower()
        assert "entities_disease" in result.reasoning


class TestAggregateChunkMetadata:
    """Tests for EnrichmentClassifier.aggregate_chunk_metadata()."""

    def test_deduplicates_entities_case_insensitive(self):
        """Same entity in different cases → kept once."""
        chunks = [
            {"entities_person": ["John Smith"]},
            {"entities_person": ["john smith", "Jane Doe"]},
        ]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        persons = result.get("entities_person", [])
        # Case-insensitive dedup: "John Smith" and "john smith" are same
        assert len(persons) == 2  # John Smith + Jane Doe

    def test_ors_boolean_flags(self):
        """Boolean flags OR'd across chunks."""
        chunks = [
            {"has_money": False, "has_people": True},
            {"has_money": True, "has_people": False},
        ]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        assert result["has_money"] is True
        assert result["has_people"] is True

    def test_averages_numerical_density(self):
        """meta_numerical_density averaged across chunks."""
        chunks = [
            {"meta_numerical_density": 0.1},
            {"meta_numerical_density": 0.3},
        ]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        assert abs(result["meta_numerical_density"] - 0.2) < 0.001

    def test_sums_entity_count(self):
        """entity_count summed across chunks."""
        chunks = [
            {"entity_count": 5},
            {"entity_count": 3},
        ]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        assert result["entity_count"] == 8

    def test_empty_chunks_returns_empty(self):
        """No chunks → empty dict."""
        assert EnrichmentClassifier.aggregate_chunk_metadata([]) == {}

    def test_none_chunks_skipped(self):
        """None values in chunk list are skipped."""
        chunks = [None, {"entity_count": 5}, None]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        assert result["entity_count"] == 5

    def test_merges_entity_lists_across_chunks(self):
        """Entity lists from different chunks are merged."""
        chunks = [
            {"entities_disease": ["pneumonia"]},
            {"entities_disease": ["COPD"], "entities_drug": ["metformin"]},
        ]
        result = EnrichmentClassifier.aggregate_chunk_metadata(chunks)
        assert set(result["entities_disease"]) == {"pneumonia", "COPD"}
        assert result["entities_drug"] == ["metformin"]
