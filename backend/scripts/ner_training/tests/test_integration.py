"""Integration tests for the NER training pipeline + backend integration."""

import pytest


class TestSettingsIntegration:
    """Verify settings.py NER config points to en_leepi_ner."""

    def test_ner_models_setting(self):
        from backend.app.platform.config.settings import Settings
        s = Settings()
        assert s.NER_MODELS == "en_leepi_ner"

    def test_spacy_model_setting(self):
        from backend.app.platform.config.settings import Settings
        s = Settings()
        assert s.SPACY_MODEL == "en_leepi_ner"

    def test_no_scispacy_in_ner_models(self):
        from backend.app.platform.config.settings import Settings
        s = Settings()
        assert "bc5cdr" not in s.NER_MODELS
        assert "bionlp13cg" not in s.NER_MODELS


class TestEnrichmentClassifierIntegration:
    """Verify enrichment classifier uses new entity types."""

    def test_medical_category_has_new_types(self):
        from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
        from app.features.intelligence.models import DocumentCategory

        matrix = EnrichmentClassifier.DEFAULT_SCORING_MATRIX
        medical_signals = {s[0] for s in matrix[DocumentCategory.MEDICAL]}

        assert "entities_symptom" in medical_signals
        assert "entities_vaccine" in medical_signals
        assert "entities_drug_brand" in medical_signals

    def test_financial_category_has_new_types(self):
        from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
        from app.features.intelligence.models import DocumentCategory

        matrix = EnrichmentClassifier.DEFAULT_SCORING_MATRIX
        financial_signals = {s[0] for s in matrix[DocumentCategory.FINANCIAL]}

        assert "entities_stock_ticker" in financial_signals
        assert "entities_financial_metric" in financial_signals

    def test_legal_category_has_new_types(self):
        from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
        from app.features.intelligence.models import DocumentCategory

        matrix = EnrichmentClassifier.DEFAULT_SCORING_MATRIX
        legal_signals = {s[0] for s in matrix[DocumentCategory.LEGAL]}

        assert "entities_case_name" in legal_signals
        assert "entities_statute" in legal_signals
        assert "entities_judge" in legal_signals

    def test_resume_category_has_new_types(self):
        from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
        from app.features.intelligence.models import DocumentCategory

        matrix = EnrichmentClassifier.DEFAULT_SCORING_MATRIX
        resume_signals = {s[0] for s in matrix[DocumentCategory.RESUME]}

        assert "entities_job_title" in resume_signals
        assert "entities_degree" in resume_signals
        assert "entities_university" in resume_signals

    def test_technical_category_has_new_types(self):
        from app.features.intelligence.extractors.enrichment_classifier import EnrichmentClassifier
        from app.features.intelligence.models import DocumentCategory

        matrix = EnrichmentClassifier.DEFAULT_SCORING_MATRIX
        tech_signals = {s[0] for s in matrix[DocumentCategory.TECHNICAL]}

        assert "entities_programming_language" in tech_signals
        assert "entities_framework" in tech_signals
        assert "entities_algorithm" in tech_signals


class TestPipelineIntegration:
    """Verify pipeline docstring mentions en_leepi_ner."""

    def test_pipeline_docstring_updated(self):
        from app.features.intelligence.extractors.pipeline import ChunkEnrichmentPipeline
        assert "en_leepi_ner" in ChunkEnrichmentPipeline.__doc__
        assert "200" in ChunkEnrichmentPipeline.__doc__


class TestDistillLabelMap:
    """Verify distillation label map is subset of taxonomy."""

    def test_distill_labels_in_taxonomy(self):
        from backend.scripts.ner_training.distill_existing_models import DISTILL_LABEL_MAP
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES

        for source_label, our_label in DISTILL_LABEL_MAP.items():
            assert our_label in ENTITY_TYPES, (
                f"Distill label '{source_label}' → '{our_label}' not in taxonomy"
            )
