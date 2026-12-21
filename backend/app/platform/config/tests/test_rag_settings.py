"""Tests for RAG configuration settings extraction.

Validates that all previously-hardcoded RAG pipeline config values are now
exposed as Settings fields with correct defaults, env var override support,
and validation bounds.
"""

import pytest
from pydantic import ValidationError


class TestRAGSettingsDefaults:
    """Verify all new settings have defaults matching previous hardcoded values."""

    def test_context_builder_defaults(self):
        """Context builder settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_context_max_tokens == 4000
        assert s.rag_context_diversity_threshold == 0.8

    def test_synthesizer_defaults(self):
        """Synthesizer settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_synthesizer_temperature == 0.7
        assert s.rag_synthesizer_max_tokens == 1000

    def test_semantic_cache_defaults(self):
        """Semantic cache settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_semantic_cache_threshold == 0.95
        assert s.rag_semantic_cache_max_entries == 1000
        assert s.rag_semantic_cache_ttl_hours == 24

    def test_hybrid_search_defaults(self):
        """Hybrid search settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.hybrid_search_rrf_k == 60
        assert s.hybrid_search_fetch_multiplier == 3

    def test_query_expansion_defaults(self):
        """Query expansion settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_query_expansion_count == 2

    def test_multi_hop_defaults(self):
        """Multi-hop strategy settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_multi_hop_per_query_top_k == 5
        assert s.rag_multi_hop_followup_temperature == 0.3

    def test_guardrail_defaults(self):
        """Guardrail settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_guardrail_min_citation_coverage == 0.3
        assert s.rag_guardrail_min_keyword_overlap == 0.2

    def test_retriever_defaults(self):
        """Retriever settings match previous hardcoded values."""
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_retriever_fetch_multiplier == 2


class TestRAGSettingsEnvOverride:
    """Verify settings can be overridden via environment variables."""

    def test_context_max_tokens_override(self, monkeypatch):
        """RAG_CONTEXT_MAX_TOKENS env var overrides default."""
        monkeypatch.setenv("RAG_CONTEXT_MAX_TOKENS", "8000")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_context_max_tokens == 8000

    def test_synthesizer_temperature_override(self, monkeypatch):
        """RAG_SYNTHESIZER_TEMPERATURE env var overrides default."""
        monkeypatch.setenv("RAG_SYNTHESIZER_TEMPERATURE", "0.5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_synthesizer_temperature == 0.5

    def test_semantic_cache_threshold_override(self, monkeypatch):
        """RAG_SEMANTIC_CACHE_THRESHOLD env var overrides default."""
        monkeypatch.setenv("RAG_SEMANTIC_CACHE_THRESHOLD", "0.90")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_semantic_cache_threshold == 0.90

    def test_rrf_k_override(self, monkeypatch):
        """HYBRID_SEARCH_RRF_K env var overrides default."""
        monkeypatch.setenv("HYBRID_SEARCH_RRF_K", "40")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.hybrid_search_rrf_k == 40

    def test_multi_hop_top_k_override(self, monkeypatch):
        """RAG_MULTI_HOP_PER_QUERY_TOP_K env var overrides default."""
        monkeypatch.setenv("RAG_MULTI_HOP_PER_QUERY_TOP_K", "10")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_multi_hop_per_query_top_k == 10

    def test_guardrail_citation_coverage_override(self, monkeypatch):
        """RAG_GUARDRAIL_MIN_CITATION_COVERAGE env var overrides default."""
        monkeypatch.setenv("RAG_GUARDRAIL_MIN_CITATION_COVERAGE", "0.5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_guardrail_min_citation_coverage == 0.5


class TestRAGSettingsValidation:
    """Verify validation bounds reject invalid values."""

    def test_context_max_tokens_too_low(self):
        """rag_context_max_tokens rejects values below minimum."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_context_max_tokens=100)  # min is 500

    def test_context_max_tokens_too_high(self):
        """rag_context_max_tokens rejects values above maximum."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_context_max_tokens=50000)  # max is 32000

    def test_synthesizer_temperature_too_high(self):
        """rag_synthesizer_temperature rejects values above 2.0."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_synthesizer_temperature=3.0)

    def test_semantic_cache_threshold_too_low(self):
        """rag_semantic_cache_threshold rejects values below 0.80."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_semantic_cache_threshold=0.5)

    def test_rrf_k_too_low(self):
        """hybrid_search_rrf_k rejects values below 1."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(hybrid_search_rrf_k=0)

    def test_guardrail_coverage_out_of_range(self):
        """rag_guardrail_min_citation_coverage rejects values above 1.0."""
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_guardrail_min_citation_coverage=1.5)
