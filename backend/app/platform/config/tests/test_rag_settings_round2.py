"""Tests for Round 2 RAG configuration settings extraction.

Validates that all remaining hardcoded RAG pipeline config values are now
exposed as Settings fields with correct defaults, env var override support,
and validation bounds. Round 2 covers: query optimizer, query router,
query rewriter, sufficiency checker, multi-hop/sub-question strategies,
hallucination guardrail, synthesizer monitoring, chat fallback, reranker,
and hybrid search.
"""

import pytest
from pydantic import ValidationError


class TestQueryOptimizerSettingsDefaults:
    """Verify query optimizer settings have correct defaults."""

    def test_expansion_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_query_expansion_max_tokens == 150

    def test_expansion_temperature_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_query_expansion_temperature == 0.7

    def test_hyde_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hyde_max_tokens == 150

    def test_hyde_temperature_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hyde_temperature == 0.3


class TestQueryRouterSettingsDefaults:
    """Verify query router settings have correct defaults."""

    def test_vague_word_threshold_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_router_vague_word_threshold == 3

    def test_simple_word_threshold_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_router_simple_word_threshold == 10

    def test_classify_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_router_classify_max_tokens == 150


class TestQueryRewriterSettingsDefaults:
    """Verify query rewriter settings have correct defaults."""

    def test_max_length_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_rewriter_max_length == 500

    def test_max_turns_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_rewriter_max_turns == 3

    def test_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_rewriter_max_tokens == 150


class TestSufficiencyCheckerSettingsDefaults:
    """Verify sufficiency checker settings have correct defaults."""

    def test_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_sufficiency_max_tokens == 200

    def test_preview_chars_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_sufficiency_preview_chars == 2000


class TestMultiHopRound2SettingsDefaults:
    """Verify multi-hop Round 2 settings have correct defaults."""

    def test_context_preview_chars_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_multi_hop_context_preview_chars == 1000

    def test_followup_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_multi_hop_followup_max_tokens == 100


class TestSubQuestionSettingsDefaults:
    """Verify sub-question strategy settings have correct defaults."""

    def test_decompose_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_sub_question_decompose_max_tokens == 300

    def test_confidence_citation_target_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_sub_question_confidence_citation_target == 3.0


class TestHallucinationSettingsDefaults:
    """Verify hallucination guardrail settings have correct defaults."""

    def test_words_per_citation_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hallucination_words_per_citation == 120

    def test_context_preview_chars_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hallucination_context_preview_chars == 3000

    def test_response_preview_chars_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hallucination_response_preview_chars == 1000

    def test_verify_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hallucination_verify_max_tokens == 200


class TestMiscSettingsDefaults:
    """Verify synthesizer, chat, reranker, hybrid settings defaults."""

    def test_slow_llm_threshold_ms_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_slow_llm_threshold_ms == 5000

    def test_chat_fallback_max_tokens_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.chat_fallback_max_tokens == 1024

    def test_reranker_max_retries_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.reranker_max_retries == 6

    def test_hybrid_search_fetch_k_cap_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.hybrid_search_fetch_k_cap == 100


class TestRound2EnvOverrides:
    """Verify settings can be overridden via environment variables."""

    def test_expansion_max_tokens_override(self, monkeypatch):
        monkeypatch.setenv("RAG_QUERY_EXPANSION_MAX_TOKENS", "250")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_query_expansion_max_tokens == 250

    def test_hyde_temperature_override(self, monkeypatch):
        monkeypatch.setenv("RAG_HYDE_TEMPERATURE", "0.5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hyde_temperature == 0.5

    def test_router_vague_threshold_override(self, monkeypatch):
        monkeypatch.setenv("RAG_ROUTER_VAGUE_WORD_THRESHOLD", "5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_router_vague_word_threshold == 5

    def test_rewriter_max_turns_override(self, monkeypatch):
        monkeypatch.setenv("RAG_REWRITER_MAX_TURNS", "5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_rewriter_max_turns == 5

    def test_sufficiency_preview_chars_override(self, monkeypatch):
        monkeypatch.setenv("RAG_SUFFICIENCY_PREVIEW_CHARS", "4000")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_sufficiency_preview_chars == 4000

    def test_hallucination_words_per_citation_override(self, monkeypatch):
        monkeypatch.setenv("RAG_HALLUCINATION_WORDS_PER_CITATION", "80")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_hallucination_words_per_citation == 80

    def test_slow_llm_threshold_override(self, monkeypatch):
        monkeypatch.setenv("RAG_SLOW_LLM_THRESHOLD_MS", "10000")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.rag_slow_llm_threshold_ms == 10000

    def test_chat_fallback_max_tokens_override(self, monkeypatch):
        monkeypatch.setenv("CHAT_FALLBACK_MAX_TOKENS", "2048")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.chat_fallback_max_tokens == 2048


class TestRound2ValidationBounds:
    """Verify validation bounds reject invalid values."""

    def test_expansion_max_tokens_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_query_expansion_max_tokens=10)  # min 50

    def test_expansion_max_tokens_too_high(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_query_expansion_max_tokens=600)  # max 500

    def test_hyde_temperature_too_high(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_hyde_temperature=1.5)  # max 1.0

    def test_router_vague_threshold_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_router_vague_word_threshold=0)  # min 1

    def test_rewriter_max_length_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_rewriter_max_length=50)  # min 100

    def test_sufficiency_preview_chars_too_high(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_sufficiency_preview_chars=20000)  # max 10000

    def test_hallucination_words_per_citation_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_hallucination_words_per_citation=10)  # min 50

    def test_slow_llm_threshold_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(rag_slow_llm_threshold_ms=500)  # min 1000

    def test_reranker_max_retries_too_high(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(reranker_max_retries=20)  # max 10

    def test_hybrid_fetch_k_cap_too_low(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(hybrid_search_fetch_k_cap=5)  # min 20
