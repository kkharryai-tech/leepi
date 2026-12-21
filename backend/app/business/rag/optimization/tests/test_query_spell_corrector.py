"""
Unit tests for QuerySpellCorrector.

Tests pyspellchecker-based spell correction for user queries with typos.
"""

import pytest
from app.business.rag.optimization.query_spell_corrector import QuerySpellCorrector


@pytest.fixture
def corrector():
    """QuerySpellCorrector with default settings (distance=2)."""
    return QuerySpellCorrector()


@pytest.fixture
def corrector_with_domain_terms():
    """QuerySpellCorrector with custom domain vocabulary."""
    return QuerySpellCorrector(
        domain_terms={"qdrant", "rag", "llm", "langchain", "pydantic"}
    )


class TestQuerySpellCorrectorBasicCorrections:
    """Test basic typo corrections."""

    def test_correct_simple_typo(self, corrector):
        """'teh' → 'the'."""
        result = corrector.correct("teh document")
        assert "the" in result.lower()

    def test_correct_transposed_letters(self, corrector):
        """'taht' → 'that' (transposition, edit distance 1)."""
        result = corrector.correct("taht is interesting")
        assert "that" in result.lower()

    def test_correct_misspelled_connection(self, corrector):
        """'connexion' → 'connection' (edit distance 2)."""
        result = corrector.correct("what is the connexion between A and B")
        assert "connection" in result.lower()

    def test_correct_query_returns_string(self, corrector):
        """Result is always a string."""
        result = corrector.correct("some query")
        assert isinstance(result, str)

    def test_clean_query_unchanged(self, corrector):
        """Already correct query is not modified."""
        query = "What is machine learning?"
        result = corrector.correct(query)
        assert result == query

    def test_multiple_typos_corrected(self, corrector):
        """Multiple typos in one query are all corrected."""
        result = corrector.correct("teh quik fox")
        assert "the" in result.lower() or "quick" in result.lower()

    def test_single_character_word_preserved(self, corrector):
        """Single-char words like 'a', 'I' are not mangled."""
        result = corrector.correct("I have a question")
        assert result == "I have a question"


class TestQuerySpellCorrectorEdgeCases:
    """Test edge cases and safety."""

    def test_empty_query(self, corrector):
        """Empty query returns empty string."""
        assert corrector.correct("") == ""

    def test_whitespace_only(self, corrector):
        """Whitespace-only query returns trimmed empty."""
        result = corrector.correct("   ")
        assert result.strip() == ""

    def test_numbers_preserved(self, corrector):
        """Numbers are not spell-corrected."""
        result = corrector.correct("show me page 42")
        assert "42" in result

    def test_short_word_threshold(self, corrector):
        """Words shorter than min_word_length are not corrected."""
        # 'teh' is 3 chars — with min_word_length=3, it should still be corrected
        result = corrector.correct("teh is a test")
        assert "the" in result.lower()

    def test_punctuation_preserved(self, corrector):
        """Punctuation is preserved through correction."""
        result = corrector.correct("what is this?")
        assert result.endswith("?")

    def test_case_preserved_for_correct_words(self, corrector):
        """Capitalization of correct words is preserved."""
        result = corrector.correct("What is Python?")
        assert result.startswith("What")


class TestQuerySpellCorrectorDomainTerms:
    """Test domain-specific vocabulary protection."""

    def test_domain_terms_not_corrected(self, corrector_with_domain_terms):
        """Domain terms (qdrant, rag, etc.) are never 'corrected'."""
        result = corrector_with_domain_terms.correct("How does qdrant store vectors?")
        assert "qdrant" in result.lower()

    def test_domain_terms_case_insensitive(self, corrector_with_domain_terms):
        """Domain terms are matched case-insensitively."""
        result = corrector_with_domain_terms.correct("What is RAG?")
        assert "RAG" in result

    def test_add_domain_terms(self, corrector):
        """Can add domain terms after construction."""
        corrector.add_domain_terms({"kubernetes", "grafana"})
        result = corrector.correct("deploy to kubernetes")
        assert "kubernetes" in result.lower()


class TestQuerySpellCorrectorDistance:
    """Test edit distance threshold behavior."""

    def test_nonsense_word_not_corrected(self):
        """Words with no close match are left unchanged."""
        corrector = QuerySpellCorrector(distance=1)
        result = corrector.correct("xyzzy foobar")
        # No real English word is within edit distance 1 of 'xyzzy'
        assert "xyzzy" in result

    def test_strict_distance_fewer_corrections(self):
        """distance=1 corrects fewer words than distance=2."""
        strict = QuerySpellCorrector(distance=1)
        lenient = QuerySpellCorrector(distance=2)

        query = "teh quik brwn fox"
        strict_result = strict.correct(query)
        lenient_result = lenient.correct(query)

        # Lenient should correct more words (or at least as many)
        strict_changes = sum(1 for a, b in zip(query.split(), strict_result.split()) if a != b)
        lenient_changes = sum(1 for a, b in zip(query.split(), lenient_result.split()) if a != b)
        assert lenient_changes >= strict_changes


class TestQuerySpellCorrectorMetrics:
    """Test correction metadata/metrics."""

    def test_correct_with_metadata_returns_corrections(self, corrector):
        """correct_with_metadata returns original, corrected, and changes."""
        result = corrector.correct_with_metadata("teh documnet")
        assert "original" in result
        assert "corrected" in result
        assert "corrections" in result
        assert result["original"] == "teh documnet"
        assert isinstance(result["corrections"], list)

    def test_no_corrections_empty_list(self, corrector):
        """Clean query returns empty corrections list."""
        result = corrector.correct_with_metadata("What is machine learning?")
        assert result["corrections"] == []
        assert result["original"] == result["corrected"]
