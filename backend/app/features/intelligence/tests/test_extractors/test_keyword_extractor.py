"""
Tests for the YAKE Hybrid keyword extractor.

Replaces KeyBERT with: filtered NER entities + noun chunks + YAKE_Smart.
"""

import pytest
from unittest.mock import MagicMock

from app.features.intelligence.extractors.keyword_extractor import KeywordExtractor


class TestKeywordExtractorInit:
    """Tests for extractor initialization."""

    def test_creates_without_error(self):
        extractor = KeywordExtractor()
        assert extractor is not None

    def test_not_loaded_initially(self):
        extractor = KeywordExtractor()
        assert extractor._extractor is None


class TestYakeSmart:
    """Tests for pure YAKE_Smart mode (no NER/doc args)."""

    def test_extracts_keywords_from_text(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "The Federal Reserve raised interest rates by 25 basis points. "
            "Treasury yields climbed across the curve."
        )
        assert len(result) > 0
        assert all(isinstance(kw, str) for kw in result)

    def test_respects_top_n(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "NASA's Hubble Space Telescope captured stunning images of the Orion Nebula, "
            "revealing new details about star formation in the dense molecular cloud.",
            top_n=3,
        )
        assert len(result) <= 3

    def test_default_top_n_is_5(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "Apple Inc. unveiled its Vision Pro mixed reality headset at WWDC, "
            "featuring a custom M2 chip and R1 processor for real-time sensor processing. "
            "The device uses micro-OLED displays with 23 million pixels."
        )
        assert len(result) <= 5

    def test_empty_text_returns_empty(self):
        extractor = KeywordExtractor()
        result = extractor.extract("")
        assert result == []

    def test_short_text_returns_what_it_can(self):
        extractor = KeywordExtractor()
        result = extractor.extract("Hello world")
        assert isinstance(result, list)


class TestDomainStopwords:
    """Tests for domain stopword filtering."""

    def test_filters_box_statement_form(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "Box 1 Wages tips other compensation. Box 2 Federal income tax withheld. "
            "Form 1040 Schedule 1 Additional Income. Statement period May 2024."
        )
        # None of the keywords should be just "Box", "Statement", or "Form"
        for kw in result:
            assert kw.lower() not in {"box", "statement", "form"}

    def test_filters_generic_terms(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "The total amount for the period. Section 1 line item number. "
            "Report summary with account information and description of type."
        )
        single_word_generics = {"total", "amount", "period", "section", "line",
                                "item", "number", "report", "summary", "account",
                                "information", "description", "type"}
        for kw in result:
            if len(kw.split()) == 1:
                assert kw.lower() not in single_word_generics


class TestNumberFiltering:
    """Tests for number/dollar amount filtering."""

    def test_filters_pure_numbers(self):
        extractor = KeywordExtractor()
        result = extractor.extract(
            "W-2 Wage and Tax Statement. Box 1: $44,629.35. Box 2: $7,631.62. "
            "Social security wages: $44,629.35. Medicare tax withheld: $706.68."
        )
        for kw in result:
            # Keywords should not be pure dollar amounts or numbers
            cleaned = kw.replace(".", "").replace(",", "").replace("$", "").replace("-", "").strip()
            assert not cleaned.isdigit(), f"Got number keyword: {kw}"


class TestNEREntityMerge:
    """Tests for merging pre-computed NER entities."""

    def test_ner_entities_appear_first(self):
        extractor = KeywordExtractor()
        ner_entities = {
            "organization": ["University of Pittsburgh"],
            "person": ["Elizabeth A. Darling"],
        }
        result = extractor.extract(
            "W-2 Wage and Tax Statement for tax year 2024. "
            "Employer: University of Pittsburgh. Employee: Elizabeth A. Darling.",
            ner_entities=ner_entities,
        )
        assert len(result) > 0
        # NER entities should be at the front
        assert "University of Pittsburgh" in result[:3]
        assert "Elizabeth A. Darling" in result[:3]

    def test_filters_cardinal_money_percent(self):
        extractor = KeywordExtractor()
        ner_entities = {
            "organization": ["Fidelity Investments"],
            "money": ["$274,222.20", "$47,113.80"],
            "cardinal": ["65", "25", "10"],
            "percent": ["65%"],
        }
        result = extractor.extract(
            "Fidelity Investments Brokerage Statement. Total portfolio value: $274,222.20.",
            ner_entities=ner_entities,
        )
        assert "Fidelity Investments" in result
        # Money/cardinal/percent should NOT appear
        assert "$274,222.20" not in result
        assert "$47,113.80" not in result
        assert "65" not in result
        assert "65%" not in result

    def test_keeps_good_ner_types(self):
        extractor = KeywordExtractor()
        ner_entities = {
            "organization": ["Apple Inc."],
            "product": ["Vision Pro"],
            "event": ["WWDC"],
            "location": ["San Francisco"],
        }
        result = extractor.extract(
            "Apple Inc. unveiled Vision Pro at WWDC in San Francisco.",
            ner_entities=ner_entities,
        )
        assert "Apple Inc." in result
        assert "Vision Pro" in result

    def test_ner_entities_deduped_with_yake(self):
        extractor = KeywordExtractor()
        ner_entities = {
            "organization": ["Federal Reserve"],
        }
        result = extractor.extract(
            "The Federal Reserve raised interest rates. The Federal Reserve cited inflation.",
            ner_entities=ner_entities,
        )
        # Should not have duplicates
        lower_result = [kw.lower() for kw in result]
        assert len(lower_result) == len(set(lower_result))


class TestNounChunkMerge:
    """Tests for merging spaCy noun chunks via Doc object."""

    def _make_mock_doc(self, chunks_data):
        """Create a mock spaCy Doc with noun_chunks."""
        doc = MagicMock()
        mock_chunks = []
        for text, has_noun in chunks_data:
            chunk = MagicMock()
            chunk.text = text
            tokens = []
            for word in text.split():
                token = MagicMock()
                token.pos_ = "PROPN" if word[0].isupper() and has_noun else "DET"
                tokens.append(token)
            if has_noun:
                tokens[-1].pos_ = "NOUN"
            chunk.__iter__ = lambda self, t=tokens: iter(t)
            mock_chunks.append(chunk)
        doc.noun_chunks = mock_chunks
        return doc

    def test_noun_chunks_extracted(self):
        extractor = KeywordExtractor()
        doc = self._make_mock_doc([
            ("Investment Report Summary", True),
            ("Short-term capital gains", True),
            ("Qualified dividends", True),
        ])
        result = extractor.extract(
            "Investment Report Summary for Q1 2024. Short-term capital gains: $178.53. "
            "Qualified dividends: $2,380.00.",
            spacy_doc=doc,
        )
        assert "Investment Report Summary" in result

    def test_strips_leading_determiners(self):
        extractor = KeywordExtractor()
        doc = self._make_mock_doc([
            ("the Federal Reserve", True),
            ("a new policy", True),
            ("The Supreme Court", True),
        ])
        result = extractor.extract(
            "The Federal Reserve announced a new policy. The Supreme Court ruled.",
            spacy_doc=doc,
        )
        # Should strip "the", "a", "The"
        for kw in result:
            assert not kw.startswith("the ")
            assert not kw.startswith("a ")
            assert not kw.startswith("The ")

    def test_skips_short_chunks(self):
        extractor = KeywordExtractor()
        doc = self._make_mock_doc([
            ("it", False),
            ("he", False),
            ("the", False),
            ("Investment Report Summary", True),
        ])
        result = extractor.extract(
            "Investment Report Summary for the quarter.",
            spacy_doc=doc,
        )
        assert "it" not in result
        assert "he" not in result


class TestAllThreeCombined:
    """Tests for full hybrid: NER + noun chunks + YAKE."""

    def _make_mock_doc(self, chunks_data):
        doc = MagicMock()
        mock_chunks = []
        for text, has_noun in chunks_data:
            chunk = MagicMock()
            chunk.text = text
            tokens = []
            for word in text.split():
                token = MagicMock()
                token.pos_ = "PROPN" if word[0].isupper() else "NOUN" if has_noun else "DET"
                tokens.append(token)
            chunk.__iter__ = lambda self, t=tokens: iter(t)
            mock_chunks.append(chunk)
        doc.noun_chunks = mock_chunks
        return doc

    def test_all_three_layers_merge(self):
        extractor = KeywordExtractor()
        ner_entities = {
            "organization": ["Charles Schwab"],
            "person": ["Dana Jones"],
        }
        doc = self._make_mock_doc([
            ("Consolidated Form 1099", True),
            ("Total ordinary dividends", True),
        ])
        result = extractor.extract(
            "Charles Schwab Consolidated Form 1099. Account holders: Dana Jones. "
            "Total ordinary dividends: $5,805.00. Qualified dividends: $2,380.00.",
            top_n=6,
            ner_entities=ner_entities,
            spacy_doc=doc,
        )
        assert len(result) > 0
        # NER entities should come first
        assert result[0] in ["Charles Schwab", "Dana Jones"]
        # No duplicates
        lower_result = [kw.lower() for kw in result]
        assert len(lower_result) == len(set(lower_result))

    def test_dedup_across_layers(self):
        extractor = KeywordExtractor()
        ner_entities = {"organization": ["Federal Reserve"]}
        doc = self._make_mock_doc([("Federal Reserve", True)])
        result = extractor.extract(
            "The Federal Reserve raised interest rates.",
            ner_entities=ner_entities,
            spacy_doc=doc,
        )
        # "Federal Reserve" should appear only once despite being in both NER and noun chunks
        count = sum(1 for kw in result if kw.lower() == "federal reserve")
        assert count <= 1


class TestBatchExtraction:
    """Tests for batch extraction."""

    def test_batch_returns_list_of_lists(self):
        extractor = KeywordExtractor()
        texts = [
            "NASA's Hubble Space Telescope captured images of the Orion Nebula.",
            "The Federal Reserve raised interest rates by 25 basis points.",
        ]
        results = extractor.extract_batch(texts)
        assert len(results) == 2
        assert all(isinstance(r, list) for r in results)
        assert all(isinstance(kw, str) for r in results for kw in r)

    def test_empty_batch_returns_empty(self):
        extractor = KeywordExtractor()
        results = extractor.extract_batch([])
        assert results == []

    def test_batch_with_ner_entities(self):
        extractor = KeywordExtractor()
        texts = ["Apple Inc. released new products.", "Google announced AI features."]
        ner_list = [
            {"organization": ["Apple Inc."]},
            {"organization": ["Google"]},
        ]
        results = extractor.extract_batch(texts, ner_entities_list=ner_list)
        assert len(results) == 2
        assert "Apple Inc." in results[0]
        assert "Google" in results[1]

    def test_batch_respects_top_n(self):
        extractor = KeywordExtractor()
        texts = [
            "Long text about many topics including science, technology, and finance. "
            "The economy grew while tech stocks surged and new discoveries were made."
        ]
        results = extractor.extract_batch(texts, top_n=3)
        assert len(results[0]) <= 3
