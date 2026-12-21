"""
Tests for QueryEntityDetector thread safety and entity detection.
"""

import asyncio
import concurrent.futures
import threading

import pytest
from unittest.mock import MagicMock

from app.features.knowledge_graph.retrieval.query_entity_detector import (
    QueryEntityDetector,
)


class MockEntity:
    """Mock spaCy entity."""

    def __init__(self, text: str, label: str):
        self.text = text
        self.label_ = label


class MockDoc:
    """Mock spaCy Doc object."""

    def __init__(self, entities):
        self.ents = [MockEntity(t, l) for t, l in entities]


class TestQueryEntityDetectorBasic:
    """Tests for basic entity detection."""

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(self):
        detector = QueryEntityDetector(nlp=MagicMock())
        result = await detector.detect("")
        assert result == []

    @pytest.mark.asyncio
    async def test_none_nlp_uses_simple_detect(self):
        detector = QueryEntityDetector(nlp=None)
        result = await detector.detect("Apple Inc revenue")
        # Simple detect uses capitalization heuristic
        assert isinstance(result, list)

    @pytest.mark.asyncio
    async def test_nlp_extracts_entities(self):
        mock_nlp = MagicMock()
        mock_nlp.return_value = MockDoc([
            ("John Smith", "PERSON"),
            ("Google", "ORG"),
        ])
        detector = QueryEntityDetector(nlp=mock_nlp)
        result = await detector.detect("Tell me about John Smith at Google")
        assert len(result) == 2
        assert {"value": "John Smith", "type": "PERSON"} in result
        assert {"value": "Google", "type": "ORG"} in result

    @pytest.mark.asyncio
    async def test_deduplicates_entities(self):
        mock_nlp = MagicMock()
        mock_nlp.return_value = MockDoc([
            ("Apple", "ORG"),
            ("Apple", "ORG"),
        ])
        detector = QueryEntityDetector(nlp=mock_nlp)
        result = await detector.detect("Apple and Apple")
        assert len(result) == 1


class TestQueryEntityDetectorThreadSafety:
    """Tests for thread-safe NLP access via threading.Lock."""

    def test_has_lock_attribute(self):
        """QueryEntityDetector must have a threading.Lock."""
        detector = QueryEntityDetector(nlp=MagicMock())
        assert hasattr(detector, "_lock"), "QueryEntityDetector must have a _lock attribute"
        assert isinstance(detector._lock, type(threading.Lock()))

    @pytest.mark.asyncio
    async def test_concurrent_detect_no_crash(self):
        """Multiple concurrent detect() calls produce valid results."""
        mock_nlp = MagicMock()
        mock_nlp.return_value = MockDoc([("Alice", "PERSON")])

        detector = QueryEntityDetector(nlp=mock_nlp)

        async def worker(i):
            return await detector.detect(f"Query {i} about Alice")

        results = await asyncio.gather(*[worker(i) for i in range(8)])

        assert len(results) == 8
        for result in results:
            assert isinstance(result, list)
            assert len(result) == 1
            assert result[0]["value"] == "Alice"


class TestQueryEntityDetectorSimpleDetect:
    """Tests for the capitalization-based fallback detector."""

    def test_capitalized_words_detected(self):
        detector = QueryEntityDetector(nlp=None)
        result = detector._simple_detect("Revenue of Apple Inc")
        values = [e["value"] for e in result]
        assert "Apple Inc" in values or "Apple" in values

    def test_question_words_excluded(self):
        detector = QueryEntityDetector(nlp=None)
        result = detector._simple_detect("What is the revenue")
        values = [e["value"] for e in result]
        assert "What" not in values

    def test_empty_returns_empty(self):
        detector = QueryEntityDetector(nlp=None)
        result = detector._simple_detect("")
        assert result == []
