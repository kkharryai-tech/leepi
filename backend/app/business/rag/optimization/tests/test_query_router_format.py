"""Tests for QueryRouter._detect_format_intent() — SmartCards format detection."""

import pytest

from app.business.rag.optimization.query_router import QueryRouter


class TestDetectFormatIntent:
    """Tests for format intent detection (regex-based, no LLM)."""

    # -- Table (comparison) --
    def test_compare_x_and_y(self):
        assert QueryRouter._detect_format_intent("Compare PDF and DOCX processing") == "table"

    def test_versus(self):
        assert QueryRouter._detect_format_intent("Redis vs Memcached for caching") == "table"

    def test_differences_between(self):
        assert QueryRouter._detect_format_intent("What are the differences between v1 and v2?") == "table"

    def test_pros_and_cons(self):
        assert QueryRouter._detect_format_intent("Pros and cons of microservices") == "table"

    # -- List --
    def test_list_all(self):
        assert QueryRouter._detect_format_intent("List all supported file types") == "list"

    def test_key_features(self):
        assert QueryRouter._detect_format_intent("What are the key features of the RAG pipeline?") == "list"

    def test_top_n(self):
        assert QueryRouter._detect_format_intent("Top 5 reasons for churn") == "list"

    def test_steps_to(self):
        assert QueryRouter._detect_format_intent("Steps to deploy on Railway") == "list"

    # -- Timeline --
    def test_timeline_of(self):
        assert QueryRouter._detect_format_intent("Timeline of NER model improvements") == "timeline"

    def test_history_of(self):
        assert QueryRouter._detect_format_intent("History of the authentication module") == "timeline"

    def test_evolution_of(self):
        assert QueryRouter._detect_format_intent("Evolution of the upload pipeline") == "timeline"

    # -- Metric --
    def test_how_many(self):
        assert QueryRouter._detect_format_intent("How many users signed up last week?") == "metric"

    def test_percentage(self):
        assert QueryRouter._detect_format_intent("What percentage of queries use multi-hop?") == "metric"

    def test_total(self):
        assert QueryRouter._detect_format_intent("What is the total storage used?") == "metric"

    # -- Chart --
    def test_trend(self):
        assert QueryRouter._detect_format_intent("Show me the trend in query latency") == "chart"

    def test_growth(self):
        assert QueryRouter._detect_format_intent("User growth over the year") == "chart"

    def test_breakdown(self):
        assert QueryRouter._detect_format_intent("Give me a breakdown of document types") == "chart"

    # -- No format hint (simple queries) --
    def test_what_is(self):
        assert QueryRouter._detect_format_intent("What is the default context window?") is None

    def test_explain(self):
        assert QueryRouter._detect_format_intent("Explain how the reranker works") is None

    def test_who_wrote(self):
        assert QueryRouter._detect_format_intent("Who wrote this document?") is None

    def test_simple_question(self):
        assert QueryRouter._detect_format_intent("What does the RAG pipeline do?") is None
