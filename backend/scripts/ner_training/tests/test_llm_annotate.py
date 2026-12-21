"""Tests for llm_annotate.py — Claude annotation logic (no API calls)."""

import pytest


class TestAnnotationsToBio:
    """Test character-offset to BIO tag conversion."""

    def test_single_entity(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio

        text = "Mumbai is a city"
        annotations = [{"text": "Mumbai", "start": 0, "end": 6, "label": "indian_city"}]

        result = _annotations_to_bio(text, annotations)
        assert result is not None
        tokens, labels = result
        assert tokens[0] == "Mumbai"
        assert labels[0] == "B-indian_city"
        assert labels[1] == "O"

    def test_multi_token_entity(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio

        text = "New York is great"
        annotations = [{"text": "New York", "start": 0, "end": 8, "label": "us_city"}]

        result = _annotations_to_bio(text, annotations)
        assert result is not None
        tokens, labels = result
        assert labels[0] == "B-us_city"
        assert labels[1] == "I-us_city"
        assert labels[2] == "O"

    def test_multiple_entities(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio

        text = "Maharashtra has Mumbai"
        annotations = [
            {"text": "Maharashtra", "start": 0, "end": 11, "label": "indian_state"},
            {"text": "Mumbai", "start": 16, "end": 22, "label": "indian_city"},
        ]

        result = _annotations_to_bio(text, annotations)
        assert result is not None
        tokens, labels = result
        assert labels[0] == "B-indian_state"
        assert labels[2] == "B-indian_city"

    def test_empty_annotations_returns_none(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio
        result = _annotations_to_bio("some text", [])
        assert result is None

    def test_invalid_offsets_skipped(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio

        text = "hello world"
        annotations = [{"text": "x", "start": 100, "end": 50, "label": "person"}]
        result = _annotations_to_bio(text, annotations)
        assert result is None

    def test_missing_label_skipped(self):
        from backend.scripts.ner_training.llm_annotate import _annotations_to_bio

        text = "hello world"
        annotations = [{"text": "hello", "start": 0, "end": 5, "label": ""}]
        result = _annotations_to_bio(text, annotations)
        assert result is None


class TestGapTypeConfig:
    """Test gap type domain configuration."""

    def test_all_domains_have_types_and_topics(self):
        from backend.scripts.ner_training.llm_annotate import GAP_TYPES_BY_DOMAIN

        assert len(GAP_TYPES_BY_DOMAIN) >= 5
        for domain, config in GAP_TYPES_BY_DOMAIN.items():
            assert "types" in config, f"Missing types for {domain}"
            assert "wiki_topics" in config, f"Missing wiki_topics for {domain}"
            assert len(config["types"]) >= 3, f"Too few types for {domain}"
            assert len(config["wiki_topics"]) >= 3, f"Too few topics for {domain}"

    def test_gap_types_are_valid_entity_types(self):
        """All gap types should be in our 200-type taxonomy."""
        from backend.scripts.ner_training.llm_annotate import GAP_TYPES_BY_DOMAIN
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES

        for domain, config in GAP_TYPES_BY_DOMAIN.items():
            for entity_type in config["types"]:
                assert entity_type in ENTITY_TYPES, (
                    f"Gap type '{entity_type}' (domain={domain}) not in taxonomy"
                )
