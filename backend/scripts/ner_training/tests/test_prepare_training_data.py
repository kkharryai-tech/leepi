"""Tests for prepare_training_data.py — data merging, validation, splitting."""

import json
import pytest
from pathlib import Path


class TestValidation:
    """Test sample validation logic."""

    def test_valid_sample_passes(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {
            "tokens": ["John", "has", "diabetes"],
            "labels": ["B-person", "O", "B-disease"],
        }
        assert _validate_sample(sample) is True

    def test_empty_tokens_fails(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        assert _validate_sample({"tokens": [], "labels": []}) is False

    def test_mismatched_lengths_fails(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["a", "b"], "labels": ["O"]}
        assert _validate_sample(sample) is False

    def test_invalid_bio_prefix_fails(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["a"], "labels": ["X-person"]}
        assert _validate_sample(sample) is False

    def test_invalid_entity_type_fails(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["a"], "labels": ["B-nonexistent_type_xyz"]}
        assert _validate_sample(sample) is False

    def test_all_o_labels_passes(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["hello", "world"], "labels": ["O", "O"]}
        assert _validate_sample(sample) is True

    def test_orphan_i_tag_fails(self):
        """I- tag without preceding B- of same type should fail."""
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["a", "b"], "labels": ["O", "I-person"]}
        assert _validate_sample(sample) is False

    def test_i_tag_different_type_fails(self):
        """I- tag following B- of a different type should fail."""
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["a", "b"], "labels": ["B-person", "I-disease"]}
        assert _validate_sample(sample) is False

    def test_valid_bi_sequence_passes(self):
        """B- followed by I- of the same type should pass."""
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {"tokens": ["New", "York"], "labels": ["B-location", "I-location"]}
        assert _validate_sample(sample) is True


    def test_uppercase_ontonotes_labels_pass(self):
        """UPPERCASE OntoNotes labels should now pass validation."""
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {
            "tokens": ["John", "went", "to", "Paris"],
            "labels": ["B-PERSON", "O", "O", "B-GPE"],
        }
        assert _validate_sample(sample) is True

    def test_uppercase_bi_sequence_passes(self):
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {
            "tokens": ["New", "York", "City"],
            "labels": ["B-GPE", "I-GPE", "I-GPE"],
        }
        assert _validate_sample(sample) is True

    def test_mixed_case_labels_pass(self):
        """Mix of UPPERCASE core and lowercase domain labels should pass."""
        from backend.scripts.ner_training.prepare_training_data import _validate_sample
        sample = {
            "tokens": ["Dr.", "Smith", "treats", "diabetes"],
            "labels": ["O", "B-PERSON", "O", "B-disease"],
        }
        assert _validate_sample(sample) is True


class TestLabelRemapping:
    """Test _remap_labels() lowercase → UPPERCASE conversion."""

    def test_remaps_core_types(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["John", "has", "diabetes"],
            "labels": ["B-person", "O", "B-disease"],
        }]
        result = _remap_labels(samples)
        assert result[0]["labels"] == ["B-PERSON", "O", "B-disease"]

    def test_remaps_bi_sequence(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["New", "York"],
            "labels": ["B-location", "I-location"],
        }]
        result = _remap_labels(samples)
        assert result[0]["labels"] == ["B-GPE", "I-GPE"]

    def test_preserves_domain_types(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["metformin", "is", "a", "drug"],
            "labels": ["B-drug", "O", "O", "O"],
        }]
        result = _remap_labels(samples)
        assert result[0]["labels"] == ["B-drug", "O", "O", "O"]

    def test_preserves_o_tags(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["hello", "world"],
            "labels": ["O", "O"],
        }]
        result = _remap_labels(samples)
        assert result[0]["labels"] == ["O", "O"]

    def test_remaps_all_18_core_types(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        from backend.scripts.ner_training.entity_taxonomy import TRAINING_LABEL_REMAP
        for lower, upper in TRAINING_LABEL_REMAP.items():
            samples = [{"tokens": ["test"], "labels": [f"B-{lower}"]}]
            result = _remap_labels(samples)
            assert result[0]["labels"] == [f"B-{upper}"], (
                f"B-{lower} should become B-{upper}"
            )

    def test_mutates_in_place(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["John"],
            "labels": ["B-person"],
        }]
        result = _remap_labels(samples)
        assert result is samples  # Same list object
        assert samples[0]["labels"] == ["B-PERSON"]

    def test_complex_mixed_sample(self):
        from backend.scripts.ner_training.prepare_training_data import _remap_labels
        samples = [{
            "tokens": ["Dr.", "Smith", "diagnosed", "diabetes", "on", "Jan", "5"],
            "labels": ["O", "B-person", "O", "B-disease", "O", "B-date", "I-date"],
        }]
        result = _remap_labels(samples)
        assert result[0]["labels"] == [
            "O", "B-PERSON", "O", "B-disease", "O", "B-DATE", "I-DATE"
        ]


class TestDeduplication:
    """Test sample deduplication."""

    def test_removes_exact_duplicates(self):
        from backend.scripts.ner_training.prepare_training_data import _deduplicate
        samples = [
            {"tokens": ["a", "b"], "labels": ["O", "O"]},
            {"tokens": ["a", "b"], "labels": ["O", "O"]},
            {"tokens": ["c", "d"], "labels": ["O", "O"]},
        ]
        result = _deduplicate(samples)
        assert len(result) == 2

    def test_keeps_different_samples(self):
        from backend.scripts.ner_training.prepare_training_data import _deduplicate
        samples = [
            {"tokens": ["a"], "labels": ["O"]},
            {"tokens": ["b"], "labels": ["O"]},
        ]
        result = _deduplicate(samples)
        assert len(result) == 2

    def test_keeps_same_tokens_different_labels(self):
        """Same tokens with different labels are NOT duplicates."""
        from backend.scripts.ner_training.prepare_training_data import _deduplicate
        samples = [
            {"tokens": ["a", "b"], "labels": ["B-person", "O"]},
            {"tokens": ["a", "b"], "labels": ["O", "B-location"]},
        ]
        result = _deduplicate(samples)
        assert len(result) == 2


class TestSplitting:
    """Test train/dev/test splitting."""

    def test_split_ratios(self):
        from backend.scripts.ner_training.prepare_training_data import _split_data
        samples = [{"tokens": ["a"], "labels": ["O"], "source": "test"} for _ in range(100)]
        train, dev, test = _split_data(samples, 0.8, 0.1)
        assert len(train) == 80
        assert len(dev) == 10
        assert len(test) == 10

    def test_split_stratified_by_source(self):
        from backend.scripts.ner_training.prepare_training_data import _split_data
        samples = (
            [{"tokens": ["a"], "labels": ["O"], "source": "s1"} for _ in range(50)] +
            [{"tokens": ["b"], "labels": ["O"], "source": "s2"} for _ in range(50)]
        )
        train, dev, test = _split_data(samples, 0.8, 0.1)
        # Both sources should be represented in each split
        train_sources = {s["source"] for s in train}
        assert len(train_sources) == 2


class TestLabelStats:
    """Test label statistics computation."""

    def test_counts_b_tags_only(self):
        from backend.scripts.ner_training.prepare_training_data import _compute_label_stats
        samples = [
            {"labels": ["B-person", "I-person", "O", "B-disease"]},
        ]
        stats = _compute_label_stats(samples)
        assert stats["person"] == 1  # Only B- counted
        assert stats["disease"] == 1


class TestBalancing:
    """Test source balancing."""

    def test_caps_per_source(self):
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = [{"source": "big"} for _ in range(100)] + [{"source": "small"} for _ in range(10)]
        result = _balance_by_source(samples, max_per_source=20)
        big_count = sum(1 for s in result if s["source"] == "big")
        assert big_count == 20
        small_count = sum(1 for s in result if s["source"] == "small")
        assert small_count == 10

    def test_no_cap_returns_all(self):
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = [{"source": "s"} for _ in range(50)]
        result = _balance_by_source(samples, max_per_source=None)
        assert len(result) == 50


class TestSourceCaps:
    """Test per-source caps in _balance_by_source."""

    def test_source_caps_overrides_specific_source(self):
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = (
            [{"source": "finer_139", "tokens": ["a"], "labels": ["O"]} for _ in range(100)] +
            [{"source": "conll", "tokens": ["b"], "labels": ["O"]} for _ in range(50)]
        )
        result = _balance_by_source(samples, source_caps={"finer_139": 10})
        finer_count = sum(1 for s in result if s["source"] == "finer_139")
        assert finer_count == 10

    def test_source_caps_does_not_affect_other_sources(self):
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = (
            [{"source": "finer_139", "tokens": ["a"], "labels": ["O"]} for _ in range(100)] +
            [{"source": "conll", "tokens": ["b"], "labels": ["O"]} for _ in range(50)]
        )
        result = _balance_by_source(samples, source_caps={"finer_139": 10})
        conll_count = sum(1 for s in result if s["source"] == "conll")
        assert conll_count == 50  # Untouched

    def test_source_caps_none_no_effect(self):
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = [{"source": "big"} for _ in range(100)]
        result = _balance_by_source(samples, source_caps=None)
        assert len(result) == 100

    def test_source_caps_combined_with_max_per_source(self):
        """source_caps applied first, then max_per_source as global fallback."""
        from backend.scripts.ner_training.prepare_training_data import _balance_by_source
        samples = (
            [{"source": "finer_139", "tokens": ["a"], "labels": ["O"]} for _ in range(100)] +
            [{"source": "other", "tokens": ["b"], "labels": ["O"]} for _ in range(80)]
        )
        result = _balance_by_source(samples, max_per_source=30, source_caps={"finer_139": 10})
        finer_count = sum(1 for s in result if s["source"] == "finer_139")
        other_count = sum(1 for s in result if s["source"] == "other")
        assert finer_count == 10  # source_caps override
        assert other_count == 30  # max_per_source fallback


class TestOversampling:
    """Test source oversampling in _oversample_sources."""

    def test_oversample_doubles_source(self):
        from backend.scripts.ner_training.prepare_training_data import _oversample_sources
        samples = [
            {"source": "ontonotes", "tokens": ["a"], "labels": ["O"]},
            {"source": "ontonotes", "tokens": ["b"], "labels": ["O"]},
            {"source": "finer", "tokens": ["c"], "labels": ["O"]},
        ]
        result = _oversample_sources(samples, {"ontonotes": 2})
        onto_count = sum(1 for s in result if s["source"] == "ontonotes")
        finer_count = sum(1 for s in result if s["source"] == "finer")
        assert onto_count == 4  # 2 originals × 2
        assert finer_count == 1  # Untouched

    def test_oversample_preserves_other_sources(self):
        from backend.scripts.ner_training.prepare_training_data import _oversample_sources
        samples = [
            {"source": "a", "tokens": ["x"], "labels": ["O"]},
            {"source": "b", "tokens": ["y"], "labels": ["O"]},
        ]
        result = _oversample_sources(samples, {"a": 3})
        a_count = sum(1 for s in result if s["source"] == "a")
        b_count = sum(1 for s in result if s["source"] == "b")
        assert a_count == 3  # 1 × 3
        assert b_count == 1

    def test_oversample_none_no_effect(self):
        from backend.scripts.ner_training.prepare_training_data import _oversample_sources
        samples = [{"source": "s"} for _ in range(5)]
        result = _oversample_sources(samples, None)
        assert len(result) == 5

    def test_oversample_multiplier_1_no_change(self):
        from backend.scripts.ner_training.prepare_training_data import _oversample_sources
        samples = [{"source": "x", "tokens": ["a"], "labels": ["O"]} for _ in range(10)]
        result = _oversample_sources(samples, {"x": 1})
        assert len(result) == 10


class TestPrepareIntegration:
    """Integration test for the full prepare pipeline."""

    def test_prepare_with_jsonl_output(self, tmp_path):
        from backend.scripts.ner_training.prepare_training_data import prepare

        # Create mock mapped data (matches data_dir / "mapped" path)
        mapped_dir = tmp_path / "mapped"
        mapped_dir.mkdir(parents=True)

        samples = [
            {"tokens": ["John", "has", "diabetes"], "labels": ["B-person", "O", "B-disease"], "source": "test"},
        ] * 20

        with open(mapped_dir / "test_dataset.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

        result = prepare(tmp_path, tmp_path, spacy_format=False, seed=42)

        assert (tmp_path / "train.jsonl").exists()
        assert (tmp_path / "dev.jsonl").exists()
        assert (tmp_path / "test.jsonl").exists()
        assert (tmp_path / "metadata.json").exists()
        assert result["train"] + result["dev"] + result.get("test", 0) > 0

    def test_prepare_remaps_labels_in_output(self, tmp_path):
        """Verify that prepare() remaps labels in the output JSONL files."""
        from backend.scripts.ner_training.prepare_training_data import prepare

        mapped_dir = tmp_path / "mapped"
        mapped_dir.mkdir(parents=True)

        samples = [
            {"tokens": ["John", "went", "to", "Paris"], "labels": ["B-person", "O", "O", "B-location"], "source": "test"},
        ] * 20

        with open(mapped_dir / "test_dataset.jsonl", "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

        prepare(tmp_path, tmp_path, spacy_format=False, seed=42)

        # Read output and verify labels are remapped
        with open(tmp_path / "metadata.json") as f:
            metadata = json.load(f)
        label_dist = metadata["label_distribution"]
        # Should have PERSON and GPE (UPPERCASE), not person and location
        assert "PERSON" in label_dist
        assert "GPE" in label_dist
        assert "person" not in label_dist
        assert "location" not in label_dist
