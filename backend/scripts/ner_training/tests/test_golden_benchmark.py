"""Tests for golden_benchmark evaluation logic."""

import pytest

from backend.scripts.ner_training.golden_benchmark import (
    SpanMatch,
    _compute_semeval_metrics,
    _match_spans,
    _normalize_label,
    _per_type_metrics,
    CONLL_LABEL_MAP,
)


# ---------------------------------------------------------------------------
# Label normalization
# ---------------------------------------------------------------------------

class TestLabelNormalization:
    """Test _normalize_label maps model labels to canonical form."""

    def test_uppercase_passthrough(self):
        """UPPERCASE OntoNotes labels pass through unchanged."""
        assert _normalize_label("PERSON") == "PERSON"
        assert _normalize_label("ORG") == "ORG"
        assert _normalize_label("GPE") == "GPE"
        assert _normalize_label("DATE") == "DATE"

    def test_lowercase_maps_to_uppercase(self):
        """Lowercase custom labels map to UPPERCASE canonical."""
        assert _normalize_label("person") == "PERSON"
        assert _normalize_label("organization") == "ORG"
        assert _normalize_label("location") == "GPE"
        assert _normalize_label("date") == "DATE"

    def test_domain_labels_passthrough(self):
        """Domain-specific lowercase labels stay unchanged."""
        assert _normalize_label("disease") == "disease"
        assert _normalize_label("chemical_compound") == "chemical_compound"
        assert _normalize_label("financial_metric") == "financial_metric"
        assert _normalize_label("species") == "species"

    def test_conll_labels_mapped(self):
        """CoNLL-2003 labels mapped correctly."""
        assert CONLL_LABEL_MAP["PER"] == "PERSON"
        assert CONLL_LABEL_MAP["LOC"] == "GPE"
        assert CONLL_LABEL_MAP["ORG"] == "ORG"
        assert CONLL_LABEL_MAP["MISC"] == "MISC"

    def test_custom_model_labels(self):
        """en_custom_ner specific labels normalize correctly."""
        assert _normalize_label("country") == "GPE"
        assert _normalize_label("us_state") == "GPE"
        assert _normalize_label("indian_state") == "GPE"
        assert _normalize_label("company") == "ORG"
        assert _normalize_label("university") == "ORG"


# ---------------------------------------------------------------------------
# Span matching — SemEval'13 error categories
# ---------------------------------------------------------------------------

class TestSpanMatching:
    """Test _match_spans classifies COR/INC/PAR/MIS/SPU correctly."""

    def test_exact_match_cor(self):
        """Exact boundary + exact type → COR."""
        gold = [(0, 12, "PERSON")]
        pred = [(0, 12, "PERSON")]
        matches = _match_spans(gold, pred)
        assert len(matches) == 1
        assert matches[0].category == "COR"

    def test_wrong_type_inc(self):
        """Exact boundary, wrong type → INC."""
        gold = [(0, 12, "PERSON")]
        pred = [(0, 12, "ORG")]
        matches = _match_spans(gold, pred)
        cor_inc = [m for m in matches if m.category in ("COR", "INC")]
        assert len(cor_inc) == 1
        assert cor_inc[0].category == "INC"

    def test_partial_overlap_par(self):
        """Partial boundary overlap → PAR."""
        gold = [(0, 12, "PERSON")]   # "Barack Obama"
        pred = [(7, 12, "PERSON")]   # "Obama" (overlap chars 7-12)
        matches = _match_spans(gold, pred)
        gold_matches = [m for m in matches if m.gold is not None]
        assert len(gold_matches) == 1
        assert gold_matches[0].category == "PAR"

    def test_missing_mis(self):
        """Gold entity not predicted → MIS."""
        gold = [(0, 12, "PERSON")]
        pred = []
        matches = _match_spans(gold, pred)
        assert len(matches) == 1
        assert matches[0].category == "MIS"

    def test_spurious_spu(self):
        """Prediction with no gold match → SPU."""
        gold = []
        pred = [(0, 12, "PERSON")]
        matches = _match_spans(gold, pred)
        assert len(matches) == 1
        assert matches[0].category == "SPU"

    def test_multiple_entities_mixed(self):
        """Multiple entities with mixed results."""
        gold = [(0, 12, "PERSON"), (20, 30, "ORG"), (40, 50, "DATE")]
        pred = [(0, 12, "PERSON"), (20, 30, "GPE")]
        # PERSON → COR, ORG vs GPE → INC, DATE → MIS
        matches = _match_spans(gold, pred)
        categories = {m.category for m in matches}
        assert "COR" in categories
        assert "INC" in categories
        assert "MIS" in categories

    def test_no_double_matching(self):
        """Each pred matched to at most 1 gold (greedy)."""
        gold = [(0, 5, "PERSON"), (10, 15, "PERSON")]
        pred = [(0, 5, "PERSON")]
        matches = _match_spans(gold, pred)
        cor = [m for m in matches if m.category == "COR"]
        mis = [m for m in matches if m.category == "MIS"]
        assert len(cor) == 1
        assert len(mis) == 1


# ---------------------------------------------------------------------------
# Metric computation — SemEval'13 schemas
# ---------------------------------------------------------------------------

class TestMetricComputation:
    """Test _compute_semeval_metrics P/R/F1 formulas."""

    def test_perfect_score(self):
        """All COR → P=R=F1=1.0."""
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=(10, 15, "ORG"), pred=(10, 15, "ORG"), category="COR"),
        ]
        metrics = _compute_semeval_metrics(matches)
        assert metrics["strict"]["f1"] == pytest.approx(1.0)
        assert metrics["exact"]["f1"] == pytest.approx(1.0)

    def test_strict_metrics(self):
        """Strict: only COR counts, INC/PAR don't.
        1 COR + 1 INC + 1 MIS.
        POSSIBLE = 3, ACTUAL = 2.
        Strict P = 1/2, R = 1/3, F1 = 2*(0.5*0.333)/(0.5+0.333) = 0.4
        """
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=(10, 15, "ORG"), pred=(10, 15, "GPE"), category="INC"),
            SpanMatch(gold=(20, 25, "DATE"), pred=None, category="MIS"),
        ]
        metrics = _compute_semeval_metrics(matches)
        assert metrics["strict"]["precision"] == pytest.approx(0.5)
        assert metrics["strict"]["recall"] == pytest.approx(1.0 / 3.0)

    def test_exact_metrics_ignores_type(self):
        """Exact: boundary match counts regardless of type.
        1 COR + 1 INC (but boundary matches) → both count as correct for exact.
        POSSIBLE = 3, ACTUAL = 2.
        Exact P = 2/2 = 1.0, R = 2/3 ≈ 0.667
        """
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=(10, 15, "ORG"), pred=(10, 15, "GPE"), category="INC"),
            SpanMatch(gold=(20, 25, "DATE"), pred=None, category="MIS"),
        ]
        metrics = _compute_semeval_metrics(matches)
        assert metrics["exact"]["precision"] == pytest.approx(1.0)
        assert metrics["exact"]["recall"] == pytest.approx(2.0 / 3.0)

    def test_partial_metrics_half_credit(self):
        """Partial: PAR gets 0.5 credit.
        1 COR + 1 PAR + 1 MIS.
        POSSIBLE = 3, ACTUAL = 2.
        Partial P = (1 + 0.5) / 2 = 0.75
        Partial R = (1 + 0.5) / 3 = 0.5
        """
        matches = [
            SpanMatch(gold=(0, 12, "PERSON"), pred=(0, 12, "PERSON"), category="COR"),
            SpanMatch(gold=(20, 30, "ORG"), pred=(22, 30, "ORG"), category="PAR"),
            SpanMatch(gold=(40, 50, "DATE"), pred=None, category="MIS"),
        ]
        metrics = _compute_semeval_metrics(matches)
        assert metrics["partial"]["precision"] == pytest.approx(0.75)
        assert metrics["partial"]["recall"] == pytest.approx(0.5)

    def test_zero_predictions(self):
        """No predictions → P=0, R=0, F1=0."""
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=None, category="MIS"),
        ]
        metrics = _compute_semeval_metrics(matches)
        assert metrics["strict"]["precision"] == pytest.approx(0.0)
        assert metrics["strict"]["recall"] == pytest.approx(0.0)
        assert metrics["strict"]["f1"] == pytest.approx(0.0)

    def test_type_schema(self):
        """Type: overlap + matching type counts. INC (wrong type) doesn't count."""
        matches = [
            SpanMatch(gold=(0, 12, "PERSON"), pred=(0, 12, "PERSON"), category="COR"),
            SpanMatch(gold=(20, 30, "ORG"), pred=(20, 30, "GPE"), category="INC"),
        ]
        metrics = _compute_semeval_metrics(matches)
        # Type schema: COR counts, INC doesn't (wrong type)
        # POSSIBLE=2, ACTUAL=2, COR=1
        assert metrics["type"]["precision"] == pytest.approx(0.5)
        assert metrics["type"]["recall"] == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Per-type metrics
# ---------------------------------------------------------------------------

class TestPerTypeMetrics:
    """Test _per_type_metrics computes per-entity-type P/R/F1."""

    def test_single_type_perfect(self):
        """Single type, all correct → F1=1.0."""
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=(10, 15, "PERSON"), pred=(10, 15, "PERSON"), category="COR"),
        ]
        per_type = _per_type_metrics(matches)
        assert "PERSON" in per_type
        assert per_type["PERSON"]["f1"] == pytest.approx(1.0)

    def test_multiple_types(self):
        """Different types have different scores."""
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=(10, 15, "ORG"), pred=None, category="MIS"),
        ]
        per_type = _per_type_metrics(matches)
        assert per_type["PERSON"]["recall"] == pytest.approx(1.0)
        assert per_type["ORG"]["recall"] == pytest.approx(0.0)

    def test_spurious_counted_for_type(self):
        """SPU predictions affect precision for their type."""
        matches = [
            SpanMatch(gold=(0, 5, "PERSON"), pred=(0, 5, "PERSON"), category="COR"),
            SpanMatch(gold=None, pred=(10, 15, "PERSON"), category="SPU"),
        ]
        per_type = _per_type_metrics(matches)
        # 1 COR + 1 SPU for PERSON → P = 1/2
        assert per_type["PERSON"]["precision"] == pytest.approx(0.5)
        assert per_type["PERSON"]["recall"] == pytest.approx(1.0)
