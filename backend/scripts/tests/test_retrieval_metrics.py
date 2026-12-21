"""Tests for retrieval quality metrics: MRR, NDCG, Hit Rate@K, Recall@K."""

import math
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from retrieval_metrics import (
    extract_key_terms,
    _resolve_key_terms,
    _MIN_KEY_TERMS,
    used_question_fallback,
    chunk_is_relevant,
    chunk_relevance_score,
    compute_mrr,
    compute_ndcg,
    compute_hit_rate_at_k,
    compute_recall_at_k,
    compute_all_retrieval_metrics,
)


# ---------------------------------------------------------------------------
# extract_key_terms
# ---------------------------------------------------------------------------

class TestExtractKeyTerms:
    def test_removes_stopwords(self):
        terms = extract_key_terms("The cat is on the mat")
        assert "the" not in terms
        assert "is" not in terms
        assert "on" not in terms
        assert "cat" in terms
        assert "mat" in terms

    def test_lowercases(self):
        terms = extract_key_terms("Python JavaScript RUST")
        assert terms == {"python", "javascript", "rust"}

    def test_strips_punctuation(self):
        terms = extract_key_terms("Hello, world! How's it going?")
        assert "hello" in terms
        assert "world" in terms
        assert "how's" in terms

    def test_empty_string(self):
        assert extract_key_terms("") == set()

    def test_only_stopwords(self):
        assert extract_key_terms("the is a an") == set()


# ---------------------------------------------------------------------------
# chunk_is_relevant
# ---------------------------------------------------------------------------

class TestChunkIsRelevant:
    def test_relevant_high_overlap(self):
        key_terms = {"mercury", "diameter", "4879", "km"}
        chunk = "Mercury has a diameter of 4,879 km and orbits the Sun."
        assert chunk_is_relevant(chunk, key_terms) is True

    def test_not_relevant_low_overlap(self):
        key_terms = {"mercury", "diameter", "4879", "km"}
        chunk = "Jupiter is the largest planet in the Solar System."
        assert chunk_is_relevant(chunk, key_terms) is False

    def test_threshold_boundary(self):
        key_terms = {"alpha", "beta", "gamma", "delta", "epsilon",
                     "zeta", "eta", "theta", "iota", "kappa"}
        # 3 out of 10 = 0.3, exactly at threshold
        chunk = "alpha beta gamma are Greek letters."
        assert chunk_is_relevant(chunk, key_terms, threshold=0.3) is True

    def test_empty_key_terms(self):
        assert chunk_relevance_score("some text", set()) == 0.0


# ---------------------------------------------------------------------------
# MRR
# ---------------------------------------------------------------------------

class TestMRR:
    def test_first_chunk_relevant(self):
        contexts = [
            "Mercury has a diameter of 4,879 km.",
            "Venus is the hottest planet.",
            "Earth supports life.",
        ]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_mrr(contexts, gt) == 1.0

    def test_second_chunk_relevant(self):
        contexts = [
            "Jupiter is the largest planet.",
            "Mercury has a diameter of 4,879 km.",
            "Earth supports life.",
        ]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_mrr(contexts, gt) == 0.5

    def test_third_chunk_relevant(self):
        contexts = [
            "Jupiter is the largest planet.",
            "Venus is the hottest planet.",
            "Mercury has a diameter of 4,879 km.",
        ]
        gt = "Mercury has a diameter of 4,879 km."
        assert abs(compute_mrr(contexts, gt) - 1/3) < 1e-9

    def test_no_relevant_chunk(self):
        contexts = [
            "Jupiter is the largest planet.",
            "Venus is the hottest planet.",
        ]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_mrr(contexts, gt) == 0.0

    def test_empty_contexts(self):
        assert compute_mrr([], "Some ground truth") == 0.0

    def test_empty_ground_truth(self):
        assert compute_mrr(["Some chunk"], "") == 0.0


# ---------------------------------------------------------------------------
# NDCG
# ---------------------------------------------------------------------------

class TestNDCG:
    def test_perfect_ranking(self):
        """All relevant chunks at top — NDCG should be 1.0."""
        contexts = [
            "Mercury diameter is 4,879 km.",
            "Mercury orbits in 88 days.",
            "Jupiter is unrelated.",
        ]
        gt = "Mercury has a diameter of 4,879 km and orbits in 88 Earth days."
        assert compute_ndcg(contexts, gt) == 1.0

    def test_worst_ranking(self):
        """Relevant chunk at bottom — NDCG should be < 1.0."""
        contexts = [
            "Jupiter is unrelated.",
            "Venus is unrelated.",
            "Saturn is unrelated.",
            "Mercury diameter is 4,879 km and orbits in 88 days.",
        ]
        gt = "Mercury has a diameter of 4,879 km and orbits in 88 Earth days."
        ndcg = compute_ndcg(contexts, gt)
        assert 0.0 < ndcg < 1.0

    def test_no_relevant_chunks(self):
        contexts = ["Jupiter info.", "Venus info."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_ndcg(contexts, gt) == 0.0

    def test_single_relevant_chunk(self):
        contexts = ["Mercury diameter is 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_ndcg(contexts, gt) == 1.0

    def test_empty_contexts(self):
        assert compute_ndcg([], "Some GT") == 0.0


# ---------------------------------------------------------------------------
# Hit Rate@K
# ---------------------------------------------------------------------------

class TestHitRateAtK:
    def test_hit_at_1_first_relevant(self):
        contexts = ["Mercury diameter 4,879 km.", "Venus info."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_hit_rate_at_k(contexts, gt, k=1) == 1.0

    def test_miss_at_1_third_relevant(self):
        contexts = ["Venus info.", "Jupiter info.", "Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_hit_rate_at_k(contexts, gt, k=1) == 0.0

    def test_hit_at_3_third_relevant(self):
        contexts = ["Venus info.", "Jupiter info.", "Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_hit_rate_at_k(contexts, gt, k=3) == 1.0

    def test_miss_at_10_no_relevant(self):
        contexts = [f"Irrelevant chunk {i}" for i in range(10)]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_hit_rate_at_k(contexts, gt, k=10) == 0.0

    def test_k_zero(self):
        assert compute_hit_rate_at_k(["chunk"], "gt", k=0) == 0.0

    def test_k_larger_than_contexts(self):
        contexts = ["Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        assert compute_hit_rate_at_k(contexts, gt, k=10) == 1.0


# ---------------------------------------------------------------------------
# Recall@K
# ---------------------------------------------------------------------------

class TestRecallAtK:
    def test_full_recall_at_1(self):
        contexts = ["Mercury has a diameter of 4,879 km and orbits in 88 days."]
        gt = "Mercury diameter 4,879 km orbits 88 days."
        recall = compute_recall_at_k(contexts, gt, k=1)
        assert recall == 1.0

    def test_partial_recall_at_1(self):
        contexts = ["Mercury has a diameter of 4,879 km."]
        gt = "Mercury diameter 4,879 km orbits 88 days."
        recall = compute_recall_at_k(contexts, gt, k=1)
        # Has mercury, diameter, 4879, km but not orbits, 88, days
        assert 0.0 < recall < 1.0

    def test_recall_increases_with_k(self):
        contexts = [
            "Mercury has a diameter of 4,879 km.",
            "Mercury orbits the Sun in 88 Earth days.",
        ]
        gt = "Mercury diameter 4,879 km orbits 88 days."
        recall_1 = compute_recall_at_k(contexts, gt, k=1)
        recall_2 = compute_recall_at_k(contexts, gt, k=2)
        assert recall_2 >= recall_1

    def test_zero_recall(self):
        contexts = ["Jupiter is the largest planet."]
        gt = "Mercury diameter 4,879 km."
        recall = compute_recall_at_k(contexts, gt, k=1)
        assert recall == 0.0

    def test_empty_contexts(self):
        assert compute_recall_at_k([], "some gt", k=5) == 0.0

    def test_empty_ground_truth(self):
        assert compute_recall_at_k(["chunk"], "", k=5) == 0.0


# ---------------------------------------------------------------------------
# compute_all_retrieval_metrics
# ---------------------------------------------------------------------------

class TestComputeAllRetrievalMetrics:
    def test_returns_all_keys(self):
        contexts = ["Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        result = compute_all_retrieval_metrics(contexts, gt)
        expected_keys = {
            "mrr", "ndcg", "question_fallback",
            "hit_rate_at_1", "hit_rate_at_3", "hit_rate_at_5", "hit_rate_at_10",
            "recall_at_1", "recall_at_3", "recall_at_5", "recall_at_10",
        }
        assert set(result.keys()) == expected_keys

    def test_numeric_values_are_floats(self):
        contexts = ["Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        result = compute_all_retrieval_metrics(contexts, gt)
        for k, v in result.items():
            if k == "question_fallback":
                assert isinstance(v, bool)
            else:
                assert isinstance(v, float)

    def test_custom_k_values(self):
        contexts = ["Mercury diameter 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km."
        result = compute_all_retrieval_metrics(contexts, gt, k_values=[1, 20])
        assert "hit_rate_at_1" in result
        assert "hit_rate_at_20" in result
        assert "hit_rate_at_3" not in result

    def test_empty_inputs(self):
        result = compute_all_retrieval_metrics([], "")
        assert all(v == 0.0 for v in result.values())

    def test_question_fallback_passed_through(self):
        contexts = ["The European Union changed its stance towards X regarding disinformation policies."]
        gt = "no"
        # Without question: "no" is a stopword → 0 key terms → all zeros
        result_no_q = compute_all_retrieval_metrics(contexts, gt)
        assert result_no_q["mrr"] == 0.0
        assert result_no_q["question_fallback"] is False
        # With question: falls back to question terms → finds relevant chunk
        question = "Has the stance of the European Union towards X regarding disinformation changed?"
        result_with_q = compute_all_retrieval_metrics(contexts, gt, question=question)
        assert result_with_q["mrr"] > 0.0
        assert result_with_q["question_fallback"] is True

    def test_question_fallback_flag_false_for_long_gt(self):
        contexts = ["Mercury has a diameter of 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km and orbits in 88 Earth days."
        result = compute_all_retrieval_metrics(contexts, gt, question="What is Mercury's diameter?")
        assert result["question_fallback"] is False


# ---------------------------------------------------------------------------
# _resolve_key_terms — question fallback
# ---------------------------------------------------------------------------

class TestUsedQuestionFallback:
    def test_true_for_yes_no_gt(self):
        assert used_question_fallback("no", "Did the EU change its stance?") is True
        assert used_question_fallback("Yes", "Was fraud committed?") is True

    def test_false_for_long_gt(self):
        assert used_question_fallback("Mercury has a diameter of 4879 km and orbits the Sun", "What is Mercury?") is False

    def test_false_without_question(self):
        assert used_question_fallback("no") is False
        assert used_question_fallback("no", None) is False

    def test_false_when_question_is_empty(self):
        assert used_question_fallback("no", "") is False

    def test_true_for_single_word_gt(self):
        assert used_question_fallback("ChatGPT", "Which AI chatbot grew fastest?") is True

    def test_false_at_min_terms_boundary(self):
        # "Sam Bankman-Fried" → 3 terms = _MIN_KEY_TERMS → no fallback
        assert used_question_fallback("Sam Bankman-Fried", "Who committed fraud?") is False


class TestResolveKeyTerms:
    def test_uses_gt_when_sufficient_terms(self):
        gt = "Mercury has a diameter of 4,879 km and orbits in 88 days"
        question = "What is the diameter of Mercury?"
        terms = _resolve_key_terms(gt, question)
        # gt has enough terms (mercury, diameter, 4879, km, orbits, 88, days) → use gt
        assert "mercury" in terms
        assert "diameter" in terms
        assert "orbits" in terms

    def test_falls_back_to_question_when_gt_is_no(self):
        gt = "no"
        question = "Does the European Union regulate disinformation on social media?"
        terms = _resolve_key_terms(gt, question)
        # "no" is a stopword → 0 terms → falls back to question
        assert "european" in terms
        assert "union" in terms
        assert "disinformation" in terms

    def test_falls_back_to_question_when_gt_is_yes(self):
        gt = "Yes"
        question = "Did Sam Bankman-Fried commit fraud at FTX?"
        terms = _resolve_key_terms(gt, question)
        # "yes" is only 1 term (< _MIN_KEY_TERMS) → falls back to question
        assert "sam" in terms
        assert "bankman" in terms
        assert "fraud" in terms

    def test_falls_back_when_gt_is_single_word(self):
        gt = "ChatGPT"
        question = "Which AI chatbot reached 100 million users fastest?"
        terms = _resolve_key_terms(gt, question)
        # "chatgpt" is 1 term → falls back to question
        assert "chatbot" in terms
        assert "100" in terms
        assert "million" in terms

    def test_no_fallback_without_question(self):
        gt = "yes"
        terms = _resolve_key_terms(gt, question=None)
        assert terms == {"yes"}

    def test_no_fallback_when_question_is_empty(self):
        gt = "yes"
        terms = _resolve_key_terms(gt, question="")
        assert terms == {"yes"}

    def test_gt_with_exactly_min_terms_uses_gt(self):
        # _MIN_KEY_TERMS = 3
        gt = "Sam Bankman-Fried"  # → {"sam", "bankman", "fried"} = 3 terms
        question = "Who committed fraud at FTX?"
        terms = _resolve_key_terms(gt, question)
        assert terms == {"sam", "bankman", "fried"}


# ---------------------------------------------------------------------------
# Question fallback in individual metric functions
# ---------------------------------------------------------------------------

class TestMRRQuestionFallback:
    def test_yes_no_gt_without_question_returns_zero(self):
        contexts = ["The European Union changed its stance towards X regarding disinformation policies."]
        assert compute_mrr(contexts, "no") == 0.0

    def test_yes_no_gt_with_question_finds_relevant(self):
        # Chunk contains enough question terms to be relevant
        contexts = ["The European Union changed its stance towards X regarding disinformation policies."]
        question = "Has the stance of the European Union towards X regarding disinformation changed?"
        assert compute_mrr(contexts, "no", question=question) > 0.0

    def test_long_gt_ignores_question(self):
        contexts = ["Mercury has a diameter of 4,879 km."]
        gt = "Mercury has a diameter of 4,879 km and orbits in 88 Earth days."
        question = "Completely irrelevant question about pandas?"
        # gt has enough terms → question is ignored → chunk is relevant
        assert compute_mrr(contexts, gt, question=question) == 1.0


class TestNDCGQuestionFallback:
    def test_yes_no_gt_with_question(self):
        contexts = [
            "Unrelated sports article about basketball.",
            "The European Union changed its stance towards X regarding disinformation and illegal content.",
        ]
        question = "Has the European Union stance on X regarding disinformation changed?"
        assert compute_ndcg(contexts, "no", question=question) > 0.0
        assert compute_ndcg(contexts, "no") == 0.0


class TestHitRateQuestionFallback:
    def test_yes_no_gt_with_question(self):
        contexts = ["Sam Bankman-Fried was convicted of fraud at FTX."]
        question = "Did Sam Bankman-Fried commit fraud at FTX?"
        assert compute_hit_rate_at_k(contexts, "Yes", k=1, question=question) == 1.0
        assert compute_hit_rate_at_k(contexts, "Yes", k=1) == 0.0


class TestRecallQuestionFallback:
    def test_yes_no_gt_with_question(self):
        contexts = ["Sam Bankman-Fried was convicted of fraud at FTX."]
        question = "Did Sam Bankman-Fried commit fraud at FTX?"
        recall_with = compute_recall_at_k(contexts, "Yes", k=1, question=question)
        recall_without = compute_recall_at_k(contexts, "Yes", k=1)
        assert recall_with > 0.0
        assert recall_without == 0.0
