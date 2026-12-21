#!/usr/bin/env python3
"""Deterministic RAG Evaluation — Industry-Standard Metrics.

Replaces non-deterministic LLM-as-judge (RAGAS faithfulness, context recall)
with reproducible metrics: SQuAD Token F1, Exact Match, BERTScore, ROUGE-L,
Semantic Similarity, Retrieval Hit Rate, MRR@K.

Usage:
    # Evaluate existing RAGAS CSV
    python3 backend/scripts/deterministic_eval.py --csv ragas_per_sample_prod_20260310_085710.csv

    # A/B comparison of two runs
    python3 backend/scripts/deterministic_eval.py \
        --csv-a ragas_per_sample_prod_20260310_085710.csv \
        --csv-b ragas_per_sample_prod_20260310_114014.csv \
        --labels "Jina v2" "BGE-v2-m3"
"""

import argparse
import ast
import csv
import html as html_mod
import json
import math
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# SQuAD-standard answer normalization
# ---------------------------------------------------------------------------

def normalize_answer(s: str) -> str:
    """SQuAD official normalization: lowercase, remove articles/punctuation/whitespace."""
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return " ".join(s.split())


# ---------------------------------------------------------------------------
# Tier 1: Answer Quality (all deterministic)
# ---------------------------------------------------------------------------

def exact_match(answer: str, ground_truth: str) -> float:
    """SQuAD Exact Match — 1.0 if normalized strings are identical."""
    return 1.0 if normalize_answer(answer) == normalize_answer(ground_truth) else 0.0


def token_f1(answer: str, ground_truth: str) -> float:
    """SQuAD Token F1 — harmonic mean of token precision and recall."""
    pred_tokens = normalize_answer(answer).split()
    gt_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 1.0 if pred_tokens == gt_tokens else 0.0
    common = set(pred_tokens) & set(gt_tokens)
    if not common:
        return 0.0
    # Count token occurrences (not just set intersection)
    from collections import Counter
    pred_counts = Counter(pred_tokens)
    gt_counts = Counter(gt_tokens)
    num_common = sum(min(pred_counts[t], gt_counts[t]) for t in common)
    precision = num_common / len(pred_tokens)
    recall = num_common / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)


def rouge_l(answer: str, ground_truth: str) -> float:
    """ROUGE-L F1 — longest common subsequence based metric."""
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        print("WARN: rouge-score not installed, skipping ROUGE-L (pip install rouge-score)")
        return float("nan")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(ground_truth, answer)
    return scores["rougeL"].fmeasure


class BERTScoreEvaluator:
    """Lazy-loaded BERTScore evaluator (downloads roberta-large on first use)."""

    def __init__(self):
        self._scorer = None

    def _load(self):
        if self._scorer is not None:
            return
        try:
            from bert_score import BERTScorer
            print("Loading BERTScore model (roberta-large)...")
            self._scorer = BERTScorer(lang="en", model_type="roberta-large", rescale_with_baseline=True)
            print("BERTScore model loaded.")
        except ImportError:
            print("WARN: bert-score not installed, skipping BERTScore (pip install bert-score)")
            self._scorer = "unavailable"

    def score_batch(self, answers: list[str], ground_truths: list[str]) -> list[float]:
        """Batch BERTScore F1 — much faster than per-sample."""
        self._load()
        if self._scorer == "unavailable":
            return [float("nan")] * len(answers)
        _, _, f1 = self._scorer.score(answers, ground_truths)
        return f1.tolist()


class SemanticSimilarityEvaluator:
    """Cosine similarity using sentence-transformers (already installed)."""

    def __init__(self):
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import SentenceTransformer
            print("Loading sentence-transformers model (all-MiniLM-L6-v2)...")
            self._model = SentenceTransformer("all-MiniLM-L6-v2")
            print("Semantic similarity model loaded.")
        except ImportError:
            print("WARN: sentence-transformers not installed, skipping semantic similarity")
            self._model = "unavailable"

    def score_batch(self, answers: list[str], ground_truths: list[str]) -> list[float]:
        """Batch cosine similarity."""
        self._load()
        if self._model == "unavailable":
            return [float("nan")] * len(answers)
        emb_a = self._model.encode(answers, show_progress_bar=False, convert_to_numpy=True)
        emb_g = self._model.encode(ground_truths, show_progress_bar=False, convert_to_numpy=True)
        # Row-wise cosine similarity
        dot = np.sum(emb_a * emb_g, axis=1)
        norm_a = np.linalg.norm(emb_a, axis=1)
        norm_g = np.linalg.norm(emb_g, axis=1)
        sims = dot / (norm_a * norm_g + 1e-10)
        return sims.tolist()


# ---------------------------------------------------------------------------
# Tier 2: Retrieval Quality
# ---------------------------------------------------------------------------

def answer_in_context(contexts: list[str], ground_truth: str) -> float:
    """Does any retrieved context contain the ground truth (normalized substring match)?"""
    gt_norm = normalize_answer(ground_truth)
    gt_tokens = set(gt_norm.split())
    if not gt_tokens:
        return 1.0
    for ctx in contexts:
        ctx_norm = normalize_answer(ctx)
        ctx_tokens = set(ctx_norm.split())
        # If ≥80% of ground truth tokens appear in context, count as hit
        overlap = len(gt_tokens & ctx_tokens) / len(gt_tokens)
        if overlap >= 0.8:
            return 1.0
    return 0.0


def mrr_at_k(contexts: list[str], ground_truth: str, k: int = 10) -> float:
    """Mean Reciprocal Rank — rank of first context containing ≥80% of ground truth tokens."""
    gt_norm = normalize_answer(ground_truth)
    gt_tokens = set(gt_norm.split())
    if not gt_tokens:
        return 1.0
    for i, ctx in enumerate(contexts[:k]):
        ctx_norm = normalize_answer(ctx)
        ctx_tokens = set(ctx_norm.split())
        overlap = len(gt_tokens & ctx_tokens) / len(gt_tokens)
        if overlap >= 0.8:
            return 1.0 / (i + 1)
    return 0.0


# ---------------------------------------------------------------------------
# Tier 3: System Quality
# ---------------------------------------------------------------------------

_REFUSAL_PATTERNS = [
    r"i (?:don'?t|do not) have (?:enough |sufficient )?(?:information|context|data)",
    r"(?:cannot|can'?t|unable to) (?:find|determine|answer|provide)",
    r"no (?:relevant |specific )?(?:information|data|context) (?:was |is )?(?:found|available)",
    r"i'?m (?:sorry|afraid),? (?:but )?i (?:cannot|can'?t|don'?t)",
    r"based on the (?:provided |available )?(?:context|documents?),? (?:i |there )?(?:cannot|can'?t|is no)",
]
_REFUSAL_RE = re.compile("|".join(_REFUSAL_PATTERNS), re.IGNORECASE)


def is_refusal(answer: str) -> bool:
    """Detect if the answer is a refusal to answer."""
    if len(answer.strip()) < 20:
        return True
    return bool(_REFUSAL_RE.search(answer[:500]))


def has_citations(answer: str) -> bool:
    """Detect if answer contains citation markers like [1], [2], etc."""
    return bool(re.search(r"\[\d+\]", answer))


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

def _safe_parse_contexts(raw: str) -> list[str]:
    """Parse retrieved_contexts column — it's a Python list literal."""
    if not raw or raw == "[]":
        return []
    try:
        parsed = ast.literal_eval(raw)
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
    except (ValueError, SyntaxError):
        pass
    return [raw]


def load_csv(path: str) -> list[dict]:
    """Load ragas_per_sample CSV into list of sample dicts."""
    samples = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            answer = row.get("response", "").strip()
            ground_truth = row.get("reference", "").strip()
            if not answer or not ground_truth:
                continue
            samples.append({
                "question": row.get("user_input", ""),
                "answer": answer,
                "ground_truth": ground_truth,
                "contexts": _safe_parse_contexts(row.get("retrieved_contexts", "")),
                "source": row.get("source", "unknown"),
                "doc_id": row.get("doc_id", "unknown"),
                "latency_retrieval_ms": _safe_float(row.get("latency_retrieval_ms")),
                "latency_synthesis_ms": _safe_float(row.get("latency_synthesis_ms")),
            })
    return samples


def _safe_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


# ---------------------------------------------------------------------------
# Batch evaluation
# ---------------------------------------------------------------------------

def evaluate_batch(
    samples: list[dict],
    use_bertscore: bool = True,
    use_semantic_sim: bool = True,
) -> tuple[list[dict], dict]:
    """Evaluate all samples, return (per_sample_results, aggregate_scores)."""
    n = len(samples)
    print(f"\nEvaluating {n} samples...")

    # --- Token-level metrics (fast, pure Python) ---
    print("  Computing Token F1 + Exact Match...")
    for s in samples:
        s["exact_match"] = exact_match(s["answer"], s["ground_truth"])
        s["token_f1"] = token_f1(s["answer"], s["ground_truth"])

    # --- ROUGE-L ---
    print("  Computing ROUGE-L...")
    for s in samples:
        s["rouge_l"] = rouge_l(s["answer"], s["ground_truth"])

    # --- BERTScore (batch for speed) ---
    if use_bertscore:
        print("  Computing BERTScore F1 (batch)...")
        bert_eval = BERTScoreEvaluator()
        answers = [s["answer"] for s in samples]
        gts = [s["ground_truth"] for s in samples]
        bert_scores = bert_eval.score_batch(answers, gts)
        for s, bs in zip(samples, bert_scores):
            s["bertscore_f1"] = bs
    else:
        for s in samples:
            s["bertscore_f1"] = float("nan")

    # --- Semantic Similarity (batch for speed) ---
    if use_semantic_sim:
        print("  Computing Semantic Similarity (batch)...")
        sem_eval = SemanticSimilarityEvaluator()
        answers = [s["answer"] for s in samples]
        gts = [s["ground_truth"] for s in samples]
        sem_scores = sem_eval.score_batch(answers, gts)
        for s, ss in zip(samples, sem_scores):
            s["semantic_similarity"] = ss
    else:
        for s in samples:
            s["semantic_similarity"] = float("nan")

    # --- Retrieval metrics ---
    print("  Computing Retrieval Hit Rate + MRR@10...")
    for s in samples:
        s["answer_in_context"] = answer_in_context(s["contexts"], s["ground_truth"])
        s["mrr_at_10"] = mrr_at_k(s["contexts"], s["ground_truth"], k=10)

    # --- System quality ---
    print("  Computing Refusal Rate + Citation Rate...")
    for s in samples:
        s["is_refusal"] = is_refusal(s["answer"])
        s["has_citations"] = has_citations(s["answer"])

    # --- Aggregate ---
    def avg(key: str) -> float:
        vals = [s[key] for s in samples if not (isinstance(s[key], float) and math.isnan(s[key]))]
        return sum(vals) / len(vals) if vals else float("nan")

    def avg_bool(key: str) -> float:
        vals = [1.0 if s[key] else 0.0 for s in samples]
        return sum(vals) / len(vals) if vals else 0.0

    # Latency
    lat_total = [
        (s.get("latency_retrieval_ms") or 0) + (s.get("latency_synthesis_ms") or 0)
        for s in samples
        if s.get("latency_retrieval_ms") is not None
    ]
    lat_total_sorted = sorted(lat_total) if lat_total else []

    scores = {
        "exact_match": avg("exact_match"),
        "token_f1": avg("token_f1"),
        "bertscore_f1": avg("bertscore_f1"),
        "rouge_l": avg("rouge_l"),
        "semantic_similarity": avg("semantic_similarity"),
        "answer_in_context": avg("answer_in_context"),
        "mrr_at_10": avg("mrr_at_10"),
        "refusal_rate": avg_bool("is_refusal"),
        "citation_rate": avg_bool("has_citations"),
        "latency_p50_ms": lat_total_sorted[len(lat_total_sorted) // 2] if lat_total_sorted else None,
        "latency_p95_ms": lat_total_sorted[int(len(lat_total_sorted) * 0.95)] if lat_total_sorted else None,
    }

    # Source breakdown
    sources = sorted(set(s["source"] for s in samples))
    source_breakdown = {}
    for src in sources:
        src_samples = [s for s in samples if s["source"] == src]
        if not src_samples:
            continue

        def src_avg(key):
            vals = [s[key] for s in src_samples if not (isinstance(s[key], float) and math.isnan(s[key]))]
            return sum(vals) / len(vals) if vals else float("nan")

        source_breakdown[src] = {
            "total": len(src_samples),
            "exact_match": src_avg("exact_match"),
            "token_f1": src_avg("token_f1"),
            "bertscore_f1": src_avg("bertscore_f1"),
            "rouge_l": src_avg("rouge_l"),
            "semantic_similarity": src_avg("semantic_similarity"),
            "answer_in_context": src_avg("answer_in_context"),
            "mrr_at_10": src_avg("mrr_at_10"),
            "refusal_rate": sum(1 for s in src_samples if s["is_refusal"]) / len(src_samples),
            "citation_rate": sum(1 for s in src_samples if s["has_citations"]) / len(src_samples),
        }

    scores["source_breakdown"] = source_breakdown
    print("  Done.\n")
    return samples, scores


# ---------------------------------------------------------------------------
# A/B Comparison with paired bootstrap significance testing
# ---------------------------------------------------------------------------

def paired_bootstrap_test(
    scores_a: list[float], scores_b: list[float], n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """Paired bootstrap significance test (ACL/EMNLP standard).

    Returns (p_value, ci_lower, ci_upper) for the difference (B - A).
    """
    rng = np.random.RandomState(seed)
    n = len(scores_a)
    arr_a = np.array(scores_a)
    arr_b = np.array(scores_b)
    observed_diff = np.mean(arr_b) - np.mean(arr_a)

    # If the difference is negligibly small, skip bootstrap
    if abs(observed_diff) < 1e-6:
        return 1.0, 0.0, 0.0

    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        diff = np.mean(arr_b[idx]) - np.mean(arr_a[idx])
        diffs.append(diff)
    diffs = np.array(diffs)
    # Two-sided p-value: proportion of bootstrap samples where sign differs
    if observed_diff >= 0:
        p_value = np.mean(diffs < 0)
    else:
        p_value = np.mean(diffs > 0)
    p_value = min(p_value * 2, 1.0)  # two-sided
    ci_lower = float(np.percentile(diffs, 2.5))
    ci_upper = float(np.percentile(diffs, 97.5))
    return float(p_value), ci_lower, ci_upper


def compare_runs(
    samples_a: list[dict],
    samples_b: list[dict],
    label_a: str = "Run A",
    label_b: str = "Run B",
) -> dict:
    """Head-to-head A/B comparison with bootstrap significance testing."""
    # Match by question
    qa_map = {}
    for s in samples_a:
        qa_map[s["question"]] = {"a": s}
    for s in samples_b:
        if s["question"] in qa_map:
            qa_map[s["question"]]["b"] = s
    matched = {q: v for q, v in qa_map.items() if "a" in v and "b" in v}
    n = len(matched)
    print(f"\nA/B Comparison: {n} matched questions")

    metrics = ["token_f1", "bertscore_f1", "rouge_l", "semantic_similarity",
               "answer_in_context", "mrr_at_10"]
    results = {}
    for metric in metrics:
        vals_a = [matched[q]["a"].get(metric, 0) for q in matched]
        vals_b = [matched[q]["b"].get(metric, 0) for q in matched]
        # Filter NaN
        valid = [(a, b) for a, b in zip(vals_a, vals_b)
                 if not (math.isnan(a) if isinstance(a, float) else False)
                 and not (math.isnan(b) if isinstance(b, float) else False)]
        if not valid:
            results[metric] = {"a": None, "b": None, "delta": None, "p_value": None, "significant": False}
            continue
        va, vb = zip(*valid)
        mean_a = sum(va) / len(va)
        mean_b = sum(vb) / len(vb)
        p_val, ci_lo, ci_hi = paired_bootstrap_test(list(va), list(vb))
        results[metric] = {
            "a": mean_a,
            "b": mean_b,
            "delta": mean_b - mean_a,
            "p_value": p_val,
            "ci_95": (ci_lo, ci_hi),
            "significant": p_val < 0.05,
        }

    # Refusal rate + citation rate (boolean metrics)
    for bkey in ["is_refusal", "has_citations"]:
        display = "refusal_rate" if bkey == "is_refusal" else "citation_rate"
        vals_a = [1.0 if matched[q]["a"].get(bkey) else 0.0 for q in matched]
        vals_b = [1.0 if matched[q]["b"].get(bkey) else 0.0 for q in matched]
        mean_a = sum(vals_a) / len(vals_a)
        mean_b = sum(vals_b) / len(vals_b)
        p_val, ci_lo, ci_hi = paired_bootstrap_test(vals_a, vals_b)
        results[display] = {
            "a": mean_a, "b": mean_b, "delta": mean_b - mean_a,
            "p_value": p_val, "ci_95": (ci_lo, ci_hi), "significant": p_val < 0.05,
        }

    # Latency comparison
    lat_a = [(matched[q]["a"].get("latency_retrieval_ms") or 0) + (matched[q]["a"].get("latency_synthesis_ms") or 0) for q in matched]
    lat_b = [(matched[q]["b"].get("latency_retrieval_ms") or 0) + (matched[q]["b"].get("latency_synthesis_ms") or 0) for q in matched]
    valid_lat = [(a, b) for a, b in zip(lat_a, lat_b) if a > 0 and b > 0]
    if valid_lat:
        vla, vlb = zip(*valid_lat)
        p_val, ci_lo, ci_hi = paired_bootstrap_test(list(vla), list(vlb))
        results["latency_ms"] = {
            "a": sum(vla) / len(vla), "b": sum(vlb) / len(vlb),
            "delta": sum(vlb) / len(vlb) - sum(vla) / len(vla),
            "p_value": p_val, "ci_95": (ci_lo, ci_hi), "significant": p_val < 0.05,
        }

    # Per-question F1 breakdown
    f1_threshold = 0.05
    a_better = b_better = tied = 0
    for q in matched:
        fa = matched[q]["a"].get("token_f1", 0)
        fb = matched[q]["b"].get("token_f1", 0)
        if fb - fa > f1_threshold:
            b_better += 1
        elif fa - fb > f1_threshold:
            a_better += 1
        else:
            tied += 1

    return {
        "matched_count": n,
        "label_a": label_a,
        "label_b": label_b,
        "metrics": results,
        "head_to_head": {
            "a_better": a_better,
            "b_better": b_better,
            "tied": tied,
            "threshold": f1_threshold,
        },
    }


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def print_single_report(scores: dict, n_samples: int):
    """Pretty-print single evaluation results."""
    sb = scores.get("source_breakdown", {})
    sources = sorted(sb.keys())

    def _fmt(val, pct: bool = True) -> str:
        if val is None or (isinstance(val, float) and math.isnan(val)):
            return "  N/A"
        return f"{val:6.1%}" if pct else f"{val:6.3f}"

    def _fmt_ms(val) -> str:
        if val is None:
            return "  N/A"
        return f"{val:6.0f}ms"

    print("=" * 65)
    print(f"  DETERMINISTIC RAG EVALUATION — {n_samples} samples")
    print("=" * 65)

    # Header
    header = f"{'':28s} {'Overall':>8s}"
    for src in sources:
        label = src[:8]
        header += f" {label:>8s}"
    print(f"\n  ANSWER QUALITY (answer vs ground truth)")
    print(f"  {header}")
    print(f"  {'-' * 56}")

    rows = [
        ("Exact Match (EM)", "exact_match", True),
        ("Token F1", "token_f1", True),
        ("BERTScore F1", "bertscore_f1", True),
        ("ROUGE-L", "rouge_l", True),
        ("Semantic Similarity", "semantic_similarity", False),
    ]
    for label, key, pct in rows:
        line = f"  {label:28s} {_fmt(scores.get(key), pct):>8s}"
        for src in sources:
            line += f" {_fmt(sb.get(src, {}).get(key), pct):>8s}"
        print(line)

    print(f"\n  RETRIEVAL QUALITY")
    print(f"  {'-' * 56}")
    for label, key in [("Answer in Context", "answer_in_context"), ("MRR@10", "mrr_at_10")]:
        line = f"  {label:28s} {_fmt(scores.get(key)):>8s}"
        for src in sources:
            line += f" {_fmt(sb.get(src, {}).get(key)):>8s}"
        print(line)

    print(f"\n  SYSTEM QUALITY")
    print(f"  {'-' * 56}")
    for label, key in [("Refusal Rate", "refusal_rate"), ("Citation Rate", "citation_rate")]:
        line = f"  {label:28s} {_fmt(scores.get(key)):>8s}"
        for src in sources:
            line += f" {_fmt(sb.get(src, {}).get(key)):>8s}"
        print(line)

    line = f"  {'Latency P50':28s} {_fmt_ms(scores.get('latency_p50_ms')):>8s}"
    print(line)
    line = f"  {'Latency P95':28s} {_fmt_ms(scores.get('latency_p95_ms')):>8s}"
    print(line)
    print()


def print_ab_report(comparison: dict):
    """Pretty-print A/B comparison."""
    la = comparison["label_a"]
    lb = comparison["label_b"]
    n = comparison["matched_count"]
    metrics = comparison["metrics"]
    h2h = comparison["head_to_head"]

    print("=" * 70)
    print(f"  HEAD-TO-HEAD: {la} vs {lb} ({n} matched questions)")
    print("=" * 70)

    header = f"{'':24s} {la:>10s} {lb:>10s} {'Delta':>10s} {'Sig?':>14s}"
    print(f"  {header}")
    print(f"  {'-' * 68}")

    display_order = [
        ("Token F1", "token_f1", True),
        ("BERTScore F1", "bertscore_f1", True),
        ("ROUGE-L", "rouge_l", True),
        ("Semantic Sim", "semantic_similarity", False),
        ("Answer in Ctx", "answer_in_context", True),
        ("MRR@10", "mrr_at_10", True),
        ("Refusal Rate", "refusal_rate", True),
        ("Citation Rate", "citation_rate", True),
        ("Latency", "latency_ms", False),
    ]

    for label, key, is_pct in display_order:
        m = metrics.get(key)
        if not m or m["a"] is None:
            continue
        if key == "latency_ms":
            a_str = f"{m['a']:.0f}ms"
            b_str = f"{m['b']:.0f}ms"
            d_str = f"{m['delta']:+.0f}ms"
        elif is_pct:
            a_str = f"{m['a']:.1%}"
            b_str = f"{m['b']:.1%}"
            d_str = f"{m['delta']:+.1%}"
        else:
            a_str = f"{m['a']:.3f}"
            b_str = f"{m['b']:.3f}"
            d_str = f"{m['delta']:+.3f}"
        sig = f"YES (p={m['p_value']:.3f})" if m["significant"] else f"NO (p={m['p_value']:.2f})"
        print(f"  {label:24s} {a_str:>10s} {b_str:>10s} {d_str:>10s} {sig:>14s}")

    print(f"\n  Per-question breakdown (Token F1, threshold {h2h['threshold']:.0%}):")
    print(f"    {la} better: {h2h['a_better']}")
    print(f"    {lb} better: {h2h['b_better']}")
    print(f"    Tied: {h2h['tied']}")

    # Auto-verdict
    sig_metrics = [k for k, v in metrics.items() if v and v.get("significant") and k != "latency_ms"]
    if not sig_metrics:
        lat = metrics.get("latency_ms")
        if lat and lat["significant"]:
            faster = la if lat["delta"] > 0 else lb
            ratio = max(lat["a"], lat["b"]) / min(lat["a"], lat["b"])
            print(f"\n  Verdict: No significant quality difference. {faster} {ratio:.1f}x faster.")
        else:
            print(f"\n  Verdict: No significant difference on any metric.")
    else:
        print(f"\n  Verdict: Significant difference on: {', '.join(sig_metrics)}")
    print()


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

def _build_html_single(scores: dict, samples: list[dict], n_samples: int,
                       elapsed_s: float, csv_source: str, timestamp: str) -> str:
    """Build HTML report for single evaluation run."""
    sb = scores.get("source_breakdown", {})
    sources = sorted(sb.keys())

    def _pct(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "N/A"
        return f"{v:.1%}"

    def _f3(v):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "N/A"
        return f"{v:.3f}"

    def _color(v, good=0.5, bad=0.2):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "#888"
        if v >= good:
            return "#22c55e"
        if v >= bad:
            return "#eab308"
        return "#ef4444"

    # Metric rows for scorecard
    metric_rows = [
        ("Exact Match (EM)", "exact_match", True, 0.1, 0.02),
        ("Token F1", "token_f1", True, 0.4, 0.15),
        ("BERTScore F1", "bertscore_f1", True, 0.7, 0.4),
        ("ROUGE-L", "rouge_l", True, 0.4, 0.15),
        ("Semantic Similarity", "semantic_similarity", False, 0.7, 0.4),
        ("Answer in Context", "answer_in_context", True, 0.7, 0.4),
        ("MRR@10", "mrr_at_10", True, 0.5, 0.2),
        ("Refusal Rate", "refusal_rate", True, None, None),
        ("Citation Rate", "citation_rate", True, None, None),
    ]

    # Scorecard table
    score_rows_html = ""
    for label, key, is_pct, good, bad in metric_rows:
        fmt = _pct if is_pct else _f3
        val = scores.get(key)
        color = _color(val, good, bad) if good is not None else "#ddd"
        row = f'<tr><td style="font-weight:600">{label}</td>'
        row += f'<td style="color:{color}">{fmt(val)}</td>'
        for src in sources:
            sv = sb.get(src, {}).get(key)
            sc = _color(sv, good, bad) if good is not None else "#ddd"
            row += f'<td style="color:{sc}">{fmt(sv)}</td>'
        row += "</tr>\n"
        score_rows_html += row

    source_headers = "".join(f"<th>{html_mod.escape(s[:12])}</th>" for s in sources)

    # Per-sample detail rows
    sample_rows_html = ""
    for i, s in enumerate(samples):
        q = html_mod.escape(s["question"][:120])
        a = html_mod.escape(s["answer"][:200])
        gt = html_mod.escape(s["ground_truth"][:200])
        src = html_mod.escape(s.get("source", ""))
        f1 = s.get("token_f1", 0)
        bs = s.get("bertscore_f1", 0)
        rl = s.get("rouge_l", 0)
        ss = s.get("semantic_similarity", 0)
        aic = s.get("answer_in_context", 0)
        ref_flag = "YES" if s.get("is_refusal") else ""
        cit_flag = "YES" if s.get("has_citations") else ""

        f1_color = _color(f1, 0.4, 0.15)
        bs_color = _color(bs if not math.isnan(bs) else 0, 0.7, 0.4) if isinstance(bs, float) and not math.isnan(bs) else "#888"

        sample_rows_html += f"""<tr>
            <td>{i+1}</td><td title="{q}">{q}</td><td>{src}</td>
            <td style="color:{f1_color}">{f1:.1%}</td>
            <td style="color:{bs_color}">{_pct(bs)}</td>
            <td>{_pct(rl)}</td><td>{_f3(ss)}</td><td>{aic:.0%}</td>
            <td>{ref_flag}</td><td>{cit_flag}</td>
        </tr>\n"""

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Deterministic RAG Evaluation — {timestamp}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ color: #38bdf8; font-size: 24px; }}
  h2 {{ color: #7dd3fc; font-size: 18px; margin-top: 32px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th {{ background: #1e293b; color: #94a3b8; text-align: left; padding: 8px 12px; font-size: 13px; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #1e293b; font-size: 13px; }}
  tr:hover {{ background: #1e293b; }}
  .scorecard td {{ font-size: 15px; }}
  .scorecard th {{ font-size: 14px; }}
  .section {{ background: #1e293b; border-radius: 8px; padding: 16px; margin: 16px 0; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
  .badge-green {{ background: #166534; color: #86efac; }}
  .badge-red {{ background: #7f1d1d; color: #fca5a5; }}
  details {{ margin: 4px 0; }}
  summary {{ cursor: pointer; color: #7dd3fc; }}
</style>
</head><body>
<h1>Deterministic RAG Evaluation</h1>
<div class="meta">
  {n_samples} samples &middot; {elapsed_s:.1f}s &middot; {timestamp}<br>
  Source: {html_mod.escape(csv_source)}
</div>

<div class="section">
<h2>Scorecard</h2>
<table class="scorecard">
<tr><th>Metric</th><th>Overall</th>{source_headers}</tr>
{score_rows_html}
<tr><td style="font-weight:600">Latency P50</td><td>{scores.get('latency_p50_ms', 'N/A'):.0f}ms</td>{"".join('<td>-</td>' for _ in sources)}</tr>
<tr><td style="font-weight:600">Latency P95</td><td>{scores.get('latency_p95_ms', 'N/A'):.0f}ms</td>{"".join('<td>-</td>' for _ in sources)}</tr>
</table>
</div>

<div class="section">
<h2>Per-Sample Detail ({n_samples} samples)</h2>
<table>
<tr><th>#</th><th>Question</th><th>Source</th><th>Token F1</th><th>BERTScore</th><th>ROUGE-L</th><th>Sem Sim</th><th>In Ctx</th><th>Refusal</th><th>Citation</th></tr>
{sample_rows_html}
</table>
</div>

</body></html>"""


def _build_html_ab(comparison: dict, elapsed_s: float, timestamp: str) -> str:
    """Build HTML report for A/B comparison."""
    la = comparison["label_a"]
    lb = comparison["label_b"]
    n = comparison["matched_count"]
    metrics = comparison["metrics"]
    h2h = comparison["head_to_head"]

    def _fmt(v, is_pct, is_delta=False):
        if v is None:
            return "N/A"
        if is_pct:
            return f"{v:+.1%}" if is_delta else f"{v:.1%}"
        return f"{v:+.3f}" if is_delta else f"{v:.3f}"

    metric_rows_html = ""
    display = [
        ("Token F1", "token_f1", True),
        ("BERTScore F1", "bertscore_f1", True),
        ("ROUGE-L", "rouge_l", True),
        ("Semantic Similarity", "semantic_similarity", False),
        ("Answer in Context", "answer_in_context", True),
        ("MRR@10", "mrr_at_10", True),
        ("Refusal Rate", "refusal_rate", True),
        ("Citation Rate", "citation_rate", True),
        ("Latency", "latency_ms", False),
    ]

    for label, key, is_pct in display:
        m = metrics.get(key)
        if not m or m["a"] is None:
            continue
        if key == "latency_ms":
            a_str = f"{m['a']:.0f}ms"
            b_str = f"{m['b']:.0f}ms"
            d_str = f"{m['delta']:+.0f}ms"
        else:
            a_str = _fmt(m["a"], is_pct)
            b_str = _fmt(m["b"], is_pct)
            d_str = _fmt(m["delta"], is_pct, is_delta=True)

        sig = m.get("significant", False)
        sig_badge = '<span class="badge badge-green">YES</span>' if sig else '<span class="badge badge-red">NO</span>'
        p_str = f"p={m['p_value']:.3f}" if m["p_value"] is not None else ""

        metric_rows_html += f"""<tr>
            <td style="font-weight:600">{label}</td>
            <td>{a_str}</td><td>{b_str}</td><td>{d_str}</td>
            <td>{sig_badge} {p_str}</td>
        </tr>\n"""

    # Verdict
    sig_metrics = [k for k, v in metrics.items() if v and v.get("significant") and k != "latency_ms"]
    if not sig_metrics:
        lat = metrics.get("latency_ms")
        if lat and lat["significant"]:
            faster = la if lat["delta"] > 0 else lb
            ratio = max(lat["a"], lat["b"]) / min(lat["a"], lat["b"]) if min(lat["a"], lat["b"]) > 0 else 0
            verdict = f"No significant quality difference. {faster} {ratio:.1f}x faster."
            verdict_color = "#22c55e"
        else:
            verdict = "No significant difference on any metric."
            verdict_color = "#94a3b8"
    else:
        verdict = f"Significant difference on: {', '.join(sig_metrics)}"
        verdict_color = "#eab308"

    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>A/B Comparison: {html_mod.escape(la)} vs {html_mod.escape(lb)} — {timestamp}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ color: #38bdf8; font-size: 24px; }}
  h2 {{ color: #7dd3fc; font-size: 18px; margin-top: 32px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 24px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
  th {{ background: #1e293b; color: #94a3b8; text-align: left; padding: 10px 14px; font-size: 14px; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #1e293b; font-size: 14px; }}
  tr:hover {{ background: #1e293b; }}
  .section {{ background: #1e293b; border-radius: 8px; padding: 16px; margin: 16px 0; }}
  .verdict {{ font-size: 18px; font-weight: 700; padding: 16px; border-radius: 8px; margin: 24px 0; text-align: center; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
  .badge-green {{ background: #166534; color: #86efac; }}
  .badge-red {{ background: #7f1d1d; color: #fca5a5; }}
  .h2h {{ display: flex; gap: 24px; justify-content: center; margin: 16px 0; }}
  .h2h-card {{ background: #0f172a; padding: 16px 24px; border-radius: 8px; text-align: center; }}
  .h2h-num {{ font-size: 28px; font-weight: 700; }}
  .h2h-label {{ font-size: 12px; color: #94a3b8; margin-top: 4px; }}
</style>
</head><body>
<h1>A/B Comparison: {html_mod.escape(la)} vs {html_mod.escape(lb)}</h1>
<div class="meta">{n} matched questions &middot; {elapsed_s:.1f}s &middot; {timestamp}</div>

<div class="verdict" style="background:{verdict_color}20; color:{verdict_color}; border: 1px solid {verdict_color}40">
  {html_mod.escape(verdict)}
</div>

<div class="section">
<h2>Metric Comparison</h2>
<table>
<tr><th>Metric</th><th>{html_mod.escape(la)}</th><th>{html_mod.escape(lb)}</th><th>Delta</th><th>Significant?</th></tr>
{metric_rows_html}
</table>
</div>

<div class="section">
<h2>Per-Question Breakdown (Token F1, threshold {h2h['threshold']:.0%})</h2>
<div class="h2h">
  <div class="h2h-card"><div class="h2h-num" style="color:#38bdf8">{h2h['a_better']}</div><div class="h2h-label">{html_mod.escape(la)} better</div></div>
  <div class="h2h-card"><div class="h2h-num" style="color:#94a3b8">{h2h['tied']}</div><div class="h2h-label">Tied</div></div>
  <div class="h2h-card"><div class="h2h-num" style="color:#a78bfa">{h2h['b_better']}</div><div class="h2h-label">{html_mod.escape(lb)} better</div></div>
</div>
</div>

<div class="meta" style="margin-top:32px">
  Statistical method: Paired Bootstrap Test (1000 resamples, p &lt; 0.05 threshold)<br>
  Standard: ACL/EMNLP NLP evaluation methodology
</div>
</body></html>"""


# ---------------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------------

def save_outputs(
    scores: dict,
    samples: list[dict],
    elapsed_s: float,
    csv_source: str,
    timestamp: str,
    env: str = "eval",
    use_bertscore: bool = True,
    use_semantic_sim: bool = True,
) -> tuple[str, str, str]:
    """Save JSON, HTML, CSV. Returns (json_path, html_path, csv_path)."""
    prefix = f"deterministic_eval_{env}_{timestamp}"

    # JSON
    json_data = {
        "metadata": {
            "env": env,
            "timestamp": timestamp,
            "total_samples": len(samples),
            "elapsed_s": elapsed_s,
            "bertscore_enabled": use_bertscore,
            "semantic_sim_enabled": use_semantic_sim,
            "csv_source": csv_source,
        },
        "scores": {k: v for k, v in scores.items() if k != "source_breakdown"},
        "source_breakdown": scores.get("source_breakdown", {}),
        "samples": [
            {
                "question": s["question"],
                "answer": s["answer"][:500],
                "ground_truth": s["ground_truth"][:500],
                "source": s.get("source", ""),
                "exact_match": s.get("exact_match", 0),
                "token_f1": s.get("token_f1", 0),
                "bertscore_f1": s.get("bertscore_f1"),
                "rouge_l": s.get("rouge_l"),
                "semantic_similarity": s.get("semantic_similarity"),
                "answer_in_context": s.get("answer_in_context", 0),
                "mrr_at_10": s.get("mrr_at_10", 0),
                "is_refusal": s.get("is_refusal", False),
                "has_citations": s.get("has_citations", False),
            }
            for s in samples
        ],
    }

    json_path = f"{prefix}.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"Saved: {json_path}")

    # HTML
    html_content = _build_html_single(scores, samples, len(samples), elapsed_s, csv_source, timestamp)
    html_path = f"{prefix}.html"
    with open(html_path, "w") as f:
        f.write(html_content)
    print(f"Saved: {html_path}")

    # CSV
    csv_path = f"deterministic_eval_per_sample_{env}_{timestamp}.csv"
    with open(csv_path, "w", newline="") as f:
        cols = ["question", "answer", "ground_truth", "source", "exact_match", "token_f1",
                "bertscore_f1", "rouge_l", "semantic_similarity", "answer_in_context",
                "mrr_at_10", "is_refusal", "has_citations"]
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for s in samples:
            row = {c: s.get(c, "") for c in cols}
            row["is_refusal"] = 1 if s.get("is_refusal") else 0
            row["has_citations"] = 1 if s.get("has_citations") else 0
            writer.writerow(row)
    print(f"Saved: {csv_path}")

    return json_path, html_path, csv_path


def save_ab_outputs(comparison: dict, elapsed_s: float, timestamp: str) -> tuple[str, str]:
    """Save A/B comparison JSON + HTML. Returns (json_path, html_path)."""
    la = comparison["label_a"].replace(" ", "_").lower()
    lb = comparison["label_b"].replace(" ", "_").lower()
    prefix = f"deterministic_ab_{la}_vs_{lb}_{timestamp}"

    # JSON
    json_path = f"{prefix}.json"
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"Saved: {json_path}")

    # HTML
    html_content = _build_html_ab(comparison, elapsed_s, timestamp)
    html_path = f"{prefix}.html"
    with open(html_path, "w") as f:
        f.write(html_content)
    print(f"Saved: {html_path}")

    return json_path, html_path


# ---------------------------------------------------------------------------
# Auto-append to RAG_BENCHMARK.md
# ---------------------------------------------------------------------------

def append_to_benchmark_md(scores: dict, n_samples: int, elapsed_s: float,
                           timestamp: str, env: str, csv_source: str):
    """Insert results before '## Report Files' marker in RAG_BENCHMARK.md."""
    md_path = Path(__file__).parent.parent.parent / "RAG_BENCHMARK.md"
    if not md_path.exists():
        print(f"WARN: {md_path} not found, skipping markdown append")
        return

    date_str = f"{timestamp[:4]}-{timestamp[4:6]}-{timestamp[6:8]}"
    sb = scores.get("source_breakdown", {})
    sources = sorted(sb.keys())

    lines = [
        f"\n### Deterministic Eval: {date_str} ({env})\n",
        "| Metric | Overall |" + "".join(f" {s[:10]} |" for s in sources),
        "|--------|---------|" + "".join("----------|" for _ in sources),
    ]

    metric_display = [
        ("Token F1", "token_f1", True),
        ("BERTScore F1", "bertscore_f1", True),
        ("ROUGE-L", "rouge_l", True),
        ("Semantic Sim", "semantic_similarity", False),
        ("Answer in Ctx", "answer_in_context", True),
        ("MRR@10", "mrr_at_10", True),
        ("Refusal Rate", "refusal_rate", True),
    ]

    def _md_fmt(v, is_pct):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "N/A"
        return f"{v:.1%}" if is_pct else f"{v:.3f}"

    for display, key, is_pct in metric_display:
        val = scores.get(key)
        row = f"| {display} | {_md_fmt(val, is_pct)} |"
        for src in sources:
            sv = sb.get(src, {}).get(key)
            row += f" {_md_fmt(sv, is_pct)} |"
        lines.append(row)

    lines.append(f"\n{n_samples} samples, {elapsed_s:.0f}s. Source: `{csv_source}`\n")
    entry = "\n".join(lines)

    content = md_path.read_text()
    marker = "## Report Files"
    if marker in content:
        content = content.replace(marker, entry + "\n---\n\n" + marker)
    else:
        content += "\n" + entry

    md_path.write_text(content)
    print(f"Appended to {md_path.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Deterministic RAG Evaluation — Industry-Standard Metrics"
    )
    # Mode 1: Evaluate existing CSV
    parser.add_argument("--csv", type=str, help="Path to ragas_per_sample CSV to evaluate")
    # Mode 2: A/B comparison
    parser.add_argument("--csv-a", type=str, help="Path to CSV for run A")
    parser.add_argument("--csv-b", type=str, help="Path to CSV for run B")
    parser.add_argument("--labels", nargs=2, default=["Run A", "Run B"],
                        help="Labels for A/B comparison")
    # Feature flags
    parser.add_argument("--no-bertscore", action="store_true",
                        help="Skip BERTScore (saves ~625MB download)")
    parser.add_argument("--no-semantic-sim", action="store_true",
                        help="Skip semantic similarity")
    parser.add_argument("--env", default="eval", help="Environment label for output filenames")

    args = parser.parse_args()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    use_bs = not args.no_bertscore
    use_ss = not args.no_semantic_sim

    if args.csv_a and args.csv_b:
        # --- A/B comparison mode ---
        print(f"Loading CSV A: {args.csv_a}")
        samples_a = load_csv(args.csv_a)
        print(f"  {len(samples_a)} samples loaded")
        print(f"Loading CSV B: {args.csv_b}")
        samples_b = load_csv(args.csv_b)
        print(f"  {len(samples_b)} samples loaded")

        start = time.perf_counter()
        samples_a, scores_a = evaluate_batch(samples_a, use_bertscore=use_bs, use_semantic_sim=use_ss)
        samples_b, scores_b = evaluate_batch(samples_b, use_bertscore=use_bs, use_semantic_sim=use_ss)

        print_single_report(scores_a, len(samples_a))
        print(f"  ^^^ {args.labels[0]} ^^^\n")
        print_single_report(scores_b, len(samples_b))
        print(f"  ^^^ {args.labels[1]} ^^^\n")

        comparison = compare_runs(samples_a, samples_b, args.labels[0], args.labels[1])
        elapsed = time.perf_counter() - start
        print_ab_report(comparison)

        # Save individual reports
        save_outputs(scores_a, samples_a, elapsed, args.csv_a, timestamp, env=args.env,
                     use_bertscore=use_bs, use_semantic_sim=use_ss)
        # Save A/B report
        save_ab_outputs(comparison, elapsed, timestamp)

    elif args.csv:
        # --- Single evaluation mode ---
        print(f"Loading CSV: {args.csv}")
        samples = load_csv(args.csv)
        print(f"  {len(samples)} samples loaded")

        start = time.perf_counter()
        samples, scores = evaluate_batch(samples, use_bertscore=use_bs, use_semantic_sim=use_ss)
        elapsed = time.perf_counter() - start

        print_single_report(scores, len(samples))
        save_outputs(scores, samples, elapsed, args.csv, timestamp, env=args.env,
                     use_bertscore=use_bs, use_semantic_sim=use_ss)
        append_to_benchmark_md(scores, len(samples), elapsed, timestamp, args.env, args.csv)

    else:
        parser.print_help()
        print("\nError: Provide --csv for single eval or --csv-a/--csv-b for A/B comparison")
        sys.exit(1)


if __name__ == "__main__":
    main()
