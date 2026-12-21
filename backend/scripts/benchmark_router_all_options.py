#!/usr/bin/env python3
"""
Benchmark ALL query router options — vanilla, no training.

Tests 5 approaches on the same 200-query benchmark:
  A. Rules-only (regex heuristics, 0MB)
  B. all-MiniLM-L6-v2 cosine-sim exemplar (22MB, no training)
  C. all-mpnet-base-v2 + LogReg (418MB, pre-trained)
  D. deberta-v3-xsmall-zeroshot NLI (142MB, no training)
  E. semantic-router exemplar (22MB, no training)

Usage:
    python3 backend/scripts/benchmark_router_all_options.py
    python3 backend/scripts/benchmark_router_all_options.py --no-open
    python3 backend/scripts/benchmark_router_all_options.py --skip D,E  # skip slow ones
"""

import argparse
import json
import os
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

# Import the 200-query benchmark set
from benchmark_router_rules_vs_ml import BENCHMARK_QUERIES

# Exemplar queries per category — used by cosine-sim and semantic-router (no training)
EXEMPLARS = {
    "simple": [
        "What is machine learning?",
        "Who is the CEO?",
        "When was the company founded?",
        "Where is the headquarters?",
        "How much revenue did we make?",
        "How many employees are there?",
        "List the key findings",
        "Show me the balance sheet",
        "What was the dividend payout?",
        "Find the executive summary",
        "What does the report say about costs?",
        "Tell me about the methodology",
        "What is the interest rate?",
        "Give me the conclusion",
        "What percentage came from sales?",
    ],
    "comparison": [
        "Compare Q1 and Q2 revenue",
        "What are the differences between plan A and plan B?",
        "Pros and cons of the approach",
        "Which option is better?",
        "Evaluate the strengths and weaknesses",
        "What are the tradeoffs?",
        "Remote work vs in-office",
        "What are the alternatives?",
        "Contrast the old and new policies",
        "Assess the risk profiles of both",
    ],
    "complex": [
        "How did the Industrial Revolution lead to urbanization?",
        "Why did revenue decline?",
        "Explain how the algorithm works",
        "What caused the system failure?",
        "How does inflation impact bond yields?",
        "What factors led to the decision?",
        "What was the impact on revenue?",
        "Explain the relationship between X and Y",
        "What went wrong with the project?",
        "Why is the error rate increasing?",
    ],
    "vague": [
        "it",
        "tell me more",
        "AI",
        "what about that thing",
        "can you help with this",
        "the thing from yesterday",
        "more details please",
        "show me those results again",
        "huh",
        "go on",
    ],
}

# NLI hypotheses for zero-shot classification
NLI_HYPOTHESES = {
    "simple": "This is a simple factual question asking for a specific piece of information like a name, number, date, or location.",
    "comparison": "This query asks to compare, contrast, evaluate, or analyze multiple options, alternatives, or aspects side by side.",
    "complex": "This is a complex analytical question asking about causes, effects, explanations, relationships, or reasoning that requires multi-step thinking.",
    "vague": "This query is vague, ambiguous, or underspecified, using pronouns or lacking clear intent, and needs clarification or context.",
}


# ──────────────────────────────────────────────────────────────
# Option A: Rules-only
# ──────────────────────────────────────────────────────────────
def classify_rules(query: str) -> str:
    from app.business.rag.optimization.query_router import QueryRouter
    from unittest.mock import Mock
    router = QueryRouter(llm_provider=Mock(), use_llm_fallback=False, model_enabled=False, confidence_threshold=1.0)
    result = router._classify_rule_based(query)
    label = result["complexity"]
    return "simple" if label == "multi_term" else label


# ──────────────────────────────────────────────────────────────
# Option B: Cosine-sim exemplar (MiniLM-L6-v2, 22MB)
# ──────────────────────────────────────────────────────────────
def load_cosine_minilm():
    from sentence_transformers import SentenceTransformer
    print("  Loading all-MiniLM-L6-v2...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    load_time = time.perf_counter() - t0

    # Pre-compute exemplar embeddings (no training — just encode examples)
    label_embeddings = {}
    for label, queries in EXEMPLARS.items():
        embs = encoder.encode(queries, normalize_embeddings=True)
        label_embeddings[label] = embs  # shape: (n_exemplars, 384)

    size_mb = sum(p.nelement() * p.element_size() for p in encoder[0].auto_model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return encoder, label_embeddings, size_mb, load_time


def classify_cosine_minilm(query: str, encoder, label_embeddings: dict) -> str:
    emb = encoder.encode([query], normalize_embeddings=True)  # (1, 384)
    best_label = "simple"
    best_score = -1.0
    for label, exemplar_embs in label_embeddings.items():
        # Max similarity to any exemplar in this category
        sims = np.dot(exemplar_embs, emb.T).flatten()
        score = float(np.max(sims))
        if score > best_score:
            best_score = score
            best_label = label
    return best_label


# ──────────────────────────────────────────────────────────────
# Option C: all-mpnet-base-v2 + LogReg (418MB, pre-trained)
# ──────────────────────────────────────────────────────────────
def load_mpnet_logreg():
    import pickle
    from sentence_transformers import SentenceTransformer
    print("  Loading all-mpnet-base-v2 + LogReg...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("all-mpnet-base-v2")
    load_time = time.perf_counter() - t0

    model_dir = str(ROOT / "backend" / "models" / "query_router" / "all-mpnet-base-v2_logistic")
    with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
        classifier = pickle.load(f)

    size_mb = sum(p.nelement() * p.element_size() for p in encoder[0].auto_model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return encoder, classifier, size_mb, load_time


def classify_mpnet_logreg(query: str, encoder, classifier) -> str:
    ID2LABEL = {0: "simple", 1: "complex", 2: "comparison", 3: "vague", 4: "debate"}
    emb = encoder.encode([query])
    pred = classifier.predict(emb)[0]
    return ID2LABEL.get(pred, "simple")


# ──────────────────────────────────────────────────────────────
# Option D: deberta-v3-xsmall-zeroshot NLI (142MB, no training)
# ──────────────────────────────────────────────────────────────
def load_nli_deberta():
    from transformers import pipeline
    print("  Loading deberta-v3-xsmall-zeroshot...")
    t0 = time.perf_counter()
    classifier = pipeline(
        "zero-shot-classification",
        model="MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33",
        device=-1,  # CPU
    )
    load_time = time.perf_counter() - t0

    # Estimate size from model parameters
    size_mb = sum(p.nelement() * p.element_size() for p in classifier.model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return classifier, size_mb, load_time


def classify_nli_deberta(query: str, classifier) -> str:
    labels = list(NLI_HYPOTHESES.keys())
    hypotheses = list(NLI_HYPOTHESES.values())
    result = classifier(query, hypotheses, hypothesis_template="{}")
    # result["labels"] is sorted by score descending
    # Map hypothesis back to label
    top_hypothesis = result["labels"][0]
    for label, hyp in NLI_HYPOTHESES.items():
        if hyp == top_hypothesis:
            return label
    return "simple"


# ──────────────────────────────────────────────────────────────
# Option E: Cosine-sim exemplar with mpnet (same as B but 418MB)
#           (proxy for semantic-router without extra dependency)
# ──────────────────────────────────────────────────────────────
def load_cosine_mpnet():
    from sentence_transformers import SentenceTransformer
    print("  Loading all-mpnet-base-v2 (cosine exemplar)...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer("all-mpnet-base-v2")
    load_time = time.perf_counter() - t0

    label_embeddings = {}
    for label, queries in EXEMPLARS.items():
        embs = encoder.encode(queries, normalize_embeddings=True)
        label_embeddings[label] = embs

    size_mb = sum(p.nelement() * p.element_size() for p in encoder[0].auto_model.parameters()) / 1024 / 1024
    print(f"  Loaded ({size_mb:.0f}MB, {load_time:.1f}s)")
    return encoder, label_embeddings, size_mb, load_time


# ──────────────────────────────────────────────────────────────
# Benchmark runner
# ──────────────────────────────────────────────────────────────
def run_option(name: str, classify_fn, queries: List[Tuple[str, str]]) -> Dict:
    correct = 0
    total = len(queries)
    latencies = []
    misses = []

    for query, expected in queries:
        expected_norm = "simple" if expected == "multi_term" else expected
        t0 = time.perf_counter()
        predicted = classify_fn(query)
        lat_ms = (time.perf_counter() - t0) * 1000
        latencies.append(lat_ms)

        predicted_norm = "simple" if predicted == "multi_term" else predicted
        is_correct = predicted_norm == expected_norm
        if is_correct:
            correct += 1
        else:
            misses.append({"query": query, "expected": expected, "predicted": predicted})

    # Per-category
    cats = {}
    for i, (query, expected) in enumerate(queries):
        exp = "simple" if expected == "multi_term" else expected
        if exp not in cats:
            cats[exp] = {"correct": 0, "total": 0}
        cats[exp]["total"] += 1
        predicted = classify_fn(query)
        pred_norm = "simple" if predicted == "multi_term" else predicted
        if pred_norm == exp:
            cats[exp]["correct"] += 1

    return {
        "name": name,
        "correct": correct,
        "total": total,
        "accuracy": correct / total if total > 0 else 0,
        "avg_latency_ms": np.mean(latencies),
        "p95_latency_ms": np.percentile(latencies, 95),
        "misses": misses,
        "per_category": {
            cat: {"accuracy": d["correct"] / d["total"] if d["total"] > 0 else 0,
                  "correct": d["correct"], "total": d["total"]}
            for cat, d in cats.items()
        },
    }


def generate_html(results: List[Dict], timestamp: str) -> str:
    def _color(acc: float) -> str:
        if acc >= 0.95: return "#16a34a"
        if acc >= 0.85: return "#d97706"
        return "#dc2626"

    # Summary table
    summary_rows = ""
    for r in results:
        acc = r["accuracy"]
        summary_rows += (
            f"<tr>"
            f"<td><b>{r['name']}</b></td>"
            f"<td style='font-size:11px;color:#6b7280'>{r.get('size_mb', 0):.0f}MB</td>"
            f"<td style='color:{_color(acc)};font-weight:700;font-size:18px'>{acc:.1%}</td>"
            f"<td>{r['correct']}/{r['total']}</td>"
            f"<td>{r['avg_latency_ms']:.1f}ms</td>"
            f"<td>{r['p95_latency_ms']:.1f}ms</td>"
            f"<td>{r.get('load_time_s', 0):.1f}s</td>"
            f"<td>{len(r['misses'])}</td>"
            f"</tr>"
        )

    # Per-category table
    cat_rows = ""
    for cat in ["simple", "comparison", "complex", "vague"]:
        cat_rows += f"<tr><td><b>{cat}</b></td>"
        for r in results:
            pc = r["per_category"].get(cat, {})
            acc = pc.get("accuracy", 0)
            cat_rows += f"<td style='color:{_color(acc)}'>{acc:.0%} ({pc.get('correct',0)}/{pc.get('total',0)})</td>"
        cat_rows += "</tr>"

    # Misses detail per option
    miss_sections = ""
    for r in results:
        if r["misses"]:
            miss_rows = ""
            for m in r["misses"][:30]:  # Cap at 30
                miss_rows += (
                    f"<tr style='background:#fef2f2'>"
                    f"<td>{m['query'][:65]}</td>"
                    f"<td><b>{m['expected']}</b></td>"
                    f"<td style='color:#dc2626'>{m['predicted']}</td>"
                    f"</tr>"
                )
            miss_sections += f"""
            <h2>{r['name']} — Misses ({len(r['misses'])})</h2>
            <table>
            <thead><tr><th>Query</th><th>Expected</th><th>Predicted</th></tr></thead>
            <tbody>{miss_rows}</tbody>
            </table>"""

    option_headers = "".join(f"<th>{r['name']}</th>" for r in results)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Router Options Benchmark — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px;max-width:1300px;margin:0 auto}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:9px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .winner{{background:#f0fdf4;border:2px solid #16a34a;border-radius:8px;padding:14px 20px;font-size:16px;font-weight:700;color:#166534;margin-bottom:24px}}
</style>
</head>
<body>
<h1>Query Router: All Options Benchmark</h1>
<div class="meta">{timestamp} &nbsp;|&nbsp; {results[0]['total']} queries &nbsp;|&nbsp; 4 categories (simple/comparison/complex/vague)</div>

<div class="winner">
  Winner: {max(results, key=lambda r: r['accuracy'])['name']}
  ({max(results, key=lambda r: r['accuracy'])['accuracy']:.1%} accuracy,
   {max(results, key=lambda r: r['accuracy']).get('size_mb', 0):.0f}MB)
</div>

<h2>Overall Comparison</h2>
<table>
<thead><tr>
  <th>Option</th><th>Size</th><th>Accuracy</th><th>Score</th><th>Avg Latency</th><th>P95 Latency</th><th>Load Time</th><th>Misses</th>
</tr></thead>
<tbody>{summary_rows}</tbody>
</table>

<h2>Per-Category Accuracy</h2>
<table>
<thead><tr><th>Category</th>{option_headers}</tr></thead>
<tbody>{cat_rows}</tbody>
</table>

{miss_sections}

</body>
</html>"""


def main():
    parser = argparse.ArgumentParser(description="Benchmark all query router options")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--skip", type=str, default="", help="Comma-separated options to skip: A,B,C,D,E")
    args = parser.parse_args()

    skip = set(args.skip.upper().split(",")) if args.skip else set()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    queries = BENCHMARK_QUERIES

    print("=" * 65)
    print(f"Router Options Benchmark — {len(queries)} queries")
    print("=" * 65)

    all_results = []

    # ── A: Rules-only ──
    if "A" not in skip:
        print("\n[A] Rules-only (0MB)...")
        r = run_option("A. Rules-only", classify_rules, queries)
        r["size_mb"] = 0
        r["load_time_s"] = 0
        all_results.append(r)
        print(f"    Accuracy: {r['accuracy']:.1%}  Avg: {r['avg_latency_ms']:.2f}ms  Misses: {len(r['misses'])}")

    # ── B: MiniLM cosine-sim exemplar ──
    if "B" not in skip:
        print("\n[B] MiniLM-L6-v2 cosine exemplar (22MB)...")
        encoder_b, label_embs_b, size_b, load_b = load_cosine_minilm()
        r = run_option("B. MiniLM cosine-sim", lambda q: classify_cosine_minilm(q, encoder_b, label_embs_b), queries)
        r["size_mb"] = size_b
        r["load_time_s"] = load_b
        all_results.append(r)
        print(f"    Accuracy: {r['accuracy']:.1%}  Avg: {r['avg_latency_ms']:.1f}ms  Misses: {len(r['misses'])}")
        del encoder_b
        import gc; gc.collect()

    # ── C: mpnet + LogReg (pre-trained) ──
    if "C" not in skip:
        print("\n[C] mpnet-base-v2 + LogReg (418MB, pre-trained)...")
        encoder_c, clf_c, size_c, load_c = load_mpnet_logreg()
        r = run_option("C. mpnet+LogReg", lambda q: classify_mpnet_logreg(q, encoder_c, clf_c), queries)
        r["size_mb"] = size_c
        r["load_time_s"] = load_c
        all_results.append(r)
        print(f"    Accuracy: {r['accuracy']:.1%}  Avg: {r['avg_latency_ms']:.1f}ms  Misses: {len(r['misses'])}")
        del encoder_c, clf_c
        import gc; gc.collect()

    # ── D: DeBERTa NLI zero-shot ──
    if "D" not in skip:
        print("\n[D] DeBERTa-v3-xsmall-zeroshot NLI (142MB)...")
        try:
            clf_d, size_d, load_d = load_nli_deberta()
            r = run_option("D. DeBERTa NLI", lambda q: classify_nli_deberta(q, clf_d), queries)
            r["size_mb"] = size_d
            r["load_time_s"] = load_d
            all_results.append(r)
            print(f"    Accuracy: {r['accuracy']:.1%}  Avg: {r['avg_latency_ms']:.1f}ms  Misses: {len(r['misses'])}")
            del clf_d
            import gc; gc.collect()
        except Exception as e:
            print(f"    SKIPPED: {e}")

    # ── E: mpnet cosine-sim exemplar (proxy for semantic-router) ──
    if "E" not in skip:
        print("\n[E] mpnet cosine-sim exemplar (418MB, no training)...")
        encoder_e, label_embs_e, size_e, load_e = load_cosine_mpnet()
        r = run_option("E. mpnet cosine-sim", lambda q: classify_cosine_minilm(q, encoder_e, label_embs_e), queries)
        r["size_mb"] = size_e
        r["load_time_s"] = load_e
        all_results.append(r)
        print(f"    Accuracy: {r['accuracy']:.1%}  Avg: {r['avg_latency_ms']:.1f}ms  Misses: {len(r['misses'])}")
        del encoder_e
        import gc; gc.collect()

    # ── Results ──
    print(f"\n{'=' * 65}")
    print("FINAL RESULTS")
    print(f"{'=' * 65}")
    print(f"  {'Option':<35s} {'Accuracy':>8s} {'Size':>6s} {'Avg Lat':>8s} {'Misses':>7s}")
    print(f"  {'-'*35} {'-'*8} {'-'*6} {'-'*8} {'-'*7}")
    for r in sorted(all_results, key=lambda x: -x["accuracy"]):
        print(f"  {r['name']:<35s} {r['accuracy']:>7.1%} {r['size_mb']:>5.0f}MB {r['avg_latency_ms']:>6.1f}ms {len(r['misses']):>7d}")

    # Save
    json_path = str(ROOT / f"router_options_benchmark_{timestamp}.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nJSON: {json_path}")

    html_path = str(ROOT / f"router_options_benchmark_{timestamp}.html")
    html = generate_html(all_results, timestamp)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    main()
