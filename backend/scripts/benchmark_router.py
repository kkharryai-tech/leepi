#!/usr/bin/env python3
"""
Benchmark query router: Rules vs NLI zero-shot classification.

Measures accuracy and latency of:
1. Current rule-based classifier
2. NLI zero-shot (cross-encoder/nli-deberta-v3-xsmall) — already in codebase
3. NLI zero-shot (cross-encoder/nli-deberta-v3-small) — larger variant

Run: python3 backend/scripts/benchmark_router.py
"""

import sys
import os
import time
import numpy as np
from collections import defaultdict
from typing import Dict, List, Tuple, Optional

# Add backend to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# =============================================================================
# Golden Dataset — 50 queries with expected classifications
# =============================================================================

BENCHMARK_QUERIES: List[Tuple[str, str]] = [
    # === SIMPLE: factual lookups (25 queries) ===

    # Present tense (currently handled by rules)
    ("What is machine learning?", "simple"),
    ("Who is Alan Turing?", "simple"),
    ("When was Python created?", "simple"),
    ("Where is the headquarters located?", "simple"),
    ("How much did Q1 revenue increase?", "simple"),
    ("How many employees are listed?", "simple"),

    # Past tense (CURRENTLY BROKEN — falls through to LLM → multi_hop)
    ("What was the dividend pay out?", "simple"),
    ("What were the total earnings?", "simple"),
    ("What was the 1b qualified dividends?", "simple"),
    ("Who was the CEO in 2023?", "simple"),
    ("Where was the company incorporated?", "simple"),
    ("When did the merger complete?", "simple"),

    # Financial/document field lookups
    ("What is box 1a on the 1099?", "simple"),
    ("What was the gross income?", "simple"),
    ("How much was the tax withholding?", "simple"),
    ("What is the total distribution amount?", "simple"),
    ("What was the interest rate?", "simple"),
    ("Show me the balance sheet totals", "simple"),

    # Direct lookups / imperative
    ("List all the authors", "simple"),
    ("Name the key findings", "simple"),
    ("Find the executive summary", "simple"),
    ("Tell me about the methodology", "simple"),
    ("Give me the conclusion", "simple"),
    ("Summarize the key points", "simple"),
    ("What does the report say about costs?", "simple"),

    # === COMPARISON: multi-faceted (6 queries) ===
    ("Compare Q1 and Q2 revenue", "comparison"),
    ("What are the differences between plan A and plan B?", "comparison"),
    ("Pros and cons of the proposed approach", "comparison"),
    ("Which option is better for cost reduction?", "comparison"),
    ("Evaluate the strengths and weaknesses", "comparison"),
    ("What are the tradeoffs between speed and accuracy?", "comparison"),

    # === COMPLEX: causal/analytical (7 queries) ===
    ("How did the Industrial Revolution lead to urbanization?", "complex"),
    ("Why did revenue decline in Q3?", "complex"),
    ("Explain how the algorithm works step by step", "complex"),
    ("What caused the system failure?", "complex"),
    ("How does inflation impact bond yields?", "complex"),
    ("Why is the error rate increasing over time?", "complex"),
    ("Explain the relationship between X and Y", "complex"),

    # === VAGUE: ambiguous/underspecified (5 queries) ===
    ("it", "vague"),
    ("AI", "vague"),
    ("tell me more", "vague"),
    ("what about that thing", "vague"),
    ("can you help with this", "vague"),

    # === TRICKY EDGE CASES (7 queries) ===
    ("What was the impact on revenue?", "complex"),
    ("How did they calculate the dividend?", "complex"),
    ("What is the difference between A and B?", "comparison"),
    ("What factors led to the decision?", "complex"),
    ("What are the types of investments mentioned?", "simple"),
    ("How long did the project take?", "simple"),
    ("What is the outlook for next quarter?", "simple"),
]

# Map router complexity → our 4 canonical categories
COMPLEXITY_TO_CATEGORY = {
    "simple": "simple",
    "multi_term": "simple",  # multi_term maps to simple strategy
    "comparison": "comparison",
    "complex": "complex",
    "vague": "vague",
}

# NLI hypothesis templates — different phrasings to benchmark
HYPOTHESIS_SETS = {
    "v1_basic": {
        "simple": "This is a simple factual question asking for a specific value, name, date, or definition.",
        "comparison": "This question asks to compare, contrast, or evaluate differences between multiple things.",
        "complex": "This question requires multi-step causal reasoning or explanation of why or how something happened.",
        "vague": "This question is ambiguous, very short, or uses pronouns without clear context.",
    },
    "v2_detailed": {
        "simple": "This is a direct factual lookup question. It asks for a specific piece of information like a number, name, date, amount, value, or definition that can be found in a single passage.",
        "comparison": "This question asks to compare, contrast, weigh pros and cons, evaluate tradeoffs, or analyze differences between two or more things.",
        "complex": "This question requires reasoning about causes, effects, mechanisms, or relationships. It asks why something happened, how something works, or what led to an outcome.",
        "vague": "This question is unclear, very short, uses pronouns without context, or lacks enough information to understand what is being asked.",
    },
    "v3_entailment": {
        "simple": "The person is asking for a specific fact, number, or piece of information.",
        "comparison": "The person is asking to compare or contrast multiple items.",
        "complex": "The person is asking about causes, effects, or requires analytical reasoning.",
        "vague": "The question is unclear or too short to understand.",
    },
}


def run_rule_benchmark(queries: List[Tuple[str, str]]) -> Dict:
    """Run current rule-based classifier against golden set."""
    from app.business.rag.optimization.query_router import QueryRouter

    # Create router without LLM (we only want rule-based)
    router = QueryRouter.__new__(QueryRouter)
    router._vague_word_threshold = 3
    router._simple_word_threshold = 10

    results = []
    latencies = []

    for query, expected in queries:
        start = time.perf_counter()
        result = router._classify_rule_based(query)
        elapsed_ms = (time.perf_counter() - start) * 1000

        predicted = COMPLEXITY_TO_CATEGORY.get(result["complexity"], result["complexity"])
        correct = predicted == expected

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "raw_complexity": result["complexity"],
            "confidence": result["confidence"],
            "correct": correct,
        })
        latencies.append(elapsed_ms)

    return {"results": results, "latencies": latencies}


def run_nli_benchmark(
    queries: List[Tuple[str, str]],
    model_name: str,
    hypotheses: Dict[str, str],
) -> Dict:
    """Run NLI zero-shot classifier against golden set."""
    from sentence_transformers import CrossEncoder

    print(f"  Loading model: {model_name}...")
    load_start = time.perf_counter()
    model = CrossEncoder(model_name)
    load_ms = (time.perf_counter() - load_start) * 1000
    print(f"  Model loaded in {load_ms:.0f}ms")

    categories = list(hypotheses.keys())
    hypothesis_texts = list(hypotheses.values())

    results = []
    latencies = []

    for query, expected in queries:
        # Build premise-hypothesis pairs
        pairs = [(query, h) for h in hypothesis_texts]

        start = time.perf_counter()
        scores = model.predict(pairs)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # scores shape: (N, 3) for 3-class NLI [contradiction, entailment, neutral]
        scores_array = np.array(scores)

        # Get entailment scores (index 1)
        entailment_scores = scores_array[:, 1]
        best_idx = int(np.argmax(entailment_scores))
        predicted = categories[best_idx]
        best_score = float(entailment_scores[best_idx])

        correct = predicted == expected

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "score": best_score,
            "all_scores": {cat: float(entailment_scores[i]) for i, cat in enumerate(categories)},
            "correct": correct,
        })
        latencies.append(elapsed_ms)

    return {
        "results": results,
        "latencies": latencies,
        "model_load_ms": load_ms,
    }


def run_grahamaco_benchmark(queries: List[Tuple[str, str]]) -> Dict:
    """Benchmark grahamaco/question-complexity-classifier (pre-trained DistilBERT).

    Binary SIMPLE/COMPLEX only — we map our 4 labels for comparison:
    - simple → SIMPLE
    - comparison → COMPLEX
    - complex → COMPLEX
    - vague → COMPLEX
    """
    from transformers import pipeline as hf_pipeline

    print("  Loading model: grahamaco/question-complexity-classifier...")
    load_start = time.perf_counter()
    classifier = hf_pipeline(
        "text-classification",
        model="grahamaco/question-complexity-classifier",
        truncation=True,
        max_length=128,
    )
    load_ms = (time.perf_counter() - load_start) * 1000
    print(f"  Model loaded in {load_ms:.0f}ms")

    # Map our 4-class labels to binary for fair comparison
    # Model outputs LABEL_0 (simple) or LABEL_1 (complex) based on HF card
    EXPECTED_BINARY = {
        "simple": "LABEL_0",
        "comparison": "LABEL_1",
        "complex": "LABEL_1",
        "vague": "LABEL_1",
    }

    # Map model output back to our 4-class (best effort)
    MODEL_TO_4CLASS = {
        "LABEL_0": "simple",
        "LABEL_1": "complex",
    }

    results = []
    latencies = []

    for query, expected in queries:
        start = time.perf_counter()
        output = classifier(query)
        elapsed_ms = (time.perf_counter() - start) * 1000

        model_label = output[0]["label"]  # "SIMPLE" or "COMPLEX"
        model_score = output[0]["score"]

        # Binary comparison (fair — model only knows 2 classes)
        expected_binary = EXPECTED_BINARY[expected]
        correct_binary = model_label == expected_binary

        # 4-class comparison (unfair — model can't distinguish comparison/vague)
        predicted_4class = MODEL_TO_4CLASS.get(model_label, "complex")
        correct_4class = predicted_4class == expected

        results.append({
            "query": query,
            "expected": expected,
            "expected_binary": expected_binary,
            "predicted_binary": model_label,
            "predicted": predicted_4class,
            "score": model_score,
            "correct_binary": correct_binary,
            "correct": correct_4class,
        })
        latencies.append(elapsed_ms)

    return {
        "results": results,
        "latencies": latencies,
        "model_load_ms": load_ms,
    }


def print_report(name: str, data: Dict, queries: List[Tuple[str, str]]) -> None:
    """Print accuracy report for a benchmark run."""
    results = data["results"]
    latencies = data["latencies"]

    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    accuracy = correct / total * 100

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  Overall accuracy: {correct}/{total} ({accuracy:.1f}%)")

    # Per-category breakdown
    categories = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        cat = r["expected"]
        categories[cat]["total"] += 1
        if r["correct"]:
            categories[cat]["correct"] += 1

    print(f"\n  Per-category:")
    for cat in ["simple", "comparison", "complex", "vague"]:
        if cat in categories:
            c = categories[cat]["correct"]
            t = categories[cat]["total"]
            pct = c / t * 100 if t > 0 else 0
            print(f"    {cat:12s}: {c:2d}/{t:2d} ({pct:.0f}%)")

    # Latency stats
    avg_lat = np.mean(latencies)
    p50_lat = np.median(latencies)
    p95_lat = np.percentile(latencies, 95)
    p99_lat = np.percentile(latencies, 99)

    print(f"\n  Latency:")
    print(f"    avg={avg_lat:.2f}ms  p50={p50_lat:.2f}ms  p95={p95_lat:.2f}ms  p99={p99_lat:.2f}ms")

    if "model_load_ms" in data:
        print(f"    model_load={data['model_load_ms']:.0f}ms (one-time)")

    # Misclassified queries
    misses = [r for r in results if not r["correct"]]
    if misses:
        print(f"\n  Misclassified ({len(misses)}):")
        for r in misses:
            confidence = r.get("confidence", r.get("score", "?"))
            if isinstance(confidence, float):
                confidence = f"{confidence:.2f}"
            print(f"    \"{r['query'][:55]:55s}\"  expected={r['expected']:10s}  got={r['predicted']:10s}  conf={confidence}")


def print_confusion_matrix(name: str, data: Dict) -> None:
    """Print confusion matrix."""
    results = data["results"]
    cats = ["simple", "comparison", "complex", "vague"]

    matrix = defaultdict(lambda: defaultdict(int))
    for r in results:
        matrix[r["expected"]][r["predicted"]] += 1

    print(f"\n  Confusion Matrix ({name}):")
    header = f"  {'':12s} | " + " | ".join(f"{c:10s}" for c in cats)
    print(header)
    print(f"  {'-' * len(header)}")
    for expected in cats:
        row = f"  {expected:12s} | "
        row += " | ".join(f"{matrix[expected][predicted]:10d}" for predicted in cats)
        print(row)


def print_comparison(rule_data: Dict, nli_data: Dict, label: str) -> None:
    """Print side-by-side comparison of disagreements."""
    rule_results = rule_data["results"]
    nli_results = nli_data["results"]

    print(f"\n{'=' * 60}")
    print(f"  DISAGREEMENTS: Rules vs {label}")
    print(f"{'=' * 60}")

    disagreements = []
    for r, n in zip(rule_results, nli_results):
        if r["predicted"] != n["predicted"]:
            disagreements.append((r, n))

    if not disagreements:
        print("  None — both agree on all queries!")
        return

    print(f"  {len(disagreements)} disagreements:\n")
    for r, n in disagreements:
        marker = ""
        if r["correct"] and not n["correct"]:
            marker = " ← Rules correct"
        elif n["correct"] and not r["correct"]:
            marker = f" ← {label} correct"
        elif not r["correct"] and not n["correct"]:
            marker = " ← Both wrong"

        print(f"  \"{r['query'][:50]:50s}\"")
        print(f"    expected={r['expected']:10s}  rules={r['predicted']:10s}  {label}={n['predicted']:10s}{marker}")
        print()


def print_binary_report(name: str, data: Dict) -> None:
    """Print binary accuracy report for grahamaco model."""
    results = data["results"]
    latencies = data["latencies"]

    correct_binary = sum(1 for r in results if r["correct_binary"])
    correct_4class = sum(1 for r in results if r["correct"])
    total = len(results)

    print(f"\n{'=' * 60}")
    print(f"  {name}")
    print(f"{'=' * 60}")
    print(f"  Binary accuracy (SIMPLE/COMPLEX): {correct_binary}/{total} ({correct_binary/total*100:.1f}%)")
    print(f"  4-class accuracy (unfair):         {correct_4class}/{total} ({correct_4class/total*100:.1f}%)")

    # Per-category binary breakdown
    categories = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        cat = r["expected"]
        categories[cat]["total"] += 1
        if r["correct_binary"]:
            categories[cat]["correct"] += 1

    print(f"\n  Per-category (binary):")
    for cat in ["simple", "comparison", "complex", "vague"]:
        if cat in categories:
            c = categories[cat]["correct"]
            t = categories[cat]["total"]
            pct = c / t * 100 if t > 0 else 0
            expected_bin = "simple" if cat == "simple" else "complex"
            print(f"    {cat:12s} (→{expected_bin:7s}): {c:2d}/{t:2d} ({pct:.0f}%)")

    # Latency
    avg_lat = np.mean(latencies)
    p50_lat = np.median(latencies)
    p95_lat = np.percentile(latencies, 95)

    print(f"\n  Latency:")
    print(f"    avg={avg_lat:.2f}ms  p50={p50_lat:.2f}ms  p95={p95_lat:.2f}ms")
    print(f"    model_load={data['model_load_ms']:.0f}ms (one-time)")

    # Misclassified (binary)
    misses = [r for r in results if not r["correct_binary"]]
    if misses:
        print(f"\n  Misclassified binary ({len(misses)}):")
        for r in misses:
            print(f"    \"{r['query'][:55]:55s}\"  expected={r['expected_binary']:7s}  got={r['predicted_binary']:7s}  score={r['score']:.3f}")


def run_sklearn_benchmark(queries: List[Tuple[str, str]]) -> Dict:
    """Benchmark the trained sentence-transformers + sklearn classifier."""
    from sentence_transformers import SentenceTransformer
    import pickle

    model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "query_router", "all-mpnet-base-v2_logistic")
    model_dir = os.path.abspath(model_dir)

    print(f"  Loading sklearn model from: {model_dir}")
    load_start = time.perf_counter()
    encoder = SentenceTransformer("all-mpnet-base-v2")
    with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
        classifier = pickle.load(f)
    with open(os.path.join(model_dir, "config.pkl"), "rb") as f:
        config = pickle.load(f)
    load_ms = (time.perf_counter() - load_start) * 1000
    print(f"  Model loaded in {load_ms:.0f}ms")

    id2label = config.get("id2label", {0: "simple", 1: "comparison", 2: "complex", 3: "vague"})

    results = []
    latencies = []

    for query, expected in queries:
        start = time.perf_counter()
        embedding = encoder.encode([query])
        pred_id = int(classifier.predict(embedding)[0])
        elapsed_ms = (time.perf_counter() - start) * 1000

        predicted = id2label[pred_id]
        correct = predicted == expected

        # Get confidence via predict_proba if available
        score = 0.0
        if hasattr(classifier, "predict_proba"):
            proba = classifier.predict_proba(embedding)[0]
            score = float(proba[pred_id])

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "score": score,
            "correct": correct,
        })
        latencies.append(elapsed_ms)

    return {
        "results": results,
        "latencies": latencies,
        "model_load_ms": load_ms,
    }


def run_hybrid_benchmark(queries: List[Tuple[str, str]], threshold: float = 0.8,
                         encoder=None, classifier=None, id2label=None, router=None) -> Dict:
    """Benchmark the full hybrid chain: rules (high conf) → sklearn model.

    Args:
        threshold: confidence threshold for rules. Use 2.0 to skip rules entirely (model-only).
    """
    from app.business.rag.optimization.query_router import QueryRouter
    from sentence_transformers import SentenceTransformer
    import pickle

    # Reuse preloaded objects if provided
    if router is None:
        router = QueryRouter.__new__(QueryRouter)
        router._vague_word_threshold = 3
        router._simple_word_threshold = 10

    if encoder is None:
        model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "query_router", "all-mpnet-base-v2_logistic")
        model_dir = os.path.abspath(model_dir)
        encoder = SentenceTransformer("all-mpnet-base-v2")
        with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
            classifier = pickle.load(f)
        with open(os.path.join(model_dir, "config.pkl"), "rb") as f:
            config = pickle.load(f)
        id2label = config.get("id2label", {0: "simple", 1: "comparison", 2: "complex", 3: "vague"})

    results = []
    latencies = []
    rule_used = 0
    model_used = 0

    for query, expected in queries:
        start = time.perf_counter()

        # Stage 1: Rules (skipped if threshold > 1.0)
        used_rules = False
        if threshold <= 1.0:
            rule_result = router._classify_rule_based(query)
            if rule_result["confidence"] >= threshold:
                predicted = COMPLEXITY_TO_CATEGORY.get(rule_result["complexity"], rule_result["complexity"])
                source = "rules"
                score = rule_result["confidence"]
                rule_used += 1
                used_rules = True

        if not used_rules:
            # Stage 2: Model
            embedding = encoder.encode([query])
            pred_id = int(classifier.predict(embedding)[0])
            predicted = id2label[pred_id]
            source = "model"
            score = 0.92
            if hasattr(classifier, "predict_proba"):
                proba = classifier.predict_proba(embedding)[0]
                score = float(proba[pred_id])
            model_used += 1

        elapsed_ms = (time.perf_counter() - start) * 1000
        correct = predicted == expected

        results.append({
            "query": query,
            "expected": expected,
            "predicted": predicted,
            "score": score,
            "correct": correct,
            "source": source,
        })
        latencies.append(elapsed_ms)

    return {
        "results": results,
        "latencies": latencies,
        "rule_used": rule_used,
        "model_used": model_used,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Query Router Benchmark")
    parser.add_argument("--only", choices=["rules", "nli", "grahamaco", "sklearn", "hybrid", "compare", "all"], default="all",
                        help="Run only a specific benchmark")
    args = parser.parse_args()

    print("=" * 60)
    print("  QUERY ROUTER BENCHMARK")
    print(f"  {len(BENCHMARK_QUERIES)} golden queries")
    print("=" * 60)

    rule_data = None
    best_nli_xsmall = None
    best_nli_small = None
    grahamaco_data = None

    # --- 1. Rule-based benchmark ---
    if args.only in ("all", "rules"):
        print("\n[1] Running rule-based benchmark...")
        rule_data = run_rule_benchmark(BENCHMARK_QUERIES)
        print_report("RULE-BASED (current)", rule_data, BENCHMARK_QUERIES)
        print_confusion_matrix("Rules", rule_data)

    # --- 2. Grahamaco pre-trained classifier ---
    if args.only in ("all", "grahamaco"):
        print("\n[2] Running grahamaco/question-complexity-classifier benchmark...")
        grahamaco_data = run_grahamaco_benchmark(BENCHMARK_QUERIES)
        print_binary_report("GRAHAMACO (DistilBERT, 67M, pre-trained)", grahamaco_data)
        print_report("GRAHAMACO (4-class mapping)", grahamaco_data, BENCHMARK_QUERIES)
        print_confusion_matrix("Grahamaco", grahamaco_data)

    # --- 3. NLI benchmarks ---
    if args.only in ("all", "nli"):
        print("\n[3] Running NLI xsmall benchmark...")
        best_nli_xsmall = None
        best_xsmall_accuracy = 0

        for hyp_name, hypotheses in HYPOTHESIS_SETS.items():
            print(f"\n  --- Hypothesis set: {hyp_name} ---")
            nli_xsmall_data = run_nli_benchmark(
                BENCHMARK_QUERIES,
                "cross-encoder/nli-deberta-v3-xsmall",
                hypotheses,
            )
            correct = sum(1 for r in nli_xsmall_data["results"] if r["correct"])
            accuracy = correct / len(BENCHMARK_QUERIES) * 100
            print(f"  Accuracy: {correct}/{len(BENCHMARK_QUERIES)} ({accuracy:.1f}%)")

            if accuracy > best_xsmall_accuracy:
                best_xsmall_accuracy = accuracy
                best_nli_xsmall = nli_xsmall_data
                best_xsmall_hyp = hyp_name

        print(f"\n  Best hypothesis set for xsmall: {best_xsmall_hyp} ({best_xsmall_accuracy:.1f}%)")
        print_report(f"NLI XSMALL (70.8M) — {best_xsmall_hyp}", best_nli_xsmall, BENCHMARK_QUERIES)
        print_confusion_matrix("NLI xsmall", best_nli_xsmall)

        print("\n[4] Running NLI small benchmark...")
        best_nli_small = None
        best_small_accuracy = 0

        for hyp_name, hypotheses in HYPOTHESIS_SETS.items():
            print(f"\n  --- Hypothesis set: {hyp_name} ---")
            nli_small_data = run_nli_benchmark(
                BENCHMARK_QUERIES,
                "cross-encoder/nli-deberta-v3-small",
                hypotheses,
            )
            correct = sum(1 for r in nli_small_data["results"] if r["correct"])
            accuracy = correct / len(BENCHMARK_QUERIES) * 100
            print(f"  Accuracy: {correct}/{len(BENCHMARK_QUERIES)} ({accuracy:.1f}%)")

            if accuracy > best_small_accuracy:
                best_small_accuracy = accuracy
                best_nli_small = nli_small_data
                best_small_hyp = hyp_name

        print(f"\n  Best hypothesis set for small: {best_small_hyp} ({best_small_accuracy:.1f}%)")
        print_report(f"NLI SMALL (100M) — {best_small_hyp}", best_nli_small, BENCHMARK_QUERIES)
        print_confusion_matrix("NLI small", best_nli_small)

    # --- 5. Sklearn model benchmark ---
    sklearn_data = None
    if args.only in ("all", "sklearn", "compare"):
        print("\n[5] Running sklearn (mpnet + logistic) benchmark...")
        sklearn_data = run_sklearn_benchmark(BENCHMARK_QUERIES)
        print_report("SKLEARN (mpnet + logistic)", sklearn_data, BENCHMARK_QUERIES)
        print_confusion_matrix("Sklearn", sklearn_data)

    # --- 6. Hybrid sweep: model-only, rules@0.8, rules@0.85, rules@0.9, rules@0.95 ---
    hybrid_variants = {}
    if args.only in ("all", "hybrid", "compare"):
        from app.business.rag.optimization.query_router import QueryRouter
        from sentence_transformers import SentenceTransformer
        import pickle

        # Preload once
        router = QueryRouter.__new__(QueryRouter)
        router._vague_word_threshold = 3
        router._simple_word_threshold = 10
        model_dir = os.path.join(os.path.dirname(__file__), "..", "models", "query_router", "all-mpnet-base-v2_logistic")
        model_dir = os.path.abspath(model_dir)
        encoder = SentenceTransformer("all-mpnet-base-v2")
        with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
            classifier = pickle.load(f)
        with open(os.path.join(model_dir, "config.pkl"), "rb") as f:
            config = pickle.load(f)
        id2label = config.get("id2label", {0: "simple", 1: "comparison", 2: "complex", 3: "vague"})

        thresholds = [
            (2.0, "Model ONLY (no rules)"),
            (0.8, "Rules@0.80 → Model"),
            (0.85, "Rules@0.85 → Model"),
            (0.9, "Rules@0.90 → Model"),
            (0.95, "Rules@0.95 → Model"),
        ]

        for thresh, label in thresholds:
            print(f"\n[6] Running: {label}...")
            data = run_hybrid_benchmark(
                BENCHMARK_QUERIES, threshold=thresh,
                encoder=encoder, classifier=classifier, id2label=id2label, router=router,
            )
            hybrid_variants[label] = data
            correct = sum(1 for r in data["results"] if r["correct"])
            avg_lat = np.mean(data["latencies"])
            print(f"    Accuracy: {correct}/50 ({correct/50*100:.0f}%)  Avg latency: {avg_lat:.1f}ms  Rules: {data['rule_used']}  Model: {data['model_used']}")

            misses = [r for r in data["results"] if not r["correct"]]
            if misses:
                for r in misses:
                    print(f"    [{r['source']:5s}] \"{r['query'][:50]:50s}\" expected={r['expected']:10s} got={r['predicted']:10s}")

    # --- Summary ---
    print(f"\n{'=' * 60}")
    print(f"  SUMMARY")
    print(f"{'=' * 60}")
    total = len(BENCHMARK_QUERIES)
    print(f"  {'Approach':35s} | {'Accuracy':>10s} | {'Avg Latency':>12s}")
    print(f"  {'-' * 35}-+-{'-' * 10}-+-{'-' * 12}")

    if rule_data:
        rule_correct = sum(1 for r in rule_data["results"] if r["correct"])
        rule_avg_lat = np.mean(rule_data["latencies"])
        print(f"  {'Rules (current)':35s} | {rule_correct:>2d}/{total} ({rule_correct/total*100:4.1f}%) | {rule_avg_lat:>8.2f}ms")

    if sklearn_data:
        sk_correct = sum(1 for r in sklearn_data["results"] if r["correct"])
        sk_avg_lat = np.mean(sklearn_data["latencies"])
        print(f"  {'Sklearn (mpnet + logistic)':35s} | {sk_correct:>2d}/{total} ({sk_correct/total*100:4.1f}%) | {sk_avg_lat:>8.2f}ms")

    for label, data in hybrid_variants.items():
        hy_correct = sum(1 for r in data["results"] if r["correct"])
        hy_avg_lat = np.mean(data["latencies"])
        routing = f"R:{data['rule_used']} M:{data['model_used']}"
        print(f"  {label:35s} | {hy_correct:>2d}/{total} ({hy_correct/total*100:4.1f}%) | {hy_avg_lat:>8.2f}ms | {routing}")

    if grahamaco_data:
        gram_correct_bin = sum(1 for r in grahamaco_data["results"] if r["correct_binary"])
        gram_correct_4 = sum(1 for r in grahamaco_data["results"] if r["correct"])
        gram_avg_lat = np.mean(grahamaco_data["latencies"])
        print(f"  {'Grahamaco (binary SIMPLE/COMPLEX)':35s} | {gram_correct_bin:>2d}/{total} ({gram_correct_bin/total*100:4.1f}%) | {gram_avg_lat:>8.2f}ms")
        print(f"  {'Grahamaco (4-class mapped)':35s} | {gram_correct_4:>2d}/{total} ({gram_correct_4/total*100:4.1f}%) | {gram_avg_lat:>8.2f}ms")

    if best_nli_xsmall:
        xsmall_correct = sum(1 for r in best_nli_xsmall["results"] if r["correct"])
        xsmall_avg_lat = np.mean(best_nli_xsmall["latencies"])
        print(f"  {f'NLI xsmall ({best_xsmall_hyp})':35s} | {xsmall_correct:>2d}/{total} ({xsmall_correct/total*100:4.1f}%) | {xsmall_avg_lat:>8.2f}ms")

    if best_nli_small:
        small_correct = sum(1 for r in best_nli_small["results"] if r["correct"])
        small_avg_lat = np.mean(best_nli_small["latencies"])
        print(f"  {f'NLI small ({best_small_hyp})':35s} | {small_correct:>2d}/{total} ({small_correct/total*100:4.1f}%) | {small_avg_lat:>8.2f}ms")

    print()


if __name__ == "__main__":
    main()
