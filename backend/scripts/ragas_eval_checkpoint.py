#!/usr/bin/env python3
"""
Re-run RAGAS evaluation on an existing checkpoint using Groq evaluator.
Avoids OpenAI rate limits by using Groq's llama-3.3-70b-versatile as LLM judge.

Usage:
    python3 backend/scripts/ragas_eval_checkpoint.py
    python3 backend/scripts/ragas_eval_checkpoint.py --checkpoint ragas_checkpoint_prod.json --batch-size 5
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Load env files (same as ragas_benchmark.py)
from test_report_builder import load_env_file

project_root = str(Path(__file__).resolve().parent.parent.parent)
scripts_dir = str(Path(__file__).resolve().parent)
load_env_file(os.path.join(scripts_dir, "..", ".env.test"))
load_env_file(os.path.join(scripts_dir, "..", ".env"))
load_env_file(os.path.join(project_root, ".env"))

# RAGAS imports
try:
    from ragas import evaluate, EvaluationDataset
    from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall, FactualCorrectness
    from ragas.dataset_schema import SingleTurnSample
    RAGAS_AVAILABLE = True
except ImportError:
    print("ERROR: ragas not installed. Run: pip install ragas")
    sys.exit(1)

try:
    from langchain_groq import ChatGroq
    GROQ_AVAILABLE = True
except ImportError:
    GROQ_AVAILABLE = False

try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


def run_eval(checkpoint_path: str, evaluator: str, batch_size: int, output_prefix: str):
    """Load checkpoint and run RAGAS evaluation in batches."""

    # Load checkpoint
    print(f"\nLoading checkpoint: {checkpoint_path}")
    with open(checkpoint_path) as f:
        ckpt = json.load(f)

    samples = [s for s in ckpt.get("ragas_samples", []) if s["status"] == "OK"]
    print(f"Found {len(samples)} OK samples")

    # Setup LLM
    if evaluator == "groq":
        if not GROQ_AVAILABLE:
            print("ERROR: langchain-groq not installed")
            sys.exit(1)
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("ERROR: GROQ_API_KEY not set")
            sys.exit(1)
        llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=api_key,
                       request_timeout=60, max_retries=5)
        print("Using Groq evaluator (llama-3.3-70b-versatile)")
    else:
        if not OPENAI_AVAILABLE:
            print("ERROR: langchain-openai not installed")
            sys.exit(1)
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: OPENAI_API_KEY not set")
            sys.exit(1)
        llm = ChatOpenAI(model="gpt-4o-mini", api_key=api_key,
                         request_timeout=60, max_retries=5)
        print("Using OpenAI evaluator (gpt-4o-mini)")

    # Metrics
    metrics = [
        Faithfulness(llm=llm),
        LLMContextPrecisionWithReference(llm=llm),
        LLMContextRecall(llm=llm),
        FactualCorrectness(llm=llm),
    ]

    # Process in batches
    total_batches = math.ceil(len(samples) / batch_size)
    all_results = []

    print(f"\nEvaluating {len(samples)} samples in {total_batches} batches of {batch_size}")
    print("=" * 80)

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        end = min(start + batch_size, len(samples))
        batch = samples[start:end]

        print(f"\n  Batch {batch_idx + 1}/{total_batches} (samples {start + 1}-{end}/{len(samples)})")

        # Build RAGAS samples
        ragas_samples = []
        for s in batch:
            ragas_samples.append(SingleTurnSample(
                user_input=s["question"],
                response=s["answer"],
                retrieved_contexts=s["contexts"] if s["contexts"] else ["No context retrieved"],
                reference=s["ground_truth"],
            ))

        try:
            t0 = time.time()
            result = evaluate(
                dataset=EvaluationDataset(samples=ragas_samples),
                metrics=metrics,
            )
            elapsed = time.time() - t0

            df = result.to_pandas()

            # Print per-sample scores
            for i, row in df.iterrows():
                sample_idx = start + i + 1
                faith = row.get("faithfulness", float("nan"))
                cp = row.get("llm_context_precision_with_reference", float("nan"))
                cr = row.get("context_recall", float("nan"))
                fc = row.get("factual_correctness(mode=f1)", float("nan"))
                q = batch[i]["question"][:70]

                faith_s = f"{faith:.2f}" if not (isinstance(faith, float) and math.isnan(faith)) else "NaN"
                cp_s = f"{cp:.2f}" if not (isinstance(cp, float) and math.isnan(cp)) else "NaN"
                cr_s = f"{cr:.2f}" if not (isinstance(cr, float) and math.isnan(cr)) else "NaN"
                fc_s = f"{fc:.2f}" if not (isinstance(fc, float) and math.isnan(fc)) else "NaN"

                print(f"    #{sample_idx}: faith={faith_s}, cp={cp_s}, cr={cr_s}, fc={fc_s}  — {q}")

                all_results.append({
                    "sample_idx": sample_idx,
                    "question": batch[i]["question"],
                    "answer": batch[i]["answer"],
                    "ground_truth": batch[i]["ground_truth"],
                    "source": batch[i].get("source", "custom"),
                    "doc_id": batch[i].get("doc_id", ""),
                    "faithfulness": faith if not (isinstance(faith, float) and math.isnan(faith)) else None,
                    "context_precision": cp if not (isinstance(cp, float) and math.isnan(cp)) else None,
                    "context_recall": cr if not (isinstance(cr, float) and math.isnan(cr)) else None,
                    "factual_correctness": fc if not (isinstance(fc, float) and math.isnan(fc)) else None,
                    "latency_ms": batch[i].get("latency_ms"),
                    "confidence": batch[i].get("confidence"),
                    "citations_count": batch[i].get("citations_count"),
                    "contexts_count": len(batch[i].get("contexts", [])),
                })

            print(f"    ({elapsed:.1f}s)")

        except Exception as e:
            print(f"    ERROR: {e}")
            for i in range(len(batch)):
                all_results.append({
                    "sample_idx": start + i + 1,
                    "question": batch[i]["question"],
                    "source": batch[i].get("source", "custom"),
                    "doc_id": batch[i].get("doc_id", ""),
                    "faithfulness": None,
                    "context_precision": None,
                    "context_recall": None,
                    "factual_correctness": None,
                    "error": str(e),
                })

        # Save intermediate results every 10 batches
        if (batch_idx + 1) % 10 == 0:
            _save_results(all_results, output_prefix, interim=True)

    # Final save
    _save_results(all_results, output_prefix, interim=False)
    _print_summary(all_results)


def _save_results(results: list, prefix: str, interim: bool):
    """Save results to JSON."""
    suffix = "_interim" if interim else ""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = f"{prefix}_ragas_eval_{ts}{suffix}.json"
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\n  {'Interim' if interim else 'Final'} results saved: {path}")


def _print_summary(results: list):
    """Print final summary with averages."""
    print("\n" + "=" * 80)
    print("  FINAL RAGAS EVALUATION RESULTS")
    print("=" * 80)

    # Overall
    for metric, key in [
        ("Faithfulness", "faithfulness"),
        ("Context Precision", "context_precision"),
        ("Context Recall", "context_recall"),
        ("Factual Correctness", "factual_correctness"),
    ]:
        values = [r[key] for r in results if r.get(key) is not None]
        if values:
            avg = sum(values) / len(values)
            bar = "█" * int(avg * 30)
            print(f"  {metric:<22} {avg:.3f}  {bar}  ({len(values)}/{len(results)} scored)")
        else:
            print(f"  {metric:<22} N/A  (0 scored)")

    # By source
    print("\n  By source:")
    sources = set(r.get("source", "custom") for r in results)
    for source in sorted(sources):
        src_results = [r for r in results if r.get("source", "custom") == source]
        print(f"\n  [{source}] ({len(src_results)} samples)")
        for metric, key in [
            ("Faithfulness", "faithfulness"),
            ("Context Precision", "context_precision"),
            ("Context Recall", "context_recall"),
            ("Factual Correctness", "factual_correctness"),
        ]:
            values = [r[key] for r in src_results if r.get(key) is not None]
            if values:
                avg = sum(values) / len(values)
                print(f"    {metric:<22} {avg:.3f}  ({len(values)} scored)")

    # By domain (top 10 worst)
    print("\n  Worst domains by Faithfulness:")
    domain_faith = {}
    for r in results:
        if r.get("faithfulness") is not None:
            domain = r.get("doc_id", "unknown")
            domain_faith.setdefault(domain, []).append(r["faithfulness"])

    sorted_domains = sorted(domain_faith.items(), key=lambda x: sum(x[1]) / len(x[1]))
    for domain, scores in sorted_domains[:10]:
        avg = sum(scores) / len(scores)
        print(f"    {domain:30s}  {avg:.3f}  (n={len(scores)})")

    print("\n" + "=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Re-run RAGAS eval on checkpoint with Groq")
    parser.add_argument("--checkpoint", default="ragas_checkpoint_prod.json",
                        help="Checkpoint file path")
    parser.add_argument("--evaluator", choices=["groq", "openai"], default="groq",
                        help="LLM evaluator (default: groq)")
    parser.add_argument("--batch-size", type=int, default=5,
                        help="Samples per batch (default: 5)")
    parser.add_argument("--output", default=".",
                        help="Output directory prefix")
    args = parser.parse_args()

    run_eval(args.checkpoint, args.evaluator, args.batch_size, args.output)
