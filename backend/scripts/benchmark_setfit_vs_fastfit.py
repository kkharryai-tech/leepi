#!/usr/bin/env python3
"""
SetFit vs FastFit — Head-to-Head Benchmark

Trains a vanilla FastFit model on the SAME data as SetFit, then benchmarks
both on the same held-out test set from benchmark_setfit_classifier.py.

Outputs:
  setfit_vs_fastfit_{timestamp}.html  (auto-opened)
  setfit_vs_fastfit_{timestamp}.json

Usage:
    python3 backend/scripts/benchmark_setfit_vs_fastfit.py
    python3 backend/scripts/benchmark_setfit_vs_fastfit.py --train-per-class 30 --test-per-class 50
    python3 backend/scripts/benchmark_setfit_vs_fastfit.py --no-open
"""

import argparse
import gc
import json
import os
import sys
import tempfile
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

# Fix torch_shm_manager permissions (broken pip install state)
try:
    import torch
    shm = Path(torch.__file__).parent / "bin" / "torch_shm_manager"
    if shm.exists() and not os.access(str(shm), os.X_OK):
        shm.chmod(shm.stat().st_mode | 0o111)
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# Reuse data fetchers from existing benchmark
sys.path.insert(0, str(ROOT / "backend" / "scripts"))
from benchmark_setfit_classifier import (
    CATEGORY_ORDER,
    FETCHERS,
    DATA_SOURCES,
    MIN_TEXT_CHARS,
    MAX_TEXT_CHARS,
    _clean,
)

# Monkey-patch datasets.load_metric for FastFit compatibility
import datasets
try:
    import evaluate
    if not hasattr(datasets, "load_metric"):
        datasets.load_metric = evaluate.load
except ImportError:
    pass

SEED = 42
PASS_THRESHOLD = 0.80


# ---------------------------------------------------------------------------
# Data: split fetched samples into train/test
# ---------------------------------------------------------------------------
def fetch_and_split(
    train_per_class: int, test_per_class: int
) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Fetch enough samples per category and split into train/test."""
    total_needed = train_per_class + test_per_class
    print(f"\nFetching {total_needed} samples/class ({train_per_class} train + {test_per_class} test)...")

    train_data: Dict[str, List[str]] = {}
    test_data: Dict[str, List[str]] = {}

    for cat in CATEGORY_ORDER:
        t0 = time.perf_counter()
        texts = FETCHERS[cat](total_needed)
        elapsed = time.perf_counter() - t0

        # Deterministic split
        import random
        rng = random.Random(SEED)
        rng.shuffle(texts)

        train_data[cat] = texts[:train_per_class]
        test_data[cat] = texts[train_per_class : train_per_class + test_per_class]

        tr = len(train_data[cat])
        te = len(test_data[cat])
        print(f"  {cat:<14} train={tr:<3} test={te:<3}  ({elapsed:.1f}s)")

    return train_data, test_data


# ---------------------------------------------------------------------------
# Train FastFit
# ---------------------------------------------------------------------------
def train_fastfit(
    train_data: Dict[str, List[str]],
    test_data: Dict[str, List[str]],
    base_model: str = "BAAI/bge-small-en-v1.5",
    num_epochs: int = 3,
) -> "FastFit":
    """Train a FastFit model on the training data."""
    from fastfit.modeling import FastFit
    from fastfit.train import FastFitTrainer

    # Build HuggingFace Dataset
    texts, labels = [], []
    for cat in CATEGORY_ORDER:
        for t in train_data.get(cat, []):
            texts.append(t)
            labels.append(cat)

    ds = datasets.Dataset.from_dict({"text": texts, "label": labels})

    # FastFit requires a test dataset
    test_texts, test_labels = [], []
    for cat in CATEGORY_ORDER:
        for t in test_data.get(cat, []):
            test_texts.append(t)
            test_labels.append(cat)

    test_ds = datasets.Dataset.from_dict({"text": test_texts, "label": test_labels})

    print(f"\nTraining FastFit on {len(texts)} samples...")
    print(f"  Base model: {base_model}")
    print(f"  Epochs: {num_epochs}")

    output_dir = tempfile.mkdtemp(prefix="fastfit_")
    t0 = time.perf_counter()

    trainer = FastFitTrainer(
        train_dataset=ds,
        test_dataset=test_ds,
        model_name_or_path=base_model,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=16,
        max_text_length=256,
        output_dir=output_dir,
        overwrite_output_dir=True,
        save_strategy="no",
        report_to="none",
        logging_steps=50,
        dataloader_drop_last=False,
        label_column_name="label",
        text_column_name="text",
        no_cuda=True,  # Force CPU — MPS doesn't support float64
        use_mps_device=False,
    )

    trainer.train()
    elapsed = time.perf_counter() - t0
    print(f"  Training done in {elapsed:.1f}s")

    return trainer.model, elapsed


# ---------------------------------------------------------------------------
# Train SetFit (retrain from scratch for fair comparison)
# ---------------------------------------------------------------------------
def train_setfit(
    train_data: Dict[str, List[str]],
    base_model: str = "BAAI/bge-small-en-v1.5",
    num_epochs: int = 1,
) -> "SetFitModel":
    """Train a SetFit model on the same training data."""
    from setfit import SetFitModel, SetFitTrainer

    texts, labels = [], []
    for cat in CATEGORY_ORDER:
        for t in train_data.get(cat, []):
            texts.append(t)
            labels.append(cat)

    ds = datasets.Dataset.from_dict({"text": texts, "label": labels})

    print(f"\nTraining SetFit on {len(texts)} samples...")
    print(f"  Base model: {base_model}")
    print(f"  Epochs: {num_epochs}")

    model = SetFitModel.from_pretrained(base_model)

    t0 = time.perf_counter()
    trainer = SetFitTrainer(
        model=model,
        train_dataset=ds,
        num_epochs=num_epochs,
        batch_size=16,
        num_iterations=20,
        column_mapping={"text": "text", "label": "label"},
    )
    trainer.train()
    elapsed = time.perf_counter() - t0
    print(f"  Training done in {elapsed:.1f}s")

    return model, elapsed


# ---------------------------------------------------------------------------
# Benchmark a model
# ---------------------------------------------------------------------------
def benchmark_model(
    model,
    test_data: Dict[str, List[str]],
    model_type: str,  # "setfit" or "fastfit"
    batch_size: int = 32,
) -> Dict:
    """Run predictions and compute metrics."""
    from sklearn.metrics import classification_report, accuracy_score

    all_texts, all_true = [], []
    for cat in CATEGORY_ORDER:
        for t in test_data.get(cat, []):
            all_texts.append(t)
            all_true.append(cat)

    print(f"\n  Predicting ({model_type}) on {len(all_texts)} test samples...")
    t0 = time.perf_counter()

    if model_type == "setfit":
        preds_raw = model.predict(all_texts)
        all_preds = [str(p) for p in preds_raw]
    else:  # fastfit — use native inference API
        from transformers import AutoTokenizer
        tok_name = getattr(model.config, '_name_or_path', '') or "BAAI/bge-small-en-v1.5"
        tokenizer = AutoTokenizer.from_pretrained(tok_name)

        # Set label documents for FastFit inference
        labels = [c for c in CATEGORY_ORDER if c in set(all_true)]
        doc_tokens = tokenizer(labels, padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
        model.set_documetns((doc_tokens["input_ids"], doc_tokens["attention_mask"]))
        model.eval()

        all_preds = []
        for i in range(0, len(all_texts), batch_size):
            batch = all_texts[i:i + batch_size]
            tokens = tokenizer(batch, padding=True, truncation=True,
                               max_length=256, return_tensors="pt")
            logits = model.inference_forward(tokens["input_ids"], tokens["attention_mask"])
            pred_indices = logits.argmax(dim=-1).tolist()
            all_preds.extend([labels[idx] for idx in pred_indices])

    elapsed = time.perf_counter() - t0
    ms_per = elapsed / len(all_texts) * 1000

    labels = [c for c in CATEGORY_ORDER if c in set(all_true)]
    report = classification_report(
        all_true, all_preds, labels=labels, output_dict=True, zero_division=0
    )
    accuracy = accuracy_score(all_true, all_preds)

    print(f"  Done in {elapsed:.1f}s ({ms_per:.1f}ms/sample)")
    print(f"  Accuracy: {accuracy:.4f}  Macro F1: {report['macro avg']['f1-score']:.4f}")

    return {
        "model_type": model_type,
        "elapsed_s": elapsed,
        "ms_per_sample": ms_per,
        "n_samples": len(all_texts),
        "accuracy": accuracy,
        "macro_f1": report["macro avg"]["f1-score"],
        "weighted_f1": report["weighted avg"]["f1-score"],
        "per_category": {
            label: {
                "f1": report[label]["f1-score"],
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "true_labels": all_true,
        "pred_labels": all_preds,
    }


# ---------------------------------------------------------------------------
# Also benchmark the pretrained SetFit model (production)
# ---------------------------------------------------------------------------
def benchmark_pretrained_setfit(
    test_data: Dict[str, List[str]],
    model_path: str,
) -> Dict:
    """Benchmark the existing production SetFit model."""
    from setfit import SetFitModel

    print(f"\nLoading pretrained SetFit from {model_path}...")
    model = SetFitModel.from_pretrained(model_path)
    return benchmark_model(model, test_data, "setfit")


# ---------------------------------------------------------------------------
# HTML report
# ---------------------------------------------------------------------------
def _f1_color(f: float) -> str:
    if f >= 0.80:
        return "#16a34a"
    if f >= 0.60:
        return "#d97706"
    return "#dc2626"


def _delta_html(a: float, b: float) -> str:
    """Show delta between a and b with color."""
    d = a - b
    if abs(d) < 0.005:
        return "<span style='color:#6b7280'>~0</span>"
    color = "#16a34a" if d > 0 else "#dc2626"
    sign = "+" if d > 0 else ""
    return f"<span style='color:{color};font-weight:600'>{sign}{d:.3f}</span>"


def generate_html(
    setfit_retrained: Dict,
    fastfit_result: Dict,
    setfit_pretrained: Dict,
    train_time_setfit: float,
    train_time_fastfit: float,
    train_per_class: int,
    test_per_class: int,
    timestamp: str,
) -> str:
    models = [
        ("SetFit (pretrained)", setfit_pretrained),
        ("SetFit (retrained)", setfit_retrained),
        ("FastFit (vanilla)", fastfit_result),
    ]

    # Summary cards
    summary_rows = ""
    for name, m in models:
        f1_color = _f1_color(m["macro_f1"])
        summary_rows += (
            f"<tr>"
            f"<td><b>{name}</b></td>"
            f"<td style='color:{f1_color};font-weight:700;font-size:18px'>{m['macro_f1']:.3f}</td>"
            f"<td>{m['weighted_f1']:.3f}</td>"
            f"<td>{m['accuracy']:.3f}</td>"
            f"<td>{m['ms_per_sample']:.1f}ms</td>"
            f"<td>{m['n_samples']}</td>"
            f"</tr>"
        )

    # Per-category comparison
    categories = sorted(set(
        list(setfit_retrained["per_category"].keys()) +
        list(fastfit_result["per_category"].keys())
    ))

    cat_rows = ""
    setfit_wins = 0
    fastfit_wins = 0
    for cat in categories:
        sf = setfit_retrained["per_category"].get(cat, {})
        ff = fastfit_result["per_category"].get(cat, {})
        sp = setfit_pretrained["per_category"].get(cat, {})

        sf_f1 = sf.get("f1", 0)
        ff_f1 = ff.get("f1", 0)
        sp_f1 = sp.get("f1", 0)

        if ff_f1 > sf_f1 + 0.005:
            fastfit_wins += 1
            winner = "fastfit"
        elif sf_f1 > ff_f1 + 0.005:
            setfit_wins += 1
            winner = "setfit"
        else:
            winner = "tie"

        winner_bg = {
            "fastfit": "background:#eff6ff",
            "setfit": "background:#fef9c3",
            "tie": "",
        }[winner]

        cat_rows += (
            f"<tr style='{winner_bg}'>"
            f"<td><b>{cat}</b></td>"
            f"<td style='color:{_f1_color(sp_f1)}'>{sp_f1:.3f}</td>"
            f"<td style='color:{_f1_color(sf_f1)}'>{sf_f1:.3f}</td>"
            f"<td style='color:{_f1_color(ff_f1)}'>{ff_f1:.3f}</td>"
            f"<td>{_delta_html(ff_f1, sf_f1)}</td>"
            f"<td>{sf.get('support', 0)}</td>"
            f"</tr>"
        )

    # Training cost comparison
    train_rows = (
        f"<tr><td><b>SetFit</b></td><td>{train_time_setfit:.1f}s</td><td>BAAI/bge-small-en-v1.5</td>"
        f"<td>{train_per_class * len(CATEGORY_ORDER)}</td><td>~60MB</td></tr>"
        f"<tr><td><b>FastFit</b></td><td>{train_time_fastfit:.1f}s</td><td>BAAI/bge-small-en-v1.5</td>"
        f"<td>{train_per_class * len(CATEGORY_ORDER)}</td><td>~120MB</td></tr>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SetFit vs FastFit Benchmark — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px;max-width:1100px;margin:0 auto}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  .verdict{{padding:14px 20px;border-radius:8px;font-size:17px;font-weight:700;margin-bottom:24px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:9px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:28px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;min-width:130px}}
  .cl{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
  .cv{{font-size:26px;font-weight:700;margin-top:4px}}
  .legend{{font-size:12px;color:#6b7280;margin-bottom:10px}}
</style>
</head>
<body>
<h1>SetFit vs FastFit — Head-to-Head Benchmark</h1>
<div class="meta">
  {timestamp} &nbsp;|&nbsp;
  {train_per_class} train/class, {test_per_class} test/class &nbsp;|&nbsp;
  {len(CATEGORY_ORDER)} categories &nbsp;|&nbsp;
  Base: BAAI/bge-small-en-v1.5
</div>

<div class="cards">
  <div class="card"><div class="cl">SetFit wins</div><div class="cv" style="color:#d97706">{setfit_wins}</div></div>
  <div class="card"><div class="cl">FastFit wins</div><div class="cv" style="color:#2563eb">{fastfit_wins}</div></div>
  <div class="card"><div class="cl">Ties</div><div class="cv" style="color:#6b7280">{len(categories) - setfit_wins - fastfit_wins}</div></div>
</div>

<h2>Overall Comparison</h2>
<table>
<thead><tr>
  <th>Model</th><th>Macro F1</th><th>Weighted F1</th><th>Accuracy</th><th>Latency</th><th>Samples</th>
</tr></thead>
<tbody>{summary_rows}</tbody>
</table>

<h2>Per-Category F1 Comparison</h2>
<div class="legend">
  <span style="background:#fef9c3;padding:2px 8px;border-radius:4px">SetFit wins</span> &nbsp;
  <span style="background:#eff6ff;padding:2px 8px;border-radius:4px">FastFit wins</span> &nbsp;
  Delta = FastFit − SetFit (retrained)
</div>
<table>
<thead><tr>
  <th>Category</th><th>SetFit (pretrained)</th><th>SetFit (retrained)</th><th>FastFit</th><th>Delta</th><th>Support</th>
</tr></thead>
<tbody>{cat_rows}</tbody>
</table>

<h2>Training Cost</h2>
<table style="max-width:600px">
<thead><tr><th>Model</th><th>Train Time</th><th>Base Model</th><th>Train Samples</th><th>RAM</th></tr></thead>
<tbody>{train_rows}</tbody>
</table>

<h2>Verdict</h2>
<div class="verdict" style="background:#f0f9ff;border:2px solid #2563eb;color:#1e40af">
  FastFit Macro F1: {fastfit_result['macro_f1']:.3f} &nbsp;|&nbsp;
  SetFit retrained Macro F1: {setfit_retrained['macro_f1']:.3f} &nbsp;|&nbsp;
  SetFit pretrained Macro F1: {setfit_pretrained['macro_f1']:.3f}<br>
  <span style="font-size:14px;font-weight:400;color:#374151">
    FastFit {'+' if fastfit_result['macro_f1'] >= setfit_retrained['macro_f1'] else ''}{(fastfit_result['macro_f1'] - setfit_retrained['macro_f1']):.3f} vs retrained SetFit &nbsp;|&nbsp;
    FastFit {'faster' if fastfit_result['ms_per_sample'] < setfit_retrained['ms_per_sample'] else 'slower'}
    ({fastfit_result['ms_per_sample']:.1f}ms vs {setfit_retrained['ms_per_sample']:.1f}ms per sample) &nbsp;|&nbsp;
    FastFit trained in {train_time_fastfit:.0f}s vs SetFit {train_time_setfit:.0f}s
  </span>
</div>

</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="SetFit vs FastFit head-to-head benchmark")
    parser.add_argument("--train-per-class", type=int, default=30,
                        help="Training samples per class (default: 30)")
    parser.add_argument("--test-per-class", type=int, default=50,
                        help="Test samples per class (default: 50)")
    parser.add_argument("--base-model", default="BAAI/bge-small-en-v1.5",
                        help="Base encoder model (default: BAAI/bge-small-en-v1.5)")
    parser.add_argument("--setfit-model", default="models/doc_classifier",
                        help="Path to pretrained SetFit model")
    parser.add_argument("--no-open", action="store_true",
                        help="Don't open HTML in browser")
    parser.add_argument("--skip-retrain", action="store_true",
                        help="Skip retraining SetFit — only train FastFit + benchmark pretrained SetFit v2")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    setfit_model_path = str(ROOT / args.setfit_model)

    print("=" * 60)
    print("SetFit vs FastFit — Head-to-Head Benchmark")
    print("=" * 60)
    print(f"Base model:      {args.base_model}")
    print(f"Train/class:     {args.train_per_class}")
    print(f"Test/class:      {args.test_per_class}")
    print(f"Categories:      {len(CATEGORY_ORDER)}")
    print(f"Pretrained:      {setfit_model_path}")

    # 1. Fetch and split data
    train_data, test_data = fetch_and_split(args.train_per_class, args.test_per_class)

    print("\n" + "=" * 60)
    print("BENCHMARKING")
    print("=" * 60)

    if args.skip_retrain:
        # Skip SetFit retraining — only train FastFit + benchmark pretrained
        train_time_setfit = 0.0
        setfit_retrained = None
    else:
        # 2. Train SetFit from scratch (fair comparison)
        setfit_model, train_time_setfit = train_setfit(
            train_data, base_model=args.base_model
        )
        setfit_retrained = benchmark_model(setfit_model, test_data, "setfit")
        del setfit_model
        gc.collect()

    # Train FastFit from scratch
    fastfit_model, train_time_fastfit = train_fastfit(
        train_data, test_data, base_model=args.base_model
    )

    # Benchmark FastFit, then free it
    fastfit_result = benchmark_model(fastfit_model, test_data, "fastfit")
    del fastfit_model
    gc.collect()

    # Benchmark pretrained SetFit v2
    setfit_pretrained = benchmark_pretrained_setfit(test_data, setfit_model_path)

    # If skipped retrain, use pretrained as stand-in for retrained in report
    if setfit_retrained is None:
        setfit_retrained = setfit_pretrained

    # 7. Console summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    for name, r in [
        ("SetFit (pretrained)", setfit_pretrained),
        ("SetFit (retrained)", setfit_retrained),
        ("FastFit (vanilla)", fastfit_result),
    ]:
        print(f"\n  {name}:")
        print(f"    Macro F1:    {r['macro_f1']:.4f}")
        print(f"    Weighted F1: {r['weighted_f1']:.4f}")
        print(f"    Accuracy:    {r['accuracy']:.4f}")
        print(f"    Latency:     {r['ms_per_sample']:.1f}ms/sample")

    print(f"\n  Training time: SetFit {train_time_setfit:.1f}s  |  FastFit {train_time_fastfit:.1f}s")

    # 8. Save JSON
    json_path = str(ROOT / f"setfit_vs_fastfit_{timestamp}.json")
    payload = {
        "timestamp": timestamp,
        "base_model": args.base_model,
        "train_per_class": args.train_per_class,
        "test_per_class": args.test_per_class,
        "n_categories": len(CATEGORY_ORDER),
        "train_time_setfit_s": train_time_setfit,
        "train_time_fastfit_s": train_time_fastfit,
        "setfit_pretrained": {k: v for k, v in setfit_pretrained.items() if k not in ("true_labels", "pred_labels")},
        "setfit_retrained": {k: v for k, v in setfit_retrained.items() if k not in ("true_labels", "pred_labels")},
        "fastfit": {k: v for k, v in fastfit_result.items() if k not in ("true_labels", "pred_labels")},
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nJSON: {json_path}")

    # 9. Save HTML
    html_path = str(ROOT / f"setfit_vs_fastfit_{timestamp}.html")
    html = generate_html(
        setfit_retrained=setfit_retrained,
        fastfit_result=fastfit_result,
        setfit_pretrained=setfit_pretrained,
        train_time_setfit=train_time_setfit,
        train_time_fastfit=train_time_fastfit,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        timestamp=timestamp,
    )
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    main()
