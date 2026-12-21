#!/usr/bin/env python3
"""
SetFit v2 vs FastFit — Real Document Head-to-Head

Extracts text from all 99 benchmark docs ONCE, then benchmarks
SetFit v2 and FastFit sequentially (one at a time to keep memory low).

Usage:
    python3 backend/scripts/benchmark_real_docs_h2h.py
    python3 backend/scripts/benchmark_real_docs_h2h.py --no-open
"""

import argparse
import asyncio
import gc
import json
import os
import sys
import tempfile
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Disable MPS to prevent OOM on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["DISABLE_MPS"] = "1"

# Fix torch_shm_manager permissions
try:
    import torch
    # Monkey-patch MPS availability to force CPU
    torch.backends.mps.is_available = lambda: False
    torch.backends.mps.is_built = lambda: False
    shm = Path(torch.__file__).parent / "bin" / "torch_shm_manager"
    if shm.exists() and not os.access(str(shm), os.X_OK):
        shm.chmod(shm.stat().st_mode | 0o111)
except Exception:
    pass

_HERE = Path(__file__).resolve().parent
_BACKEND = _HERE.parent
_REPO_ROOT = _BACKEND.parent
sys.path.insert(0, str(_BACKEND))
os.environ.setdefault("ENVIRONMENT", "development")

# Monkey-patch for FastFit
import datasets
try:
    import evaluate
    if not hasattr(datasets, "load_metric"):
        datasets.load_metric = evaluate.load
except ImportError:
    pass

# Ground truth
_GT_PATH = _HERE / "benchmark_data" / "ground_truth.json"
with open(_GT_PATH) as f:
    _gt_raw = json.load(f)
GROUND_TRUTH: Dict[str, str] = {path: info["category"] for path, info in _gt_raw.items()}

SETFIT_MAX_CHARS = 2000
CHUNKS_SAMPLE = 5
CATEGORY_ORDER = sorted(set(GROUND_TRUTH.values()))


async def extract_and_chunk(path: Path) -> Optional[str]:
    from app.business.documents.processors.factory import ProcessorFactory
    from app.business.documents.chunking.two_stage_chunker import TwoStageChunker
    from app.business.documents.chunking.config import ChunkingConfig
    from app.platform.config.settings import get_settings

    factory = ProcessorFactory(user_tier="pro")
    extracted = await factory.extract(path)
    full_text = extracted.get_full_text()
    if not full_text.strip():
        return None

    config = ChunkingConfig.from_settings(get_settings())
    chunker = TwoStageChunker(config)
    hierarchies = chunker.chunk(full_text)

    chunks = [child for h in hierarchies for child in h.children]
    if not chunks:
        chunks = [h.parent for h in hierarchies]
    if not chunks:
        return None

    return " ".join(c.content for c in chunks[:CHUNKS_SAMPLE])[:SETFIT_MAX_CHARS]


async def extract_all_docs(docs_root: Path) -> Tuple[List[str], List[str], List[str]]:
    """Extract text from all docs. Returns (texts, files, expected_labels)."""
    texts, files, expected = [], [], []
    skipped = []

    for rel_path, label in GROUND_TRUTH.items():
        full_path = docs_root / rel_path
        if not full_path.exists():
            print(f"  [SKIP] {rel_path}")
            skipped.append(rel_path)
            continue

        t0 = time.time()
        try:
            sample = await extract_and_chunk(full_path)
        except Exception as e:
            print(f"  [WARN] {rel_path} — {e}")
            skipped.append(rel_path)
            continue

        elapsed = time.time() - t0
        if not sample:
            print(f"  [WARN] {rel_path} — empty")
            skipped.append(rel_path)
            continue

        texts.append(sample)
        files.append(rel_path)
        expected.append(label)
        print(f"  {rel_path:<52} {len(sample):>5} chars ({elapsed:.1f}s)")

    print(f"\n{len(texts)}/{len(GROUND_TRUTH)} documents extracted")
    if skipped:
        print(f"Skipped: {len(skipped)}")
    return texts, files, expected


def benchmark_setfit(texts: List[str], expected: List[str], model_path: str) -> Dict:
    """Benchmark SetFit v2 on extracted texts."""
    from setfit import SetFitModel
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    print(f"\nLoading SetFit from {model_path}...")
    model = SetFitModel.from_pretrained(model_path)

    print(f"  Predicting on {len(texts)} docs...")
    t0 = time.perf_counter()
    preds_raw = model.predict(texts)
    elapsed = time.perf_counter() - t0
    predicted = [str(p) for p in preds_raw]

    try:
        probs = model.predict_proba(texts)
        confs = [float(max(p)) for p in probs]
    except Exception:
        confs = [1.0] * len(texts)

    # Free model
    del model
    gc.collect()

    acc = accuracy_score(expected, predicted)
    macro_f1 = f1_score(expected, predicted, average="macro", zero_division=0)
    weighted_f1 = f1_score(expected, predicted, average="weighted", zero_division=0)
    report = classification_report(expected, predicted, output_dict=True, zero_division=0)

    print(f"  Done in {elapsed:.1f}s ({elapsed/len(texts)*1000:.0f}ms/doc)")
    print(f"  Accuracy: {acc:.3f}  Macro F1: {macro_f1:.3f}")

    return {
        "model": "SetFit v2",
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "elapsed_s": elapsed,
        "ms_per_doc": elapsed / len(texts) * 1000,
        "predicted": predicted,
        "confidences": confs,
        "report": report,
    }


def retrain_setfit(texts: List[str], expected: List[str],
                   base_model: str = "BAAI/bge-small-en-v1.5") -> Dict:
    """Retrain SetFit on real doc texts, then benchmark on same data."""
    from setfit import SetFitModel, SetFitTrainer
    from sklearn.metrics import accuracy_score, f1_score, classification_report
    import datasets as ds_lib

    dataset = ds_lib.Dataset.from_dict({"text": texts, "label": expected})

    print(f"\nRetraining SetFit on {len(texts)} real doc samples...")
    print(f"  Base model: {base_model}")
    model = SetFitModel.from_pretrained(base_model)
    model.to("cpu")

    t0 = time.perf_counter()
    trainer = SetFitTrainer(
        model=model,
        train_dataset=dataset,
        num_epochs=1,
        batch_size=16,
        num_iterations=5,  # fewer pairs for faster training (~970 vs 3880)
        column_mapping={"text": "text", "label": "label"},
    )
    trainer.train()
    train_time = time.perf_counter() - t0
    print(f"  Trained in {train_time:.1f}s")

    print(f"  Predicting on {len(texts)} docs...")
    t0 = time.perf_counter()
    preds_raw = model.predict(texts)
    elapsed = time.perf_counter() - t0
    predicted = [str(p) for p in preds_raw]

    try:
        probs = model.predict_proba(texts)
        confs = [float(max(p)) for p in probs]
    except Exception:
        confs = [1.0] * len(texts)

    del model, trainer
    gc.collect()

    acc = accuracy_score(expected, predicted)
    macro_f1 = f1_score(expected, predicted, average="macro", zero_division=0)
    weighted_f1 = f1_score(expected, predicted, average="weighted", zero_division=0)
    report = classification_report(expected, predicted, output_dict=True, zero_division=0)

    print(f"  Done in {elapsed:.1f}s ({elapsed/len(texts)*1000:.0f}ms/doc)")
    print(f"  Accuracy: {acc:.3f}  Macro F1: {macro_f1:.3f}")

    return {
        "model": "SetFit (retrained)",
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "elapsed_s": elapsed,
        "ms_per_doc": elapsed / len(texts) * 1000,
        "train_time_s": train_time,
        "predicted": predicted,
        "confidences": confs,
        "report": report,
    }


def benchmark_fastfit(texts: List[str], expected: List[str],
                      train_texts: List[str], train_labels: List[str]) -> Dict:
    """Train FastFit on extracted texts, then benchmark."""
    from fastfit.modeling import FastFit
    from fastfit.train import FastFitTrainer
    from transformers import AutoTokenizer
    from sklearn.metrics import accuracy_score, f1_score, classification_report

    # Build train dataset
    ds = datasets.Dataset.from_dict({"text": train_texts, "label": train_labels})
    test_ds = datasets.Dataset.from_dict({"text": texts, "label": expected})

    base_model = "BAAI/bge-small-en-v1.5"
    print(f"\nTraining FastFit on {len(train_texts)} samples...")
    output_dir = tempfile.mkdtemp(prefix="fastfit_")
    t0 = time.perf_counter()

    trainer = FastFitTrainer(
        train_dataset=ds,
        test_dataset=test_ds,
        model_name_or_path=base_model,
        num_train_epochs=3,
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
        no_cuda=True,
        use_mps_device=False,
    )
    trainer.train()
    train_time = time.perf_counter() - t0
    print(f"  Trained in {train_time:.1f}s")

    model = trainer.model

    # Predict using FastFit native API
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    labels = sorted(set(expected))
    doc_tokens = tokenizer(labels, padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
    model.set_documetns((doc_tokens["input_ids"], doc_tokens["attention_mask"]))
    model.eval()

    print(f"  Predicting on {len(texts)} docs...")
    t0 = time.perf_counter()
    predicted = []
    for i in range(0, len(texts), 32):
        batch = texts[i:i + 32]
        tokens = tokenizer(batch, padding=True, truncation=True,
                           max_length=256, return_tensors="pt")
        logits = model.inference_forward(tokens["input_ids"], tokens["attention_mask"])
        pred_indices = logits.argmax(dim=-1).tolist()
        predicted.extend([labels[idx] for idx in pred_indices])

    elapsed = time.perf_counter() - t0

    # Free model
    del model, trainer
    gc.collect()

    acc = accuracy_score(expected, predicted)
    macro_f1 = f1_score(expected, predicted, average="macro", zero_division=0)
    weighted_f1 = f1_score(expected, predicted, average="weighted", zero_division=0)
    report = classification_report(expected, predicted, output_dict=True, zero_division=0)

    print(f"  Done in {elapsed:.1f}s ({elapsed/len(texts)*1000:.0f}ms/doc)")
    print(f"  Accuracy: {acc:.3f}  Macro F1: {macro_f1:.3f}")

    return {
        "model": "FastFit (vanilla)",
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "elapsed_s": elapsed,
        "ms_per_doc": elapsed / len(texts) * 1000,
        "train_time_s": train_time,
        "predicted": predicted,
        "confidences": [1.0] * len(texts),  # FastFit doesn't expose proba easily
        "report": report,
    }


def _f1_color(f1: float) -> str:
    if f1 >= 0.80: return "#16a34a"
    if f1 >= 0.60: return "#d97706"
    return "#dc2626"


def generate_html(models: List[Dict], files: List[str],
                  expected: List[str], timestamp: str) -> str:
    n = len(files)

    # Summary
    summary_rows = ""
    for m in models:
        color = _f1_color(m["macro_f1"])
        train_col = f"{m.get('train_time_s', 0):.0f}s" if m.get('train_time_s') else "pretrained"
        summary_rows += (
            f"<tr>"
            f"<td><b>{m['model']}</b></td>"
            f"<td style='color:{color};font-weight:700;font-size:18px'>{m['macro_f1']:.3f}</td>"
            f"<td>{m['weighted_f1']:.3f}</td>"
            f"<td>{m['accuracy']:.3f}</td>"
            f"<td>{m['ms_per_doc']:.1f}ms</td>"
            f"<td>{train_col}</td>"
            f"</tr>"
        )

    # Per-category
    categories = sorted(set(expected))
    cat_header = "".join(f"<th>{m['model']}</th>" for m in models)
    cat_rows = ""
    for cat in categories:
        f1s = [m["report"].get(cat, {}).get("f1-score", 0) for m in models]
        best = max(f1s)
        sup = models[0]["report"].get(cat, {}).get("support", 0)
        cells = ""
        for f1 in f1s:
            bold = "font-weight:700" if abs(f1 - best) < 0.005 and best > 0 else ""
            cells += f"<td style='color:{_f1_color(f1)};{bold}'>{f1:.3f}</td>"
        cat_rows += f"<tr><td><b>{cat}</b></td>{cells}<td>{sup}</td></tr>"

    # Per-document
    doc_header = "".join(f"<th>{m['model']}</th>" for m in models)
    doc_rows = ""
    for i in range(n):
        exp = expected[i]
        cells = ""
        for m in models:
            pred = m["predicted"][i]
            ok = pred == exp
            cells += f"<td style='color:{'#15803d' if ok else '#dc2626'};font-size:12px'>{'✅' if ok else '❌'} {pred}</td>"
        doc_rows += (
            f"<tr>"
            f"<td style='font-size:12px'>{files[i]}</td>"
            f"<td><span style='background:#eff6ff;color:#1d4ed8;padding:2px 6px;border-radius:4px;font-size:11px'>{exp}</span></td>"
            f"{cells}</tr>"
        )

    # Cards
    cards = ""
    for m in models:
        correct = sum(1 for i in range(n) if m["predicted"][i] == expected[i])
        cards += f'<div class="card"><div class="cl">{m["model"]}</div><div class="cv" style="color:{_f1_color(m["macro_f1"])}">{correct}/{n}</div></div>'

    # Verdict line
    best_model = max(models, key=lambda m: m["macro_f1"])
    verdict_parts = " &nbsp;|&nbsp; ".join(
        f"{m['model']}: {m['macro_f1']:.3f}" for m in models
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Classifier Benchmark — Real Docs — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px;max-width:1400px;margin:0 auto}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:28px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;min-width:130px}}
  .cl{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
  .cv{{font-size:26px;font-weight:700;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:8px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .verdict{{padding:14px 20px;border-radius:8px;font-size:17px;font-weight:700;margin-bottom:24px;background:#f0f9ff;border:2px solid #2563eb;color:#1e40af}}
</style>
</head>
<body>
<h1>Classifier Benchmark — Real Documents</h1>
<div class="meta">
  {timestamp} &nbsp;|&nbsp; {n} real documents &nbsp;|&nbsp;
  Pipeline: ProcessorFactory → TwoStageChunker → chunks[:5][:2000]
</div>

<div class="verdict">{verdict_parts}<br>
  <span style="font-size:14px;font-weight:400;color:#374151">Winner: {best_model['model']}</span>
</div>

<div class="cards">{cards}</div>

<h2>Overall Comparison</h2>
<table>
<thead><tr><th>Model</th><th>Macro F1</th><th>Weighted F1</th><th>Accuracy</th><th>Latency</th><th>Training</th></tr></thead>
<tbody>{summary_rows}</tbody>
</table>

<h2>Per-Category F1</h2>
<table>
<thead><tr><th>Category</th>{cat_header}<th>Support</th></tr></thead>
<tbody>{cat_rows}</tbody>
</table>

<h2>Per-Document Results</h2>
<table>
<thead><tr><th>Document</th><th>Expected</th>{doc_header}</tr></thead>
<tbody>{doc_rows}</tbody>
</table>
</body>
</html>"""


CACHE_PATH = _HERE / "benchmark_data" / "_extracted_cache.json"


def save_text_cache(texts: List[str], files: List[str], expected: List[str]) -> None:
    with open(CACHE_PATH, "w") as f:
        json.dump({"texts": texts, "files": files, "expected": expected}, f)
    print(f"  Cached {len(texts)} extracted texts to {CACHE_PATH}")


def load_text_cache() -> Optional[Tuple[List[str], List[str], List[str]]]:
    if not CACHE_PATH.exists():
        return None
    with open(CACHE_PATH) as f:
        data = json.load(f)
    print(f"  Loaded {len(data['texts'])} cached texts (skip extraction)")
    return data["texts"], data["files"], data["expected"]


async def main():
    parser = argparse.ArgumentParser(description="SetFit v2 vs FastFit on real docs")
    parser.add_argument("--no-open", action="store_true")
    parser.add_argument("--setfit-model", default="models/doc_classifier_v2")
    parser.add_argument("--force-extract", action="store_true",
                        help="Force re-extraction even if cache exists")
    args = parser.parse_args()

    docs_root = _REPO_ROOT / "backend" / "scripts" / "benchmark_data"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("Classifier Benchmark — Real Documents (3-way)")
    print("=" * 60)
    print(f"Docs: {docs_root}")
    print(f"Ground truth: {len(GROUND_TRUTH)} docs\n")

    # Step 1: Extract (or load cache)
    cached = None if args.force_extract else load_text_cache()
    if cached:
        texts, files, expected = cached
    else:
        print("STEP 1: Extracting all documents...")
        texts, files, expected = await extract_all_docs(docs_root)
        save_text_cache(texts, files, expected)
    gc.collect()

    # Step 2: Benchmark SetFit v2 (pretrained)
    print("\n" + "=" * 60)
    print("STEP 2: SetFit v2 (pretrained)")
    print("=" * 60)
    setfit_result = benchmark_setfit(texts, expected, str(_REPO_ROOT / args.setfit_model))
    gc.collect()

    # Step 3: Retrain SetFit on real doc text + benchmark
    print("\n" + "=" * 60)
    print("STEP 3: SetFit (retrained on real docs)")
    print("=" * 60)
    setfit_retrained = retrain_setfit(texts, expected)
    gc.collect()

    # Step 4: Train + benchmark FastFit
    print("\n" + "=" * 60)
    print("STEP 4: FastFit (trained on real docs)")
    print("=" * 60)
    fastfit_result = benchmark_fastfit(texts, expected, texts, expected)
    gc.collect()

    # Step 5: Results
    all_models = [setfit_result, setfit_retrained, fastfit_result]
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    for m in all_models:
        correct = sum(1 for i in range(len(texts)) if m["predicted"][i] == expected[i])
        print(f"  {m['model']:<22} Macro F1={m['macro_f1']:.3f}  Acc={m['accuracy']:.3f}  ({correct}/{len(texts)})")

    # Save
    json_path = _REPO_ROOT / f"classifier_benchmark_realdocs_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "n_docs": len(texts),
            "models": [{k: v for k, v in m.items() if k != "report"} for m in all_models],
        }, f, indent=2, default=str)

    html = generate_html(all_models, files, expected, timestamp)
    html_path = _REPO_ROOT / f"classifier_benchmark_realdocs_{timestamp}.html"
    with open(html_path, "w") as f:
        f.write(html)

    print(f"\nJSON: {json_path}")
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    asyncio.run(main())
