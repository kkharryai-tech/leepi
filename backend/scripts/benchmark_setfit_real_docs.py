#!/usr/bin/env python3
"""
SetFit Real-Doc Benchmark — production pipeline

Runs SetFit classification on the 38 real test documents using the EXACT
same code path as production:
  1. ProcessorFactory.extract()  — DocLing → PyMuPDF → pdfplumber fallback
  2. TwoStageChunker.chunk()     — same chunking as upload pipeline
  3. " ".join(chunks[:5])[:2000] — same sample_text as classify_document_task

Auto-saves:
  setfit_realdoc_benchmark_{timestamp}.html  (auto-opened)
  setfit_realdoc_benchmark_{timestamp}.json

Usage:
    python3 backend/scripts/benchmark_setfit_real_docs.py
    python3 backend/scripts/benchmark_setfit_real_docs.py --model models/doc_classifier_v2
    python3 backend/scripts/benchmark_setfit_real_docs.py --no-open
"""

import argparse
import asyncio
import json
import os
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Bootstrap sys.path so app.* imports resolve without a running server
# ---------------------------------------------------------------------------
_HERE       = Path(__file__).resolve().parent
_BACKEND    = _HERE.parent
_REPO_ROOT  = _BACKEND.parent
sys.path.insert(0, str(_BACKEND))
os.environ.setdefault("ENVIRONMENT", "development")

# ---------------------------------------------------------------------------
# Ground truth — loaded from benchmark_data/ground_truth.json
# ---------------------------------------------------------------------------
_GT_PATH = Path(__file__).resolve().parent / "benchmark_data" / "ground_truth.json"
with open(_GT_PATH) as f:
    _gt_raw = json.load(f)
GROUND_TRUTH: Dict[str, str] = {path: info["category"] for path, info in _gt_raw.items()}

PASS_THRESHOLD = 0.80
SETFIT_MAX_CHARS = 2000   # matches settings.SETFIT_MAX_CHARS
CHUNKS_SAMPLE   = 5       # matches chunks[:5] in classify_document_task
SEP = "=" * 60


# ---------------------------------------------------------------------------
# Production extraction + chunking
# ---------------------------------------------------------------------------

async def extract_and_chunk(path: Path) -> Optional[str]:
    """
    Mirror of the production classify_document_task sample_text construction:
      extracted = ProcessorFactory.extract(path)
      full_text = extracted.get_full_text()
      hierarchies = TwoStageChunker(ChunkingConfig.from_settings()).chunk(full_text)
      sample_text = " ".join(c.content for c in chunks[:5])[:SETFIT_MAX_CHARS]
    """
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

    # Flatten to child chunks (same objects stored in DB)
    chunks = [child for h in hierarchies for child in h.children]
    if not chunks:
        # Fallback: use parent chunks
        chunks = [h.parent for h in hierarchies]
    if not chunks:
        return None

    return " ".join(c.content for c in chunks[:CHUNKS_SAMPLE])[:SETFIT_MAX_CHARS]


# ---------------------------------------------------------------------------
# Color + HTML helpers  (same style as benchmark_setfit_classifier.py)
# ---------------------------------------------------------------------------

def _f1_color(f1: float) -> str:
    if f1 >= 0.80:
        return "#16a34a"
    if f1 >= 0.60:
        return "#d97706"
    return "#dc2626"


def generate_html(
    results: List[Dict],
    accuracy: float,
    macro_f1: float,
    weighted_f1: float,
    per_category: Dict,
    elapsed_s: float,
    model_path: str,
    timestamp: str,
    extract_times: Dict[str, float],
) -> str:
    verdict_pass  = macro_f1 >= PASS_THRESHOLD
    verdict_color = "#16a34a" if verdict_pass else "#dc2626"
    verdict_icon  = "✅" if verdict_pass else "⚠️"
    verdict_op    = "≥" if verdict_pass else "<"
    verdict_msg   = (
        f"{verdict_icon} {'PASS' if verdict_pass else 'BELOW THRESHOLD'} — "
        f"Macro F1 {macro_f1:.3f} {verdict_op} {PASS_THRESHOLD}"
    )

    doc_rows = ""
    for r in results:
        correct = r["predicted"] == r["expected"]
        row_bg  = "" if correct else "background:#fff1f2"
        tick    = "✅" if correct else "❌"
        ext_s   = extract_times.get(r["file"], 0)
        doc_rows += (
            f"<tr style='{row_bg}'>"
            f"<td style='font-size:12px;color:#374151'>{r['file']}</td>"
            f"<td><span style='background:#eff6ff;color:#1d4ed8;padding:2px 7px;border-radius:4px;font-size:12px'>{r['expected']}</span></td>"
            f"<td><span style='background:{'#f0fdf4' if correct else '#fff1f2'};color:{'#15803d' if correct else '#dc2626'};padding:2px 7px;border-radius:4px;font-size:12px'>{r['predicted']}</span></td>"
            f"<td style='text-align:center'>{tick}</td>"
            f"<td style='font-size:11px;color:#6b7280'>{r['confidence']:.2f}</td>"
            f"<td style='font-size:11px;color:#6b7280'>{ext_s:.1f}s</td>"
            f"</tr>"
        )

    cat_rows = ""
    for cat in sorted(per_category):
        stats = per_category[cat]
        f1    = stats["f1"]
        color = _f1_color(f1)
        cat_rows += (
            f"<tr>"
            f"<td><b>{cat}</b></td>"
            f"<td style='color:{color};font-weight:700'>{f1:.3f}</td>"
            f"<td>{stats['correct']}/{stats['total']}</td>"
            f"</tr>"
        )

    n = len(results)
    ms_per_doc = elapsed_s / n * 1000 if n else 0

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>SetFit Real-Doc Benchmark — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  .note{{font-size:12px;color:#6b7280;background:#f3f4f6;border-radius:6px;padding:10px 14px;margin-bottom:20px}}
  .verdict{{padding:14px 20px;border-radius:8px;background:{verdict_color}12;border:2px solid {verdict_color};font-size:19px;font-weight:700;color:{verdict_color};margin-bottom:24px}}
  .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:28px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;min-width:130px}}
  .cl{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
  .cv{{font-size:26px;font-weight:700;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:8px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
</style>
</head>
<body>
<h1>SetFit Real-Doc Benchmark</h1>
<div class="meta">
  Model: <code>{model_path}</code> &nbsp;|&nbsp; {timestamp} &nbsp;|&nbsp;
  {n} documents &nbsp;|&nbsp; {elapsed_s:.1f}s inference &nbsp;|&nbsp; {ms_per_doc:.0f}ms/doc
</div>
<div class="note">
  Pipeline: <b>ProcessorFactory.extract()</b> → <b>TwoStageChunker.chunk()</b> → <b>chunks[:5] joined</b> → SetFit predict<br>
  Identical to production <code>classify_document_task</code> sample_text construction.
</div>

<div class="verdict">{verdict_msg}</div>

<div class="cards">
  <div class="card"><div class="cl">Macro F1</div><div class="cv" style="color:{_f1_color(macro_f1)}">{macro_f1:.3f}</div></div>
  <div class="card"><div class="cl">Weighted F1</div><div class="cv" style="color:{_f1_color(weighted_f1)}">{weighted_f1:.3f}</div></div>
  <div class="card"><div class="cl">Accuracy</div><div class="cv" style="color:{_f1_color(accuracy)}">{accuracy:.3f}</div></div>
  <div class="card"><div class="cl">Documents</div><div class="cv">{n}</div></div>
  <div class="card"><div class="cl">Correct</div><div class="cv">{sum(1 for r in results if r['predicted']==r['expected'])}/{n}</div></div>
  <div class="card"><div class="cl">ms/doc</div><div class="cv">{ms_per_doc:.0f}</div></div>
</div>

<h2>Per-Category F1</h2>
<table style="max-width:420px">
<thead><tr><th>Category</th><th>F1</th><th>Correct/Total</th></tr></thead>
<tbody>{cat_rows}</tbody>
</table>

<h2>Per-Document Results</h2>
<table>
<thead><tr>
  <th>Document</th><th>Expected</th><th>Predicted</th><th>✓</th><th>Conf</th><th>Extract</th>
</tr></thead>
<tbody>{doc_rows}</tbody>
</table>
</body>
</html>"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def run(args: argparse.Namespace) -> None:
    model_path = _REPO_ROOT / args.model
    docs_root  = _REPO_ROOT / args.docs_dir
    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(SEP)
    print("SetFit Real-Doc Benchmark  (production pipeline)")
    print(SEP)
    print(f"Model:    {model_path}")
    print(f"Docs dir: {docs_root}")
    print(f"Pipeline: ProcessorFactory → TwoStageChunker → chunks[:5][:2000]")
    print()

    # --- Load SetFit model ---
    print("Loading SetFit model...")
    from setfit import SetFitModel
    model = SetFitModel.from_pretrained(str(model_path))
    print("  Done.\n")

    # --- Extract + chunk each document ---
    print("Extracting & chunking documents...")
    texts:        List[str] = []
    files:        List[str] = []
    expected:     List[str] = []
    extract_times: Dict[str, float] = {}
    skipped:      List[str] = []

    for rel_path, label in GROUND_TRUTH.items():
        full_path = docs_root / rel_path
        if not full_path.exists():
            print(f"  [SKIP] {rel_path}  — not found")
            skipped.append(rel_path)
            continue

        t0 = time.time()
        try:
            sample = await extract_and_chunk(full_path)
        except Exception as e:
            print(f"  [WARN] {rel_path}  — extraction error: {e}")
            skipped.append(rel_path)
            continue

        elapsed = time.time() - t0
        extract_times[rel_path] = elapsed

        if not sample:
            print(f"  [WARN] {rel_path}  — empty after extraction")
            skipped.append(rel_path)
            continue

        texts.append(sample)
        files.append(rel_path)
        expected.append(label)
        print(f"  {rel_path:<52}  {len(sample):>5} chars  ({elapsed:.1f}s)")

    print(f"\n{len(texts)}/{len(GROUND_TRUTH)} documents extracted")
    if skipped:
        print(f"Skipped: {', '.join(skipped)}")
    print()

    if not texts:
        print("No documents to evaluate. Exiting.")
        sys.exit(1)

    # --- Predict ---
    print(f"Running SetFit predictions on {len(texts)} documents...")
    t0 = time.time()
    predictions = model.predict(texts)
    elapsed_inf = time.time() - t0
    predicted = [str(p) for p in predictions]
    print(f"  Done in {elapsed_inf:.1f}s ({elapsed_inf/len(texts)*1000:.0f}ms/doc)\n")

    try:
        probs = model.predict_proba(texts)
        confs = [float(max(p)) for p in probs]
    except Exception:
        confs = [1.0] * len(texts)

    # --- Build result list ---
    results: List[Dict] = [
        {
            "file":       files[i],
            "expected":   expected[i],
            "predicted":  predicted[i],
            "correct":    predicted[i] == expected[i],
            "confidence": confs[i],
            "extract_s":  extract_times.get(files[i], 0.0),
        }
        for i in range(len(texts))
    ]

    # --- Metrics ---
    from sklearn.metrics import accuracy_score, classification_report, f1_score

    acc         = accuracy_score(expected, predicted)
    macro_f1    = f1_score(expected, predicted, average="macro",    zero_division=0)
    weighted_f1 = f1_score(expected, predicted, average="weighted", zero_division=0)
    report      = classification_report(expected, predicted, output_dict=True, zero_division=0)

    per_category: Dict = {}
    for cat in sorted(set(expected)):
        idx     = [i for i, e in enumerate(expected) if e == cat]
        correct = sum(1 for i in idx if predicted[i] == cat)
        per_category[cat] = {
            "f1":      report.get(cat, {}).get("f1-score", 0.0),
            "correct": correct,
            "total":   len(idx),
        }

    # --- Print ---
    print(SEP)
    n = len(results)
    print(f"Accuracy:    {acc:.4f}  ({sum(r['correct'] for r in results)}/{n} correct)")
    print(f"Macro F1:    {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}\n")

    print("Per-document:")
    for r in results:
        tick = "✅" if r["correct"] else "❌"
        print(f"  {tick}  {r['file']:<52}  expected={r['expected']:<12}  predicted={r['predicted']:<12}  conf={r['confidence']:.2f}")

    print("\nPer-category:")
    for cat, stats in sorted(per_category.items()):
        bar = "█" * int(stats["f1"] * 20)
        print(f"  {cat:<16}  F1={stats['f1']:.3f}  {bar:<20}  ({stats['correct']}/{stats['total']})")

    verdict = "✅ PASS" if macro_f1 >= PASS_THRESHOLD else "⚠️  BELOW THRESHOLD"
    print(f"\nVerdict: Macro F1 {macro_f1:.3f} — {verdict}")

    # --- Save JSON ---
    json_path = _REPO_ROOT / f"setfit_realdoc_benchmark_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump({
            "timestamp":    timestamp,
            "model":        str(model_path),
            "pipeline":     "ProcessorFactory → TwoStageChunker → chunks[:5][:2000]",
            "n_docs":       n,
            "accuracy":     acc,
            "macro_f1":     macro_f1,
            "weighted_f1":  weighted_f1,
            "elapsed_inf_s": elapsed_inf,
            "results":      results,
            "per_category": per_category,
        }, f, indent=2)

    # --- Save HTML ---
    html = generate_html(
        results=results,
        accuracy=acc,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_category=per_category,
        elapsed_s=elapsed_inf,
        model_path=str(model_path),
        timestamp=timestamp,
        extract_times=extract_times,
    )
    html_path = _REPO_ROOT / f"setfit_realdoc_benchmark_{timestamp}.html"
    with open(html_path, "w") as f:
        f.write(html)

    print(f"\nJSON: {json_path}")
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark SetFit on real docs using production extraction pipeline"
    )
    parser.add_argument("--model", default="models/doc_classifier_v2",
                        help="Path to SetFit model (default: models/doc_classifier_v2)")
    parser.add_argument("--docs-dir", default="backend/scripts/benchmark_data",
                        help="Path to benchmark_data directory")
    parser.add_argument("--no-open", action="store_true",
                        help="Skip opening HTML in browser")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
