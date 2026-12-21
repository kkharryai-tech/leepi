"""
Benchmark chained NER models vs single model approaches.

Tests all permutations of:
  - en_core_web_lg (18 core types)
  - en_ner_bc5cdr_md (disease, chemical)
  - en_ner_jnlpba_md (protein, DNA, RNA, cell_line, cell_type)
  - en_ner_bionlp13cg_md (cancer genetics: ~13 types)

Evaluates on our domain test set (test.spacy) with per-type F1.
"""

import json
import time
import sys
import os
from pathlib import Path
from collections import defaultdict
from itertools import combinations

# Label mappings: scispaCy labels → our taxonomy labels
LABEL_MAPS = {
    "en_ner_bc5cdr_md": {
        "DISEASE": "disease",
        "CHEMICAL": "chemical_compound",
    },
    "en_ner_jnlpba_md": {
        "PROTEIN": "protein",
        "DNA": "gene",
        "RNA": "gene",
        "CELL_LINE": "cell",
        "CELL_TYPE": "cell_type",
    },
    "en_ner_bionlp13cg_md": {
        "AMINO_ACID": "protein",
        "ANATOMICAL_SYSTEM": "medical_procedure",
        "CANCER": "disease",
        "CELL": "cell",
        "CELLULAR_COMPONENT": "cell",
        "DEVELOPING_ANATOMICAL_STRUCTURE": "medical_procedure",
        "GENE_OR_GENE_PRODUCT": "gene",
        "IMMATERIAL_ANATOMICAL_ENTITY": "medical_procedure",
        "MULTI-TISSUE_STRUCTURE": "medical_procedure",
        "ORGAN": "medical_procedure",
        "ORGANISM": "species",
        "ORGANISM_SUBDIVISION": "species",
        "ORGANISM_SUBSTANCE": "species",
        "PATHOLOGICAL_FORMATION": "disease",
        "SIMPLE_CHEMICAL": "chemical_compound",
        "TISSUE": "medical_procedure",
    },
    "en_core_web_lg": {
        # Identity mapping — labels already match our taxonomy
    },
}

# Priority order for conflict resolution (higher = wins)
MODEL_PRIORITY = {
    "en_ner_bc5cdr_md": 3,      # Most specific bio NER
    "en_ner_jnlpba_md": 3,      # Most specific bio NER
    "en_ner_bionlp13cg_md": 2,  # Broader bio NER
    "en_core_web_lg": 1,        # General — lowest priority for bio spans
}


def map_label(model_name: str, label: str) -> str | None:
    """Map a model's label to our taxonomy. Returns None to skip."""
    label_map = LABEL_MAPS.get(model_name, {})
    if label_map:
        return label_map.get(label)
    # en_core_web_lg: pass through as-is
    return label


def resolve_conflicts(all_ents: list[tuple]) -> set[tuple]:
    """Resolve overlapping entity spans. Longer span wins, then higher priority."""
    if not all_ents:
        return set()

    # Sort by start, then by length descending, then by priority descending
    sorted_ents = sorted(all_ents, key=lambda e: (e[0], -(e[1] - e[0]), -e[4]))

    merged = []
    for ent in sorted_ents:
        start, end, label, text, priority = ent
        # Check if this span overlaps with any already accepted span
        overlaps = False
        for accepted in merged:
            a_start, a_end = accepted[0], accepted[1]
            if start < a_end and end > a_start:  # overlap
                overlaps = True
                break
        if not overlaps:
            merged.append(ent)

    return {(e[0], e[1], e[2]) for e in merged}


def evaluate_combination(models: dict, test_docs: list, combo_name: str) -> dict:
    """Evaluate a combination of models on the test set."""
    import spacy

    # Load models
    loaded = {}
    total_mem = 0
    for name in models:
        t0 = time.time()
        nlp = spacy.load(name)
        load_time = time.time() - t0
        # Rough memory estimate from model size on disk
        loaded[name] = nlp
        print(f"  Loaded {name} in {load_time:.1f}s, pipes: {nlp.pipe_names}", flush=True)

    # Evaluate
    overall_tp, overall_fp, overall_fn = 0, 0, 0
    per_type = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    texts = [doc.text for doc in test_docs]

    t0 = time.time()

    for i, gold_doc in enumerate(test_docs):
        gold_ents = {(e.start_char, e.end_char, e.label_) for e in gold_doc.ents}

        # Run each model and collect entities
        all_pred_ents = []
        for model_name, nlp in loaded.items():
            pred_doc = nlp(gold_doc.text)
            priority = MODEL_PRIORITY.get(model_name, 0)
            for e in pred_doc.ents:
                mapped = map_label(model_name, e.label_)
                if mapped is not None:
                    all_pred_ents.append((e.start_char, e.end_char, mapped, e.text, priority))

        # Resolve conflicts
        pred_ents = resolve_conflicts(all_pred_ents)

        tp = gold_ents & pred_ents
        fp = pred_ents - gold_ents
        fn = gold_ents - pred_ents

        overall_tp += len(tp)
        overall_fp += len(fp)
        overall_fn += len(fn)

        for e in tp:
            per_type[e[2]]["tp"] += 1
        for e in fp:
            per_type[e[2]]["fp"] += 1
        for e in fn:
            per_type[e[2]]["fn"] += 1

        if (i + 1) % 5000 == 0:
            print(f"    Processed {i+1}/{len(test_docs)} docs...")

    elapsed = time.time() - t0
    docs_per_sec = len(test_docs) / elapsed if elapsed > 0 else 0

    # Compute F1s
    results = {"per_type": {}, "speed_docs_per_sec": round(docs_per_sec, 1)}

    for t, v in sorted(per_type.items()):
        p = v["tp"] / (v["tp"] + v["fp"]) if (v["tp"] + v["fp"]) > 0 else 0
        r = v["tp"] / (v["tp"] + v["fn"]) if (v["tp"] + v["fn"]) > 0 else 0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0
        results["per_type"][t] = {"f1": round(f1, 4), "tp": v["tp"], "fp": v["fp"], "fn": v["fn"]}

    op = overall_tp / (overall_tp + overall_fp) if (overall_tp + overall_fp) > 0 else 0
    orr = overall_tp / (overall_tp + overall_fn) if (overall_tp + overall_fn) > 0 else 0
    of1 = 2 * op * orr / (op + orr) if (op + orr) > 0 else 0

    results["overall"] = {
        "f1": round(of1, 4), "p": round(op, 4), "r": round(orr, 4),
        "tp": overall_tp, "fp": overall_fp, "fn": overall_fn,
    }
    results["elapsed_sec"] = round(elapsed, 1)
    results["models"] = list(models)

    print(f"  {combo_name}: F1={of1:.4f} P={op:.3f} R={orr:.3f} | {docs_per_sec:.0f} docs/s | {elapsed:.0f}s", flush=True)

    return results


def generate_html_report(all_results: dict, output_path: str):
    """Generate an HTML report with F1 heatmaps and combination rankings."""
    from datetime import datetime

    # Sort by F1 descending
    ranked = sorted(all_results.items(), key=lambda x: -x[1]["overall"]["f1"])
    best_f1 = ranked[0][1]["overall"]["f1"] if ranked else 0

    # Collect all entity types across all combos
    all_types = set()
    for name, r in all_results.items():
        all_types.update(r.get("per_type", {}).keys())
    all_types = sorted(all_types)

    # Categorize combos by size
    def combo_size(name):
        if name == "ALL_4":
            return 4
        return len(name.split(" + "))

    h = []
    h.append("""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>NER Chain Benchmark — Model Combinations</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:20px;background:#f8f9fa;color:#1a1a2e}
h1{color:#0f3460;border-bottom:3px solid #0f3460;padding-bottom:10px}
h2{color:#16213e;margin-top:35px}
h3{color:#0f3460}
.summary-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin:15px 0}
.card{background:white;border-radius:10px;padding:16px;box-shadow:0 2px 6px rgba(0,0,0,.08);margin:10px 0;text-align:center}
.card .val{font-size:26px;font-weight:700;color:#0f3460}
.card .lbl{font-size:11px;color:#666;text-transform:uppercase;margin-top:4px}
.card.best{border:2px solid #2e7d32}
.card.best .val{color:#2e7d32}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}
th,td{border:1px solid #ddd;padding:5px 8px;text-align:left}
th{background:#e8eaf6;font-weight:600;position:sticky;top:0}
tr:nth-child(even){background:#fafafa}
.best-cell{background:#c8e6c9;font-weight:700}
.best-row{background:#e8f5e9 !important}
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;margin:1px;background:#e3f2fd;color:#1565c0}
.bar{height:14px;border-radius:3px;min-width:2px;display:inline-block;vertical-align:middle;background:#1565c0}
.verdict{background:linear-gradient(135deg,#e8f5e9,#c8e6c9);border-radius:12px;padding:20px;margin:20px 0}
.section-label{display:inline-block;padding:3px 10px;border-radius:4px;font-size:12px;font-weight:600;margin:4px 0}
.sec-1{background:#e3f2fd;color:#1565c0}
.sec-2{background:#e8f5e9;color:#2e7d32}
.sec-3{background:#fff3e0;color:#e65100}
.sec-4{background:#fce4ec;color:#c62828}
</style></head><body>
""")

    h.append("<h1>NER Chain Benchmark &mdash; Model Combinations</h1>")
    h.append(f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &bull; "
             f"{len(all_results)} combinations evaluated</p>")

    # ── Summary Cards ──
    h.append('<div class="summary-grid">')
    h.append(f'<div class="card best"><div class="val">{ranked[0][0]}</div>'
             f'<div class="lbl">Best Combination</div></div>')
    h.append(f'<div class="card best"><div class="val">{best_f1:.4f}</div>'
             f'<div class="lbl">Best F1 Score</div></div>')
    h.append(f'<div class="card"><div class="val">{len(all_results)}</div>'
             f'<div class="lbl">Combinations Tested</div></div>')
    h.append(f'<div class="card"><div class="val">{len(all_types)}</div>'
             f'<div class="lbl">Entity Types Evaluated</div></div>')
    h.append("</div>")

    # ── Full Ranking Table ──
    h.append("<h2>All Combinations Ranked by F1</h2>")
    h.append("<table><tr><th>#</th><th>Combination</th><th>Models</th>"
             "<th>F1</th><th>Precision</th><th>Recall</th>"
             "<th>docs/s</th><th>Time (s)</th><th>F1 Bar</th></tr>")

    for rank, (name, r) in enumerate(ranked, 1):
        o = r["overall"]
        is_best = rank == 1
        row_cls = ' class="best-row"' if is_best else ""
        f1_cls = ' class="best-cell"' if is_best else ""
        size = combo_size(name)
        sec_cls = f"sec-{min(size, 4)}"
        pct = o["f1"] / best_f1 * 100 if best_f1 else 0
        h.append(f'<tr{row_cls}><td>{rank}</td><td><b>{name}</b></td>'
                 f'<td><span class="section-label {sec_cls}">{size} model{"s" if size > 1 else ""}</span></td>'
                 f'<td{f1_cls}>{o["f1"]:.4f}</td><td>{o["p"]:.4f}</td><td>{o["r"]:.4f}</td>'
                 f'<td>{r["speed_docs_per_sec"]:.0f}</td><td>{r["elapsed_sec"]:.0f}</td>'
                 f'<td><span class="bar" style="width:{pct:.0f}%">&nbsp;</span></td></tr>')
    h.append("</table>")

    # ── Sections by combo size ──
    for size, label, sec_cls in [(1, "Individual Models", "sec-1"), (2, "2-Model Combinations", "sec-2"),
                                  (3, "3-Model Combinations", "sec-3"), (4, "All 4 Models", "sec-4")]:
        combos = [(n, r) for n, r in ranked if combo_size(n) == size]
        if not combos:
            continue
        h.append(f'<h2><span class="section-label {sec_cls}">{label}</span></h2>')
        h.append("<table><tr><th>Combination</th><th>F1</th><th>P</th><th>R</th>"
                 "<th>TP</th><th>FP</th><th>FN</th><th>docs/s</th></tr>")
        local_best_f1 = max(r["overall"]["f1"] for _, r in combos)
        for name, r in combos:
            o = r["overall"]
            f1_cls = ' class="best-cell"' if o["f1"] == local_best_f1 else ""
            h.append(f'<tr><td><b>{name}</b></td><td{f1_cls}>{o["f1"]:.4f}</td>'
                     f'<td>{o["p"]:.4f}</td><td>{o["r"]:.4f}</td>'
                     f'<td>{o["tp"]}</td><td>{o["fp"]}</td><td>{o["fn"]}</td>'
                     f'<td>{r["speed_docs_per_sec"]:.0f}</td></tr>')
        h.append("</table>")

    # ── Per-Type F1 Heatmap ──
    h.append("<h2>Per-Type F1 Heatmap</h2>")
    h.append('<p>Color intensity: darker blue = higher F1. Blank = type not present in predictions.</p>')
    h.append('<div style="overflow-x:auto"><table><tr><th>Entity Type</th>')
    for name, _ in ranked:
        # Shorten names for header
        short = name.replace("core_web_", "").replace("ner_", "")
        h.append(f'<th style="writing-mode:vertical-rl;text-orientation:mixed;max-width:30px;font-size:11px">{short}</th>')
    h.append("</tr>")

    for etype in all_types:
        h.append(f'<tr><td><span class="tag">{etype}</span></td>')
        for name, r in ranked:
            type_data = r.get("per_type", {}).get(etype)
            if type_data:
                f1 = type_data["f1"]
                # Color intensity: 0 = white, 1 = deep blue
                alpha = min(f1, 1.0)
                bg = f"rgba(21,101,192,{alpha * 0.5:.2f})"
                txt_color = "#fff" if alpha > 0.6 else "#1a1a2e"
                h.append(f'<td style="text-align:center;background:{bg};color:{txt_color}">{f1:.2f}</td>')
            else:
                h.append('<td style="text-align:center;color:#ccc">-</td>')
        h.append("</tr>")
    h.append("</table></div>")

    # ── Footer ──
    h.append('<p style="color:#999;font-size:11px;margin-top:30px">'
             'Generated by benchmark_chain.py | Leepi.ai NER Research</p>')
    h.append("</body></html>")

    with open(output_path, "w") as f:
        f.write("\n".join(h))
    print(f"HTML report: {output_path}")


def main():
    import spacy
    from spacy.tokens import DocBin

    test_path = Path(__file__).parent / "data" / "test.spacy"

    # Load test docs using en_core_web_lg vocab
    print("Loading test data...", flush=True)
    ref_nlp = spacy.load("en_core_web_lg")
    test_docbin = DocBin().from_disk(test_path)
    test_docs = list(test_docbin.get_docs(ref_nlp.vocab))
    # Use subset for faster benchmarking (full=18888)
    SAMPLE = int(os.environ.get("BENCH_SAMPLE", len(test_docs)))
    if SAMPLE < len(test_docs):
        import random
        random.seed(42)
        test_docs = random.sample(test_docs, SAMPLE)
    print(f"Test docs: {len(test_docs)}", flush=True)
    del ref_nlp  # free memory

    # Define all models to test
    all_models = [
        "en_core_web_lg",
        "en_ner_bc5cdr_md",
        "en_ner_jnlpba_md",
        "en_ner_bionlp13cg_md",
    ]

    all_results = {}

    # Test each individual model
    print("\n=== INDIVIDUAL MODELS ===")
    for model in all_models:
        name = model
        print(f"\nEvaluating: {name}")
        result = evaluate_combination({model: model}, test_docs, name)
        all_results[name] = result

    # Test all 2-model combinations
    print("\n=== 2-MODEL COMBINATIONS ===")
    for combo in combinations(all_models, 2):
        name = " + ".join([m.replace("en_", "").replace("_md", "").replace("_lg", "") for m in combo])
        print(f"\nEvaluating: {name}")
        models = {m: m for m in combo}
        result = evaluate_combination(models, test_docs, name)
        all_results[name] = result

    # Test all 3-model combinations
    print("\n=== 3-MODEL COMBINATIONS ===")
    for combo in combinations(all_models, 3):
        name = " + ".join([m.replace("en_", "").replace("_md", "").replace("_lg", "") for m in combo])
        print(f"\nEvaluating: {name}")
        models = {m: m for m in combo}
        result = evaluate_combination(models, test_docs, name)
        all_results[name] = result

    # Test all 4 models together
    print("\n=== ALL 4 MODELS ===")
    name = "ALL_4"
    print(f"\nEvaluating: {name}")
    models = {m: m for m in all_models}
    result = evaluate_combination(models, test_docs, name)
    all_results[name] = result

    # Save results
    output_path = Path(__file__).parent / "data" / "chain_benchmark.json"
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {output_path}")

    # Generate HTML report and open in browser
    html_path = str(output_path).replace('.json', '.html')
    generate_html_report(all_results, html_path)
    import webbrowser
    webbrowser.open(f"file://{os.path.abspath(html_path)}")

    # Print summary table
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"{'Combination':<55} {'F1':>6} {'P':>6} {'R':>6} {'docs/s':>7} {'time':>5}")
    print("-" * 80)
    for name, r in sorted(all_results.items(), key=lambda x: -x[1]["overall"]["f1"]):
        o = r["overall"]
        print(f"{name:<55} {o['f1']:.4f} {o['p']:.4f} {o['r']:.4f} {r['speed_docs_per_sec']:>7.0f} {r['elapsed_sec']:>5.0f}s")


if __name__ == "__main__":
    main()
