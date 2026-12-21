#!/usr/bin/env python3
"""
NER Per-Model Attribution Benchmark

Runs the production 6-model domain chain on all test documents and shows
exactly which model produced each entity, with quality assessment.

Usage:
    python3 backend/scripts/ner_training/benchmark_per_model_attribution.py
"""

import gc
import json
import os
import re
import sys
import time
import webbrowser
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from datetime import datetime


# ── Text extraction ───────────────────────────────────────────────

def extract_text_from_pdf(pdf_path: str, max_pages: int = 5) -> str:
    try:
        import fitz
        doc = fitz.open(pdf_path)
        texts = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            texts.append(page.get_text())
        doc.close()
        return "\n".join(texts)
    except Exception as e:
        print(f"  WARNING: Failed {pdf_path}: {e}")
        return ""


def extract_text_from_htm(htm_path: str, max_chars: int = 15000) -> str:
    try:
        with open(htm_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception:
        return ""


# ── Constants ─────────────────────────────────────────────────────

CORE_LABEL_MAP = {
    "PERSON": "person", "ORG": "organization", "GPE": "location",
    "LOC": "location", "DATE": "date", "MONEY": "money",
    "PRODUCT": "product", "EVENT": "event", "QUANTITY": "quantity",
    "CARDINAL": "cardinal", "ORDINAL": "ordinal", "PERCENT": "percent",
    "NORP": "nationality", "TIME": "time", "FAC": "facility",
    "WORK_OF_ART": "work_of_art", "LAW": "law", "LANGUAGE": "language",
}

DOMAIN_ALLOWED_TYPES = {
    "en_leepi_medical_md": {
        "disease", "drug", "gene", "protein", "anatomy",
        "cell", "cell_type", "medical_procedure", "symptom",
        "chemical_compound",
    },
    "en_leepi_financial_md": {
        "stock_ticker", "stock_exchange", "currency",
        "financial_metric", "fiscal_period", "financial_instrument",
        "financial_ratio", "financial_event", "insurance_term",
    },
    "en_leepi_legal_md": {
        "legal_citation", "statute", "judge", "legal_precedent",
        "provision", "indian_court",
    },
    "en_leepi_scitech_md": {
        "scientific_term", "scientific_journal", "species",
        "natural_phenomenon", "chemical_element",
        "programming_language", "software", "algorithm",
        "academic_field",
    },
    "en_leepi_culture_md": {
        "media", "book_title", "film", "music_genre", "artist",
        "cultural_heritage", "degree", "university",
        "island", "mountain", "ocean", "national_park",
        "battle", "federal_agency",
    },
}

MODEL_DISPLAY = {
    "en_core_web_sm": ("Core (sm)", "#1565c0", "OntoNotes 18 types"),
    "en_leepi_medical_md": ("Medical", "#c62828", "disease, drug, gene, protein..."),
    "en_leepi_financial_md": ("Financial", "#f57f17", "stock_ticker, currency, financial_metric..."),
    "en_leepi_legal_md": ("Legal", "#7b1fa2", "legal_citation, statute, provision..."),
    "en_leepi_scitech_md": ("SciTech", "#00695c", "species, algorithm, software..."),
    "en_leepi_culture_md": ("Culture", "#e65100", "artist, film, university, battle..."),
}


# ── Document loading ──────────────────────────────────────────────

def load_test_documents(docs_dir: str) -> List[Tuple[str, str, str]]:
    docs = []
    docs_path = Path(docs_dir)
    for cat in ["business", "finance", "legal", "medical", "research", "tax"]:
        cat_dir = docs_path / cat
        if not cat_dir.exists():
            continue
        for f in sorted(cat_dir.iterdir()):
            if f.suffix == ".pdf":
                text = extract_text_from_pdf(str(f), max_pages=3)
            elif f.suffix in (".htm", ".html"):
                text = extract_text_from_htm(str(f), max_chars=15000)
            else:
                continue
            if text and len(text) > 100:
                docs.append((f.name, cat, text))
    return docs


# ── Benchmark ─────────────────────────────────────────────────────

@dataclass
class EntityRecord:
    text: str
    label: str
    source_model: str
    doc_name: str
    doc_category: str
    start: int
    end: int


def run_benchmark(documents: List[Tuple[str, str, str]]) -> Tuple[List[EntityRecord], Dict]:
    import spacy

    print("\nLoading models...")
    t0 = time.time()
    sm = spacy.load("en_core_web_sm")
    print(f"  en_core_web_sm loaded ({time.time()-t0:.1f}s)")

    domain_models = {}
    models_dir = Path(__file__).parent.parent.parent.parent / "models"
    for name in DOMAIN_ALLOWED_TYPES:
        t1 = time.time()
        model_path = models_dir / name / "model-best"
        if model_path.exists():
            domain_models[name] = spacy.load(str(model_path))
            print(f"  {name} loaded ({time.time()-t1:.1f}s)")
        else:
            # Try installed package
            try:
                domain_models[name] = spacy.load(name)
                print(f"  {name} loaded from package ({time.time()-t1:.1f}s)")
            except Exception:
                print(f"  {name} NOT FOUND — skipping")

    print(f"\nTotal load time: {time.time()-t0:.1f}s")
    print(f"Models loaded: 1 core + {len(domain_models)} domain = {1+len(domain_models)} total")

    all_entities: List[EntityRecord] = []
    per_doc_stats = {}
    model_timings = defaultdict(list)  # model -> list of ms

    for doc_idx, (doc_name, category, text) in enumerate(documents):
        print(f"\n[{doc_idx+1}/{len(documents)}] {doc_name} ({category}, {len(text):,} chars)")
        doc_entities = defaultdict(list)  # model -> entities

        # Core sm
        t0 = time.perf_counter()
        doc = sm(text)
        ms = (time.perf_counter() - t0) * 1000
        model_timings["en_core_web_sm"].append(ms)

        for ent in doc.ents:
            mapped = CORE_LABEL_MAP.get(ent.label_)
            if mapped:
                rec = EntityRecord(
                    text=ent.text.strip(), label=mapped, source_model="en_core_web_sm",
                    doc_name=doc_name, doc_category=category,
                    start=ent.start_char, end=ent.end_char,
                )
                doc_entities["en_core_web_sm"].append(rec)
                all_entities.append(rec)

        sm_count = len(doc_entities["en_core_web_sm"])
        print(f"  en_core_web_sm: {sm_count} entities ({ms:.0f}ms)")

        # Domain models
        for name, nlp_model in domain_models.items():
            allowed = DOMAIN_ALLOWED_TYPES[name]
            t0 = time.perf_counter()
            doc = nlp_model(text)
            ms = (time.perf_counter() - t0) * 1000
            model_timings[name].append(ms)

            for ent in doc.ents:
                label = ent.label_.lower() if ent.label_[0:1].isupper() else ent.label_
                if label in allowed:
                    rec = EntityRecord(
                        text=ent.text.strip(), label=label, source_model=name,
                        doc_name=doc_name, doc_category=category,
                        start=ent.start_char, end=ent.end_char,
                    )
                    doc_entities[name].append(rec)
                    all_entities.append(rec)

            count = len(doc_entities[name])
            if count > 0:
                print(f"  {name}: {count} entities ({ms:.0f}ms)")
            else:
                print(f"  {name}: 0 entities ({ms:.0f}ms) — nothing useful")

        per_doc_stats[doc_name] = {
            "category": category,
            "chars": len(text),
            "per_model": {m: len(ents) for m, ents in doc_entities.items()},
            "total": sum(len(e) for e in doc_entities.values()),
        }

    timing_stats = {}
    for model, times in model_timings.items():
        timing_stats[model] = {
            "avg_ms": sum(times) / len(times),
            "total_ms": sum(times),
        }

    return all_entities, {"per_doc": per_doc_stats, "timings": timing_stats}


# ── HTML report ───────────────────────────────────────────────────

def generate_html(entities: List[EntityRecord], stats: Dict, output_path: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_docs = len(stats["per_doc"])
    total_entities = len(entities)

    # Aggregate by model
    by_model = defaultdict(lambda: {"count": 0, "types": defaultdict(int), "examples": defaultdict(list)})
    for e in entities:
        m = by_model[e.source_model]
        m["count"] += 1
        m["types"][e.label] += 1
        key = f"{e.doc_category}/{e.label}"
        if len(m["examples"][key]) < 5:
            m["examples"][key].append(e.text[:80])

    # Aggregate by category x model
    by_cat_model = defaultdict(lambda: defaultdict(int))
    for e in entities:
        by_cat_model[e.doc_category][e.source_model] += 1

    # Aggregate by category x type x model (for quality review)
    cat_type_model = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for e in entities:
        if len(cat_type_model[e.doc_category][e.label][e.source_model]) < 8:
            cat_type_model[e.doc_category][e.label][e.source_model].append(e.text[:60])

    models_ordered = ["en_core_web_sm"] + sorted(DOMAIN_ALLOWED_TYPES.keys())

    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>NER Per-Model Attribution — Leepi.ai</title>
<style>
body{{font-family:'Inter',-apple-system,BlinkMacSystemFont,sans-serif;margin:0;background:#f8f9fa;color:#1a1a2e;font-size:13px}}
.container{{max-width:1400px;margin:0 auto;padding:0 24px 40px}}
.header{{background:linear-gradient(135deg,#0f172a,#1e293b);color:white;padding:32px 40px;margin-bottom:32px}}
.header h1{{font-size:28px;font-weight:700;margin:0 0 4px}}
.header .sub{{color:#94a3b8;font-size:14px}}
.header .brand{{color:#3b82f6;font-weight:700;font-size:13px;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:8px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:14px;margin-bottom:28px}}
.card{{background:white;border-radius:12px;padding:18px 14px;text-align:center;border:1px solid #e5e7eb;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
.card .val{{font-size:26px;font-weight:700;color:#3b82f6}}
.card .lbl{{font-size:10px;color:#6b7280;text-transform:uppercase;margin-top:4px;letter-spacing:.5px}}
.card.green .val{{color:#059669}}
.card.red .val{{color:#dc2626}}
.section{{background:white;border:1px solid #e5e7eb;border-radius:12px;padding:24px 28px;margin-bottom:24px;box-shadow:0 1px 3px rgba(0,0,0,.06)}}
.section h2{{font-size:18px;margin:0 0 16px;padding-bottom:8px;border-bottom:2px solid #e5e7eb}}
.section h3{{font-size:15px;margin:16px 0 8px;color:#374151}}
table{{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}}
th,td{{border:1px solid #e5e7eb;padding:6px 10px;text-align:left}}
th{{background:#f1f5f9;font-weight:600;position:sticky;top:0;font-size:11px;text-transform:uppercase}}
tr:nth-child(even){{background:#fafafa}}
.best{{background:#dcfce7;font-weight:700}}
.zero{{color:#d1d5db}}
.pill{{display:inline-block;padding:2px 8px;border-radius:12px;font-size:10px;margin:2px 3px 2px 0}}
.pill-core{{background:#dbeafe;color:#1d4ed8}}
.pill-medical{{background:#fde2e2;color:#991b1b}}
.pill-financial{{background:#fef3c7;color:#92400e}}
.pill-legal{{background:#ede9fe;color:#5b21b6}}
.pill-scitech{{background:#d1fae5;color:#065f46}}
.pill-culture{{background:#ffedd5;color:#9a3412}}
.pill-bad{{background:#fecaca;color:#991b1b;border:1px dashed #f87171}}
.bar-container{{display:flex;height:20px;border-radius:4px;overflow:hidden;margin:4px 0}}
.bar-segment{{height:100%;min-width:1px;transition:width .3s}}
.model-dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}
.legend{{display:flex;gap:16px;flex-wrap:wrap;margin:12px 0;font-size:12px}}
.legend-item{{display:flex;align-items:center}}
details>summary{{cursor:pointer;color:#3b82f6;font-weight:600;font-size:12px;padding:4px 0}}
details>summary:hover{{color:#2563eb}}
details pre{{background:#f1f5f9;padding:12px;border-radius:8px;font-size:11px;max-height:300px;overflow-y:auto;margin-top:4px}}
.verdict{{background:linear-gradient(135deg,#fef2f2,#fee2e2);border:1px solid #fca5a5;border-radius:12px;padding:20px 28px;margin-bottom:24px}}
.verdict.good{{background:linear-gradient(135deg,#f0fdf4,#dcfce7);border-color:#86efac}}
.verdict h3{{margin:0 0 8px;font-size:16px}}
</style></head><body>
<div class="header"><div class="brand">LEEPI.AI</div>
<h1>NER Per-Model Attribution</h1>
<div class="sub">{total_docs} documents &middot; {total_entities:,} entities &middot; {now}</div>
</div>
<div class="container">
"""

    # ── KPI cards ──
    model_counts = {m: by_model[m]["count"] for m in models_ordered if m in by_model}
    sm_count = model_counts.get("en_core_web_sm", 0)
    domain_count = sum(v for k, v in model_counts.items() if k != "en_core_web_sm")
    sm_pct = round(100 * sm_count / total_entities) if total_entities else 0

    html += '<div class="cards">'
    html += f'<div class="card"><div class="val">{total_entities:,}</div><div class="lbl">Total Entities</div></div>'
    html += f'<div class="card"><div class="val">{total_docs}</div><div class="lbl">Documents</div></div>'
    html += f'<div class="card green"><div class="val">{sm_count:,}</div><div class="lbl">Core (sm)</div></div>'
    html += f'<div class="card"><div class="val">{domain_count:,}</div><div class="lbl">Domain Models</div></div>'
    html += f'<div class="card"><div class="val">{sm_pct}%</div><div class="lbl">Core Share</div></div>'

    all_types = set()
    for e in entities:
        all_types.add(e.label)
    html += f'<div class="card"><div class="val">{len(all_types)}</div><div class="lbl">Unique Types</div></div>'
    html += '</div>'

    # ── Model contribution summary ──
    html += '<div class="section"><h2>Per-Model Contribution</h2>'
    colors = {m: MODEL_DISPLAY[m][1] for m in models_ordered}

    html += '<div class="legend">'
    for m in models_ordered:
        disp, color, _ = MODEL_DISPLAY[m]
        cnt = model_counts.get(m, 0)
        html += f'<span class="legend-item"><span class="model-dot" style="background:{color}"></span>{disp}: {cnt:,}</span>'
    html += '</div>'

    html += '<table><tr><th>Model</th><th>Entities</th><th>Share</th><th>Types</th><th>Avg Latency</th><th>Top Entity Types</th></tr>'
    for m in models_ordered:
        if m not in by_model:
            continue
        md = by_model[m]
        disp, color, desc = MODEL_DISPLAY[m]
        pct = round(100 * md["count"] / total_entities) if total_entities else 0
        timing = stats["timings"].get(m, {})
        avg_ms = timing.get("avg_ms", 0)
        types_sorted = sorted(md["types"].items(), key=lambda x: -x[1])
        top_types = ", ".join(f'{t}({c})' for t, c in types_sorted[:6])
        html += f'<tr><td><b style="color:{color}">{disp}</b><br><span style="color:#999;font-size:10px">{desc}</span></td>'
        html += f'<td><b>{md["count"]:,}</b></td><td>{pct}%</td><td>{len(md["types"])}</td>'
        html += f'<td>{avg_ms:.0f}ms</td><td style="font-size:11px">{top_types}</td></tr>'
    html += '</table></div>'

    # ── Stacked bar per document ──
    html += '<div class="section"><h2>Per-Document Model Attribution</h2>'
    html += '<table><tr><th>Document</th><th>Category</th><th>Total</th>'
    for m in models_ordered:
        disp = MODEL_DISPLAY[m][0]
        html += f'<th>{disp}</th>'
    html += '<th style="min-width:200px">Distribution</th></tr>'

    for doc_name in sorted(stats["per_doc"].keys()):
        ds = stats["per_doc"][doc_name]
        html += f'<tr><td style="font-size:11px">{doc_name[:35]}</td><td>{ds["category"]}</td><td><b>{ds["total"]}</b></td>'
        for m in models_ordered:
            c = ds["per_model"].get(m, 0)
            cls = ' class="zero"' if c == 0 else ""
            html += f'<td{cls}>{c}</td>'

        # Stacked bar
        html += '<td><div class="bar-container">'
        for m in models_ordered:
            c = ds["per_model"].get(m, 0)
            if c > 0 and ds["total"] > 0:
                w = round(100 * c / ds["total"], 1)
                color = MODEL_DISPLAY[m][1]
                html += f'<div class="bar-segment" style="width:{w}%;background:{color}" title="{MODEL_DISPLAY[m][0]}: {c}"></div>'
        html += '</div></td></tr>'
    html += '</table></div>'

    # ── Per-category deep dive ──
    html += '<div class="section"><h2>Per-Category Entity Quality Review</h2>'
    html += '<p>Every entity type with examples — judge which are useful vs noise.</p>'

    categories = sorted(set(e.doc_category for e in entities))
    for cat in categories:
        html += f'<h3 style="margin-top:20px;text-transform:uppercase;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:4px">{cat}</h3>'
        html += '<table><tr><th>Entity Type</th><th>Source Model</th><th>Count</th><th>Examples</th></tr>'

        cat_types = cat_type_model[cat]
        for etype in sorted(cat_types.keys()):
            models_for_type = cat_types[etype]
            for m in models_ordered:
                if m not in models_for_type:
                    continue
                examples = models_for_type[m]
                disp, color, _ = MODEL_DISPLAY[m]
                pill_cls = f"pill-{disp.lower().replace(' (sm)', '').replace('core', 'core')}"
                pill_cls = {
                    "en_core_web_sm": "pill-core",
                    "en_leepi_medical_md": "pill-medical",
                    "en_leepi_financial_md": "pill-financial",
                    "en_leepi_legal_md": "pill-legal",
                    "en_leepi_scitech_md": "pill-scitech",
                    "en_leepi_culture_md": "pill-culture",
                }.get(m, "")
                examples_html = ", ".join(f'<em>{ex}</em>' for ex in examples[:5])
                html += f'<tr><td><b>{etype}</b></td>'
                html += f'<td><span class="pill {pill_cls}">{disp}</span></td>'
                html += f'<td>{len(examples)}</td>'
                html += f'<td style="font-size:11px">{examples_html}</td></tr>'
        html += '</table>'

    html += '</div>'

    # ── Domain model on wrong domain ──
    html += '<div class="section"><h2>Cross-Domain Misfires</h2>'
    html += '<p>Domain models firing on documents outside their domain — potential noise.</p>'

    EXPECTED_DOMAIN = {
        "en_leepi_medical_md": {"medical", "research"},
        "en_leepi_financial_md": {"finance", "business", "tax"},
        "en_leepi_legal_md": {"legal"},
        "en_leepi_scitech_md": {"research"},
        "en_leepi_culture_md": set(),  # No specific domain
    }

    misfire_data = defaultdict(lambda: defaultdict(list))
    for e in entities:
        if e.source_model == "en_core_web_sm":
            continue
        expected = EXPECTED_DOMAIN.get(e.source_model, set())
        if e.doc_category not in expected:
            if len(misfire_data[e.source_model][(e.doc_category, e.label)]) < 5:
                misfire_data[e.source_model][(e.doc_category, e.label)].append(e.text[:60])

    if misfire_data:
        html += '<table><tr><th>Model</th><th>Doc Category</th><th>Entity Type</th><th>Count</th><th>Examples</th></tr>'
        for m in models_ordered:
            if m not in misfire_data:
                continue
            disp, color, _ = MODEL_DISPLAY[m]
            for (cat, etype), examples in sorted(misfire_data[m].items()):
                examples_html = ", ".join(f'<span class="pill pill-bad">{ex}</span>' for ex in examples[:4])
                html += f'<tr><td style="color:{color};font-weight:600">{disp}</td>'
                html += f'<td>{cat}</td><td>{etype}</td><td>{len(examples)}</td>'
                html += f'<td>{examples_html}</td></tr>'
        html += '</table>'
    else:
        html += '<p>No misfires detected.</p>'
    html += '</div>'

    # ── Verdict ──
    html += '<div class="section"><h2>Verdict</h2>'

    # Count useful vs noisy per domain model
    for m in models_ordered:
        if m == "en_core_web_sm":
            continue
        if m not in by_model:
            continue
        md = by_model[m]
        disp, color, _ = MODEL_DISPLAY[m]
        expected = EXPECTED_DOMAIN.get(m, set())
        on_domain = sum(1 for e in entities if e.source_model == m and e.doc_category in expected)
        off_domain = md["count"] - on_domain
        pct_on = round(100 * on_domain / md["count"]) if md["count"] else 0

        verdict_cls = "good" if pct_on >= 50 else ""
        html += f'<div class="verdict {verdict_cls}">'
        html += f'<h3 style="color:{color}">{disp} — {md["count"]} entities</h3>'
        html += f'<p>On-domain: <b>{on_domain}</b> ({pct_on}%) | Off-domain: <b>{off_domain}</b> ({100-pct_on}%)</p>'
        types_str = ", ".join(f'{t}({c})' for t, c in sorted(md["types"].items(), key=lambda x: -x[1])[:8])
        html += f'<p style="font-size:11px;color:#666">Types: {types_str}</p>'
        html += '</div>'

    html += '</div>'

    html += f'<p style="color:#999;font-size:11px;text-align:center;margin-top:30px">'
    html += f'Generated by benchmark_per_model_attribution.py | Leepi.ai NER Research | {now}</p>'
    html += '</div></body></html>'

    with open(output_path, "w") as f:
        f.write(html)
    return output_path


# ── Main ──────────────────────────────────────────────────────────

def main():
    docs_dir = Path(__file__).parent.parent / "benchmark_data"

    print("=" * 70)
    print("NER PER-MODEL ATTRIBUTION BENCHMARK")
    print("=" * 70)

    documents = load_test_documents(str(docs_dir))
    print(f"Loaded {len(documents)} documents from {docs_dir}")

    if not documents:
        print("ERROR: No docs found!")
        sys.exit(1)

    entities, stats = run_benchmark(documents)

    # Console summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    by_model = defaultdict(int)
    for e in entities:
        by_model[e.source_model] += 1

    for m in ["en_core_web_sm"] + sorted(DOMAIN_ALLOWED_TYPES.keys()):
        cnt = by_model.get(m, 0)
        pct = round(100 * cnt / len(entities)) if entities else 0
        disp = MODEL_DISPLAY[m][0]
        print(f"  {disp:<15} {cnt:>6} entities ({pct}%)")
    print(f"  {'TOTAL':<15} {len(entities):>6}")

    base = str(Path(__file__).parent.parent.parent.parent)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    html_path = f"{base}/ner_attribution_report_{ts}.html"
    generate_html(entities, stats, html_path)

    # Also save JSON
    json_path = f"{base}/ner_attribution_report_{ts}.json"
    json_data = {
        "total_entities": len(entities),
        "total_docs": len(documents),
        "per_model": {},
    }
    for m in ["en_core_web_sm"] + sorted(DOMAIN_ALLOWED_TYPES.keys()):
        model_ents = [e for e in entities if e.source_model == m]
        type_dist = defaultdict(int)
        for e in model_ents:
            type_dist[e.label] += 1
        json_data["per_model"][m] = {
            "count": len(model_ents),
            "types": dict(sorted(type_dist.items(), key=lambda x: -x[1])),
        }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2)

    print(f"\nHTML: {html_path}")
    print(f"JSON: {json_path}")
    webbrowser.open(f"file://{os.path.abspath(html_path)}")


if __name__ == "__main__":
    main()
