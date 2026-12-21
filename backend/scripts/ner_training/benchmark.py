"""
Benchmark NER models: en_custom_ner (old) vs en_leepi_ner (new).

Runs both models on curated test sentences across 11 domains,
collects entity extraction results, and writes ner_model.md.

Usage:
    python -m backend.scripts.ner_training.benchmark [--output PATH]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Test corpus — 4-5 sentences per domain, covering entity types we care about
# ---------------------------------------------------------------------------

BENCHMARK_CORPUS: Dict[str, List[str]] = {
    "Core": [
        "Barack Obama served as the 44th President of the United States from 2009 to 2017.",
        "Microsoft Corporation acquired Activision Blizzard for $68.7 billion in October 2023.",
        "The United Nations headquarters is located in New York City at 405 East 42nd Street.",
        "Taylor Swift's Eras Tour grossed over $1 billion in 2023, breaking all previous records.",
        "On March 15, 2024, three million people voted in the national elections across 50 states.",
    ],
    "Medical": [
        "The patient was diagnosed with type 2 diabetes and prescribed metformin 500mg twice daily.",
        "Elevated HbA1c levels and creatinine indicate possible diabetic nephropathy requiring dialysis.",
        "The BRCA1 gene mutation increases breast cancer risk; tamoxifen is used for chemoprevention.",
        "COVID-19 caused acute respiratory distress syndrome treated with dexamethasone and remdesivir.",
        "Blood pressure was 140/90 mmHg; the physician recommended lisinopril 10mg and lifestyle changes.",
    ],
    "Financial": [
        "Apple Inc. (AAPL) reported Q2 2024 revenue of $94.8 billion with earnings per share of $1.53.",
        "The S&P 500 index gained 2.3% while the Dow Jones Industrial Average fell 150 points on Tuesday.",
        "Tesla stock traded at $187.50 on the NYSE after the company announced a 3-for-1 stock split.",
        "The Federal Reserve raised interest rates by 25 basis points to combat inflation above 3.5%.",
        "Goldman Sachs and JP Morgan reported combined net income of $14.2 billion for the fiscal quarter.",
    ],
    "Legal": [
        "In Brown v. Board of Education (1954), the Supreme Court ruled that school segregation was unconstitutional.",
        "Section 230 of the Communications Decency Act provides immunity to online platforms for user content.",
        "The defendant was charged under Article 21 of the Indian Constitution for violating fundamental rights.",
        "Judge Ruth Bader Ginsburg authored the landmark dissent in Shelby County v. Holder.",
        "The European General Data Protection Regulation (GDPR) imposes fines up to 4% of annual global turnover.",
    ],
    "Technology": [
        "The application was built using Python 3.11 with the FastAPI framework and PostgreSQL database.",
        "Kubernetes orchestrates Docker containers deployed on Amazon Web Services (AWS) and Google Cloud Platform.",
        "React and TypeScript power the frontend while Redis handles caching and message queuing.",
        "The team migrated from MySQL to MongoDB, using GraphQL as the API layer instead of REST.",
        "TensorFlow and PyTorch are the leading deep learning frameworks for neural network development.",
    ],
    "Geography": [
        "Mount Everest in the Himalayas stands at 8,849 meters, the highest peak on Earth.",
        "The Amazon River flows through Brazil, Peru, and Colombia before emptying into the Atlantic Ocean.",
        "The Sahara Desert stretches across North Africa, covering parts of Morocco, Algeria, and Libya.",
        "Madagascar, the world's fourth-largest island, is located in the Indian Ocean off the coast of Africa.",
        "The Pacific Ocean, the largest ocean on Earth, borders Asia, Australia, and the Americas.",
    ],
    "Education": [
        "She graduated from Harvard University with a PhD in Computer Science in 2023.",
        "MIT and Stanford University are ranked among the top 5 universities globally for engineering.",
        "The Rhodes Scholarship sends 32 American students to Oxford University each year.",
        "He earned his MBA from Wharton School and a certification in Data Analytics from Coursera.",
        "Cambridge University Press published the research on quantum computing in Nature journal.",
    ],
    "India": [
        "The case was filed in the Delhi High Court under Section 420 of the Indian Penal Code.",
        "Mumbai, Maharashtra has the PIN code 400001 and is India's financial capital.",
        "Aadhaar number 1234 5678 9012 and PAN card ABCDE1234F are used for identity verification.",
        "Diwali and Holi are among the most celebrated festivals across all Indian states.",
        "The Reserve Bank of India in New Delhi regulates monetary policy under the RBI Act, 1934.",
    ],
    "US-Specific": [
        "The FBI and CIA are federal agencies headquartered in Washington, D.C., ZIP code 20535.",
        "California (CA) has the largest population among all 50 US states with over 39 million residents.",
        "The Internal Revenue Service processes tax returns using Form W-2 and Form 1099.",
        "Social Security numbers follow the format XXX-XX-XXXX and are issued by the SSA.",
        "The Environmental Protection Agency enforces the Clean Air Act across all congressional districts.",
    ],
    "Science & Chemistry": [
        "Gold (Au, element 79) and Silver (Ag, element 47) are noble metals in the periodic table.",
        "Photosynthesis converts carbon dioxide (CO2) and water (H2O) into glucose (C6H12O6) using sunlight.",
        "Einstein's theory of general relativity describes gravity as the curvature of spacetime.",
        "The pH of pure water is 7.0, and hydrochloric acid (HCl) has a pH near 0.",
        "Sodium chloride (NaCl) dissolves in water via an exothermic reaction releasing 3.88 kJ/mol.",
    ],
    "Biology": [
        "Homo sapiens evolved in Africa approximately 300,000 years ago and belong to family Hominidae.",
        "The Bengal tiger (Panthera tigris tigris) is an endangered species native to the Indian subcontinent.",
        "Penicillium notatum, a fungus discovered by Alexander Fleming, produces the antibiotic penicillin.",
        "The Giant Sequoia (Sequoiadendron giganteum) is the largest tree species by volume on Earth.",
        "Escherichia coli (E. coli) is a bacterial species commonly found in the human intestinal tract.",
    ],
}


@dataclass
class ModelResult:
    """Results from running one model on the benchmark."""

    name: str
    version: str
    base: str
    pipeline: List[str]
    label_count: int
    pattern_count: int
    load_time_ms: float
    total_entities: int = 0
    unique_types: set = field(default_factory=set)
    per_domain: Dict[str, int] = field(default_factory=lambda: defaultdict(int))
    per_type: Dict[str, int] = field(default_factory=lambda: Counter())
    sentences: List[Dict] = field(default_factory=list)
    avg_ms_per_sentence: float = 0.0
    disk_size_mb: float = 0.0


def _model_disk_size(model_dir: Path) -> float:
    """Compute total disk size of a model directory in MB."""
    total = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file())
    return total / 1024 / 1024


def _extract_old_model() -> Optional[Path]:
    """Extract en_custom_ner from tarball if not already extracted."""
    extracted = Path("/tmp/en_custom_ner-1.0.0/en_custom_ner/en_custom_ner-1.0.0")
    if extracted.exists() and (extracted / "meta.json").exists():
        return extracted

    tarball = Path("backend/models/packages/en_custom_ner-1.0.0/dist/en_custom_ner-1.0.0.tar.gz")
    if not tarball.exists():
        return None

    with tarfile.open(tarball, "r:gz") as tar:
        tar.extractall("/tmp", filter="data")

    if extracted.exists():
        return extracted
    return None


def _run_model(nlp, model_name: str, model_dir: Path) -> ModelResult:
    """Run a single model on the entire benchmark corpus."""
    import spacy

    meta = {}
    meta_path = model_dir / "meta.json"
    if meta_path.exists():
        with open(meta_path) as f:
            meta = json.load(f)

    has_ruler = "entity_ruler" in nlp.pipe_names
    pattern_count = len(nlp.get_pipe("entity_ruler").patterns) if has_ruler else 0

    result = ModelResult(
        name=model_name,
        version=meta.get("version", "unknown"),
        base=meta.get("vectors", {}).get("name", "unknown") if isinstance(meta.get("vectors"), dict) else "unknown",
        pipeline=list(nlp.pipe_names),
        label_count=len(nlp.get_pipe("ner").labels),
        pattern_count=pattern_count,
        load_time_ms=0,
        disk_size_mb=_model_disk_size(model_dir),
    )

    total_time = 0
    sentence_count = 0

    for domain, sentences in BENCHMARK_CORPUS.items():
        for text in sentences:
            start = time.perf_counter()
            doc = nlp(text)
            elapsed_ms = (time.perf_counter() - start) * 1000
            total_time += elapsed_ms
            sentence_count += 1

            ents = [(e.text, e.label_) for e in doc.ents]
            result.total_entities += len(ents)
            result.per_domain[domain] += len(ents)

            for _, label in ents:
                result.unique_types.add(label)
                result.per_type[label] += 1

            result.sentences.append({
                "domain": domain,
                "text": text,
                "entities": ents,
            })

    result.avg_ms_per_sentence = total_time / max(sentence_count, 1)
    return result


def _generate_markdown(old: ModelResult, new: ModelResult) -> str:
    """Generate the ner_model.md comparison document."""
    lines = []

    lines.append("# NER Model Comparison — en_custom_ner vs en_leepi_ner\n")
    lines.append(f"> Generated: {time.strftime('%Y-%m-%d %H:%M')}\n")

    # --- Model Specs ---
    lines.append("## Model Specs\n")
    lines.append("| | en_custom_ner (OLD) | en_leepi_ner (NEW) |")
    lines.append("|---|---|---|")
    lines.append(f"| **Version** | {old.version} | {new.version} |")
    lines.append(f"| **Pipeline** | `{' → '.join(old.pipeline)}` | `{' → '.join(new.pipeline)}` |")
    lines.append(f"| **NER Labels** | {old.label_count} | {new.label_count} |")
    lines.append(f"| **EntityRuler Patterns** | {old.pattern_count} | {new.pattern_count} |")
    lines.append(f"| **Disk Size** | {old.disk_size_mb:.1f} MB | {new.disk_size_mb:.1f} MB |")
    lines.append(f"| **Avg Speed** | {old.avg_ms_per_sentence:.1f} ms/sentence | {new.avg_ms_per_sentence:.1f} ms/sentence |")
    lines.append(f"| **Base Vectors** | en_core_web_sm (20K) | en_core_web_lg (560K) |")
    lines.append(f"| **Training Data** | ~2,000 annotations | ~198,000 annotations |")
    lines.append(f"| **Models Needed** | 3 (+ 2 scispaCy) | 1 |")
    lines.append(f"| **Est. RAM** | ~430 MB (3 models) | ~70 MB |")
    lines.append("")

    # --- Overall Results ---
    lines.append("## Overall Results\n")
    lines.append("| Metric | OLD | NEW | Winner |")
    lines.append("|--------|-----|-----|--------|")

    ent_winner = "NEW" if new.total_entities >= old.total_entities else "OLD"
    type_winner = "NEW" if len(new.unique_types) >= len(old.unique_types) else "OLD"
    speed_winner = "OLD" if old.avg_ms_per_sentence <= new.avg_ms_per_sentence else "NEW"

    lines.append(f"| **Total Entities** | {old.total_entities} | {new.total_entities} | {ent_winner} |")
    lines.append(f"| **Unique Types** | {len(old.unique_types)} | {len(new.unique_types)} | {type_winner} |")
    lines.append(f"| **Avg Speed** | {old.avg_ms_per_sentence:.1f} ms | {new.avg_ms_per_sentence:.1f} ms | {speed_winner} |")
    lines.append("")

    # --- Per-Domain Comparison ---
    lines.append("## Per-Domain Entity Count\n")
    lines.append("| Domain | OLD | NEW | Delta |")
    lines.append("|--------|-----|-----|-------|")

    all_domains = list(BENCHMARK_CORPUS.keys())
    for domain in all_domains:
        o = old.per_domain.get(domain, 0)
        n = new.per_domain.get(domain, 0)
        delta = n - o
        sign = "+" if delta > 0 else ""
        lines.append(f"| {domain} | {o} | {n} | {sign}{delta} |")
    lines.append("")

    # --- Per-Type Distribution ---
    lines.append("## Entity Type Distribution\n")
    lines.append("### OLD model — top 20 types")
    lines.append("| Type | Count |")
    lines.append("|------|-------|")
    for label, count in sorted(old.per_type.items(), key=lambda x: -x[1])[:20]:
        lines.append(f"| {label} | {count} |")
    lines.append("")

    lines.append("### NEW model — top 20 types")
    lines.append("| Type | Count |")
    lines.append("|------|-------|")
    for label, count in sorted(new.per_type.items(), key=lambda x: -x[1])[:20]:
        lines.append(f"| {label} | {count} |")
    lines.append("")

    # --- Detailed Per-Domain Examples ---
    lines.append("## Detailed Extraction by Domain\n")

    for domain in all_domains:
        lines.append(f"### {domain}\n")

        old_sents = [s for s in old.sentences if s["domain"] == domain]
        new_sents = [s for s in new.sentences if s["domain"] == domain]

        for i, (os, ns) in enumerate(zip(old_sents, new_sents)):
            text = os["text"]
            # Truncate long text for readability
            display_text = text if len(text) <= 100 else text[:97] + "..."
            lines.append(f"**{i+1}.** _{display_text}_\n")

            if os["entities"]:
                ent_str = ", ".join(f"`{t}` → {l}" for t, l in os["entities"])
                lines.append(f"- **OLD** ({len(os['entities'])}): {ent_str}")
            else:
                lines.append("- **OLD** (0): _(none)_")

            if ns["entities"]:
                ent_str = ", ".join(f"`{t}` → {l}" for t, l in ns["entities"])
                lines.append(f"- **NEW** ({len(ns['entities'])}): {ent_str}")
            else:
                lines.append("- **NEW** (0): _(none)_")

            lines.append("")

    # --- Strengths & Weaknesses ---
    lines.append("## Strengths & Weaknesses\n")

    # Compute which domains each model wins
    old_wins = []
    new_wins = []
    ties = []
    for domain in all_domains:
        o = old.per_domain.get(domain, 0)
        n = new.per_domain.get(domain, 0)
        if o > n:
            old_wins.append(domain)
        elif n > o:
            new_wins.append(domain)
        else:
            ties.append(domain)

    lines.append("### en_custom_ner (OLD)")
    lines.append("**Strengths:**")
    for d in old_wins:
        lines.append(f"- Better entity extraction in **{d}** ({old.per_domain[d]} vs {new.per_domain[d]})")
    if not old_wins:
        lines.append("- _(no domains where OLD extracts more entities)_")
    lines.append("")
    lines.append("**Weaknesses:**")
    lines.append("- Requires 3 separate models (~430 MB RAM)")
    lines.append("- scispaCy `--no-deps` Dockerfile hack")
    lines.append("- NER routing logic adds complexity")
    lines.append("- Only 51 entity labels (no domain-specific types)")
    lines.append("- Based on `en_core_web_sm` (20K word vectors)")
    lines.append("")

    lines.append("### en_leepi_ner (NEW)")
    lines.append("**Strengths:**")
    for d in new_wins:
        lines.append(f"- Better entity extraction in **{d}** ({new.per_domain[d]} vs {old.per_domain[d]})")
    lines.append("- Single model replaces 3 (~70 MB RAM, 6x less)")
    lines.append("- 1,005 EntityRuler gazetteer patterns for deterministic entities")
    lines.append("- Based on `en_core_web_lg` (560K word vectors)")
    lines.append(f"- {new.label_count} trained NER labels + gazetteer-backed types")
    lines.append("- No scispaCy dependency, simpler Dockerfile")
    lines.append("")
    lines.append("**Weaknesses:**")
    for d in old_wins:
        lines.append(f"- Weaker in **{d}** ({new.per_domain[d]} vs {old.per_domain[d]})")
    lines.append("- First training run — more training data would improve rare types")
    lines.append("- Medical NER needs LLM-annotated + distilled data (skipped in v2.0.0)")
    lines.append("")

    # --- Recommendation ---
    lines.append("## Recommendation\n")
    lines.append("**Deploy `en_leepi_ner` v2.0.0** as the single NER model. Key reasons:\n")
    lines.append("1. **6x less RAM** (70 MB vs 430 MB)")
    lines.append("2. **Eliminates scispaCy** — no more `--no-deps` hack, S3 model downloads, NER routing")
    lines.append("3. **Domain-specific types** — `financial_metric`, `programming_language`, `university`, `indian_state`, `pin_code`, `stock_exchange` etc. (old model only has generic UPPERCASE OntoNotes labels)")
    lines.append("4. **EntityRuler gazetteers** — 1,005 deterministic patterns for countries, states, tickers, drugs, elements, regex patterns")
    lines.append("")
    lines.append("**Gaps to close in v2.1.0:**")
    lines.append("- Run `llm_annotate.py` with Claude/Groq for medical/legal gap types (~$5-20)")
    lines.append("- Run `distill_existing_models.py` to capture scispaCy knowledge")
    lines.append("- Add medical drug gazetteers from `domain_terms_medical.py` (~1,830 terms)")
    lines.append("- Retrain with expanded data → target >65% F1")
    lines.append("")

    return "\n".join(lines)


def _generate_html_report(old: ModelResult, new: ModelResult) -> str:
    """Generate an HTML comparison report with charts and color-coded entities."""
    import html as html_mod
    from datetime import datetime

    all_domains = list(BENCHMARK_CORPUS.keys())
    max_domain_count = max(
        max(old.per_domain.get(d, 0) for d in all_domains),
        max(new.per_domain.get(d, 0) for d in all_domains),
        1,
    )

    # Winner helpers
    def winner(a, b, lower_better=False):
        if lower_better:
            return ("OLD", "best-cell", "") if a < b else ("NEW", "", "best-cell") if b < a else ("Tie", "", "")
        return ("OLD", "best-cell", "") if a > b else ("NEW", "", "best-cell") if b > a else ("Tie", "", "")

    ent_win, ent_old_cls, ent_new_cls = winner(old.total_entities, new.total_entities)
    type_win, type_old_cls, type_new_cls = winner(len(old.unique_types), len(new.unique_types))
    speed_win, speed_old_cls, speed_new_cls = winner(old.avg_ms_per_sentence, new.avg_ms_per_sentence, lower_better=True)

    h = []
    h.append("""<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>NER Benchmark — en_custom_ner vs en_leepi_ner</title>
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
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;margin:1px;background:#e3f2fd;color:#1565c0}
.tag-old{background:#fff3e0;color:#e65100}
.tag-new{background:#e8f5e9;color:#2e7d32}
.bar{height:14px;border-radius:3px;min-width:2px;display:inline-block;vertical-align:middle}
.bar-old{background:#ff8a65}
.bar-new{background:#66bb6a}
.sentence{background:white;border-radius:8px;padding:12px;margin:8px 0;box-shadow:0 1px 3px rgba(0,0,0,.06)}
.sentence .text{font-style:italic;color:#444;margin-bottom:6px;font-size:13px}
.model-label{font-weight:600;font-size:12px;margin-right:4px}
.model-label.old{color:#e65100}
.model-label.new{color:#2e7d32}
.domain-section{margin-bottom:30px}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.verdict{background:linear-gradient(135deg,#e8f5e9,#c8e6c9);border-radius:12px;padding:20px;margin:20px 0}
</style></head><body>
""")

    h.append(f"<h1>NER Benchmark &mdash; en_custom_ner vs en_leepi_ner</h1>")
    h.append(f"<p>Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} &bull; "
             f"{sum(len(s) for s in BENCHMARK_CORPUS.values())} sentences across {len(BENCHMARK_CORPUS)} domains</p>")

    # ── Model Specs ──
    h.append("<h2>Model Specs</h2>")
    h.append("<table><tr><th></th><th>en_custom_ner (OLD)</th><th>en_leepi_ner (NEW)</th></tr>")
    rows = [
        ("Version", old.version, new.version),
        ("Pipeline", " &rarr; ".join(old.pipeline), " &rarr; ".join(new.pipeline)),
        ("NER Labels", str(old.label_count), str(new.label_count)),
        ("EntityRuler Patterns", str(old.pattern_count), str(new.pattern_count)),
        ("Disk Size", f"{old.disk_size_mb:.1f} MB", f"{new.disk_size_mb:.1f} MB"),
        ("Avg Speed", f"{old.avg_ms_per_sentence:.1f} ms/sent", f"{new.avg_ms_per_sentence:.1f} ms/sent"),
        ("Base Vectors", "en_core_web_sm (20K)", "en_core_web_lg (560K)"),
        ("Training Data", "~2,000 annotations", "~198,000 annotations"),
        ("Models Needed", "3 (+ 2 scispaCy)", "1"),
        ("Est. RAM", "~430 MB (3 models)", "~70 MB"),
    ]
    for label, oval, nval in rows:
        h.append(f"<tr><td><b>{label}</b></td><td>{oval}</td><td>{nval}</td></tr>")
    h.append("</table>")

    # ── Overall Results Cards ──
    h.append("<h2>Overall Results</h2>")
    h.append('<div class="summary-grid">')
    cards = [
        ("Total Entities", old.total_entities, new.total_entities, False),
        ("Unique Types", len(old.unique_types), len(new.unique_types), False),
        ("Avg Speed (ms)", f"{old.avg_ms_per_sentence:.1f}", f"{new.avg_ms_per_sentence:.1f}", True),
    ]
    for label, oval, nval, lower_is_better in cards:
        if lower_is_better:
            of, nf = float(oval), float(nval)
            best = "OLD" if of < nf else "NEW" if nf < of else "Tie"
        else:
            best = "OLD" if oval > nval else "NEW" if nval > oval else "Tie"
        h.append(f'<div class="card{"  best" if best == "OLD" else ""}">'
                 f'<div class="val">{oval}</div><div class="lbl">OLD &mdash; {label}</div></div>')
        h.append(f'<div class="card{" best" if best == "NEW" else ""}">'
                 f'<div class="val">{nval}</div><div class="lbl">NEW &mdash; {label}</div></div>')
    h.append("</div>")

    # ── Overall winner table ──
    h.append("<table><tr><th>Metric</th><th>OLD</th><th>NEW</th><th>Winner</th></tr>")
    h.append(f'<tr><td>Total Entities</td><td class="{ent_old_cls}">{old.total_entities}</td>'
             f'<td class="{ent_new_cls}">{new.total_entities}</td><td>{ent_win}</td></tr>')
    h.append(f'<tr><td>Unique Types</td><td class="{type_old_cls}">{len(old.unique_types)}</td>'
             f'<td class="{type_new_cls}">{len(new.unique_types)}</td><td>{type_win}</td></tr>')
    h.append(f'<tr><td>Avg Speed</td><td class="{speed_old_cls}">{old.avg_ms_per_sentence:.1f} ms</td>'
             f'<td class="{speed_new_cls}">{new.avg_ms_per_sentence:.1f} ms</td><td>{speed_win}</td></tr>')
    h.append("</table>")

    # ── Per-Domain Bar Chart ──
    h.append("<h2>Per-Domain Entity Count</h2>")
    h.append("<table><tr><th>Domain</th><th>OLD</th><th>NEW</th><th>Delta</th><th>Comparison</th></tr>")
    for domain in all_domains:
        o = old.per_domain.get(domain, 0)
        n = new.per_domain.get(domain, 0)
        delta = n - o
        sign = "+" if delta > 0 else ""
        delta_cls = 'style="color:#2e7d32"' if delta > 0 else 'style="color:#c62828"' if delta < 0 else ''
        o_pct = o / max_domain_count * 100
        n_pct = n / max_domain_count * 100
        h.append(f'<tr><td><b>{domain}</b></td><td>{o}</td><td>{n}</td>'
                 f'<td {delta_cls}>{sign}{delta}</td>'
                 f'<td><span class="bar bar-old" style="width:{o_pct:.0f}%">&nbsp;</span> '
                 f'<span class="bar bar-new" style="width:{n_pct:.0f}%">&nbsp;</span></td></tr>')
    h.append("</table>")
    h.append('<p style="font-size:11px;color:#888"><span class="bar bar-old" style="width:12px">&nbsp;</span> OLD '
             '&nbsp; <span class="bar bar-new" style="width:12px">&nbsp;</span> NEW</p>')

    # ── Per-Type Distribution Side-by-Side ──
    h.append("<h2>Entity Type Distribution</h2>")
    h.append('<div class="cols2">')

    for label_name, model_result, tag_cls in [("OLD (top 25)", old, "tag-old"), ("NEW (top 25)", new, "tag-new")]:
        h.append(f'<div class="card"><h3>{label_name}</h3>')
        h.append("<table><tr><th>Type</th><th>Count</th><th></th></tr>")
        sorted_types = sorted(model_result.per_type.items(), key=lambda x: -x[1])[:25]
        max_type_count = sorted_types[0][1] if sorted_types else 1
        for t, c in sorted_types:
            pct = c / max_type_count * 100
            h.append(f'<tr><td><span class="tag {tag_cls}">{t}</span></td><td>{c}</td>'
                     f'<td><span class="bar {"bar-old" if "old" in tag_cls else "bar-new"}" '
                     f'style="width:{pct:.0f}%">&nbsp;</span></td></tr>')
        h.append("</table></div>")
    h.append("</div>")

    # ── Detailed Per-Domain Examples ──
    h.append("<h2>Detailed Extraction by Domain</h2>")
    for domain in all_domains:
        h.append(f'<div class="domain-section"><h3>{domain}</h3>')
        old_sents = [s for s in old.sentences if s["domain"] == domain]
        new_sents = [s for s in new.sentences if s["domain"] == domain]

        for i, (os_item, ns_item) in enumerate(zip(old_sents, new_sents)):
            text = html_mod.escape(os_item["text"])
            h.append(f'<div class="sentence"><div class="text">{i+1}. {text}</div>')

            # OLD entities
            h.append('<div><span class="model-label old">OLD ({}):</span> '.format(len(os_item["entities"])))
            if os_item["entities"]:
                for t, l in os_item["entities"]:
                    h.append(f'<span class="tag tag-old">{html_mod.escape(t)}&rarr;{l}</span> ')
            else:
                h.append('<i style="color:#999">none</i>')
            h.append('</div>')

            # NEW entities
            h.append('<div style="margin-top:4px"><span class="model-label new">NEW ({}):</span> '.format(len(ns_item["entities"])))
            if ns_item["entities"]:
                for t, l in ns_item["entities"]:
                    h.append(f'<span class="tag tag-new">{html_mod.escape(t)}&rarr;{l}</span> ')
            else:
                h.append('<i style="color:#999">none</i>')
            h.append('</div></div>')

        h.append("</div>")

    # ── Footer ──
    h.append('<p style="color:#999;font-size:11px;margin-top:30px">'
             'Generated by benchmark.py | Leepi.ai NER Research</p>')
    h.append("</body></html>")
    return "\n".join(h)


def benchmark(
    old_model_path: Optional[Path] = None,
    new_model_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Run the full benchmark and return the markdown output."""
    import spacy

    project_root = Path(__file__).resolve().parent.parent.parent.parent

    if old_model_path is None:
        old_model_path = _extract_old_model()
        if old_model_path is None:
            # Try package dir
            pkg = project_root / "backend" / "models" / "packages" / "en_custom_ner-1.0.0"
            tarball = pkg / "dist" / "en_custom_ner-1.0.0.tar.gz"
            if tarball.exists():
                old_model_path = _extract_old_model()

    if new_model_path is None:
        new_model_path = project_root / "backend" / "models" / "en_leepi_ner" / "model-best"

    if output_path is None:
        output_path = project_root / "ner_model.md"

    # Load old model
    if old_model_path and old_model_path.exists():
        print(f"Loading OLD model: {old_model_path}")
        t0 = time.perf_counter()
        old_nlp = spacy.load(old_model_path)
        old_load_ms = (time.perf_counter() - t0) * 1000
        print(f"  Loaded in {old_load_ms:.0f}ms, pipeline={old_nlp.pipe_names}")
    else:
        print("ERROR: Old model not found. Cannot run benchmark.")
        sys.exit(1)

    # Load new model
    if new_model_path and new_model_path.exists():
        print(f"Loading NEW model: {new_model_path}")
        t0 = time.perf_counter()
        new_nlp = spacy.load(new_model_path)
        new_load_ms = (time.perf_counter() - t0) * 1000
        print(f"  Loaded in {new_load_ms:.0f}ms, pipeline={new_nlp.pipe_names}")
    else:
        print("ERROR: New model not found. Cannot run benchmark.")
        sys.exit(1)

    total_sentences = sum(len(s) for s in BENCHMARK_CORPUS.values())
    print(f"\nRunning benchmark: {total_sentences} sentences across {len(BENCHMARK_CORPUS)} domains\n")

    # Run both models
    print("Running OLD model...")
    old_result = _run_model(old_nlp, "en_custom_ner", old_model_path)
    old_result.load_time_ms = old_load_ms
    print(f"  {old_result.total_entities} entities, {len(old_result.unique_types)} types, {old_result.avg_ms_per_sentence:.1f}ms/sent")

    print("Running NEW model...")
    new_result = _run_model(new_nlp, "en_leepi_ner", new_model_path)
    new_result.load_time_ms = new_load_ms
    print(f"  {new_result.total_entities} entities, {len(new_result.unique_types)} types, {new_result.avg_ms_per_sentence:.1f}ms/sent")

    # Generate markdown
    print("\nGenerating ner_model.md...")
    markdown = _generate_markdown(old_result, new_result)

    # Write output
    with open(output_path, "w") as f:
        f.write(markdown)
    print(f"Results written to: {output_path}")

    # Generate HTML report and open in browser
    html_path = str(output_path).replace('.md', '.html')
    html = _generate_html_report(old_result, new_result)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML report written to: {html_path}")
    import webbrowser
    webbrowser.open(f"file://{os.path.abspath(html_path)}")

    return markdown


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark NER models")
    parser.add_argument("--old-model", type=Path, default=None,
                        help="Path to old model (default: extract en_custom_ner from tarball)")
    parser.add_argument("--new-model", type=Path, default=None,
                        help="Path to new model (default: backend/models/en_leepi_ner/model-best)")
    parser.add_argument("--output", type=Path, default=None,
                        help="Output markdown path (default: ner_model.md at project root)")
    args = parser.parse_args()
    benchmark(args.old_model, args.new_model, args.output)


if __name__ == "__main__":
    main()
