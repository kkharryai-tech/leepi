#!/usr/bin/env python3
"""
PoC Benchmark: Multi-model NER chain architectures.

Tests two architectures on REAL documents:
  Option A: spaCy sm × 3 chain (core, financial, legal)
  Option B: spaCy lg + GLiNER-small hybrid

Measures: speed, memory, entity counts, quality, KG coverage.
Outputs an HTML report with side-by-side comparison.

Usage:
    python3 backend/scripts/ner_training/benchmark_chain_poc.py
"""

import gc
import json
import os
import re
import sys
import time
import traceback
import tracemalloc
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# ── Utility: extract text from PDFs/HTM files ──────────────────────

def extract_text_from_pdf(pdf_path: str, max_pages: int = 5) -> str:
    """Extract text from first N pages of a PDF using PyMuPDF."""
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        texts = []
        for i, page in enumerate(doc):
            if i >= max_pages:
                break
            texts.append(page.get_text())
        doc.close()
        return "\n".join(texts)
    except Exception as e:
        print(f"  ⚠ Failed to read {pdf_path}: {e}")
        return ""


def extract_text_from_htm(htm_path: str, max_chars: int = 15000) -> str:
    """Extract text from HTML file, strip tags."""
    try:
        with open(htm_path, "r", encoding="utf-8", errors="ignore") as f:
            raw = f.read()
        # Simple tag stripping
        text = re.sub(r"<[^>]+>", " ", raw)
        text = re.sub(r"\s+", " ", text).strip()
        return text[:max_chars]
    except Exception as e:
        print(f"  ⚠ Failed to read {htm_path}: {e}")
        return ""


# ── Entity data structures ─────────────────────────────────────────

@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    source: str  # which model found it
    confidence: float = 1.0

@dataclass
class DocResult:
    doc_name: str
    doc_category: str
    entities: List[Entity] = field(default_factory=list)
    entity_count: int = 0
    unique_types: int = 0
    latency_ms: float = 0.0
    text_len: int = 0

@dataclass
class ArchitectureResult:
    name: str
    doc_results: List[DocResult] = field(default_factory=list)
    total_entities: int = 0
    total_unique_types: int = 0
    avg_latency_ms: float = 0.0
    peak_memory_mb: float = 0.0
    load_time_s: float = 0.0
    type_distribution: Dict[str, int] = field(default_factory=dict)
    per_category: Dict[str, Dict[str, Any]] = field(default_factory=dict)


# ── Conflict resolution ────────────────────────────────────────────

def resolve_span_conflicts(entities: List[Entity]) -> List[Entity]:
    """Resolve overlapping entity spans.

    Priority:
    1. Longer span wins (more specific)
    2. Domain model wins over core model
    3. First model in chain wins (tie-breaker)
    """
    if not entities:
        return []

    # Priority mapping
    SOURCE_PRIORITY = {
        "gliner": 3,       # Domain-specific zero-shot
        "sm_financial": 3,  # Domain-specific trained
        "sm_legal": 3,      # Domain-specific trained
        "sm_core": 1,       # General NER
        "lg_core": 1,       # General NER
    }

    # Sort by: start, then length descending, then priority descending
    sorted_ents = sorted(
        entities,
        key=lambda e: (e.start, -(e.end - e.start), -SOURCE_PRIORITY.get(e.source, 0))
    )

    accepted = []
    for ent in sorted_ents:
        overlaps = False
        for a in accepted:
            if ent.start < a.end and ent.end > a.start:
                overlaps = True
                break
        if not overlaps:
            accepted.append(ent)

    return accepted


# ── Option A: spaCy sm × 3 Chain ──────────────────────────────────

# OntoNotes core types for sm_core
CORE_LABEL_MAP = {
    "PERSON": "person", "ORG": "organization", "GPE": "location",
    "LOC": "location", "DATE": "date", "MONEY": "money",
    "PRODUCT": "product", "EVENT": "event", "QUANTITY": "quantity",
    "CARDINAL": "cardinal", "ORDINAL": "ordinal", "PERCENT": "percent",
    "NORP": "nationality", "TIME": "time", "FAC": "facility",
    "WORK_OF_ART": "work_of_art", "LAW": "law", "LANGUAGE": "language",
}

# Financial types that sm_financial should capture
# (we'll use the same sm model but demonstrate the architecture)
FINANCIAL_LABEL_MAP = {
    "MONEY": "currency_amount", "PERCENT": "percentage",
    "CARDINAL": "financial_figure", "DATE": "fiscal_period",
    "ORG": "company",
}

# Legal types for sm_legal
LEGAL_LABEL_MAP = {
    "LAW": "statute", "ORG": "court", "PERSON": "judge_or_party",
    "DATE": "legal_date",
}


class SpacySmChain:
    """Option A: 3 × en_core_web_sm with vertical-specific label maps."""

    def __init__(self):
        self.models = {}
        self.load_time = 0.0

    def load(self):
        import spacy
        t0 = time.time()
        # Load 3 instances of sm (in real impl, each would be separately trained)
        self.models["sm_core"] = spacy.load("en_core_web_sm")
        self.models["sm_financial"] = spacy.load("en_core_web_sm")
        self.models["sm_legal"] = spacy.load("en_core_web_sm")
        self.load_time = time.time() - t0
        print(f"  Option A loaded 3 × sm in {self.load_time:.1f}s")

    def extract(self, text: str) -> List[Entity]:
        all_entities = []

        label_maps = {
            "sm_core": CORE_LABEL_MAP,
            "sm_financial": FINANCIAL_LABEL_MAP,
            "sm_legal": LEGAL_LABEL_MAP,
        }

        for model_name, nlp in self.models.items():
            lmap = label_maps[model_name]
            doc = nlp(text)
            for ent in doc.ents:
                mapped = lmap.get(ent.label_)
                if mapped:
                    all_entities.append(Entity(
                        text=ent.text.strip(),
                        label=mapped,
                        start=ent.start_char,
                        end=ent.end_char,
                        source=model_name,
                    ))

        return resolve_span_conflicts(all_entities)


# ── Option B: spaCy lg + GLiNER Hybrid ────────────────────────────

# GLiNER entity labels to search for (zero-shot)
GLINER_FINANCIAL_LABELS = [
    "financial metric", "revenue figure", "profit margin",
    "stock ticker", "fiscal period", "currency amount",
    "financial ratio", "market cap", "earnings per share",
    "debt amount", "interest rate", "tax rate",
]

GLINER_LEGAL_LABELS = [
    "legal citation", "court name", "statute name",
    "case number", "legal provision", "jurisdiction",
    "contract clause", "party name", "effective date",
    "regulatory body", "compliance requirement",
]

GLINER_MEDICAL_LABELS = [
    "disease", "drug", "medical procedure", "symptom",
    "dosage", "anatomical structure", "clinical trial",
    "biomarker", "treatment protocol",
]

GLINER_INDIA_LABELS = [
    "indian court", "indian statute", "aadhaar number",
    "PAN number", "GSTIN", "indian state", "indian city",
    "pincode", "IFSC code",
]

# Combine all for a single GLiNER pass
ALL_GLINER_LABELS = (
    GLINER_FINANCIAL_LABELS + GLINER_LEGAL_LABELS +
    GLINER_MEDICAL_LABELS + GLINER_INDIA_LABELS
)


class SpacyLgGlinerHybrid:
    """Option B: en_core_web_lg + GLiNER-small hybrid."""

    def __init__(self):
        self.lg_model = None
        self.gliner_model = None
        self.load_time = 0.0

    def load(self):
        import spacy
        from gliner import GLiNER

        t0 = time.time()
        self.lg_model = spacy.load("en_core_web_lg")
        self.gliner_model = GLiNER.from_pretrained("urchade/gliner_small-v2.1")
        self.load_time = time.time() - t0
        print(f"  Option B loaded lg + GLiNER in {self.load_time:.1f}s")

    def extract(self, text: str) -> List[Entity]:
        all_entities = []

        # 1) spaCy lg — core types (fast)
        doc = self.lg_model(text)
        for ent in doc.ents:
            mapped = CORE_LABEL_MAP.get(ent.label_)
            if mapped:
                all_entities.append(Entity(
                    text=ent.text.strip(),
                    label=mapped,
                    start=ent.start_char,
                    end=ent.end_char,
                    source="lg_core",
                ))

        # 2) GLiNER — domain types (zero-shot)
        # GLiNER works on chunks (max ~512 tokens)
        # Process in 2000-char chunks with overlap
        chunk_size = 2000
        overlap = 200
        chunks = []
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            if chunk.strip():
                chunks.append((i, chunk))

        for offset, chunk in chunks:
            try:
                gliner_ents = self.gliner_model.predict_entities(
                    chunk,
                    ALL_GLINER_LABELS,
                    threshold=0.3,
                )
                for ge in gliner_ents:
                    label = ge["label"].replace(" ", "_")
                    all_entities.append(Entity(
                        text=ge["text"].strip(),
                        label=label,
                        start=offset + ge["start"],
                        end=offset + ge["end"],
                        source="gliner",
                        confidence=ge.get("score", 0.5),
                    ))
            except Exception as e:
                # GLiNER can fail on very short chunks
                pass

        return resolve_span_conflicts(all_entities)


# ── Baseline: Current en_leepi_ner single model ──────────────────

class CurrentModelBaseline:
    """Baseline: current en_leepi_ner single model."""

    def __init__(self):
        self.model = None
        self.load_time = 0.0

    def load(self):
        import spacy
        t0 = time.time()
        try:
            self.model = spacy.load("en_leepi_ner")
            self.load_time = time.time() - t0
            print(f"  Baseline loaded en_leepi_ner in {self.load_time:.1f}s")
        except OSError:
            # Try en_core_web_lg as fallback
            self.model = spacy.load("en_core_web_lg")
            self.load_time = time.time() - t0
            print(f"  Baseline loaded en_core_web_lg (fallback) in {self.load_time:.1f}s")

    def extract(self, text: str) -> List[Entity]:
        doc = self.model(text)
        entities = []
        for ent in doc.ents:
            # Use the SpacyNERAdapter LABEL_MAP logic
            label = CORE_LABEL_MAP.get(ent.label_)
            if label is None and ent.label_[0:1].islower():
                label = ent.label_  # domain types pass through
            if not label:
                label = ent.label_.lower()
            entities.append(Entity(
                text=ent.text.strip(),
                label=label,
                start=ent.start_char,
                end=ent.end_char,
                source="en_leepi_ner",
            ))
        return entities


# ── Document loading ──────────────────────────────────────────────

def load_test_documents(docs_dir: str) -> List[Tuple[str, str, str]]:
    """Load test documents. Returns [(name, category, text), ...]"""
    docs = []
    docs_path = Path(docs_dir)

    categories = ["business", "finance", "legal", "medical", "research", "tax"]

    for cat in categories:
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
                print(f"  Loaded {cat}/{f.name}: {len(text):,} chars")

    return docs


# ── Benchmark runner ──────────────────────────────────────────────

def benchmark_architecture(
    name: str,
    extractor: Any,
    documents: List[Tuple[str, str, str]],
) -> ArchitectureResult:
    """Run benchmark for one architecture."""

    result = ArchitectureResult(name=name)
    result.load_time_s = extractor.load_time

    all_types = set()
    type_counts = defaultdict(int)
    category_stats = defaultdict(lambda: {
        "docs": 0, "entities": 0, "types": set(),
        "latency_ms": 0.0, "sample_entities": [],
    })

    # Measure peak memory
    tracemalloc.start()

    for doc_name, category, text in documents:
        t0 = time.perf_counter()
        entities = extractor.extract(text)
        latency_ms = (time.perf_counter() - t0) * 1000

        doc_types = set()
        for e in entities:
            all_types.add(e.label)
            doc_types.add(e.label)
            type_counts[e.label] += 1

        doc_result = DocResult(
            doc_name=doc_name,
            doc_category=category,
            entities=entities,
            entity_count=len(entities),
            unique_types=len(doc_types),
            latency_ms=latency_ms,
            text_len=len(text),
        )
        result.doc_results.append(doc_result)

        # Category aggregation
        cs = category_stats[category]
        cs["docs"] += 1
        cs["entities"] += len(entities)
        cs["types"].update(doc_types)
        cs["latency_ms"] += latency_ms
        # Keep top 5 sample entities per category
        for e in entities[:10]:
            if len(cs["sample_entities"]) < 15:
                cs["sample_entities"].append({
                    "text": e.text[:50], "label": e.label,
                    "source": e.source, "conf": round(e.confidence, 2),
                })

    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result.total_entities = sum(dr.entity_count for dr in result.doc_results)
    result.total_unique_types = len(all_types)
    result.avg_latency_ms = (
        sum(dr.latency_ms for dr in result.doc_results) / len(result.doc_results)
        if result.doc_results else 0
    )
    result.peak_memory_mb = peak / (1024 * 1024)
    result.type_distribution = dict(sorted(type_counts.items(), key=lambda x: -x[1]))

    # Convert category stats
    for cat, cs in category_stats.items():
        result.per_category[cat] = {
            "docs": cs["docs"],
            "total_entities": cs["entities"],
            "unique_types": len(cs["types"]),
            "type_names": sorted(cs["types"]),
            "avg_latency_ms": round(cs["latency_ms"] / cs["docs"], 1) if cs["docs"] else 0,
            "sample_entities": cs["sample_entities"],
        }

    return result


# ── HTML Report ───────────────────────────────────────────────────

def generate_html_report(
    results: List[ArchitectureResult],
    output_path: str,
) -> None:
    """Generate side-by-side HTML comparison report."""

    html = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NER Chain PoC Benchmark</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 20px; background: #f5f5f5; }
  h1 { color: #1a1a2e; }
  h2 { color: #16213e; margin-top: 30px; }
  h3 { color: #0f3460; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 20px; }
  .card { background: white; border-radius: 12px; padding: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }
  .card h3 { margin-top: 0; }
  table { border-collapse: collapse; width: 100%; margin: 10px 0; font-size: 13px; }
  th, td { border: 1px solid #ddd; padding: 6px 10px; text-align: left; }
  th { background: #f0f0f0; font-weight: 600; }
  tr:nth-child(even) { background: #fafafa; }
  .metric { font-size: 28px; font-weight: 700; color: #0f3460; }
  .metric-label { font-size: 12px; color: #666; text-transform: uppercase; }
  .metric-box { text-align: center; padding: 15px; }
  .metrics-row { display: flex; gap: 15px; flex-wrap: wrap; }
  .tag { display: inline-block; background: #e3f2fd; color: #1565c0; padding: 2px 8px;
         border-radius: 4px; font-size: 11px; margin: 2px; }
  .tag-gliner { background: #e8f5e9; color: #2e7d32; }
  .tag-core { background: #fff3e0; color: #e65100; }
  .winner { background: #c8e6c9; }
  .sample { font-size: 12px; color: #555; }
  .bar { height: 8px; background: #1565c0; border-radius: 4px; }
  pre { background: #f5f5f5; padding: 10px; border-radius: 6px; font-size: 12px; overflow-x: auto; }
</style>
</head>
<body>
<h1>NER Chain PoC Benchmark</h1>
<p>Comparing multi-model NER architectures on real documents.</p>
"""

    # ── Summary comparison table ──
    html += "<h2>Summary Comparison</h2>"
    html += '<table><tr><th>Metric</th>'
    for r in results:
        html += f'<th>{r.name}</th>'
    html += '</tr>'

    metrics = [
        ("Load Time", lambda r: f"{r.load_time_s:.1f}s"),
        ("Total Entities", lambda r: f"{r.total_entities:,}"),
        ("Unique Entity Types", lambda r: f"{r.total_unique_types}"),
        ("Avg Latency / Doc", lambda r: f"{r.avg_latency_ms:.1f}ms"),
        ("Peak Memory", lambda r: f"{r.peak_memory_mb:.1f}MB"),
        ("Documents", lambda r: f"{len(r.doc_results)}"),
    ]

    for label, fn in metrics:
        html += f'<tr><td><b>{label}</b></td>'
        vals = [fn(r) for r in results]
        for v in vals:
            html += f'<td>{v}</td>'
        html += '</tr>'
    html += '</table>'

    # ── Per-architecture detail cards ──
    html += "<h2>Architecture Details</h2>"
    html += '<div class="grid">'

    for r in results:
        html += f'<div class="card"><h3>{r.name}</h3>'

        # Metrics row
        html += '<div class="metrics-row">'
        html += f'<div class="metric-box"><div class="metric">{r.total_entities:,}</div><div class="metric-label">Entities</div></div>'
        html += f'<div class="metric-box"><div class="metric">{r.total_unique_types}</div><div class="metric-label">Types</div></div>'
        html += f'<div class="metric-box"><div class="metric">{r.avg_latency_ms:.0f}ms</div><div class="metric-label">Avg Latency</div></div>'
        html += '</div>'

        # Type distribution (top 15)
        html += '<h4>Top Entity Types</h4><table><tr><th>Type</th><th>Count</th><th>Bar</th></tr>'
        max_count = max(r.type_distribution.values()) if r.type_distribution else 1
        for t, c in list(r.type_distribution.items())[:20]:
            pct = (c / max_count) * 100
            tag_class = "tag-gliner" if "gliner" in str(t) else "tag-core"
            html += f'<tr><td><span class="tag">{t}</span></td><td>{c}</td>'
            html += f'<td><div class="bar" style="width:{pct}%"></div></td></tr>'
        html += '</table>'

        html += '</div>'  # card

    html += '</div>'  # grid

    # ── Per-category comparison ──
    html += "<h2>Per-Category Results</h2>"

    all_cats = set()
    for r in results:
        all_cats.update(r.per_category.keys())

    for cat in sorted(all_cats):
        html += f'<h3>{cat.upper()}</h3>'
        html += '<div class="grid">'

        for r in results:
            if cat not in r.per_category:
                continue
            cs = r.per_category[cat]
            html += f'<div class="card"><h4>{r.name}</h4>'
            html += f'<p>{cs["docs"]} docs | {cs["total_entities"]} entities | '
            html += f'{cs["unique_types"]} types | {cs["avg_latency_ms"]:.0f}ms avg</p>'

            # Types found
            html += '<p><b>Types:</b> '
            for t in cs["type_names"]:
                html += f'<span class="tag">{t}</span> '
            html += '</p>'

            # Sample entities
            html += '<p><b>Samples:</b></p><table><tr><th>Text</th><th>Type</th><th>Source</th></tr>'
            for se in cs["sample_entities"][:10]:
                html += f'<tr><td class="sample">{se["text"]}</td>'
                html += f'<td><span class="tag">{se["label"]}</span></td>'
                html += f'<td>{se["source"]}</td></tr>'
            html += '</table>'
            html += '</div>'

        html += '</div>'

    # ── Per-document latency comparison ──
    html += "<h2>Per-Document Latency</h2>"
    html += '<table><tr><th>Document</th><th>Category</th><th>Chars</th>'
    for r in results:
        html += f'<th>{r.name} (ms)</th><th>Entities</th>'
    html += '</tr>'

    # Build doc lookup
    doc_map = {}
    for r in results:
        for dr in r.doc_results:
            doc_map.setdefault(dr.doc_name, {})[r.name] = dr

    for doc_name in sorted(doc_map.keys()):
        first_dr = next(iter(doc_map[doc_name].values()))
        html += f'<tr><td>{doc_name}</td><td>{first_dr.doc_category}</td><td>{first_dr.text_len:,}</td>'
        for r in results:
            dr = doc_map[doc_name].get(r.name)
            if dr:
                html += f'<td>{dr.latency_ms:.1f}</td><td>{dr.entity_count}</td>'
            else:
                html += '<td>-</td><td>-</td>'
        html += '</tr>'
    html += '</table>'

    # ── KG Impact Analysis ──
    html += "<h2>Knowledge Graph Impact</h2>"
    html += '<div class="grid">'

    for r in results:
        html += f'<div class="card"><h3>{r.name}</h3>'

        # Count entity types by domain
        core_types = {"person", "organization", "location", "date", "time", "money",
                      "percent", "cardinal", "ordinal", "quantity", "nationality",
                      "facility", "event", "work_of_art", "law", "product", "language",
                      "miscellaneous"}

        core_count = sum(c for t, c in r.type_distribution.items() if t in core_types)
        domain_count = sum(c for t, c in r.type_distribution.items() if t not in core_types)
        domain_types = [t for t in r.type_distribution if t not in core_types]

        html += f'<p><b>Core entities (KG nodes):</b> {core_count:,}</p>'
        html += f'<p><b>Domain entities (KG enrichment):</b> {domain_count:,}</p>'
        html += f'<p><b>Domain types discovered:</b></p>'
        for dt in domain_types[:20]:
            html += f'<span class="tag tag-gliner">{dt}</span> '

        # KG potential
        kg_node_types = len([t for t in r.type_distribution
                            if t in {"person", "organization", "location", "company",
                                    "judge_or_party", "court", "stock_ticker"}])
        kg_edge_types = len([t for t in r.type_distribution
                            if t in {"date", "fiscal_period", "legal_date", "statute",
                                    "financial_metric", "currency_amount"}])

        html += f'<p><b>KG node types:</b> {kg_node_types} | <b>KG edge/property types:</b> {kg_edge_types}</p>'
        html += '</div>'

    html += '</div>'

    # ── Verdict ──
    html += "<h2>Verdict</h2>"
    html += '<div class="card">'

    if len(results) >= 3:
        opt_a = results[0] if "sm" in results[0].name.lower() else results[1]
        opt_b = results[1] if "gliner" in results[1].name.lower() else results[2]
        baseline = results[2] if "baseline" in results[2].name.lower() else results[0]

        html += '<table><tr><th>Dimension</th><th>Winner</th><th>Why</th></tr>'

        # Speed
        fastest = min(results, key=lambda r: r.avg_latency_ms)
        html += f'<tr><td>Speed</td><td class="winner">{fastest.name}</td>'
        html += f'<td>{fastest.avg_latency_ms:.0f}ms avg vs others</td></tr>'

        # Coverage
        most_types = max(results, key=lambda r: r.total_unique_types)
        html += f'<tr><td>Type Coverage</td><td class="winner">{most_types.name}</td>'
        html += f'<td>{most_types.total_unique_types} unique types</td></tr>'

        # Entity count
        most_ents = max(results, key=lambda r: r.total_entities)
        html += f'<tr><td>Entity Volume</td><td class="winner">{most_ents.name}</td>'
        html += f'<td>{most_ents.total_entities:,} total entities</td></tr>'

        # Memory
        least_mem = min(results, key=lambda r: r.peak_memory_mb)
        html += f'<tr><td>Memory</td><td class="winner">{least_mem.name}</td>'
        html += f'<td>{least_mem.peak_memory_mb:.0f}MB peak</td></tr>'

        html += '</table>'

    html += '</div>'

    html += """
<p style="color:#999; font-size:12px; margin-top:30px;">
Generated by benchmark_chain_poc.py | Leepi.ai NER Research
</p>
</body></html>"""

    with open(output_path, "w") as f:
        f.write(html)

    print(f"\nReport saved to: {output_path}")


# ── Main ──────────────────────────────────────────────────────────

def main():
    docs_dir = Path(__file__).parent.parent / "benchmark_data"

    print("=" * 70)
    print("NER CHAIN PoC BENCHMARK")
    print("=" * 70)

    # 1) Load test documents
    print("\n[1/5] Loading test documents...")
    documents = load_test_documents(str(docs_dir))
    print(f"  Total: {len(documents)} documents loaded")

    if not documents:
        print("ERROR: No test documents found!")
        sys.exit(1)

    results = []

    # 2) Option A: spaCy sm × 3
    print("\n[2/5] Benchmarking Option A: spaCy sm × 3 Chain...")
    try:
        chain_a = SpacySmChain()
        chain_a.load()
        gc.collect()
        result_a = benchmark_architecture("Option A: sm×3 Chain", chain_a, documents)
        results.append(result_a)
        print(f"  → {result_a.total_entities:,} entities, {result_a.total_unique_types} types, "
              f"{result_a.avg_latency_ms:.0f}ms avg")
        # Free memory
        del chain_a
        gc.collect()
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()

    # 3) Option B: spaCy lg + GLiNER
    print("\n[3/5] Benchmarking Option B: spaCy lg + GLiNER...")
    try:
        chain_b = SpacyLgGlinerHybrid()
        chain_b.load()
        gc.collect()
        result_b = benchmark_architecture("Option B: lg+GLiNER", chain_b, documents)
        results.append(result_b)
        print(f"  → {result_b.total_entities:,} entities, {result_b.total_unique_types} types, "
              f"{result_b.avg_latency_ms:.0f}ms avg")
        del chain_b
        gc.collect()
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()

    # 4) Baseline: current model
    print("\n[4/5] Benchmarking Baseline: en_leepi_ner...")
    try:
        baseline = CurrentModelBaseline()
        baseline.load()
        gc.collect()
        result_base = benchmark_architecture("Baseline: en_leepi_ner", baseline, documents)
        results.append(result_base)
        print(f"  → {result_base.total_entities:,} entities, {result_base.total_unique_types} types, "
              f"{result_base.avg_latency_ms:.0f}ms avg")
        del baseline
        gc.collect()
    except Exception as e:
        print(f"  ERROR: {e}")
        traceback.print_exc()

    # 5) Generate report
    print("\n[5/5] Generating report...")

    # Console summary
    print("\n" + "=" * 70)
    print("RESULTS SUMMARY")
    print("=" * 70)
    print(f"{'Architecture':<30} {'Entities':>10} {'Types':>8} {'Latency':>10} {'Memory':>10} {'Load':>8}")
    print("-" * 76)
    for r in results:
        print(f"{r.name:<30} {r.total_entities:>10,} {r.total_unique_types:>8} "
              f"{r.avg_latency_ms:>8.0f}ms {r.peak_memory_mb:>8.0f}MB {r.load_time_s:>6.1f}s")

    # Type coverage comparison
    print("\n\nTYPE COVERAGE COMPARISON")
    print("-" * 70)
    all_types = set()
    for r in results:
        all_types.update(r.type_distribution.keys())

    print(f"{'Type':<25}", end="")
    for r in results:
        print(f" {r.name[:15]:>15}", end="")
    print()

    for t in sorted(all_types):
        print(f"{t:<25}", end="")
        for r in results:
            c = r.type_distribution.get(t, 0)
            print(f" {c:>15}", end="")
        print()

    # Generate HTML report
    report_path = str(Path(__file__).parent.parent.parent.parent / "ner_chain_poc_report.html")
    generate_html_report(results, report_path)
    import webbrowser
    webbrowser.open(f"file://{os.path.abspath(report_path)}")

    # Also save JSON
    json_path = report_path.replace(".html", ".json")
    json_data = {}
    for r in results:
        json_data[r.name] = {
            "total_entities": r.total_entities,
            "unique_types": r.total_unique_types,
            "avg_latency_ms": round(r.avg_latency_ms, 1),
            "peak_memory_mb": round(r.peak_memory_mb, 1),
            "load_time_s": round(r.load_time_s, 1),
            "type_distribution": r.type_distribution,
            "per_category": r.per_category,
        }
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"JSON saved to: {json_path}")


if __name__ == "__main__":
    main()
