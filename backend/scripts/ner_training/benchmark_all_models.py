#!/usr/bin/env python3
"""
Head-to-head NER benchmark: ALL available models on real documents.

Models tested:
  1. GLiNER-only (zero-shot, no spaCy)
  2. lg + GLiNER hybrid
  3. en_leepi_ner v3.4.0 (current production)
  4. en_custom_ner v1.0.0 (older custom)
  5. en_core_web_lg v3.8.0 (vanilla large)
  6. en_ner_bc5cdr_md (disease/chemical)
  7. en_ner_jnlpba_md (protein/DNA/RNA/cell)
  8. en_ner_bionlp13cg_md (cancer genetics, 16 types)

Usage:
    python3 backend/scripts/ner_training/benchmark_all_models.py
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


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
    except Exception as e:
        return ""


# ── Data structures ───────────────────────────────────────────────

@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    source: str
    confidence: float = 1.0

@dataclass
class ModelResult:
    name: str
    total_entities: int = 0
    unique_types: int = 0
    avg_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    peak_memory_mb: float = 0.0
    load_time_s: float = 0.0
    model_size_mb: float = 0.0
    type_distribution: Dict[str, int] = field(default_factory=dict)
    per_doc: List[Dict] = field(default_factory=list)
    per_category: Dict[str, Dict] = field(default_factory=dict)
    sample_entities: Dict[str, List[Dict]] = field(default_factory=dict)


# ── Conflict resolution ──────────────────────────────────────────

SOURCE_PRIORITY = {
    "gliner": 3, "sm_financial": 3, "sm_legal": 3,
    "sm_core": 1, "lg_core": 1,
}

def resolve_span_conflicts(entities: List[Entity]) -> List[Entity]:
    if not entities:
        return []
    sorted_ents = sorted(
        entities,
        key=lambda e: (e.start, -(e.end - e.start), -SOURCE_PRIORITY.get(e.source, 0))
    )
    accepted = []
    for ent in sorted_ents:
        if not any(ent.start < a.end and ent.end > a.start for a in accepted):
            accepted.append(ent)
    return accepted


# ── GLiNER label definitions ─────────────────────────────────────

GLINER_CORE_LABELS = [
    "person", "organization", "location", "date", "time",
    "money", "percentage", "product", "event", "facility",
    "nationality", "language", "law", "work of art",
]

GLINER_FINANCIAL_LABELS = [
    "financial metric", "revenue figure", "profit margin",
    "stock ticker", "fiscal period", "currency amount",
    "financial ratio", "market cap", "earnings per share",
    "debt amount", "interest rate", "tax rate",
    "stock exchange", "financial instrument",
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
    "biomarker", "treatment protocol", "gene", "protein",
]

GLINER_INDIA_LABELS = [
    "indian court", "indian statute", "aadhaar number",
    "PAN number", "GSTIN", "indian state", "indian city",
    "pincode", "IFSC code",
]

GLINER_SCIENCE_LABELS = [
    "algorithm", "programming language", "software",
    "scientific journal", "chemical compound", "species",
]

ALL_GLINER_LABELS = (
    GLINER_CORE_LABELS + GLINER_FINANCIAL_LABELS + GLINER_LEGAL_LABELS +
    GLINER_MEDICAL_LABELS + GLINER_INDIA_LABELS + GLINER_SCIENCE_LABELS
)

# spaCy OntoNotes label map
CORE_LABEL_MAP = {
    "PERSON": "person", "ORG": "organization", "GPE": "location",
    "LOC": "location", "DATE": "date", "MONEY": "money",
    "PRODUCT": "product", "EVENT": "event", "QUANTITY": "quantity",
    "CARDINAL": "cardinal", "ORDINAL": "ordinal", "PERCENT": "percent",
    "NORP": "nationality", "TIME": "time", "FAC": "facility",
    "WORK_OF_ART": "work_of_art", "LAW": "law", "LANGUAGE": "language",
}

# scispaCy label maps
SCISPACY_LABEL_MAPS = {
    "en_ner_bc5cdr_md": {"DISEASE": "disease", "CHEMICAL": "chemical_compound"},
    "en_ner_jnlpba_md": {
        "PROTEIN": "protein", "DNA": "gene", "RNA": "gene",
        "CELL_LINE": "cell", "CELL_TYPE": "cell_type",
    },
    "en_ner_bionlp13cg_md": {
        "AMINO_ACID": "protein", "ANATOMICAL_SYSTEM": "anatomy",
        "CANCER": "disease", "CELL": "cell",
        "CELLULAR_COMPONENT": "cell", "DEVELOPING_ANATOMICAL_STRUCTURE": "anatomy",
        "GENE_OR_GENE_PRODUCT": "gene", "IMMATERIAL_ANATOMICAL_ENTITY": "anatomy",
        "MULTI-TISSUE_STRUCTURE": "anatomy", "ORGAN": "anatomy",
        "ORGANISM": "species", "ORGANISM_SUBDIVISION": "species",
        "ORGANISM_SUBSTANCE": "species", "PATHOLOGICAL_FORMATION": "disease",
        "SIMPLE_CHEMICAL": "chemical_compound", "TISSUE": "anatomy",
    },
}


# ── Model extractors ─────────────────────────────────────────────

def _gliner_extract(gliner_model, text: str, labels: List[str], threshold: float = 0.3) -> List[Entity]:
    """Run GLiNER on text in chunks."""
    entities = []
    chunk_size = 1500
    overlap = 200
    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i + chunk_size]
        if not chunk.strip():
            continue
        try:
            preds = gliner_model.predict_entities(chunk, labels, threshold=threshold)
            for ge in preds:
                entities.append(Entity(
                    text=ge["text"].strip(),
                    label=ge["label"].replace(" ", "_"),
                    start=i + ge["start"],
                    end=i + ge["end"],
                    source="gliner",
                    confidence=ge.get("score", 0.5),
                ))
        except Exception:
            pass
    return entities


def _spacy_extract(nlp, text: str, label_map: Dict[str, str], source: str) -> List[Entity]:
    """Run a spaCy model and map labels."""
    doc = nlp(text)
    entities = []
    for ent in doc.ents:
        mapped = label_map.get(ent.label_)
        # Also pass through lowercase domain labels
        if mapped is None and ent.label_[0:1].islower():
            mapped = ent.label_
        if not mapped:
            continue
        entities.append(Entity(
            text=ent.text.strip(),
            label=mapped,
            start=ent.start_char,
            end=ent.end_char,
            source=source,
        ))
    return entities


class ModelConfig:
    """Configuration for a single benchmark entry."""
    def __init__(self, name: str, load_fn, extract_fn, desc: str = ""):
        self.name = name
        self.load_fn = load_fn
        self.extract_fn = extract_fn
        self.desc = desc
        self.state = {}


def build_model_configs() -> List[ModelConfig]:
    configs = []

    # 1) en_core_web_sm (vanilla)
    def load_sm_vanilla(state):
        import spacy
        state["model"] = spacy.load("en_core_web_sm")

    def extract_sm_vanilla(state, text):
        return _spacy_extract(state["model"], text, CORE_LABEL_MAP, "en_core_web_sm")

    configs.append(ModelConfig(
        "en_core_web_sm", load_sm_vanilla, extract_sm_vanilla,
        "Vanilla OntoNotes 18 types. 12MB."
    ))

    # 2) en_core_web_md (vanilla)
    def load_md_vanilla(state):
        import spacy
        state["model"] = spacy.load("en_core_web_md")

    def extract_md_vanilla(state, text):
        return _spacy_extract(state["model"], text, CORE_LABEL_MAP, "en_core_web_md")

    configs.append(ModelConfig(
        "en_core_web_md", load_md_vanilla, extract_md_vanilla,
        "Vanilla OntoNotes 18 types. 40MB."
    ))

    # 3) en_leepi_ner v3.4.0 (standalone)
    def load_leepi(state):
        import spacy
        state["model"] = spacy.load("en_leepi_ner")

    def extract_leepi(state, text):
        return _spacy_extract(state["model"], text, CORE_LABEL_MAP, "en_leepi_ner")

    configs.append(ModelConfig(
        "en_leepi_ner v3.4", load_leepi, extract_leepi,
        "Current production. tok2vec+entity_ruler+ner. 51 labels."
    ))

    # 7) en_custom_ner v1.0.0
    def load_custom(state):
        import spacy
        state["model"] = spacy.load("en_custom_ner")

    def extract_custom(state, text):
        return _spacy_extract(state["model"], text, CORE_LABEL_MAP, "en_custom_ner")

    configs.append(ModelConfig(
        "en_custom_ner v1.0", load_custom, extract_custom,
        "Older custom model. NER only pipe. 51 labels."
    ))

    # 8) en_core_web_lg v3.8.0 (vanilla)
    def load_lg_vanilla(state):
        import spacy
        state["model"] = spacy.load("en_core_web_lg")

    def extract_lg_vanilla(state, text):
        return _spacy_extract(state["model"], text, CORE_LABEL_MAP, "en_core_web_lg")

    configs.append(ModelConfig(
        "en_core_web_lg (vanilla)", load_lg_vanilla, extract_lg_vanilla,
        "Vanilla OntoNotes 18 types. 746MB."
    ))

    # 9) sm + bc5cdr chain (medical PoC — zero overlap)
    def load_sm_bc5cdr(state):
        import spacy
        state["sm"] = spacy.load("en_core_web_sm")
        state["bc5cdr"] = spacy.load("en_ner_bc5cdr_md")

    def extract_sm_bc5cdr(state, text):
        sm_ents = _spacy_extract(state["sm"], text, CORE_LABEL_MAP, "sm_core")
        bc5_ents = _spacy_extract(state["bc5cdr"], text, SCISPACY_LABEL_MAPS["en_ner_bc5cdr_md"], "bc5cdr")
        return resolve_span_conflicts(sm_ents + bc5_ents)

    configs.append(ModelConfig(
        "sm + bc5cdr chain", load_sm_bc5cdr, extract_sm_bc5cdr,
        "en_core_web_sm (18 core) + bc5cdr (disease/chemical). Zero type overlap."
    ))

    # 10) 6-model domain chain (sm + 5 domain md models with allowed_types)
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

    def load_6chain(state):
        import spacy
        state["sm"] = spacy.load("en_core_web_sm")
        models_dir = Path(__file__).parent.parent.parent.parent / "models"
        state["domain_models"] = {}
        for name in DOMAIN_ALLOWED_TYPES:
            model_path = models_dir / name / "model-best"
            if model_path.exists():
                state["domain_models"][name] = spacy.load(str(model_path))

    def extract_6chain(state, text):
        # Core sm entities
        ents = _spacy_extract(state["sm"], text, CORE_LABEL_MAP, "sm_core")
        # Domain models with allowed_types filtering
        for name, nlp_model in state["domain_models"].items():
            allowed = DOMAIN_ALLOWED_TYPES[name]
            doc = nlp_model(text)
            for ent in doc.ents:
                label = ent.label_.lower() if ent.label_[0:1].isupper() else ent.label_
                if label in allowed:
                    ents.append(Entity(
                        text=ent.text.strip(), label=label,
                        start=ent.start_char, end=ent.end_char,
                        source=name,
                    ))
        return resolve_span_conflicts(ents)

    domain_count = sum(1 for n in DOMAIN_ALLOWED_TYPES
                       if (Path(__file__).parent.parent.parent.parent / "models" / n / "model-best").exists())
    configs.append(ModelConfig(
        f"sm + {domain_count} domain chain", load_6chain, extract_6chain,
        f"en_core_web_sm + {domain_count} domain md models with allowed_types. ~100MB total."
    ))

    # 11-13) scispaCy bio models
    for sci_model in ["en_ner_bc5cdr_md", "en_ner_jnlpba_md", "en_ner_bionlp13cg_md"]:
        lmap = SCISPACY_LABEL_MAPS[sci_model]
        short = sci_model.replace("en_ner_", "").replace("_md", "")

        def make_load(m):
            def load_sci(state):
                import spacy
                state["model"] = spacy.load(m)
            return load_sci

        def make_extract(m, lm):
            def extract_sci(state, text):
                return _spacy_extract(state["model"], text, lm, m)
            return extract_sci

        configs.append(ModelConfig(
            short, make_load(sci_model), make_extract(sci_model, lmap),
            f"scispaCy {sci_model}. {len(lmap)} mapped types."
        ))

    return configs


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


# ── Benchmark runner ──────────────────────────────────────────────

def benchmark_model(config: ModelConfig, documents: List[Tuple[str, str, str]]) -> ModelResult:
    result = ModelResult(name=config.name)
    all_types = set()
    type_counts = defaultdict(int)
    cat_stats = defaultdict(lambda: {
        "docs": 0, "entities": 0, "types": set(), "latency_ms": 0.0
    })

    # Load
    t0 = time.time()
    config.load_fn(config.state)
    result.load_time_s = time.time() - t0

    tracemalloc.start()

    for doc_name, category, text in documents:
        t0 = time.perf_counter()
        entities = config.extract_fn(config.state, text)
        lat_ms = (time.perf_counter() - t0) * 1000

        doc_types = set()
        for e in entities:
            all_types.add(e.label)
            doc_types.add(e.label)
            type_counts[e.label] += 1

        result.per_doc.append({
            "name": doc_name, "category": category,
            "chars": len(text), "entities": len(entities),
            "types": len(doc_types), "latency_ms": round(lat_ms, 1),
        })

        cs = cat_stats[category]
        cs["docs"] += 1
        cs["entities"] += len(entities)
        cs["types"].update(doc_types)
        cs["latency_ms"] += lat_ms

        # Sample entities per category (up to 8)
        if category not in result.sample_entities:
            result.sample_entities[category] = []
        for e in entities[:12]:
            if len(result.sample_entities[category]) < 8:
                result.sample_entities[category].append({
                    "text": e.text[:60], "label": e.label,
                    "conf": round(e.confidence, 2),
                })

    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    result.total_entities = sum(d["entities"] for d in result.per_doc)
    result.total_latency_ms = sum(d["latency_ms"] for d in result.per_doc)
    result.avg_latency_ms = result.total_latency_ms / len(result.per_doc) if result.per_doc else 0
    result.unique_types = len(all_types)
    result.peak_memory_mb = peak / (1024 * 1024)
    result.type_distribution = dict(sorted(type_counts.items(), key=lambda x: -x[1]))

    for cat, cs in cat_stats.items():
        result.per_category[cat] = {
            "docs": cs["docs"],
            "entities": cs["entities"],
            "types": sorted(cs["types"]),
            "avg_latency_ms": round(cs["latency_ms"] / cs["docs"], 1),
        }

    return result


# ── HTML report ───────────────────────────────────────────────────

def generate_report(results: List[ModelResult], output_path: str):
    html = """<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>NER Model Showdown — spaCy Models</title>
<style>
body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:20px;background:#f8f9fa;color:#1a1a2e}
h1{color:#0f3460;border-bottom:3px solid #0f3460;padding-bottom:10px}
h2{color:#16213e;margin-top:35px}
h3{color:#0f3460}
.summary-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:12px;margin:15px 0}
.summary-card{background:white;border-radius:10px;padding:16px;box-shadow:0 2px 6px rgba(0,0,0,.08);text-align:center}
.summary-card .val{font-size:26px;font-weight:700;color:#0f3460}
.summary-card .lbl{font-size:11px;color:#666;text-transform:uppercase;margin-top:4px}
.summary-card.best .val{color:#2e7d32}
.summary-card.best{border:2px solid #2e7d32}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:13px}
th,td{border:1px solid #ddd;padding:5px 8px;text-align:left}
th{background:#e8eaf6;font-weight:600;position:sticky;top:0}
tr:nth-child(even){background:#fafafa}
.best-cell{background:#c8e6c9;font-weight:700}
.tag{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11px;margin:1px;
     background:#e3f2fd;color:#1565c0}
.tag-domain{background:#e8f5e9;color:#2e7d32}
.tag-bio{background:#fce4ec;color:#c62828}
.tag-fin{background:#fff8e1;color:#f57f17}
.tag-legal{background:#f3e5f5;color:#7b1fa2}
.bar{height:6px;background:#1565c0;border-radius:3px;min-width:2px}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:20px}
.card{background:white;border-radius:10px;padding:16px;box-shadow:0 2px 6px rgba(0,0,0,.08);margin:10px 0}
pre{background:#f5f5f5;padding:8px;border-radius:6px;font-size:11px;overflow-x:auto}
.verdict{background:linear-gradient(135deg,#e8f5e9,#c8e6c9);border-radius:12px;padding:20px;margin:20px 0}
.verdict h3{margin-top:0}
</style></head><body>
<h1>NER Model Showdown — spaCy Only</h1>
<p>Models tested on 33 real documents (10-K filings, legal agreements, medical papers, tax forms, research papers)</p>
"""

    # ── Big comparison table ──
    html += "<h2>Head-to-Head Comparison</h2>"
    html += "<table><tr><th>Model</th><th>Entities</th><th>Types</th>"
    html += "<th>Avg Latency</th><th>Total Time</th><th>Load Time</th><th>Peak RAM</th></tr>"

    best_ents = max(r.total_entities for r in results)
    best_types = max(r.unique_types for r in results)
    best_lat = min(r.avg_latency_ms for r in results)
    best_mem = min(r.peak_memory_mb for r in results)

    for r in results:
        html += f'<tr><td><b>{r.name}</b></td>'
        cls = ' class="best-cell"' if r.total_entities == best_ents else ''
        html += f'<td{cls}>{r.total_entities:,}</td>'
        cls = ' class="best-cell"' if r.unique_types == best_types else ''
        html += f'<td{cls}>{r.unique_types}</td>'
        cls = ' class="best-cell"' if r.avg_latency_ms == best_lat else ''
        html += f'<td{cls}>{r.avg_latency_ms:.0f}ms</td>'
        html += f'<td>{r.total_latency_ms/1000:.1f}s</td>'
        html += f'<td>{r.load_time_s:.1f}s</td>'
        cls = ' class="best-cell"' if r.peak_memory_mb == best_mem else ''
        html += f'<td{cls}>{r.peak_memory_mb:.0f}MB</td></tr>'
    html += "</table>"

    # ── Type coverage matrix ──
    html += "<h2>Entity Type Coverage Matrix</h2>"
    html += '<p>Which model finds which types (and how many):</p>'
    all_types = set()
    for r in results:
        all_types.update(r.type_distribution.keys())

    # Categorize types for coloring
    bio_types = {"disease", "drug", "protein", "gene", "cell", "cell_type", "anatomy",
                 "species", "chemical_compound", "biomarker", "symptom", "dosage",
                 "anatomical_structure", "clinical_trial", "treatment_protocol"}
    fin_types = {"financial_metric", "revenue_figure", "profit_margin", "stock_ticker",
                 "fiscal_period", "currency_amount", "financial_ratio", "market_cap",
                 "earnings_per_share", "debt_amount", "interest_rate", "tax_rate",
                 "stock_exchange", "financial_instrument", "financial_event",
                 "accounting_term", "credit_rating", "insurance_term"}
    legal_types = {"legal_citation", "court_name", "statute_name", "case_number",
                   "legal_provision", "jurisdiction", "contract_clause", "party_name",
                   "effective_date", "regulatory_body", "compliance_requirement",
                   "indian_court", "indian_statute", "statute", "judge", "provision"}

    html += '<table><tr><th>Entity Type</th>'
    for r in results:
        html += f'<th style="writing-mode:vertical-rl;text-orientation:mixed;max-width:30px">{r.name}</th>'
    html += '</tr>'

    for t in sorted(all_types):
        tag_cls = "tag-bio" if t in bio_types else "tag-fin" if t in fin_types else "tag-legal" if t in legal_types else "tag-domain"
        html += f'<tr><td><span class="tag {tag_cls}">{t}</span></td>'
        for r in results:
            c = r.type_distribution.get(t, 0)
            if c > 0:
                html += f'<td style="text-align:center;background:rgba(21,101,192,{min(c/200, 0.3):.2f})">{c}</td>'
            else:
                html += '<td style="text-align:center;color:#ccc">-</td>'
        html += '</tr>'
    html += '</table>'

    # ── Per-category breakdown ──
    html += "<h2>Per-Category Performance</h2>"
    categories = set()
    for r in results:
        categories.update(r.per_category.keys())

    for cat in sorted(categories):
        html += f"<h3>{cat.upper()}</h3>"
        html += '<table><tr><th>Model</th><th>Entities</th><th>Types Found</th><th>Avg Latency</th><th>Sample Entities</th></tr>'
        for r in results:
            cs = r.per_category.get(cat, {})
            if not cs:
                continue
            html += f'<tr><td><b>{r.name}</b></td>'
            html += f'<td>{cs.get("entities", 0)}</td>'
            html += f'<td>{", ".join(cs.get("types", []))}</td>'
            html += f'<td>{cs.get("avg_latency_ms", 0):.0f}ms</td>'
            html += '<td>'
            samples = r.sample_entities.get(cat, [])
            for s in samples[:5]:
                html += f'<span class="tag">{s["text"][:30]}→{s["label"]}</span> '
            html += '</td></tr>'
        html += '</table>'

    # ── Per-document latency table ──
    html += "<h2>Per-Document Detail</h2>"
    html += '<table><tr><th>Document</th><th>Cat</th><th>Chars</th>'
    for r in results:
        html += f'<th>{r.name[:12]} ents</th><th>ms</th>'
    html += '</tr>'

    doc_map = {}
    for r in results:
        for d in r.per_doc:
            doc_map.setdefault(d["name"], {})[r.name] = d

    for doc_name in sorted(doc_map.keys()):
        first = next(iter(doc_map[doc_name].values()))
        html += f'<tr><td>{doc_name[:30]}</td><td>{first["category"]}</td><td>{first["chars"]:,}</td>'
        for r in results:
            d = doc_map[doc_name].get(r.name, {})
            html += f'<td>{d.get("entities", "-")}</td><td>{d.get("latency_ms", "-")}</td>'
        html += '</tr>'
    html += '</table>'

    # ── Final verdict ──
    html += '<h2>Final Verdict</h2><div class="verdict"><h3>Recommendation</h3>'
    html += '<table><tr><th>Dimension</th><th>Winner</th><th>Notes</th></tr>'

    fastest = min(results, key=lambda r: r.avg_latency_ms)
    most_types = max(results, key=lambda r: r.unique_types)
    most_ents = max(results, key=lambda r: r.total_entities)
    lightest = min(results, key=lambda r: r.load_time_s)

    html += f'<tr><td>Speed</td><td class="best-cell">{fastest.name}</td><td>{fastest.avg_latency_ms:.0f}ms avg</td></tr>'
    html += f'<tr><td>Type Coverage</td><td class="best-cell">{most_types.name}</td><td>{most_types.unique_types} types</td></tr>'
    html += f'<tr><td>Entity Volume</td><td class="best-cell">{most_ents.name}</td><td>{most_ents.total_entities:,} entities</td></tr>'
    html += f'<tr><td>Startup</td><td class="best-cell">{lightest.name}</td><td>{lightest.load_time_s:.1f}s load</td></tr>'
    html += '</table></div>'

    html += '<p style="color:#999;font-size:11px;margin-top:30px">'
    html += 'Generated by benchmark_all_models.py | Leepi.ai NER Research</p>'
    html += "</body></html>"

    with open(output_path, "w") as f:
        f.write(html)
    print(f"Report: {output_path}")


# ── Main ──────────────────────────────────────────────────────────

def main():
    docs_dir = Path(__file__).parent.parent / "benchmark_data"

    print("=" * 70)
    print("NER MODEL SHOWDOWN — SPACY MODELS")
    print("=" * 70)

    # Load docs
    print("\nLoading documents...")
    documents = load_test_documents(str(docs_dir))
    print(f"Loaded {len(documents)} documents")

    if not documents:
        print("ERROR: No docs found!")
        sys.exit(1)

    configs = build_model_configs()
    results = []

    for i, config in enumerate(configs):
        print(f"\n[{i+1}/{len(configs)}] {config.name} — {config.desc}")
        try:
            result = benchmark_model(config, documents)
            results.append(result)
            print(f"  → {result.total_entities:,} entities | {result.unique_types} types | "
                  f"{result.avg_latency_ms:.0f}ms avg | {result.load_time_s:.1f}s load")
            # Free memory
            config.state.clear()
            gc.collect()
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()

    # Console summary
    print("\n" + "=" * 90)
    print(f"{'Model':<25} {'Entities':>9} {'Types':>6} {'Avg ms':>8} {'Total s':>8} {'Load s':>7} {'RAM MB':>7}")
    print("-" * 90)
    for r in results:
        print(f"{r.name:<25} {r.total_entities:>9,} {r.unique_types:>6} "
              f"{r.avg_latency_ms:>7.0f} {r.total_latency_ms/1000:>7.1f} "
              f"{r.load_time_s:>6.1f} {r.peak_memory_mb:>6.0f}")

    # Reports
    base = str(Path(__file__).parent.parent.parent.parent)
    html_path = f"{base}/ner_showdown_report.html"
    generate_report(results, html_path)
    import webbrowser
    webbrowser.open(f"file://{os.path.abspath(html_path)}")

    with open(f"{base}/ner_showdown_report.json", "w") as f:
        json_data = {}
        for r in results:
            json_data[r.name] = {
                "total_entities": r.total_entities,
                "unique_types": r.unique_types,
                "avg_latency_ms": round(r.avg_latency_ms, 1),
                "total_latency_ms": round(r.total_latency_ms, 1),
                "load_time_s": round(r.load_time_s, 1),
                "peak_memory_mb": round(r.peak_memory_mb, 1),
                "type_distribution": r.type_distribution,
                "per_category": r.per_category,
            }
        json.dump(json_data, f, indent=2, default=str)
    print(f"JSON: {base}/ner_showdown_report.json")


if __name__ == "__main__":
    main()
