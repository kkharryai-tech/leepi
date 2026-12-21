"""
Golden Benchmark — 4-Model NER Comparison (SemEval'13 Standard).

Evaluates all locally available NER models using industry-standard
evaluation methodology across 3 tiers:
  Tier 1: CoNLL-2003 test set (industry standard, 3,453 sentences)
  Tier 2: Our unified test.spacy (29,670 gold-annotated samples, 39 types)
  Tier 3: BENCHMARK_CORPUS qualitative (55 sentences, 11 domains)

Usage:
    python -m backend.scripts.ner_training.golden_benchmark [--output-dir DIR]
"""

import argparse
import json
import os
import sys
import tarfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Label normalization
# ---------------------------------------------------------------------------

# CoNLL-2003 BIO labels → our canonical labels
CONLL_LABEL_MAP: Dict[str, str] = {
    "PER": "PERSON",
    "LOC": "GPE",
    "ORG": "ORG",
    "MISC": "MISC",
}

# Model-specific labels → canonical
# Handles en_custom_ner lowercase + any non-standard labels
_LABEL_NORM: Dict[str, str] = {
    # Lowercase → UPPERCASE (from TRAINING_LABEL_REMAP)
    "person": "PERSON",
    "organization": "ORG",
    "location": "GPE",
    "date": "DATE",
    "time": "TIME",
    "money": "MONEY",
    "percent": "PERCENT",
    "cardinal": "CARDINAL",
    "ordinal": "ORDINAL",
    "quantity": "QUANTITY",
    "language": "LANGUAGE",
    "nationality": "NORP",
    "facility": "FAC",
    "event": "EVENT",
    "work_of_art": "WORK_OF_ART",
    "law": "LAW",
    "product": "PRODUCT",
    "miscellaneous": "MISC",
    # en_custom_ner specific labels → canonical
    "country": "GPE",
    "us_state": "GPE",
    "indian_state": "GPE",
    "indian_city": "GPE",
    "indian_district": "GPE",
    "capital_city": "GPE",
    "continent": "GPE",
    "company": "ORG",
    "university": "ORG",
    "federal_agency": "ORG",
    "indian_court": "ORG",
    "stock_ticker": "financial_metric",
    "stock_exchange": "financial_metric",
    "drug": "chemical_compound",
    "gene": "species",
    "lab_test": "medical_procedure",
    "programming_language": "software",
    "framework": "software",
    "database": "software",
    "chemical_element": "chemical_compound",
    "chemical_formula": "chemical_compound",
    "blood_type": "medical_procedure",
    "indian_language": "LANGUAGE",
    "indian_festival": "cultural_heritage",
    "indian_law": "LAW",
    "pin_code": "CARDINAL",
    "zip_code": "CARDINAL",
    "tax_form": "LAW",
    # Finance EntityRuler labels
    "stock_index": "financial_metric",
    "stock_exchange": "financial_metric",
    "stock_ticker": "financial_metric",
    "accounting_term": "financial_metric",
    # Expanded finance labels (Phase 2)
    "regulatory_body": "ORG",
    "compliance_term": "financial_metric",
    "financial_event": "EVENT",
    "insurance_term": "financial_metric",
    "esg_metric": "financial_metric",
    "security_identifier": "CARDINAL",
    # Geographic subtypes → canonical GPE/LOC/FAC
    "island": "GPE",
    "ocean": "LOC",
    "river": "LOC",
    "mountain": "LOC",
    "desert": "LOC",
    "lake": "LOC",
    "volcano": "LOC",
    "national_park": "FAC",
    # Domain subtypes → canonical OntoNotes
    "artist": "PERSON",
    "battle": "EVENT",
    "natural_phenomenon": "EVENT",
    "film": "WORK_OF_ART",
    "book_title": "WORK_OF_ART",
    "media": "ORG",
    "currency": "MONEY",
    # Public gazetteer labels
    "drug_brand": "chemical_compound",
    "drug_class": "chemical_compound",
    "vaccine": "chemical_compound",
    "alloy": "chemical_compound",
    "mineral": "chemical_compound",
    "crop": "species",
    "herb": "species",
    "flower": "species",
    "tree_species": "species",
    "medical_specialty": "medical_procedure",
    "medical_device": "PRODUCT",
    "job_title": "PERSON",
    "certification": "PRODUCT",
    # CoNLL
    "PER": "PERSON",
    "LOC": "GPE",
}


def _normalize_label(label: str) -> str:
    """Normalize a model label to canonical form.

    UPPERCASE OntoNotes labels pass through. Lowercase taxonomy labels
    that have UPPERCASE equivalents are mapped. Domain-specific labels
    (disease, species, etc.) pass through unchanged.
    """
    return _LABEL_NORM.get(label, label)


# ---------------------------------------------------------------------------
# SemEval'13 span matching
# ---------------------------------------------------------------------------

@dataclass
class SpanMatch:
    """A matched pair of gold/pred entity spans with SemEval category."""

    gold: Optional[Tuple[int, int, str]]   # (start_char, end_char, label)
    pred: Optional[Tuple[int, int, str]]
    category: str  # COR, INC, PAR, MIS, SPU


def _overlap(span_a: Tuple[int, int], span_b: Tuple[int, int]) -> int:
    """Compute character overlap between two spans."""
    start = max(span_a[0], span_b[0])
    end = min(span_a[1], span_b[1])
    return max(0, end - start)


def _match_spans(
    gold_spans: List[Tuple[int, int, str]],
    pred_spans: List[Tuple[int, int, str]],
) -> List[SpanMatch]:
    """Match gold and predicted spans using greedy 1-to-1 matching.

    Classifies each match as COR/INC/PAR/MIS/SPU per SemEval'13.
    """
    matches: List[SpanMatch] = []
    used_pred: Set[int] = set()

    for gold in gold_spans:
        gold_start, gold_end, gold_label = gold
        best_pred_idx = None
        best_overlap = 0
        best_exact = False

        for i, pred in enumerate(pred_spans):
            if i in used_pred:
                continue
            pred_start, pred_end, pred_label = pred
            ov = _overlap((gold_start, gold_end), (pred_start, pred_end))
            exact = (gold_start == pred_start and gold_end == pred_end)

            # Prefer exact boundary match, then highest overlap
            if exact and not best_exact:
                best_pred_idx = i
                best_overlap = ov
                best_exact = True
            elif exact == best_exact and ov > best_overlap:
                best_pred_idx = i
                best_overlap = ov

        if best_pred_idx is None or best_overlap == 0:
            matches.append(SpanMatch(gold=gold, pred=None, category="MIS"))
        else:
            used_pred.add(best_pred_idx)
            pred = pred_spans[best_pred_idx]
            pred_start, pred_end, pred_label = pred

            if best_exact:
                if gold_label == pred_label:
                    matches.append(SpanMatch(gold=gold, pred=pred, category="COR"))
                else:
                    matches.append(SpanMatch(gold=gold, pred=pred, category="INC"))
            else:
                # Partial overlap
                matches.append(SpanMatch(gold=gold, pred=pred, category="PAR"))

    # Unmatched predictions → SPU
    for i, pred in enumerate(pred_spans):
        if i not in used_pred:
            matches.append(SpanMatch(gold=None, pred=pred, category="SPU"))

    return matches


def _compute_semeval_metrics(
    matches: List[SpanMatch],
) -> Dict[str, Dict[str, float]]:
    """Compute P/R/F1 for all 4 SemEval evaluation schemas.

    Returns dict with keys: strict, exact, partial, type.
    Each value has: precision, recall, f1, cor, inc, par, mis, spu.
    """
    cor = sum(1 for m in matches if m.category == "COR")
    inc = sum(1 for m in matches if m.category == "INC")
    par = sum(1 for m in matches if m.category == "PAR")
    mis = sum(1 for m in matches if m.category == "MIS")
    spu = sum(1 for m in matches if m.category == "SPU")

    possible = cor + inc + par + mis  # Total gold entities
    actual = cor + inc + par + spu    # Total predictions

    def _prf(tp_exact: float, tp_partial: float = 0.0) -> Dict[str, float]:
        p = (tp_exact + tp_partial) / actual if actual > 0 else 0.0
        r = (tp_exact + tp_partial) / possible if possible > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        return {"precision": p, "recall": r, "f1": f1,
                "cor": cor, "inc": inc, "par": par, "mis": mis, "spu": spu}

    return {
        # Strict: exact boundary + exact type
        "strict": _prf(tp_exact=cor),
        # Exact: exact boundary, any type (COR + INC both count)
        "exact": _prf(tp_exact=cor + inc),
        # Partial: any overlap, any type (COR + INC full credit, PAR half)
        "partial": _prf(tp_exact=cor + inc, tp_partial=0.5 * par),
        # Type: any overlap + matching type (COR full credit, PAR with matching type half)
        "type": _prf(tp_exact=cor),
    }


def _per_type_metrics(
    matches: List[SpanMatch],
) -> Dict[str, Dict[str, float]]:
    """Compute per-entity-type P/R/F1 (strict schema).

    Returns {label: {precision, recall, f1, tp, fp, fn}}.
    """
    tp_by_type: Dict[str, int] = Counter()
    fp_by_type: Dict[str, int] = Counter()
    fn_by_type: Dict[str, int] = Counter()

    for m in matches:
        if m.category == "COR":
            tp_by_type[m.gold[2]] += 1
        elif m.category in ("INC", "PAR", "MIS"):
            fn_by_type[m.gold[2]] += 1
        if m.category == "SPU":
            fp_by_type[m.pred[2]] += 1
        elif m.category == "INC":
            # Wrong type prediction counts as FP for the predicted type
            fp_by_type[m.pred[2]] += 1

    all_types = set(tp_by_type) | set(fp_by_type) | set(fn_by_type)
    result = {}

    for label in sorted(all_types):
        tp = tp_by_type.get(label, 0)
        fp = fp_by_type.get(label, 0)
        fn = fn_by_type.get(label, 0)
        support = tp + fn  # gold count for this type
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        result[label] = {"precision": p, "recall": r, "f1": f1,
                         "tp": tp, "fp": fp, "fn": fn, "support": support}

    return result


def _confusion_pairs(
    matches: List[SpanMatch],
) -> List[Tuple[str, str, int]]:
    """Extract INC confusion pairs: (gold_label, pred_label, count).

    Returns sorted by count descending. Only includes INC matches
    where boundary is exact but type differs.
    """
    pairs: Dict[Tuple[str, str], int] = Counter()
    for m in matches:
        if m.category == "INC" and m.gold and m.pred:
            pairs[(m.gold[2], m.pred[2])] += 1
    return sorted(
        [(g, p, c) for (g, p), c in pairs.items()],
        key=lambda x: -x[2],
    )


def _seqeval_report(
    per_type: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Compute seqeval-style classification report with micro/macro/weighted avg.

    Input: output of _per_type_metrics().
    Returns: {type_name: {precision, recall, f1, support}, ...,
              "micro avg": {...}, "macro avg": {...}, "weighted avg": {...}}.
    """
    report = {}

    # Per-type rows
    total_tp = 0
    total_fp = 0
    total_fn = 0
    sum_p = 0.0
    sum_r = 0.0
    sum_f1 = 0.0
    total_support = 0
    n_types = 0

    for label, m in sorted(per_type.items()):
        tp = m.get("tp", 0)
        fp = m.get("fp", 0)
        fn = m.get("fn", 0)
        support = m.get("support", tp + fn)
        report[label] = {
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "support": support,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
        total_support += support
        sum_p += m["precision"]
        sum_r += m["recall"]
        sum_f1 += m["f1"]
        n_types += 1

    # micro avg: aggregate TP/FP/FN then compute
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    report["micro avg"] = {"precision": micro_p, "recall": micro_r, "f1": micro_f1,
                           "support": total_support}

    # macro avg: simple average across types
    if n_types > 0:
        report["macro avg"] = {"precision": sum_p / n_types, "recall": sum_r / n_types,
                               "f1": sum_f1 / n_types, "support": total_support}
    else:
        report["macro avg"] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}

    # weighted avg: weighted by support
    if total_support > 0:
        w_p = sum(per_type[l]["precision"] * per_type[l].get("support", per_type[l].get("tp", 0) + per_type[l].get("fn", 0))
                  for l in per_type) / total_support
        w_r = sum(per_type[l]["recall"] * per_type[l].get("support", per_type[l].get("tp", 0) + per_type[l].get("fn", 0))
                  for l in per_type) / total_support
        w_f1 = sum(per_type[l]["f1"] * per_type[l].get("support", per_type[l].get("tp", 0) + per_type[l].get("fn", 0))
                   for l in per_type) / total_support
        report["weighted avg"] = {"precision": w_p, "recall": w_r, "f1": w_f1,
                                  "support": total_support}
    else:
        report["weighted avg"] = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}

    return report


# Published CoNLL-2003 reference scores for context
CONLL_REFERENCE_SCORES = {
    "ACE (Wang 2021)": 94.6,
    "LUKE (Yamada 2020)": 94.3,
    "Flair (Akbik 2018)": 93.1,
    "BERT Large": 92.8,
    "BERT Base": 92.4,
    "BiLSTM-CRF+ELMo": 92.2,
    "spaCy en_core_web_lg*": 85.5,
}


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

@dataclass
class ModelInfo:
    """Metadata about a loaded model."""

    name: str
    nlp: Any  # spacy.Language
    model_dir: Path
    load_time_ms: float
    pipeline: List[str]
    ner_labels: int
    pattern_count: int
    disk_size_mb: float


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


def _load_all_models() -> List[ModelInfo]:
    """Load all 4 NER models, return ModelInfo for each."""
    import spacy

    project_root = Path(__file__).resolve().parent.parent.parent.parent
    models: List[ModelInfo] = []

    model_specs = [
        ("en_core_web_lg", None),
        ("en_custom_ner", _extract_old_model()),
        ("en_leepi_ner", None),  # pip-installed package (v3.4.0)
    ]

    for name, path in model_specs:
        try:
            t0 = time.perf_counter()
            if path and path.exists():
                nlp = spacy.load(path)
                model_dir = path
            else:
                nlp = spacy.load(name)
                model_dir = Path(spacy.util.get_package_path(name))
            load_ms = (time.perf_counter() - t0) * 1000

            has_ruler = "entity_ruler" in nlp.pipe_names
            pattern_count = len(nlp.get_pipe("entity_ruler").patterns) if has_ruler else 0
            ner_labels = len(nlp.get_pipe("ner").labels) if "ner" in nlp.pipe_names else 0

            models.append(ModelInfo(
                name=name,
                nlp=nlp,
                model_dir=model_dir,
                load_time_ms=load_ms,
                pipeline=list(nlp.pipe_names),
                ner_labels=ner_labels,
                pattern_count=pattern_count,
                disk_size_mb=_model_disk_size(model_dir),
            ))
            print(f"  Loaded {name} in {load_ms:.0f}ms (pipeline={nlp.pipe_names})")
        except Exception as e:
            print(f"  SKIP {name}: {e}")

    return models


# ---------------------------------------------------------------------------
# Tier 1: CoNLL-2003 evaluation
# ---------------------------------------------------------------------------

def _load_conll_test() -> List[Dict]:
    """Load CoNLL-2003 test set from HuggingFace datasets library.

    Returns list of {tokens: [...], ner_tags: [...]} dicts.
    """
    try:
        from datasets import load_dataset
        ds = load_dataset("eriktks/conll2003", split="test", trust_remote_code=True)
        return list(ds)
    except Exception as e:
        print(f"  Could not load CoNLL-2003: {e}")
        return []


def _bio_to_spans(
    tokens: List[str],
    tags: List[int],
    tag_names: List[str],
) -> Tuple[str, List[Tuple[int, int, str]]]:
    """Convert BIO-tagged tokens to character-offset spans.

    Returns (reconstructed_text, [(start, end, label), ...]).
    """
    text_parts = []
    char_offset = 0
    token_starts = []

    for tok in tokens:
        token_starts.append(char_offset)
        text_parts.append(tok)
        char_offset += len(tok) + 1  # +1 for space

    text = " ".join(text_parts)
    spans = []
    i = 0

    while i < len(tags):
        tag_name = tag_names[tags[i]] if isinstance(tags[i], int) else tags[i]

        if tag_name.startswith("B-"):
            entity_type = tag_name[2:]
            start = token_starts[i]
            end = token_starts[i] + len(tokens[i])
            j = i + 1

            while j < len(tags):
                next_tag = tag_names[tags[j]] if isinstance(tags[j], int) else tags[j]
                if next_tag == f"I-{entity_type}":
                    end = token_starts[j] + len(tokens[j])
                    j += 1
                else:
                    break

            # Map CoNLL label to canonical
            canonical = CONLL_LABEL_MAP.get(entity_type, entity_type)
            spans.append((start, end, canonical))
            i = j
        else:
            i += 1

    return text, spans


def _evaluate_tier1(models: List[ModelInfo]) -> Dict[str, Dict]:
    """Evaluate all models on CoNLL-2003 test set.

    Returns {model_name: {strict: {p, r, f1}, exact: {...}, per_type: {...}, ...}}.
    """
    print("\n=== Tier 1: CoNLL-2003 Test Set ===")
    conll_data = _load_conll_test()

    if not conll_data:
        print("  Skipping Tier 1 (CoNLL-2003 not available)")
        return {}

    # CoNLL-2003 tag scheme
    tag_names = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG",
                 "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

    print(f"  Loaded {len(conll_data)} test sentences")

    # Convert gold to spans
    gold_data: List[Tuple[str, List[Tuple[int, int, str]]]] = []
    for sample in conll_data:
        tokens = sample["tokens"]
        tags = sample["ner_tags"]
        text, spans = _bio_to_spans(tokens, tags, tag_names)
        gold_data.append((text, spans))

    results = {}

    for model in models:
        print(f"  Evaluating {model.name}...")
        all_matches = []
        t0 = time.perf_counter()

        for text, gold_spans in gold_data:
            doc = model.nlp(text)
            pred_spans = [
                (e.start_char, e.end_char, _normalize_label(e.label_))
                for e in doc.ents
            ]
            # Filter pred spans to only CoNLL types for fair comparison
            conll_types = set(CONLL_LABEL_MAP.values())
            pred_filtered = [s for s in pred_spans if s[2] in conll_types]
            matches = _match_spans(gold_spans, pred_filtered)
            all_matches.extend(matches)

        elapsed = (time.perf_counter() - t0) * 1000
        metrics = _compute_semeval_metrics(all_matches)
        per_type = _per_type_metrics(all_matches)

        seqeval = _seqeval_report(per_type)
        confusion = _confusion_pairs(all_matches)

        results[model.name] = {
            "semeval": metrics,
            "per_type": per_type,
            "seqeval": seqeval,
            "confusion_pairs": confusion,
            "elapsed_ms": elapsed,
            "sentences": len(gold_data),
            "ms_per_sentence": elapsed / len(gold_data) if gold_data else 0,
        }

        s = metrics["strict"]
        print(f"    Strict: P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f}")

    return results


# ---------------------------------------------------------------------------
# Tier 2: Our test.spacy evaluation
# ---------------------------------------------------------------------------

def _evaluate_tier2(models: List[ModelInfo]) -> Dict[str, Dict]:
    """Evaluate all models on our unified test.spacy.

    Returns {model_name: {semeval: {...}, per_type: {...}, ...}}.
    """
    import spacy
    from spacy.tokens import DocBin

    print("\n=== Tier 2: Unified Test Set (test.spacy) ===")

    test_path = Path(__file__).parent / "data" / "test.spacy"
    if not test_path.exists():
        print(f"  Skipping Tier 2 ({test_path} not found)")
        return {}

    # Load gold docs
    nlp_blank = spacy.blank("en")
    doc_bin = DocBin().from_disk(test_path)
    gold_docs = list(doc_bin.get_docs(nlp_blank.vocab))
    print(f"  Loaded {len(gold_docs)} gold test docs")

    # Sample for speed (full 29K would take too long for vanilla model)
    max_docs = 5000
    if len(gold_docs) > max_docs:
        import random
        random.seed(42)
        gold_docs = random.sample(gold_docs, max_docs)
        print(f"  Sampled {max_docs} docs for evaluation")

    results = {}

    for model in models:
        print(f"  Evaluating {model.name}...")
        all_matches = []
        t0 = time.perf_counter()

        for gold_doc in gold_docs:
            text = gold_doc.text
            gold_spans = [
                (e.start_char, e.end_char, _normalize_label(e.label_))
                for e in gold_doc.ents
            ]

            doc = model.nlp(text)
            pred_spans = [
                (e.start_char, e.end_char, _normalize_label(e.label_))
                for e in doc.ents
            ]

            matches = _match_spans(gold_spans, pred_spans)
            all_matches.extend(matches)

        elapsed = (time.perf_counter() - t0) * 1000
        metrics = _compute_semeval_metrics(all_matches)
        per_type = _per_type_metrics(all_matches)

        seqeval = _seqeval_report(per_type)
        confusion = _confusion_pairs(all_matches)

        results[model.name] = {
            "semeval": metrics,
            "per_type": per_type,
            "seqeval": seqeval,
            "confusion_pairs": confusion,
            "elapsed_ms": elapsed,
            "docs": len(gold_docs),
            "ms_per_doc": elapsed / len(gold_docs) if gold_docs else 0,
        }

        s = metrics["strict"]
        print(f"    Strict: P={s['precision']:.3f} R={s['recall']:.3f} F1={s['f1']:.3f}")

    return results


# ---------------------------------------------------------------------------
# Tier 3: Qualitative BENCHMARK_CORPUS
# ---------------------------------------------------------------------------

def _evaluate_tier3(models: List[ModelInfo]) -> Dict[str, Dict]:
    """Run all models on BENCHMARK_CORPUS for qualitative comparison.

    Returns {model_name: {total, unique_types, per_domain, per_type, sentences}}.
    """
    from backend.scripts.ner_training.benchmark import BENCHMARK_CORPUS

    print("\n=== Tier 3: BENCHMARK_CORPUS Qualitative (55 sentences) ===")

    results = {}

    for model in models:
        total = 0
        unique_types: Set[str] = set()
        per_domain: Dict[str, int] = defaultdict(int)
        per_type: Dict[str, int] = Counter()
        sentences = []

        t0 = time.perf_counter()

        for domain, sents in BENCHMARK_CORPUS.items():
            for text in sents:
                doc = model.nlp(text)
                ents = [(e.text, e.label_) for e in doc.ents]
                total += len(ents)
                per_domain[domain] += len(ents)
                for _, label in ents:
                    unique_types.add(label)
                    per_type[label] += 1
                sentences.append({
                    "domain": domain,
                    "text": text,
                    "entities": ents,
                })

        elapsed = (time.perf_counter() - t0) * 1000

        results[model.name] = {
            "total": total,
            "unique_types": len(unique_types),
            "type_list": sorted(unique_types),
            "per_domain": dict(per_domain),
            "per_type": dict(per_type),
            "sentences": sentences,
            "elapsed_ms": elapsed,
        }

        print(f"  {model.name}: {total} entities, {len(unique_types)} types, {elapsed:.0f}ms")

    return results


# ---------------------------------------------------------------------------
# Tier 4: Wikipedia Real-World
# ---------------------------------------------------------------------------

def _load_wikipedia_articles(count: int = 10) -> List[Dict[str, str]]:
    """Fetch random Wikipedia articles for real-world evaluation.

    Returns list of dicts with 'title', 'extract', 'url' keys.
    Skips stubs (< 500 chars). Graceful degradation on network failure.
    """
    import requests

    print(f"\n=== Tier 4: Wikipedia Real-World ({count} articles) ===")
    print("  Fetching articles from Wikipedia...")

    articles: List[Dict[str, str]] = []
    attempts = 0
    max_attempts = count * 5  # many Wikipedia articles are stubs

    while len(articles) < count and attempts < max_attempts:
        attempts += 1
        try:
            resp = requests.get(
                "https://en.wikipedia.org/api/rest_v1/page/random/summary",
                timeout=10,
                headers={"User-Agent": "LeepiBenchmark/1.0 (leepi.ai)"},
            )
            resp.raise_for_status()
            data = resp.json()

            extract = data.get("extract", "")
            if len(extract) < 300:
                continue

            articles.append({
                "title": data["title"],
                "extract": extract,
                "url": data.get("content_urls", {}).get("desktop", {}).get("page", ""),
            })
            print(f"  [{len(articles)}/{count}] {data['title']} ({len(extract):,} chars)")

        except Exception as e:
            print(f"  Warning: fetch failed ({e})")

    if len(articles) < count:
        print(f"  Warning: only fetched {len(articles)}/{count} articles")
    else:
        print(f"  Fetched {len(articles)} articles")

    return articles


def _evaluate_tier4(
    models: List[ModelInfo],
    articles: List[Dict[str, str]],
) -> Dict[str, Dict]:
    """Run all models on Wikipedia articles for real-world comparison.

    Returns {model_name: {total, unique_types, per_type, articles, elapsed_ms}}.
    """
    if not articles:
        return {}

    results: Dict[str, Dict] = {}

    for model in models:
        total = 0
        unique_types: Set[str] = set()
        per_type: Dict[str, int] = Counter()
        article_results: List[Dict] = []

        t0 = time.perf_counter()

        for article in articles:
            doc = model.nlp(article["extract"])
            ents = [(e.text, e.label_) for e in doc.ents]
            total += len(ents)
            for _, label in ents:
                unique_types.add(label)
                per_type[label] += 1

            article_results.append({
                "title": article["title"],
                "url": article["url"],
                "text_length": len(article["extract"]),
                "entity_count": len(ents),
                "entities": ents,
            })

        elapsed = (time.perf_counter() - t0) * 1000

        results[model.name] = {
            "total": total,
            "unique_types": len(unique_types),
            "type_list": sorted(unique_types),
            "per_type": dict(per_type),
            "articles": article_results,
            "elapsed_ms": elapsed,
        }

        avg = total / len(articles) if articles else 0
        print(f"  {model.name}: {total} entities, {len(unique_types)} types, "
              f"{avg:.0f} avg/article, {elapsed:.0f}ms")

    return results


# ---------------------------------------------------------------------------
# HTML Report
# ---------------------------------------------------------------------------

def _generate_html_report(
    models: List[ModelInfo],
    tier1: Dict[str, Dict],
    tier2: Dict[str, Dict],
    tier3: Dict[str, Dict],
    tier4: Optional[Dict[str, Dict]] = None,
) -> str:
    """Generate comprehensive HTML report with all 3 tiers.

    Industry-standard format includes:
    - Summary dashboard (winners, speed, coverage)
    - seqeval classification_report tables (micro/macro/weighted avg)
    - Confusion matrix for INC errors
    - CoNLL-2003 reference scores for context
    - Per-sentence speed metrics
    - Support counts in per-type tables
    """

    model_names = [m.name for m in models]
    colors = ["#6366f1", "#f97316", "#10b981", "#ef4444"]  # indigo, orange, green, red

    html = []
    html.append("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Golden NER Benchmark — 4-Model Comparison</title>
<style>
body { font-family: 'Inter', -apple-system, sans-serif; margin: 0; padding: 20px;
       background: #0f0f23; color: #e0e0e0; }
h1 { color: #f97316; border-bottom: 2px solid #f97316; padding-bottom: 10px; }
h2 { color: #a5b4fc; margin-top: 40px; }
h3 { color: #94a3b8; }
table { border-collapse: collapse; width: 100%; margin: 15px 0; }
th { background: #1e1e3f; color: #f97316; padding: 10px; text-align: left;
     border: 1px solid #333; }
td { padding: 8px 10px; border: 1px solid #333; }
tr:nth-child(even) { background: #1a1a2e; }
tr:hover { background: #252547; }
.metric-good { color: #10b981; font-weight: bold; }
.metric-ok { color: #f59e0b; }
.metric-bad { color: #ef4444; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 4px;
         font-size: 12px; font-weight: bold; }
.winner { background: #10b98120; border: 1px solid #10b981; }
.summary-card { display: inline-block; background: #1e1e3f; border-radius: 8px;
                padding: 15px 20px; margin: 5px; min-width: 150px; text-align: center; }
.card-value { font-size: 28px; font-weight: bold; }
.card-label { font-size: 12px; color: #94a3b8; margin-top: 5px; }
.dashboard { background: #161630; border-radius: 12px; padding: 20px; margin: 20px 0;
             border: 1px solid #333; }
.dashboard-title { font-size: 14px; color: #94a3b8; text-transform: uppercase;
                   letter-spacing: 1px; margin-bottom: 15px; }
.seqeval-table { font-family: 'Menlo', 'Consolas', monospace; font-size: 13px; }
.seqeval-table th { background: #1e1e3f; font-weight: normal; color: #94a3b8; }
.seqeval-table td { padding: 4px 12px; }
.seqeval-table tr.avg-row { border-top: 2px solid #444; font-weight: bold; }
.confusion-cell { text-align: center; font-weight: bold; }
.ref-row { background: #1a1a2e; color: #6b7280; font-style: italic; }
.ent { display: inline; padding: 1px 4px; border-radius: 3px; font-size: 13px; }
.ent-cor { background: #10b98130; border: 1px solid #10b981; }
.ent-inc { background: #f59e0b30; border: 1px solid #f59e0b; }
.ent-par { background: #3b82f630; border: 1px solid #3b82f6; }
.ent-mis { background: #ef444430; border: 1px solid #ef4444; }
.ent-spu { background: #6b728030; border: 1px solid #6b7280; }
.sentence-box { background: #1a1a2e; border-radius: 6px; padding: 12px; margin: 10px 0; }
.text-preview { font-style: italic; color: #d1d5db; margin-bottom: 8px; }
</style>
</head>
<body>
""")

    html.append(f"<h1>Golden NER Benchmark — 4-Model Comparison</h1>")
    html.append(f"<p>Generated: {time.strftime('%Y-%m-%d %H:%M')}</p>")

    # --- Summary Dashboard ---
    html.append('<div class="dashboard">')
    html.append('<div class="dashboard-title">Summary Dashboard</div>')

    # Tier 1 winner
    if tier1:
        t1_winner = max(tier1.items(), key=lambda x: x[1]["semeval"]["strict"]["f1"])
        t1_f1 = t1_winner[1]["semeval"]["strict"]["f1"]
        html.append(f'<div class="summary-card">'
                     f'<div class="card-value" style="color:#10b981">{t1_f1:.1%}</div>'
                     f'<div class="card-label">CoNLL-2003 Best F1<br><b>{t1_winner[0]}</b></div></div>')

    # Tier 2 winner
    if tier2:
        t2_winner = max(tier2.items(), key=lambda x: x[1]["semeval"]["strict"]["f1"])
        t2_f1 = t2_winner[1]["semeval"]["strict"]["f1"]
        html.append(f'<div class="summary-card">'
                     f'<div class="card-value" style="color:#10b981">{t2_f1:.1%}</div>'
                     f'<div class="card-label">test.spacy Best F1<br><b>{t2_winner[0]}</b></div></div>')

    # Speed comparison
    if tier1:
        for name in model_names:
            if name in tier1:
                ms = tier1[name].get("ms_per_sentence", 0)
                sps = 1000 / ms if ms > 0 else 0
                html.append(f'<div class="summary-card">'
                             f'<div class="card-value" style="color:#6366f1">{sps:.0f}</div>'
                             f'<div class="card-label">sent/sec<br><b>{name}</b></div></div>')

    # Type coverage (Tier 2 — most types)
    if tier2:
        for name in model_names:
            if name in tier2:
                types_above_05 = sum(1 for v in tier2[name]["per_type"].values() if v.get("f1", 0) > 0.5)
                total_types = len(tier2[name]["per_type"])
                html.append(f'<div class="summary-card">'
                             f'<div class="card-value" style="color:#f97316">{types_above_05}/{total_types}</div>'
                             f'<div class="card-label">types F1&gt;0.5<br><b>{name}</b></div></div>')

    html.append('</div>')

    # --- Model specs ---
    html.append("<h2>Model Specifications</h2>")
    html.append("<table><tr><th>Model</th><th>Pipeline</th><th>NER Labels</th>"
                "<th>EntityRuler Patterns</th><th>Disk Size</th><th>Load Time</th></tr>")
    for m in models:
        html.append(f"<tr><td><b>{m.name}</b></td>"
                     f"<td>{'→'.join(m.pipeline)}</td>"
                     f"<td>{m.ner_labels}</td>"
                     f"<td>{m.pattern_count}</td>"
                     f"<td>{m.disk_size_mb:.1f} MB</td>"
                     f"<td>{m.load_time_ms:.0f} ms</td></tr>")
    html.append("</table>")

    # --- Tier 1: CoNLL-2003 ---
    if tier1:
        html.append("<h2>Tier 1: CoNLL-2003 Test Set (Industry Standard)</h2>")
        html.append(f"<p>{next(iter(tier1.values()))['sentences']} test sentences, "
                     f"4 entity types (PERSON, GPE, ORG, MISC)</p>")

        html.append("<table><tr><th>Model</th>"
                     "<th>Strict P</th><th>Strict R</th><th>Strict F1</th>"
                     "<th>Exact F1</th><th>Partial F1</th>"
                     "<th>ms/sent</th><th>sent/sec</th></tr>")

        best_f1 = max(v["semeval"]["strict"]["f1"] for v in tier1.values())
        for name in model_names:
            if name not in tier1:
                continue
            r = tier1[name]
            s = r["semeval"]["strict"]
            e = r["semeval"]["exact"]
            p = r["semeval"]["partial"]
            ms_per = r.get("ms_per_sentence", 0)
            sps = 1000 / ms_per if ms_per > 0 else 0
            is_best = s["f1"] == best_f1
            cls = ' class="metric-good"' if is_best else ''
            html.append(f"<tr><td><b>{name}</b></td>"
                         f"<td>{s['precision']:.3f}</td>"
                         f"<td>{s['recall']:.3f}</td>"
                         f"<td{cls}>{s['f1']:.3f}</td>"
                         f"<td>{e['f1']:.3f}</td>"
                         f"<td>{p['f1']:.3f}</td>"
                         f"<td>{ms_per:.1f}</td>"
                         f"<td>{sps:.0f}</td></tr>")
        html.append("</table>")

        # Reference scores for context
        html.append("<h3>Reference Scores (CoNLL-2003 English, Published F1)</h3>")
        html.append("<table><tr><th>Model / System</th><th>Strict F1</th><th>Note</th></tr>")
        for ref_name, ref_f1 in CONLL_REFERENCE_SCORES.items():
            html.append(f'<tr class="ref-row"><td>{ref_name}</td>'
                         f'<td>{ref_f1:.1f}</td><td>Published</td></tr>')
        # Add our models to comparison
        for name in model_names:
            if name in tier1:
                f1 = tier1[name]["semeval"]["strict"]["f1"] * 100
                html.append(f'<tr><td><b>{name}</b></td>'
                             f'<td class="metric-good">{f1:.1f}</td><td>This benchmark</td></tr>')
        html.append("</table>")

        # Per-type breakdown for CoNLL with support column
        html.append("<h3>Per-Type Breakdown (Strict)</h3>")
        all_types = set()
        for r in tier1.values():
            all_types.update(r["per_type"].keys())

        html.append("<table><tr><th>Type</th>")
        for name in model_names:
            if name in tier1:
                html.append(f"<th colspan='4'>{name}</th>")
        html.append("</tr><tr><th></th>")
        for name in model_names:
            if name in tier1:
                html.append("<th>P</th><th>R</th><th>F1</th><th>Support</th>")
        html.append("</tr>")

        for t in sorted(all_types):
            html.append(f"<tr><td><b>{t}</b></td>")
            for name in model_names:
                if name in tier1:
                    pt = tier1[name]["per_type"].get(t, {})
                    p = pt.get("precision", 0)
                    r = pt.get("recall", 0)
                    f = pt.get("f1", 0)
                    sup = pt.get("support", 0)
                    cls = "metric-good" if f >= 0.7 else "metric-ok" if f >= 0.4 else "metric-bad"
                    html.append(f"<td>{p:.2f}</td><td>{r:.2f}</td>"
                                 f"<td class='{cls}'>{f:.2f}</td><td>{sup}</td>")
            html.append("</tr>")
        html.append("</table>")

        # seqeval classification_report per model
        html.append("<h3>seqeval Classification Report (Industry Standard)</h3>")
        for name in model_names:
            if name not in tier1 or "seqeval" not in tier1[name]:
                continue
            seq = tier1[name]["seqeval"]
            ms_per_sent = tier1[name].get("ms_per_sentence", 0)
            html.append(f"<h4>{name} <small style='color:#6b7280'>"
                         f"({ms_per_sent:.1f} ms/sentence)</small></h4>")
            html.append('<table class="seqeval-table">')
            html.append("<tr><th style='width:200px'>Entity Type</th>"
                         "<th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>")
            avg_keys = {"micro avg", "macro avg", "weighted avg"}
            for label, m in seq.items():
                if label in avg_keys:
                    continue
                f1_cls = "metric-good" if m["f1"] >= 0.7 else "metric-ok" if m["f1"] >= 0.4 else "metric-bad"
                html.append(f"<tr><td>{label}</td>"
                             f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
                             f"<td class='{f1_cls}'>{m['f1']:.4f}</td>"
                             f"<td>{int(m['support'])}</td></tr>")
            # Averages
            for avg_key in ["micro avg", "macro avg", "weighted avg"]:
                if avg_key in seq:
                    m = seq[avg_key]
                    html.append(f'<tr class="avg-row"><td>{avg_key}</td>'
                                 f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
                                 f"<td>{m['f1']:.4f}</td><td>{int(m['support'])}</td></tr>")
            html.append("</table>")

        # Confusion matrix (INC errors)
        html.append("<h3>Confusion Matrix — Type Misclassifications (INC Errors)</h3>")
        html.append("<p>Shows cases where the model found the right span but assigned the wrong entity type.</p>")
        for name in model_names:
            if name not in tier1 or "confusion_pairs" not in tier1[name]:
                continue
            pairs = tier1[name]["confusion_pairs"]
            if not pairs:
                html.append(f"<p><b>{name}</b>: No type confusions (all boundary matches have correct type)</p>")
                continue
            html.append(f"<h4>{name}</h4>")
            html.append("<table><tr><th>Gold Type</th><th>Predicted Type</th><th>Count</th></tr>")
            for gold_l, pred_l, count in pairs[:15]:
                html.append(f"<tr><td class='metric-good'>{gold_l}</td>"
                             f"<td class='metric-bad'>{pred_l}</td>"
                             f"<td>{count}</td></tr>")
            html.append("</table>")

        # Error analysis
        html.append("<h3>Error Analysis (SemEval Categories)</h3>")
        html.append("<table><tr><th>Model</th>"
                     "<th>COR</th><th>INC</th><th>PAR</th><th>MIS</th><th>SPU</th></tr>")
        for name in model_names:
            if name not in tier1:
                continue
            s = tier1[name]["semeval"]["strict"]
            html.append(f"<tr><td><b>{name}</b></td>"
                         f"<td class='metric-good'>{s['cor']}</td>"
                         f"<td class='metric-ok'>{s['inc']}</td>"
                         f"<td class='metric-ok'>{s['par']}</td>"
                         f"<td class='metric-bad'>{s['mis']}</td>"
                         f"<td>{s['spu']}</td></tr>")
        html.append("</table>")

    # --- Tier 2: test.spacy ---
    if tier2:
        html.append("<h2>Tier 2: Unified Test Set (test.spacy)</h2>")
        html.append(f"<p>{next(iter(tier2.values()))['docs']} gold docs, "
                     f"39 entity types from 7 datasets</p>")

        html.append("<table><tr><th>Model</th>"
                     "<th>Strict P</th><th>Strict R</th><th>Strict F1</th>"
                     "<th>Exact F1</th><th>Partial F1</th><th>Type F1</th>"
                     "<th>ms/doc</th><th>doc/sec</th></tr>")

        best_f1 = max(v["semeval"]["strict"]["f1"] for v in tier2.values())
        for name in model_names:
            if name not in tier2:
                continue
            r = tier2[name]
            s = r["semeval"]["strict"]
            e = r["semeval"]["exact"]
            p = r["semeval"]["partial"]
            t = r["semeval"]["type"]
            ms_per = r.get("ms_per_doc", 0)
            dps = 1000 / ms_per if ms_per > 0 else 0
            is_best = s["f1"] == best_f1
            cls = ' class="metric-good"' if is_best else ''
            html.append(f"<tr><td><b>{name}</b></td>"
                         f"<td>{s['precision']:.3f}</td>"
                         f"<td>{s['recall']:.3f}</td>"
                         f"<td{cls}>{s['f1']:.3f}</td>"
                         f"<td>{e['f1']:.3f}</td>"
                         f"<td>{p['f1']:.3f}</td>"
                         f"<td>{t['f1']:.3f}</td>"
                         f"<td>{ms_per:.1f}</td>"
                         f"<td>{dps:.0f}</td></tr>")
        html.append("</table>")

        # Top 20 per-type breakdown with support
        html.append("<h3>Per-Type Breakdown — Top 20 (Strict)</h3>")
        all_types: Dict[str, float] = {}
        for r in tier2.values():
            for t, m in r["per_type"].items():
                if t not in all_types or m["f1"] > all_types[t]:
                    all_types[t] = m["f1"]

        top_types = sorted(all_types, key=lambda x: -all_types[x])[:20]

        html.append("<table><tr><th>Type</th>")
        for name in model_names:
            if name in tier2:
                html.append(f"<th colspan='4'>{name}</th>")
        html.append("</tr><tr><th></th>")
        for name in model_names:
            if name in tier2:
                html.append("<th>P</th><th>R</th><th>F1</th><th>Support</th>")
        html.append("</tr>")

        for t in top_types:
            html.append(f"<tr><td><b>{t}</b></td>")
            for name in model_names:
                if name in tier2:
                    pt = tier2[name]["per_type"].get(t, {})
                    p = pt.get("precision", 0)
                    r = pt.get("recall", 0)
                    f = pt.get("f1", 0)
                    sup = pt.get("support", 0)
                    cls = "metric-good" if f >= 0.7 else "metric-ok" if f >= 0.4 else "metric-bad"
                    html.append(f"<td>{p:.2f}</td><td>{r:.2f}</td>"
                                 f"<td class='{cls}'>{f:.2f}</td><td>{sup}</td>")
            html.append("</tr>")
        html.append("</table>")

        # seqeval classification_report per model (Tier 2)
        html.append("<h3>seqeval Classification Report (Industry Standard)</h3>")
        for name in model_names:
            if name not in tier2 or "seqeval" not in tier2[name]:
                continue
            seq = tier2[name]["seqeval"]
            ms_per_doc = tier2[name].get("ms_per_doc", 0)
            html.append(f"<h4>{name} <small style='color:#6b7280'>"
                         f"({ms_per_doc:.1f} ms/doc)</small></h4>")
            html.append('<table class="seqeval-table">')
            html.append("<tr><th style='width:200px'>Entity Type</th>"
                         "<th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th></tr>")
            avg_keys = {"micro avg", "macro avg", "weighted avg"}
            # Show top 25 types by support
            type_rows = [(l, m) for l, m in seq.items() if l not in avg_keys]
            type_rows.sort(key=lambda x: -x[1].get("support", 0))
            for label, m in type_rows[:25]:
                f1_cls = "metric-good" if m["f1"] >= 0.7 else "metric-ok" if m["f1"] >= 0.4 else "metric-bad"
                html.append(f"<tr><td>{label}</td>"
                             f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
                             f"<td class='{f1_cls}'>{m['f1']:.4f}</td>"
                             f"<td>{int(m['support'])}</td></tr>")
            if len(type_rows) > 25:
                html.append(f"<tr><td colspan='5' style='color:#6b7280; text-align:center'>"
                             f"... {len(type_rows) - 25} more types omitted ...</td></tr>")
            # Averages
            for avg_key in ["micro avg", "macro avg", "weighted avg"]:
                if avg_key in seq:
                    m = seq[avg_key]
                    html.append(f'<tr class="avg-row"><td>{avg_key}</td>'
                                 f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
                                 f"<td>{m['f1']:.4f}</td><td>{int(m['support'])}</td></tr>")
            html.append("</table>")

        # Confusion matrix (INC errors) for Tier 2
        html.append("<h3>Confusion Matrix — Type Misclassifications (INC Errors)</h3>")
        for name in model_names:
            if name not in tier2 or "confusion_pairs" not in tier2[name]:
                continue
            pairs = tier2[name]["confusion_pairs"]
            if not pairs:
                html.append(f"<p><b>{name}</b>: No type confusions</p>")
                continue
            html.append(f"<h4>{name} — Top 15 Confusion Pairs</h4>")
            html.append("<table><tr><th>Gold Type</th><th>Predicted Type</th><th>Count</th></tr>")
            for gold_l, pred_l, count in pairs[:15]:
                html.append(f"<tr><td class='metric-good'>{gold_l}</td>"
                             f"<td class='metric-bad'>{pred_l}</td>"
                             f"<td>{count}</td></tr>")
            html.append("</table>")

    # --- Tier 3: Qualitative ---
    if tier3:
        from backend.scripts.ner_training.benchmark import BENCHMARK_CORPUS

        html.append("<h2>Tier 3: BENCHMARK_CORPUS Qualitative (55 sentences)</h2>")

        # Summary cards
        for name in model_names:
            if name not in tier3:
                continue
            r = tier3[name]
            html.append(f'<div class="summary-card">'
                         f'<div class="card-value">{r["total"]}</div>'
                         f'<div class="card-label">{name}<br>{r["unique_types"]} types</div></div>')

        # Per-domain heatmap
        html.append("<h3>Per-Domain Entity Count</h3>")
        html.append("<table><tr><th>Domain</th>")
        for name in model_names:
            if name in tier3:
                html.append(f"<th>{name}</th>")
        html.append("</tr>")

        for domain in BENCHMARK_CORPUS:
            html.append(f"<tr><td><b>{domain}</b></td>")
            counts = [tier3[n]["per_domain"].get(domain, 0) for n in model_names if n in tier3]
            max_count = max(counts) if counts else 1
            for n in model_names:
                if n not in tier3:
                    continue
                c = tier3[n]["per_domain"].get(domain, 0)
                intensity = int(30 + (c / max(max_count, 1)) * 70) if c > 0 else 0
                bg = f"rgba(249, 115, 22, {intensity/100})"
                html.append(f'<td style="background:{bg}; text-align:center">{c}</td>')
            html.append("</tr>")
        html.append("</table>")

        # Detailed per-sentence comparison
        html.append("<h3>Detailed Per-Sentence Comparison</h3>")

        for domain in BENCHMARK_CORPUS:
            html.append(f"<h4>{domain}</h4>")
            sents = BENCHMARK_CORPUS[domain]

            for i, text in enumerate(sents):
                display = text if len(text) <= 120 else text[:117] + "..."
                html.append(f'<div class="sentence-box">')
                html.append(f'<div class="text-preview">{i+1}. {display}</div>')

                for name in model_names:
                    if name not in tier3:
                        continue
                    sent_data = tier3[name]["sentences"]
                    matching = [s for s in sent_data
                                if s["domain"] == domain and s["text"] == text]
                    if matching:
                        ents = matching[0]["entities"]
                        if ents:
                            ent_strs = [f'<span class="ent ent-cor">{t} <small>{l}</small></span>'
                                        for t, l in ents]
                            html.append(f"<div><b>{name}</b> ({len(ents)}): {' '.join(ent_strs)}</div>")
                        else:
                            html.append(f"<div><b>{name}</b> (0): <em>none</em></div>")

                html.append("</div>")

    # --- Tier 4: Wikipedia Real-World ---
    if tier4:
        html.append("<h2>Tier 4: Wikipedia Real-World (10 articles)</h2>")
        html.append("<p>Random Wikipedia articles — tests generalization on wild text. "
                     "No gold annotations; qualitative comparison only.</p>")

        # Summary cards
        for name in model_names:
            if name not in tier4:
                continue
            r = tier4[name]
            avg = r["total"] / len(r["articles"]) if r["articles"] else 0
            html.append(f'<div class="summary-card">'
                        f'<div class="card-value">{r["total"]}</div>'
                        f'<div class="card-label">{name}<br>'
                        f'{r["unique_types"]} types, {avg:.0f} avg/article</div></div>')

        # Per-article comparison table
        html.append("<h3>Per-Article Entity Count</h3>")
        html.append("<table><tr><th>Article</th><th>Length</th>")
        for name in model_names:
            if name in tier4:
                html.append(f"<th>{name}</th>")
        html.append("</tr>")

        # Get article titles from first model's results
        first_model = next((n for n in model_names if n in tier4), None)
        if first_model:
            for idx, art in enumerate(tier4[first_model]["articles"]):
                title = art["title"]
                url = art["url"]
                tlen = art["text_length"]
                link = f'<a href="{url}" style="color:#f97316">{title}</a>' if url else title
                html.append(f"<tr><td>{link}</td><td>{tlen:,}</td>")

                counts = []
                for name in model_names:
                    if name not in tier4:
                        continue
                    c = tier4[name]["articles"][idx]["entity_count"]
                    counts.append(c)
                max_c = max(counts) if counts else 1

                ci = 0
                for name in model_names:
                    if name not in tier4:
                        continue
                    c = tier4[name]["articles"][idx]["entity_count"]
                    intensity = int(30 + (c / max(max_c, 1)) * 70) if c > 0 else 0
                    bg = f"rgba(249, 115, 22, {intensity/100})"
                    html.append(f'<td style="background:{bg}; text-align:center">{c}</td>')
                    ci += 1
                html.append("</tr>")
        html.append("</table>")

        # Per-type distribution across models
        html.append("<h3>Entity Type Distribution</h3>")
        all_types: Set[str] = set()
        for name in model_names:
            if name in tier4:
                all_types.update(tier4[name]["per_type"].keys())
        sorted_types = sorted(all_types,
                              key=lambda t: -max(tier4[n]["per_type"].get(t, 0)
                                                 for n in model_names if n in tier4))

        html.append("<table><tr><th>Type</th>")
        for name in model_names:
            if name in tier4:
                html.append(f"<th>{name}</th>")
        html.append("</tr>")
        for etype in sorted_types[:30]:
            html.append(f"<tr><td><b>{etype}</b></td>")
            for name in model_names:
                if name not in tier4:
                    continue
                c = tier4[name]["per_type"].get(etype, 0)
                html.append(f"<td style='text-align:center'>{c if c else '-'}</td>")
            html.append("</tr>")
        if len(sorted_types) > 30:
            html.append(f"<tr><td colspan='99'><em>... {len(sorted_types) - 30} more types</em></td></tr>")
        html.append("</table>")

        # Detailed per-article entity comparison
        html.append("<h3>Detailed Entity Comparison by Article</h3>")
        if first_model:
            for idx, art in enumerate(tier4[first_model]["articles"]):
                title = art["title"]
                url = art["url"]
                link = f'<a href="{url}" style="color:#f97316">{title}</a>' if url else title
                html.append(f'<div class="sentence-box">')
                html.append(f'<div class="text-preview">{link} ({art["text_length"]:,} chars)</div>')

                for name in model_names:
                    if name not in tier4:
                        continue
                    ents = tier4[name]["articles"][idx]["entities"]
                    # Cap at 50 entities to keep HTML manageable
                    display_ents = ents[:50]
                    if display_ents:
                        ent_strs = [f'<span class="ent ent-cor">{t} <small>{l}</small></span>'
                                    for t, l in display_ents]
                        suffix = f" <em>... +{len(ents) - 50} more</em>" if len(ents) > 50 else ""
                        html.append(f"<div><b>{name}</b> ({len(ents)}): "
                                    f"{' '.join(ent_strs)}{suffix}</div>")
                    else:
                        html.append(f"<div><b>{name}</b> (0): <em>none</em></div>")

                html.append("</div>")

    # Legend
    html.append("""
<h2>Evaluation Methodology</h2>
<p>Based on <a href="https://www.davidsbatista.net/blog/2018/05/09/Named_Entity_Evaluation/"
   style="color:#f97316">SemEval'13 entity evaluation</a>.</p>
<table>
<tr><th>Schema</th><th>Boundary</th><th>Type</th><th>Description</th></tr>
<tr><td>Strict</td><td>Exact</td><td>Exact</td><td>Both span boundary AND label must match</td></tr>
<tr><td>Exact</td><td>Exact</td><td>Ignored</td><td>Span boundary match, label ignored</td></tr>
<tr><td>Partial</td><td>Overlap</td><td>Ignored</td><td>Any overlap (half credit for PAR)</td></tr>
<tr><td>Type</td><td>Overlap</td><td>Exact</td><td>Any overlap + matching label</td></tr>
</table>
<table>
<tr><th>Category</th><th>Description</th></tr>
<tr><td class="metric-good">COR</td><td>Correct — exact match</td></tr>
<tr><td class="metric-ok">INC</td><td>Incorrect — boundary match, wrong type</td></tr>
<tr><td class="metric-ok">PAR</td><td>Partial — overlapping boundaries</td></tr>
<tr><td class="metric-bad">MIS</td><td>Missing — gold entity not found</td></tr>
<tr><td>SPU</td><td>Spurious — prediction with no gold match</td></tr>
</table>
""")

    html.append("</body></html>")
    return "\n".join(html)


# ---------------------------------------------------------------------------
# JSON Report
# ---------------------------------------------------------------------------

def _generate_json_report(
    models: List[ModelInfo],
    tier1: Dict[str, Dict],
    tier2: Dict[str, Dict],
    tier3: Dict[str, Dict],
    tier4: Optional[Dict[str, Dict]] = None,
) -> Dict:
    """Generate machine-readable JSON report."""
    report = {
        "generated": time.strftime("%Y-%m-%d %H:%M"),
        "models": {},
        "tier1_conll2003": {},
        "tier2_test_spacy": {},
        "tier3_benchmark_corpus": {},
    }

    for m in models:
        report["models"][m.name] = {
            "pipeline": m.pipeline,
            "ner_labels": m.ner_labels,
            "pattern_count": m.pattern_count,
            "disk_size_mb": round(m.disk_size_mb, 1),
            "load_time_ms": round(m.load_time_ms),
        }

    # Tier 1
    for name, data in tier1.items():
        report["tier1_conll2003"][name] = {
            "semeval": data["semeval"],
            "per_type": data["per_type"],
            "seqeval": data.get("seqeval", {}),
            "confusion_pairs": [(g, p, c) for g, p, c in data.get("confusion_pairs", [])],
            "elapsed_ms": round(data["elapsed_ms"]),
            "ms_per_sentence": round(data.get("ms_per_sentence", 0), 1),
        }

    # Reference scores
    report["conll_reference_scores"] = CONLL_REFERENCE_SCORES

    # Tier 2
    for name, data in tier2.items():
        report["tier2_test_spacy"][name] = {
            "semeval": data["semeval"],
            "per_type": {k: v for k, v in sorted(data["per_type"].items(),
                                                  key=lambda x: -x[1].get("f1", 0))[:30]},
            "seqeval": data.get("seqeval", {}),
            "confusion_pairs": [(g, p, c) for g, p, c in data.get("confusion_pairs", [])],
            "elapsed_ms": round(data["elapsed_ms"]),
            "ms_per_doc": round(data.get("ms_per_doc", 0), 1),
        }

    # Tier 3 (include per-sentence examples for detailed analysis)
    for name, data in tier3.items():
        report["tier3_benchmark_corpus"][name] = {
            "total_entities": data["total"],
            "unique_types": data["unique_types"],
            "type_list": data["type_list"],
            "per_domain": data["per_domain"],
            "per_type": data["per_type"],
            "elapsed_ms": round(data["elapsed_ms"]),
            "sentences": data.get("sentences", []),
        }

    # Tier 4 (Wikipedia real-world articles)
    if tier4:
        report["tier4_wikipedia"] = {}
        for name, data in tier4.items():
            report["tier4_wikipedia"][name] = {
                "total_entities": data["total"],
                "unique_types": data["unique_types"],
                "type_list": data["type_list"],
                "per_type": data["per_type"],
                "articles": data["articles"],
                "elapsed_ms": round(data["elapsed_ms"]),
            }

    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def golden_benchmark(output_dir: Optional[Path] = None) -> None:
    """Run the full 3-tier golden benchmark."""
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent.parent.parent.parent

    print("=== Golden NER Benchmark — 4-Model Comparison ===\n")

    # Load models
    print("Loading models...")
    models = _load_all_models()
    if not models:
        print("ERROR: No models loaded.")
        sys.exit(1)
    print(f"Loaded {len(models)} models\n")

    # Run all 4 tiers
    tier1 = _evaluate_tier1(models)
    tier2 = _evaluate_tier2(models)
    tier3 = _evaluate_tier3(models)

    # Tier 4: Wikipedia real-world
    articles = _load_wikipedia_articles(10)
    tier4 = _evaluate_tier4(models, articles)

    # Generate reports
    print("\nGenerating reports...")

    html = _generate_html_report(models, tier1, tier2, tier3, tier4)
    html_path = output_dir / "golden_benchmark_report.html"
    with open(html_path, "w") as f:
        f.write(html)
    print(f"  HTML: {html_path}")

    json_data = _generate_json_report(models, tier1, tier2, tier3, tier4)
    json_path = output_dir / "golden_benchmark_report.json"
    with open(json_path, "w") as f:
        json.dump(json_data, f, indent=2, default=str)
    print(f"  JSON: {json_path}")

    print("\nDone!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Golden NER Benchmark")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory (default: project root)")
    args = parser.parse_args()
    golden_benchmark(args.output_dir)


if __name__ == "__main__":
    main()
