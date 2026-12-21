"""
Evaluate en_leepi_ner model with per-type comparison against vanilla baseline.

Standard reporting format: side-by-side per-entity-type comparison showing
Vanilla F1 vs Trained F1 with delta, sorted by trained F1 descending.

Includes automated verification:
- Golden smoke test: 20 real-world sentences, ~75 must-find entity checks
- Benchmark gate: hard thresholds on test.spacy (core recall, F1, FPs, etc.)

Usage:
    # Full eval with comparison + verification (standard)
    python -m backend.scripts.ner_training.evaluate \
        --model backend/models/en_leepi_ner/model-best \
        --baseline en_core_web_lg

    # Smoke test only (quick, no test.spacy needed)
    python -m backend.scripts.ner_training.evaluate \
        --model backend/models/en_leepi_ner/model-best \
        --smoke-only

    # Single model eval (legacy, no comparison)
    python -m backend.scripts.ner_training.evaluate \
        --model backend/models/en_leepi_ner/model-best \
        --no-baseline
"""

import argparse
import json
import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPT_DIR = Path(__file__).parent
DEFAULT_MODEL = SCRIPT_DIR.parent.parent / "models" / "en_leepi_ner" / "model-best"
DEFAULT_TEST = SCRIPT_DIR / "data" / "test.spacy"
DEFAULT_BASELINE = "en_core_web_lg"

# Core types (OntoNotes UPPERCASE)
CORE_TYPES = {
    "PERSON", "ORG", "GPE", "DATE", "TIME", "MONEY", "PERCENT", "CARDINAL",
    "ORDINAL", "QUANTITY", "LANGUAGE", "NORP", "FAC", "EVENT", "WORK_OF_ART",
    "LAW", "PRODUCT", "LOC", "MISC",
}

# ---------------------------------------------------------------------------
# Golden Smoke Test — 20 sentences, ~75 must-find checks across 7 verticals
# ---------------------------------------------------------------------------
# must_find: (text_substring, expected_label) — both must match
#   If expected_label is None, any label is OK (same as must_find_any_label)
# must_find_any_label: text must appear as SOME entity, any label acceptable

GOLDEN_SMOKE_TESTS = [
    # ── FINANCE (3 sentences) ──
    {
        "text": "Apple Inc. reported revenue of $94.8 billion for Q3 2024, with "
                "earnings per share of $1.26 and a price-to-earnings ratio of "
                "28.5. The company declared a quarterly dividend of $0.25 per "
                "share payable on August 15, 2024.",
        "must_find": [
            ("Apple Inc.", "ORG"),
            ("Q3 2024", "DATE"),
            ("August 15, 2024", "DATE"),
        ],
        "must_find_any_label": ["$94.8 billion", "$1.26", "$0.25"],
    },
    {
        "text": "Tesla's market capitalization exceeded $800 billion in January "
                "2025. Elon Musk holds approximately 13% of the company. The "
                "stock traded at $248.50 on the NYSE.",
        "must_find": [
            ("Tesla", "ORG"),
            ("January 2025", "DATE"),
            ("Elon Musk", "PERSON"),
            ("NYSE", "ORG"),
        ],
        "must_find_any_label": ["$800 billion", "13%", "$248.50"],
    },
    {
        "text": "Goldman Sachs reported net income of $2.9 billion for fiscal "
                "year 2023. The return on equity was 10.2%, down from 14.8% the "
                "previous year.",
        "must_find": [
            ("Goldman Sachs", "ORG"),
            ("2023", "DATE"),
        ],
        "must_find_any_label": ["$2.9 billion", "10.2%", "14.8%"],
    },

    # ── LEGAL + INDIA (3 sentences) ──
    {
        "text": "In State of Maharashtra v. Prakash Daulat Pawar, the Supreme "
                "Court of India, presided by Justice D.Y. Chandrachud, upheld "
                "the conviction under Section 302 of the Indian Penal Code, 1860.",
        "must_find": [],
        "must_find_any_label": [
            "Supreme Court of India",
            "D.Y. Chandrachud",
            "Section 302",
            "Indian Penal Code",
        ],
    },
    {
        "text": "The Delhi High Court ruled on March 15, 2024 that the "
                "Information Technology Act, 2000 applies to cryptocurrency "
                "exchanges operating in India. Justice Prathiba M. Singh "
                "delivered the verdict.",
        "must_find": [
            ("March 15, 2024", "DATE"),
        ],
        "must_find_any_label": [
            "Delhi High Court",
            "India",
            "Prathiba M. Singh",
        ],
    },
    {
        "text": "Under Article 21 of the Constitution of India, the Bombay "
                "High Court granted bail to 3 defendants in Case No. 1247/2023, "
                "citing insufficient evidence presented by the CBI.",
        "must_find": [
            ("3", "CARDINAL"),
        ],
        "must_find_any_label": [
            "Bombay High Court",
            "Constitution of India",
            "CBI",
        ],
    },

    # ── MEDICAL (3 sentences) ──
    {
        "text": "The patient was diagnosed with Type 2 diabetes mellitus and "
                "prescribed metformin 500mg. Blood tests revealed elevated "
                "hemoglobin A1c levels. An MRI of the brain showed no signs "
                "of Alzheimer's disease.",
        "must_find": [],
        "must_find_any_label": [
            "diabetes mellitus",
            "metformin",
            "Alzheimer's disease",
        ],
    },
    {
        "text": "Pfizer's COVID-19 vaccine Comirnaty generated $37.8 billion "
                "in revenue in 2022. The WHO approved it for emergency use. "
                "Side effects include fatigue, headache, and myalgia.",
        "must_find": [
            ("Pfizer", "ORG"),
            ("2022", "DATE"),
            ("WHO", "ORG"),
        ],
        "must_find_any_label": ["$37.8 billion", "COVID-19"],
    },
    {
        "text": "Researchers at Johns Hopkins University found that aspirin "
                "reduces the risk of colorectal cancer by 25%. The study, "
                "published in The Lancet on June 3, 2024, followed 12,500 "
                "patients over 10 years.",
        "must_find": [
            ("Johns Hopkins University", "ORG"),
            ("June 3, 2024", "DATE"),
        ],
        "must_find_any_label": ["25%", "12,500", "10 years", "The Lancet"],
    },

    # ── EDUCATION + RESEARCH (2 sentences) ──
    {
        "text": "Dr. Sarah Chen, a professor of computational linguistics at "
                "MIT, published a paper in Nature on a novel transformer "
                "algorithm for protein folding prediction using Python and "
                "TensorFlow.",
        "must_find": [
            ("Sarah Chen", "PERSON"),
            ("MIT", "ORG"),
        ],
        "must_find_any_label": [],
    },
    {
        "text": "Stanford University awarded 2,100 degrees in 2024, including "
                "650 PhDs. Professor James Rodriguez received the Turing Award "
                "for his work on quantum computing algorithms.",
        "must_find": [
            ("2024", "DATE"),
            ("James Rodriguez", "PERSON"),
        ],
        "must_find_any_label": [
            "Stanford University",
            "2,100",
            "650",
            "Turing Award",
        ],
    },

    # ── ARTS + MEDIA (2 sentences) ──
    {
        "text": "Bob Dylan won the Nobel Prize in Literature in 2016. His album "
                "'Highway 61 Revisited' influenced artists like Bruce "
                "Springsteen. The documentary 'No Direction Home' by Martin "
                "Scorsese premiered at the Toronto International Film Festival.",
        "must_find": [
            ("Bob Dylan", "PERSON"),
            ("Bruce Springsteen", "PERSON"),
            ("Martin Scorsese", "PERSON"),
            ("2016", "DATE"),
        ],
        "must_find_any_label": [],
    },
    {
        "text": "The Beatles released 'Abbey Road' in September 1969. It sold "
                "over 31 million copies worldwide. In 2023, AI was used to "
                "extract John Lennon's voice from a demo tape for the single "
                "'Now and Then'.",
        "must_find": [
            ("September 1969", "DATE"),
            ("2023", "DATE"),
            ("John Lennon", "PERSON"),
        ],
        "must_find_any_label": ["31 million", "The Beatles"],
    },

    # ── GEOGRAPHY + SCIENCE (2 sentences) ──
    {
        "text": "Mount Everest, located in the Himalayas between Nepal and "
                "Tibet, rises to 8,849 metres. The island of Madagascar in the "
                "Indian Ocean is home to over 11,000 endemic plant species.",
        "must_find": [
            ("Nepal", "GPE"),
            ("Tibet", "GPE"),
            ("8,849 metres", "QUANTITY"),
        ],
        "must_find_any_label": [
            "Mount Everest",
            "Indian Ocean",
            "Madagascar",
        ],
    },
    {
        "text": "The Amazon River flows 6,400 kilometres through Brazil, Peru, "
                "and Colombia. Lake Baikal in Russia contains 20% of the "
                "world's unfrozen fresh water and is over 25 million years old.",
        "must_find": [
            ("Brazil", "GPE"),
            ("Peru", "GPE"),
            ("Colombia", "GPE"),
            ("Russia", "GPE"),
        ],
        "must_find_any_label": [
            "6,400 kilometres",
            "20%",
            "Amazon River",
            "Lake Baikal",
        ],
    },

    # ── EDGE CASES (4 sentences) ──
    {
        # Abbreviations + possessives
        "text": "IBM's Q4 revenue was $17.4 billion. The CEO, Arvind Krishna, "
                "announced 3,900 layoffs on January 25th. The U.S. Securities "
                "and Exchange Commission is reviewing the filing.",
        "must_find": [
            ("IBM", "ORG"),
            ("Arvind Krishna", "PERSON"),
            ("January 25th", "DATE"),
        ],
        "must_find_any_label": [
            "$17.4 billion",
            "3,900",
            "U.S. Securities and Exchange Commission",
        ],
    },
    {
        # Numbers in different formats
        "text": "The population of Tokyo is approximately 13.96 million as of "
                "2023. India's GDP grew by 7.2% to reach $3.73 trillion, making "
                "it the fifth-largest economy globally.",
        "must_find": [
            ("Tokyo", "GPE"),
            ("2023", "DATE"),
            ("India", "GPE"),
        ],
        "must_find_any_label": [
            "13.96 million",
            "7.2%",
            "$3.73 trillion",
            "fifth",
        ],
    },
    {
        # Time expressions + currency symbols
        "text": "The meeting is scheduled for 3:30 PM on Wednesday, March 12. "
                "The budget allocation of 500,000 euros was approved by a vote "
                "of 7 to 3. Only two members abstained.",
        "must_find": [
            ("3:30 PM", "TIME"),
            ("Wednesday, March 12", "DATE"),
        ],
        "must_find_any_label": ["500,000", "two"],
    },
    {
        # Multi-org acquisition
        "text": "Microsoft acquired Activision Blizzard for $68.7 billion on "
                "October 13, 2023, the largest gaming deal in history. The "
                "European Commission approved the merger after an 18-month "
                "review. CEO Satya Nadella called it a transformative moment "
                "for gaming.",
        "must_find": [
            ("Microsoft", "ORG"),
            ("Activision Blizzard", "ORG"),
            ("October 13, 2023", "DATE"),
            ("Satya Nadella", "PERSON"),
        ],
        "must_find_any_label": [
            "$68.7 billion",
            "European Commission",
            "18-month",
        ],
    },
]

# ---------------------------------------------------------------------------
# Benchmark Gates — hard minimum thresholds on test.spacy
# ---------------------------------------------------------------------------

DEFAULT_BENCHMARK_GATES = {
    "overall_f1": 0.43,
    "core_recall": 0.60,
    "core_f1": 0.50,
    "precision": 0.40,
    "max_fps": 35000,
    "max_zero_types": 25,
}


# ---------------------------------------------------------------------------
# Test data loading
# ---------------------------------------------------------------------------

def _load_test_data_spacy(test_path: Path, nlp) -> List[Dict]:
    """Load test data from .spacy file."""
    from spacy.tokens import DocBin

    doc_bin = DocBin().from_disk(test_path)
    docs = list(doc_bin.get_docs(nlp.vocab))

    samples = []
    for doc in docs:
        gold_entities = set()
        for ent in doc.ents:
            gold_entities.add((ent.start_char, ent.end_char, ent.label_))
        samples.append({
            "text": doc.text,
            "gold_entities": gold_entities,
        })
    return samples


def _load_test_data_jsonl(test_path: Path) -> List[Dict]:
    """Load test data from JSONL file."""
    samples = []
    with open(test_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            tokens = data.get("tokens", [])
            labels = data.get("labels", [])

            text = " ".join(tokens)
            gold_entities = set()
            i = 0
            pos = 0
            positions = []
            for token in tokens:
                idx = text.find(token, pos)
                positions.append(idx)
                pos = idx + len(token)

            while i < len(labels):
                if labels[i].startswith("B-"):
                    entity_type = labels[i][2:]
                    start = positions[i]
                    end = positions[i] + len(tokens[i])
                    j = i + 1
                    while j < len(labels) and labels[j] == f"I-{entity_type}":
                        end = positions[j] + len(tokens[j])
                        j += 1
                    gold_entities.add((start, end, entity_type))
                    i = j
                else:
                    i += 1

            samples.append({
                "text": text,
                "gold_entities": gold_entities,
            })
    return samples


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------

def _compute_metrics(
    gold: Set[Tuple[int, int, str]],
    pred: Set[Tuple[int, int, str]],
) -> Dict:
    """Compute precision, recall, F1 from gold and predicted entity sets."""
    tp = len(gold & pred)
    fp = len(pred - gold)
    fn = len(gold - pred)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {"f1": round(f1, 4), "p": round(precision, 4), "r": round(recall, 4),
            "tp": tp, "fp": fp, "fn": fn}


def _run_model(nlp, samples: List[Dict]) -> Dict:
    """Run a model on samples and return overall + per-type metrics."""
    all_gold: Set[Tuple] = set()
    all_pred: Set[Tuple] = set()
    per_type_gold: Dict[str, Set[Tuple]] = defaultdict(set)
    per_type_pred: Dict[str, Set[Tuple]] = defaultdict(set)

    texts = [s["text"] for s in samples]
    golds = [s["gold_entities"] for s in samples]

    offset = 0
    for doc, gold in zip(nlp.pipe(texts, batch_size=256), golds):
        pred = {(ent.start_char, ent.end_char, ent.label_) for ent in doc.ents}

        for start, end, label in gold:
            key = (start + offset, end + offset, label)
            all_gold.add(key)
            per_type_gold[label].add(key)

        for start, end, label in pred:
            key = (start + offset, end + offset, label)
            all_pred.add(key)
            per_type_pred[label].add(key)

        offset += len(doc.text) + 1

    overall = _compute_metrics(all_gold, all_pred)

    all_types = sorted(set(list(per_type_gold.keys()) + list(per_type_pred.keys())))
    per_type = {}
    for t in all_types:
        per_type[t] = _compute_metrics(
            per_type_gold.get(t, set()),
            per_type_pred.get(t, set()),
        )

    # Core vs Domain aggregation
    core_gold = set()
    core_pred = set()
    domain_gold = set()
    domain_pred = set()
    for t in all_types:
        g = per_type_gold.get(t, set())
        p = per_type_pred.get(t, set())
        if t in CORE_TYPES:
            core_gold |= g
            core_pred |= p
        else:
            domain_gold |= g
            domain_pred |= p

    core = _compute_metrics(core_gold, core_pred)
    domain = _compute_metrics(domain_gold, domain_pred)

    return {
        "overall": overall,
        "core": core,
        "domain": domain,
        "per_type": per_type,
    }


def _get_kind(entity_type: str) -> str:
    """Return 'Core' or 'Domain' for an entity type."""
    return "Core" if entity_type in CORE_TYPES else "Domain"


# ---------------------------------------------------------------------------
# Golden Smoke Test
# ---------------------------------------------------------------------------

def _entity_text_match(expected_text: str, entity_spans: List[Tuple[str, str]]) -> bool:
    """Check if expected_text appears as (or within) any predicted entity span.

    Uses substring matching to handle tokenization differences.
    e.g., "$94.8 billion" matches a span "$ 94.8 billion" or "$94.8billion".

    Args:
        expected_text: The text we expect to find as an entity.
        entity_spans: List of (entity_text, entity_label) from model predictions.

    Returns:
        True if any predicted entity text contains expected_text or vice versa.
    """
    expected_lower = expected_text.lower().strip()
    for span_text, _ in entity_spans:
        span_lower = span_text.lower().strip()
        if expected_lower in span_lower or span_lower in expected_lower:
            return True
        # Also try without spaces (handles "$ 94.8" vs "$94.8")
        if expected_lower.replace(" ", "") in span_lower.replace(" ", ""):
            return True
    return False


def _entity_text_label_match(
    expected_text: str,
    expected_label: Optional[str],
    entity_spans: List[Tuple[str, str]],
) -> bool:
    """Check if expected entity appears with correct label.

    Args:
        expected_text: Entity text to find.
        expected_label: Required label (None = any label OK).
        entity_spans: List of (entity_text, entity_label).
    """
    expected_lower = expected_text.lower().strip()
    for span_text, span_label in entity_spans:
        span_lower = span_text.lower().strip()
        text_match = (
            expected_lower in span_lower
            or span_lower in expected_lower
            or expected_lower.replace(" ", "") in span_lower.replace(" ", "")
        )
        if text_match:
            if expected_label is None or span_label == expected_label:
                return True
    return False


def run_smoke_test(
    nlp,
    threshold: float = 0.8,
    verbose: bool = True,
) -> Dict:
    """Run golden smoke tests on a model.

    Tests 20 real-world sentences across 7 verticals with ~75 must-find
    entity checks. Catches failures like missing dates, money, persons
    that users would immediately notice.

    Args:
        nlp: Loaded spaCy model.
        threshold: Minimum pass rate (0.0-1.0). Default 0.80 (80%).
        verbose: Print per-check details.

    Returns:
        Dict with pass/fail, score, and failure details.
    """
    total_checks = 0
    passed_checks = 0
    failures = []

    for i, test_case in enumerate(GOLDEN_SMOKE_TESTS):
        text = test_case["text"]
        doc = nlp(text)
        entity_spans = [(ent.text, ent.label_) for ent in doc.ents]

        # Check must_find (text + label)
        for expected_text, expected_label in test_case.get("must_find", []):
            total_checks += 1
            if _entity_text_label_match(expected_text, expected_label, entity_spans):
                passed_checks += 1
            else:
                found_as = None
                for span_text, span_label in entity_spans:
                    span_lower = span_text.lower().strip()
                    exp_lower = expected_text.lower().strip()
                    if exp_lower in span_lower or span_lower in exp_lower:
                        found_as = f"{span_text} [{span_label}]"
                        break
                failures.append({
                    "test_idx": i,
                    "text": text[:80],
                    "expected": f"{expected_text} [{expected_label}]",
                    "got": found_as or "NOT FOUND",
                    "type": "must_find",
                })

        # Check must_find_any_label (text only, any label OK)
        for expected_text in test_case.get("must_find_any_label", []):
            total_checks += 1
            if _entity_text_match(expected_text, entity_spans):
                passed_checks += 1
            else:
                failures.append({
                    "test_idx": i,
                    "text": text[:80],
                    "expected": f"{expected_text} [ANY]",
                    "got": "NOT FOUND",
                    "type": "must_find_any",
                })

    score = passed_checks / total_checks if total_checks > 0 else 0.0
    passed = score >= threshold

    if verbose:
        status = "PASS" if passed else "FAIL"
        print(f"\n{'=' * 80}")
        print(f"GOLDEN SMOKE TEST: {status} — {passed_checks}/{total_checks} "
              f"({score:.0%}, threshold={threshold:.0%})")
        print("=" * 80)

        if failures:
            print(f"\nFailed checks ({len(failures)}):")
            for f in failures:
                print(f"  [{f['test_idx']:>2d}] Expected: {f['expected']:<40s} "
                      f"Got: {f['got']}")
                if verbose:
                    print(f"       Text: {f['text']}...")

        if passed:
            print(f"\nAll critical entity checks passed at {threshold:.0%} threshold.")
        else:
            print(f"\nFAILED: {len(failures)} checks missed. "
                  f"Need {threshold:.0%} ({int(total_checks * threshold)}/{total_checks}).")

    return {
        "passed": passed,
        "score": round(score, 4),
        "total_checks": total_checks,
        "passed_checks": passed_checks,
        "threshold": threshold,
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Benchmark Gate
# ---------------------------------------------------------------------------

def run_benchmark_gate(
    nlp,
    test_path: Path,
    gates: Optional[Dict] = None,
    verbose: bool = True,
) -> Dict:
    """Run model on test data and check hard minimum thresholds.

    Args:
        nlp: Loaded spaCy model.
        test_path: Path to test.spacy or test.jsonl.
        gates: Override thresholds (default: DEFAULT_BENCHMARK_GATES).
        verbose: Print gate check details.

    Returns:
        Dict with pass/fail, individual gate results, and full metrics.
    """
    if gates is None:
        gates = DEFAULT_BENCHMARK_GATES.copy()

    # Load test data
    if test_path.suffix == ".spacy":
        samples = _load_test_data_spacy(test_path, nlp)
    elif test_path.suffix == ".jsonl":
        samples = _load_test_data_jsonl(test_path)
    else:
        logger.error(f"Unsupported test format: {test_path.suffix}")
        return {"passed": False, "error": f"Unsupported format: {test_path.suffix}"}

    logger.info(f"Benchmark gate: running on {len(samples)} test docs...")
    t0 = time.time()
    result = _run_model(nlp, samples)
    elapsed = time.time() - t0
    logger.info(f"Benchmark gate: done in {elapsed:.1f}s")

    # Count zero-F1 types
    per_type = result["per_type"]
    zero_types = sum(1 for t, m in per_type.items() if m["f1"] == 0)

    # Check each gate
    gate_results = {}

    gate_checks = {
        "overall_f1": (">=", result["overall"]["f1"]),
        "core_recall": (">=", result["core"]["r"]),
        "core_f1": (">=", result["core"]["f1"]),
        "precision": (">=", result["overall"]["p"]),
        "max_fps": ("<=", result["overall"]["fp"]),
        "max_zero_types": ("<=", zero_types),
    }

    all_passed = True
    for gate_name, threshold in gates.items():
        if gate_name not in gate_checks:
            continue
        direction, actual = gate_checks[gate_name]
        if direction == ">=":
            ok = actual >= threshold
        else:
            ok = actual <= threshold
        gate_results[gate_name] = {
            "threshold": threshold,
            "actual": actual,
            "direction": direction,
            "passed": ok,
        }
        if not ok:
            all_passed = False

    if verbose:
        status = "PASS" if all_passed else "FAIL"
        print(f"\n{'=' * 80}")
        print(f"BENCHMARK GATE: {status} ({len(samples)} test docs, {elapsed:.1f}s)")
        print("=" * 80)
        for gate_name, gr in gate_results.items():
            icon = "PASS" if gr["passed"] else "FAIL"
            print(f"  [{icon}] {gate_name:<20s} "
                  f"actual={gr['actual']:<10} "
                  f"threshold {gr['direction']} {gr['threshold']}")

    return {
        "passed": all_passed,
        "gates": gate_results,
        "test_docs": len(samples),
        "eval_time_s": round(elapsed, 1),
        "result": result,
    }


# ---------------------------------------------------------------------------
# Combined Verification
# ---------------------------------------------------------------------------

def verify_model(
    model_path_or_nlp,
    test_path: Optional[Path] = None,
    smoke_threshold: float = 0.8,
    benchmark_gates: Optional[Dict] = None,
    verbose: bool = True,
) -> Dict:
    """Full model verification: smoke test + benchmark gate.

    Args:
        model_path_or_nlp: Path to model dir, or already-loaded nlp object.
        test_path: Path to test data for benchmark gate. If None, skips gate.
        smoke_threshold: Minimum smoke test pass rate.
        benchmark_gates: Override benchmark thresholds.
        verbose: Print details.

    Returns:
        Dict with combined pass/fail, smoke test results, benchmark results.
    """
    import spacy

    if isinstance(model_path_or_nlp, (str, Path)):
        logger.info(f"Loading model for verification: {model_path_or_nlp}")
        nlp = spacy.load(str(model_path_or_nlp))
    else:
        nlp = model_path_or_nlp

    all_failures = []

    # 1. Smoke test (always runs)
    smoke_result = run_smoke_test(nlp, threshold=smoke_threshold, verbose=verbose)
    if not smoke_result["passed"]:
        all_failures.append(
            f"Smoke test: {smoke_result['passed_checks']}/{smoke_result['total_checks']} "
            f"({smoke_result['score']:.0%} < {smoke_threshold:.0%} threshold)"
        )

    # 2. Benchmark gate (only if test_path provided)
    benchmark_result = None
    if test_path is not None and test_path.exists():
        benchmark_result = run_benchmark_gate(
            nlp, test_path, gates=benchmark_gates, verbose=verbose,
        )
        if not benchmark_result["passed"]:
            failed_gates = [
                f"{name}: {gr['actual']} (need {gr['direction']} {gr['threshold']})"
                for name, gr in benchmark_result["gates"].items()
                if not gr["passed"]
            ]
            all_failures.append(f"Benchmark gate: {', '.join(failed_gates)}")
    elif test_path is not None:
        logger.warning(f"Test path not found, skipping benchmark gate: {test_path}")

    overall_passed = len(all_failures) == 0

    if verbose:
        print(f"\n{'=' * 80}")
        if overall_passed:
            print("MODEL VERIFICATION: PASSED")
        else:
            print("MODEL VERIFICATION: FAILED")
            for f in all_failures:
                print(f"  - {f}")
        print("=" * 80)

    return {
        "passed": overall_passed,
        "smoke_test": smoke_result,
        "benchmark_gate": benchmark_result,
        "failures": all_failures,
    }


# ---------------------------------------------------------------------------
# Comparison eval (existing)
# ---------------------------------------------------------------------------

def _print_comparison(
    baseline_result: Dict,
    trained_result: Dict,
    baseline_name: str,
    trained_name: str,
) -> None:
    """Print the standard comparison tables."""
    br = baseline_result
    tr = trained_result

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY COMPARISON")
    print("=" * 80)
    print(f"{'Metric':<15} {'Baseline':>12} {'Trained':>12} {'Delta':>12}")
    print("-" * 51)
    for metric in ["overall", "core", "domain"]:
        bf1 = br[metric]["f1"]
        tf1 = tr[metric]["f1"]
        delta = tf1 - bf1
        sign = "+" if delta >= 0 else ""
        print(f"{metric:<15} {bf1:>12.4f} {tf1:>12.4f} {sign}{delta:>11.4f}")

    # Count improvements
    all_types = sorted(set(list(br["per_type"].keys()) + list(tr["per_type"].keys())))
    improved = sum(1 for t in all_types
                   if tr["per_type"].get(t, {}).get("f1", 0) > br["per_type"].get(t, {}).get("f1", 0))
    regressed = sum(1 for t in all_types
                    if tr["per_type"].get(t, {}).get("f1", 0) < br["per_type"].get(t, {}).get("f1", 0))
    zero_b = sum(1 for t in all_types if br["per_type"].get(t, {}).get("f1", 0) == 0)
    zero_t = sum(1 for t in all_types if tr["per_type"].get(t, {}).get("f1", 0) == 0)

    print(f"\nTypes improved: {improved} | Regressed: {regressed} | "
          f"Zero F1: {zero_b} -> {zero_t}")

    # Per-type comparison table — sorted by trained F1 descending
    print("\n" + "=" * 120)
    print("PER-ENTITY TYPE COMPARISON (sorted by Trained F1)")
    print("=" * 120)
    header = (f"{'Type':<25} {'Kind':<7} {'Base F1':>8} {'Train F1':>9} "
              f"{'Delta':>8} {'Base TP/FP/FN':>18} {'Train TP/FP/FN':>18}")
    print(header)
    print("-" * 120)

    sorted_types = sorted(
        all_types,
        key=lambda t: tr["per_type"].get(t, {}).get("f1", 0),
        reverse=True,
    )

    for t in sorted_types:
        bm = br["per_type"].get(t, {"f1": 0, "p": 0, "r": 0, "tp": 0, "fp": 0, "fn": 0})
        tm = tr["per_type"].get(t, {"f1": 0, "p": 0, "r": 0, "tp": 0, "fp": 0, "fn": 0})
        delta = tm["f1"] - bm["f1"]
        sign = "+" if delta >= 0 else ""
        kind = _get_kind(t)

        b_counts = f"{bm['tp']}/{bm['fp']}/{bm['fn']}"
        t_counts = f"{tm['tp']}/{tm['fp']}/{tm['fn']}"

        print(f"{t:<25} {kind:<7} {bm['f1']:>8.4f} {tm['f1']:>9.4f} "
              f"{sign}{delta:>7.4f} {b_counts:>18} {t_counts:>18}")

    print("=" * 120)


def evaluate_comparison(
    model_path: Path,
    baseline: str,
    test_path: Path,
    run_verification: bool = True,
    smoke_threshold: float = 0.8,
) -> Dict:
    """Run both baseline and trained model on same test data, output comparison.

    Runs models sequentially (not simultaneously) to avoid OOM on large test sets.
    Includes smoke test + benchmark gate verification.

    Args:
        model_path: Path to trained spaCy model.
        baseline: Name of baseline model (e.g., 'en_core_web_lg').
        test_path: Path to test data (.spacy or .jsonl).
        run_verification: Run smoke test + benchmark gate after comparison.
        smoke_threshold: Minimum smoke test pass rate.

    Returns:
        Dict with both models' results + comparison + verification.
    """
    import gc
    import spacy

    # Load trained model first (need its vocab for .spacy loading)
    logger.info(f"Loading trained: {model_path}")
    t0 = time.time()
    nlp_trained = spacy.load(model_path)
    logger.info(f"Trained loaded in {time.time() - t0:.1f}s — pipeline: {nlp_trained.pipe_names}")

    # Load test data
    if test_path.suffix == ".spacy":
        samples = _load_test_data_spacy(test_path, nlp_trained)
    elif test_path.suffix == ".jsonl":
        samples = _load_test_data_jsonl(test_path)
    else:
        logger.error(f"Unsupported test format: {test_path.suffix}")
        return {}

    logger.info(f"Test samples: {len(samples)}")

    # Run trained model first
    logger.info("Running trained model predictions...")
    t0 = time.time()
    trained_result = _run_model(nlp_trained, samples)
    train_time = time.time() - t0
    logger.info(f"Trained done in {train_time:.1f}s — Overall F1={trained_result['overall']['f1']:.4f}")

    # Run verification while trained model is still loaded
    verification = None
    if run_verification:
        smoke_result = run_smoke_test(nlp_trained, threshold=smoke_threshold)
        # Benchmark gate uses the already-computed trained_result
        per_type = trained_result["per_type"]
        zero_types = sum(1 for t, m in per_type.items() if m["f1"] == 0)
        gates = DEFAULT_BENCHMARK_GATES.copy()
        gate_results = {}
        gate_checks = {
            "overall_f1": (">=", trained_result["overall"]["f1"]),
            "core_recall": (">=", trained_result["core"]["r"]),
            "core_f1": (">=", trained_result["core"]["f1"]),
            "precision": (">=", trained_result["overall"]["p"]),
            "max_fps": ("<=", trained_result["overall"]["fp"]),
            "max_zero_types": ("<=", zero_types),
        }
        all_gates_passed = True
        for gate_name, threshold in gates.items():
            if gate_name not in gate_checks:
                continue
            direction, actual = gate_checks[gate_name]
            ok = actual >= threshold if direction == ">=" else actual <= threshold
            gate_results[gate_name] = {
                "threshold": threshold,
                "actual": actual,
                "direction": direction,
                "passed": ok,
            }
            if not ok:
                all_gates_passed = False

        print(f"\n{'=' * 80}")
        print(f"BENCHMARK GATE: {'PASS' if all_gates_passed else 'FAIL'} "
              f"({len(samples)} test docs)")
        print("=" * 80)
        for gate_name, gr in gate_results.items():
            icon = "PASS" if gr["passed"] else "FAIL"
            print(f"  [{icon}] {gate_name:<20s} "
                  f"actual={gr['actual']:<10} "
                  f"threshold {gr['direction']} {gr['threshold']}")

        failures = []
        if not smoke_result["passed"]:
            failures.append(
                f"Smoke test: {smoke_result['score']:.0%} < {smoke_threshold:.0%}"
            )
        if not all_gates_passed:
            failed = [n for n, g in gate_results.items() if not g["passed"]]
            failures.append(f"Benchmark: {', '.join(failed)}")

        verification = {
            "passed": smoke_result["passed"] and all_gates_passed,
            "smoke_test": smoke_result,
            "benchmark_gate": {
                "passed": all_gates_passed,
                "gates": gate_results,
            },
            "failures": failures,
        }

        status = "PASSED" if verification["passed"] else "FAILED"
        print(f"\nMODEL VERIFICATION: {status}")
        if failures:
            for f in failures:
                print(f"  - {f}")

    # Free trained model before loading baseline
    del nlp_trained
    gc.collect()

    # Load baseline
    logger.info(f"Loading baseline: {baseline}")
    t0 = time.time()
    nlp_base = spacy.load(baseline)
    logger.info(f"Baseline loaded in {time.time() - t0:.1f}s — pipeline: {nlp_base.pipe_names}")

    # Run baseline
    logger.info("Running baseline predictions...")
    t0 = time.time()
    baseline_result = _run_model(nlp_base, samples)
    base_time = time.time() - t0
    logger.info(f"Baseline done in {base_time:.1f}s — Overall F1={baseline_result['overall']['f1']:.4f}")

    # Free baseline
    del nlp_base
    gc.collect()

    # Print comparison
    _print_comparison(baseline_result, trained_result, baseline, str(model_path))

    # Build output
    result = {
        "baseline_model": baseline,
        "trained_model": str(model_path),
        "test_path": str(test_path),
        "test_docs": len(samples),
        "baseline_time_s": round(base_time, 1),
        "trained_time_s": round(train_time, 1),
        "baseline": baseline_result,
        "trained": trained_result,
    }
    if verification:
        result["verification"] = verification

    # Save JSON
    out_path = test_path.parent / "comparison_eval.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    logger.info(f"\nComparison saved to {out_path}")

    return result


def evaluate(
    model_path: Path,
    test_path: Path,
    verbose: bool = False,
) -> Dict:
    """Evaluate a single model on test data (legacy mode).

    Args:
        model_path: Path to trained spaCy model.
        test_path: Path to test data (.spacy or .jsonl).
        verbose: Print per-type details.

    Returns:
        Dict with overall and per-type metrics.
    """
    import spacy

    logger.info(f"Loading model: {model_path}")
    nlp = spacy.load(model_path)
    logger.info(f"Pipeline: {nlp.pipe_names}")

    if test_path.suffix == ".spacy":
        samples = _load_test_data_spacy(test_path, nlp)
    elif test_path.suffix == ".jsonl":
        samples = _load_test_data_jsonl(test_path)
    else:
        logger.error(f"Unsupported test format: {test_path.suffix}")
        return {}

    logger.info(f"Test samples: {len(samples)}")

    t0 = time.time()
    result = _run_model(nlp, samples)
    elapsed = time.time() - t0

    overall = result["overall"]
    logger.info(f"\n=== Overall Metrics ({elapsed:.1f}s) ===")
    logger.info(f"  F1={overall['f1']:.4f}  P={overall['p']:.4f}  R={overall['r']:.4f}")
    logger.info(f"  Core F1={result['core']['f1']:.4f}  Domain F1={result['domain']['f1']:.4f}")
    logger.info(f"  TP={overall['tp']}, FP={overall['fp']}, FN={overall['fn']}")

    per_type = result["per_type"]
    sorted_types = sorted(per_type.keys(), key=lambda t: per_type[t]["f1"], reverse=True)

    logger.info(f"\n=== Per-Type F1 ({len(sorted_types)} types) ===")
    for t in sorted_types:
        m = per_type[t]
        if verbose or m["f1"] < 0.5:
            kind = _get_kind(t)
            logger.info(
                f"  {t:<25} [{kind}]  F1={m['f1']:.3f}  "
                f"P={m['p']:.3f}  R={m['r']:.3f}  "
                f"(TP={m['tp']} FP={m['fp']} FN={m['fn']})"
            )

    # Domain aggregation
    try:
        from backend.scripts.ner_training.entity_taxonomy import ENTITY_TYPES
        domain_scores: Dict[str, List[float]] = defaultdict(list)
        for entity_type, metrics in per_type.items():
            if entity_type in ENTITY_TYPES:
                domain = ENTITY_TYPES[entity_type].domain
                domain_scores[domain].append(metrics["f1"])

        logger.info(f"\n=== Domain-Level F1 ===")
        for domain in sorted(domain_scores.keys()):
            scores = domain_scores[domain]
            avg = sum(scores) / len(scores) if scores else 0
            logger.info(f"  {domain:20s}  avg_F1={avg:.3f}  ({len(scores)} types)")
    except ImportError:
        pass

    out = {
        "model": str(model_path),
        "test_docs": len(samples),
        "eval_time_s": round(elapsed, 1),
        **result,
    }

    out_path = test_path.parent / "evaluation_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")

    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate en_leepi_ner model")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="Path to trained model directory")
    parser.add_argument("--test", type=Path, default=DEFAULT_TEST,
                        help="Path to test data (.spacy or .jsonl)")
    parser.add_argument("--baseline", type=str, default=DEFAULT_BASELINE,
                        help="Baseline model for comparison (default: en_core_web_lg)")
    parser.add_argument("--no-baseline", action="store_true",
                        help="Skip baseline comparison, evaluate single model only")
    parser.add_argument("--smoke-only", action="store_true",
                        help="Run only the golden smoke test (no test.spacy needed)")
    parser.add_argument("--smoke-threshold", type=float, default=0.8,
                        help="Minimum smoke test pass rate (default: 0.80)")
    parser.add_argument("--no-verify", action="store_true",
                        help="Skip smoke test + benchmark gate verification")
    parser.add_argument("--verbose", action="store_true",
                        help="Print all per-type metrics")
    args = parser.parse_args()

    if args.smoke_only:
        import spacy
        logger.info(f"Loading model: {args.model}")
        nlp = spacy.load(args.model)
        run_smoke_test(nlp, threshold=args.smoke_threshold)
        return

    if args.no_baseline:
        evaluate(args.model, args.test, args.verbose)
    else:
        evaluate_comparison(
            args.model, args.baseline, args.test,
            run_verification=not args.no_verify,
            smoke_threshold=args.smoke_threshold,
        )


if __name__ == "__main__":
    main()
