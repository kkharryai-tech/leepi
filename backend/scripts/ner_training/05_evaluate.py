"""
Step 5: Evaluate the trained NER model.

Two evaluation modes:
  1. Per-entity F1 scores on the dev set
  2. Regression check on standard entity types (PERSON, ORG, DATE, etc.)

The regression check is CRITICAL — it verifies that frozen tok2vec
prevented catastrophic forgetting of existing entity recognition.

Requirements:
  pip install spacy
  Run 04_train.py first.
"""

import json
import sys
from pathlib import Path

import spacy
from spacy.scorer import Scorer
from spacy.tokens import DocBin
from spacy.training import Example

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
TRAINING_DATA_DIR = MODELS_DIR / "training_data"
DEFAULT_MODEL_PATH = MODELS_DIR / "custom_ner_v1" / "model-best"
RESULTS_DIR = MODELS_DIR / "evaluation_results"


# Standard regression test texts — these should still work after training
REGRESSION_TESTS = [
    {
        "text": "John Smith works at Google in San Francisco.",
        "expected": [
            ("John Smith", "PERSON"),
            ("Google", "ORG"),
            ("San Francisco", "GPE"),
        ],
    },
    {
        "text": "The meeting is scheduled for January 15, 2026 in New York.",
        "expected": [
            ("January 15, 2026", "DATE"),
            ("New York", "GPE"),
        ],
    },
    {
        "text": "Apple Inc. reported revenue of $94.8 billion in Q4.",
        "expected": [
            ("Apple Inc.", "ORG"),
            ("$94.8 billion", "MONEY"),
        ],
    },
    {
        "text": "Barack Obama visited the United Nations headquarters.",
        "expected": [
            ("Barack Obama", "PERSON"),
            ("the United Nations", "ORG"),
        ],
    },
    {
        "text": "Tesla delivered 500,000 vehicles in California last year.",
        "expected": [
            ("Tesla", "ORG"),
            ("500,000", "QUANTITY"),  # or CARDINAL
            ("California", "GPE"),
        ],
    },
    {
        "text": "Microsoft acquired GitHub for $7.5 billion on October 26, 2018.",
        "expected": [
            ("Microsoft", "ORG"),
            ("GitHub", "ORG"),
            ("$7.5 billion", "MONEY"),
            ("October 26, 2018", "DATE"),
        ],
    },
]

# New entity type test texts
NEW_ENTITY_TESTS = [
    {
        "text": "Patient diagnosed with diabetes mellitus and prescribed metformin 500mg.",
        "expected_labels": ["DISEASE", "CHEMICAL"],
    },
    {
        "text": "The 2BHK flat in Andheri East costs Rs. 45 lakhs with carpet area of 650 sq ft.",
        "expected_labels": ["PROPERTY_TYPE", "INR_AMOUNT", "RERA_TERM"],
    },
    {
        "text": "Quinoa is an excellent source of protein and vitamin B12.",
        "expected_labels": ["FOOD", "NUTRIENT"],
    },
    {
        "text": "The builder obtained RERA certificate for the housing project.",
        "expected_labels": ["RERA_TERM"],
    },
    {
        "text": "The company invested ₹2.5 crores in the new manufacturing plant.",
        "expected_labels": ["INR_AMOUNT"],
    },
]


def evaluate_dev_set(nlp, dev_path: Path) -> dict:
    """Evaluate model on dev set, return per-entity-type metrics."""
    dev_db = DocBin().from_disk(dev_path)
    ref_nlp = spacy.blank("en")
    dev_docs = list(dev_db.get_docs(ref_nlp.vocab))

    examples = []
    for gold_doc in dev_docs:
        pred_doc = nlp(gold_doc.text)
        example = Example(pred_doc, gold_doc)
        examples.append(example)

    scorer = Scorer()
    scores = scorer.score(examples)

    return {
        "ents_f": scores.get("ents_f", 0),
        "ents_p": scores.get("ents_p", 0),
        "ents_r": scores.get("ents_r", 0),
        "per_type": scores.get("ents_per_type", {}),
        "num_examples": len(examples),
    }


def run_regression_check(nlp) -> dict:
    """Check that standard entity types haven't degraded."""
    results = {
        "passed": 0,
        "failed": 0,
        "total": 0,
        "details": [],
    }

    for test in REGRESSION_TESTS:
        doc = nlp(test["text"])
        detected = {(ent.text, ent.label_) for ent in doc.ents}

        test_result = {
            "text": test["text"][:80],
            "expected": test["expected"],
            "detected": [(ent.text, ent.label_) for ent in doc.ents],
            "matches": [],
            "misses": [],
        }

        for exp_text, exp_label in test["expected"]:
            results["total"] += 1
            # Flexible matching: check if expected text is part of any detected entity
            matched = False
            for det_text, det_label in detected:
                # Allow label variations (GPE/LOC, CARDINAL/QUANTITY)
                label_match = (
                    det_label == exp_label
                    or (exp_label in ("GPE", "LOC") and det_label in ("GPE", "LOC"))
                    or (exp_label in ("QUANTITY", "CARDINAL") and det_label in ("QUANTITY", "CARDINAL"))
                )
                text_overlap = (
                    exp_text in det_text
                    or det_text in exp_text
                    or exp_text.lower() == det_text.lower()
                )
                if label_match and text_overlap:
                    matched = True
                    break

            if matched:
                results["passed"] += 1
                test_result["matches"].append((exp_text, exp_label))
            else:
                results["failed"] += 1
                test_result["misses"].append((exp_text, exp_label))

        results["details"].append(test_result)

    return results


def run_new_entity_check(nlp) -> dict:
    """Check that new entity types are being detected."""
    results = {
        "tests": [],
        "labels_detected": set(),
    }

    for test in NEW_ENTITY_TESTS:
        doc = nlp(test["text"])
        detected_labels = {ent.label_ for ent in doc.ents}
        expected_labels = set(test["expected_labels"])
        found = detected_labels & expected_labels

        results["tests"].append({
            "text": test["text"][:80],
            "expected_labels": list(expected_labels),
            "detected": [(ent.text, ent.label_) for ent in doc.ents],
            "found_expected": list(found),
            "missing": list(expected_labels - detected_labels),
        })
        results["labels_detected"].update(detected_labels)

    results["labels_detected"] = list(results["labels_detected"])
    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate trained NER model")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH),
                        help="Path to trained model (default: models/custom_ner_v1/model-best)")
    parser.add_argument("--baseline", action="store_true",
                        help="Also evaluate en_core_web_sm as baseline comparison")
    parser.add_argument("--save", action="store_true",
                        help="Save results to JSON file")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        print(f"ERROR: Model not found at {model_path}")
        print("Run 04_train.py first.")
        sys.exit(1)

    print(f"Loading trained model from {model_path}...")
    nlp = spacy.load(str(model_path))
    print(f"Pipeline: {nlp.pipe_names}")
    print(f"Labels: {nlp.get_pipe('ner').labels}")

    all_results = {"model": str(model_path)}

    # === 1. Dev Set Evaluation ===
    dev_path = TRAINING_DATA_DIR / "dev.spacy"
    if dev_path.exists():
        print(f"\n{'=' * 60}")
        print("1. DEV SET EVALUATION")
        print(f"{'=' * 60}")

        scores = evaluate_dev_set(nlp, dev_path)
        all_results["dev_set"] = scores

        print(f"\n  Overall F1: {scores['ents_f'] * 100:.1f}%")
        print(f"  Precision:  {scores['ents_p'] * 100:.1f}%")
        print(f"  Recall:     {scores['ents_r'] * 100:.1f}%")
        print(f"  Examples:   {scores['num_examples']:,}")

        print(f"\n  Per-Entity-Type F1 Scores:")
        print(f"  {'Label':20s}  {'P':>6s}  {'R':>6s}  {'F1':>6s}")
        print(f"  {'-' * 40}")
        for label, metrics in sorted(scores["per_type"].items(), key=lambda x: -x[1].get("f", 0)):
            p = metrics.get("p", 0) * 100
            r = metrics.get("r", 0) * 100
            f = metrics.get("f", 0) * 100
            print(f"  {label:20s}  {p:5.1f}%  {r:5.1f}%  {f:5.1f}%")
    else:
        print(f"\n  [skip] Dev set not found at {dev_path}")

    # === 2. Regression Check ===
    print(f"\n{'=' * 60}")
    print("2. REGRESSION CHECK (existing entity types)")
    print(f"{'=' * 60}")

    regression = run_regression_check(nlp)
    all_results["regression"] = {
        "passed": regression["passed"],
        "failed": regression["failed"],
        "total": regression["total"],
        "pass_rate": (regression["passed"] / regression["total"] * 100) if regression["total"] > 0 else 0,
    }

    for detail in regression["details"]:
        status = "PASS" if not detail["misses"] else "FAIL"
        print(f"\n  [{status}] \"{detail['text']}...\"")
        for text, label in detail["detected"]:
            marker = "  " if (text, label) not in [(m[0], m[1]) for m in detail["misses"]] else "!!"
            print(f"    {marker} {text:30s} → {label}")
        for text, label in detail["misses"]:
            print(f"    !! MISSED: {text} ({label})")

    pass_rate = all_results["regression"]["pass_rate"]
    print(f"\n  Regression: {regression['passed']}/{regression['total']} ({pass_rate:.0f}%)")

    if pass_rate < 80:
        print("  WARNING: Regression rate below 80% — existing entities may have degraded!")
    elif pass_rate < 95:
        print("  NOTE: Some minor regression detected. Check details above.")
    else:
        print("  EXCELLENT: Existing entity recognition preserved.")

    # === 3. New Entity Check ===
    print(f"\n{'=' * 60}")
    print("3. NEW ENTITY TYPE CHECK")
    print(f"{'=' * 60}")

    new_ent = run_new_entity_check(nlp)
    all_results["new_entities"] = new_ent

    for test in new_ent["tests"]:
        expected = test["expected_labels"]
        found = test["found_expected"]
        missing = test["missing"]
        status = "PASS" if not missing else "PARTIAL" if found else "FAIL"
        print(f"\n  [{status}] \"{test['text']}...\"")
        print(f"    Expected: {expected}")
        print(f"    Detected: {test['detected']}")
        if missing:
            print(f"    Missing:  {missing}")

    print(f"\n  New labels detected across all tests: {new_ent['labels_detected']}")

    # === 4. Baseline comparison (optional) ===
    if args.baseline:
        print(f"\n{'=' * 60}")
        print("4. BASELINE COMPARISON (en_core_web_sm)")
        print(f"{'=' * 60}")

        baseline_nlp = spacy.load("en_core_web_sm")
        baseline_regression = run_regression_check(baseline_nlp)
        baseline_pass_rate = (baseline_regression["passed"] / baseline_regression["total"] * 100) if baseline_regression["total"] > 0 else 0

        all_results["baseline"] = {
            "passed": baseline_regression["passed"],
            "total": baseline_regression["total"],
            "pass_rate": baseline_pass_rate,
        }

        print(f"\n  Baseline regression: {baseline_regression['passed']}/{baseline_regression['total']} ({baseline_pass_rate:.0f}%)")
        print(f"  Trained regression:  {regression['passed']}/{regression['total']} ({pass_rate:.0f}%)")

        diff = pass_rate - baseline_pass_rate
        if diff >= 0:
            print(f"  Delta: +{diff:.0f}% (no degradation)")
        else:
            print(f"  Delta: {diff:.0f}% (REGRESSION DETECTED)")

    # === Save results ===
    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_file = RESULTS_DIR / f"eval_{timestamp}.json"
        with open(out_file, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"\nResults saved to: {out_file}")

    # === Summary ===
    print(f"\n{'=' * 60}")
    print("EVALUATION SUMMARY")
    print(f"{'=' * 60}")
    if "dev_set" in all_results:
        print(f"  Dev set F1:          {all_results['dev_set']['ents_f'] * 100:.1f}%")
    print(f"  Regression pass:     {regression['passed']}/{regression['total']} ({pass_rate:.0f}%)")
    print(f"  New labels detected: {len(new_ent['labels_detected'])}")

    # Overall verdict
    dev_f1_pct = all_results.get("dev_set", {}).get("ents_f", 0) * 100
    if dev_f1_pct >= 85 and pass_rate >= 95:
        print(f"\n  VERDICT: READY for deployment")
    elif dev_f1_pct >= 75 and pass_rate >= 80:
        print(f"\n  VERDICT: ACCEPTABLE — consider more training data for low-F1 types")
    else:
        print(f"\n  VERDICT: NEEDS IMPROVEMENT — check per-type scores above")

    print(f"\nNext step: python 06_package_model.py")


if __name__ == "__main__":
    main()
