"""
Step 4: Train the spaCy NER model with frozen tok2vec.

Wraps `python -m spacy train` with proper paths and settings.

The key training decisions:
  - tok2vec is FROZEN: embeddings don't change, prevents catastrophic forgetting
  - Only the NER transition weights train (adds ~2-5MB to model)
  - Early stopping with patience=5 evaluations
  - Warmup linear learning rate schedule

Requirements:
  pip install spacy
  python -m spacy download en_core_web_sm
  Run 01, 02, and optionally 03 first to generate training data.
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPTS_DIR.parent.parent  # backend/
MODELS_DIR = PROJECT_DIR / "models"
TRAINING_DATA_DIR = MODELS_DIR / "training_data"
OUTPUT_DIR = MODELS_DIR / "custom_ner_v1"
CONFIG_PATH = SCRIPTS_DIR / "config.cfg"


def check_prerequisites():
    """Verify training data and dependencies exist."""
    train_path = TRAINING_DATA_DIR / "train.spacy"
    dev_path = TRAINING_DATA_DIR / "dev.spacy"

    errors = []

    if not train_path.exists():
        errors.append(f"Training data not found: {train_path}")
        errors.append("  Run: python 02_convert_to_spacy.py")

    if not dev_path.exists():
        errors.append(f"Dev data not found: {dev_path}")
        errors.append("  Run: python 02_convert_to_spacy.py")

    if not CONFIG_PATH.exists():
        errors.append(f"Config not found: {CONFIG_PATH}")

    # Check spaCy is installed
    try:
        import spacy
        spacy.load("en_core_web_sm")
    except ImportError:
        errors.append("spaCy not installed. Run: pip install spacy")
    except OSError:
        errors.append("en_core_web_sm not found. Run: python -m spacy download en_core_web_sm")

    if errors:
        print("Prerequisites check FAILED:")
        for e in errors:
            print(f"  {e}")
        sys.exit(1)

    # Print data stats
    import spacy
    from spacy.tokens import DocBin

    nlp = spacy.blank("en")
    train_db = DocBin().from_disk(train_path)
    dev_db = DocBin().from_disk(dev_path)
    train_docs = list(train_db.get_docs(nlp.vocab))
    dev_docs = list(dev_db.get_docs(nlp.vocab))

    print(f"Training data: {len(train_docs):,} docs")
    print(f"Dev data:      {len(dev_docs):,} docs")

    # Count entity types
    label_counts = {}
    for doc in train_docs + dev_docs:
        for ent in doc.ents:
            label_counts[ent.label_] = label_counts.get(ent.label_, 0) + 1

    print(f"\nEntity labels ({len(label_counts)} types):")
    for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
        print(f"  {label:20s}  {count:,}")


def train(max_epochs: int = 30, resume: bool = False):
    """Run spaCy training."""

    cmd = [
        sys.executable, "-m", "spacy", "train",
        str(CONFIG_PATH),
        "--output", str(OUTPUT_DIR),
        "--paths.train", str(TRAINING_DATA_DIR / "train.spacy"),
        "--paths.dev", str(TRAINING_DATA_DIR / "dev.spacy"),
        "--training.max_epochs", str(max_epochs),
        "--gpu-id", "-1",  # CPU only
    ]

    if resume and (OUTPUT_DIR / "model-last").exists():
        cmd.extend(["--resume-training", str(OUTPUT_DIR / "model-last")])
        print("Resuming from last checkpoint...")

    print(f"\nRunning: {' '.join(cmd)}\n")
    print("=" * 70)

    result = subprocess.run(cmd, cwd=str(SCRIPTS_DIR))

    print("=" * 70)

    if result.returncode == 0:
        best_model = OUTPUT_DIR / "model-best"
        last_model = OUTPUT_DIR / "model-last"
        print(f"\nTraining COMPLETE")
        print(f"  Best model: {best_model}")
        print(f"  Last model: {last_model}")

        if best_model.exists():
            # Quick test
            import spacy
            nlp = spacy.load(str(best_model))
            test_text = "Patient has diabetes and was prescribed metformin. The 2BHK flat costs Rs. 45 lakhs."
            doc = nlp(test_text)
            print(f"\nQuick test on: '{test_text}'")
            if doc.ents:
                for ent in doc.ents:
                    print(f"  {ent.text:30s} → {ent.label_}")
            else:
                print("  (no entities detected)")
            print(f"\nNext step: python 05_evaluate.py")
    else:
        print(f"\nTraining FAILED (exit code {result.returncode})")
        print("Check output above for errors.")
        sys.exit(1)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Train spaCy NER model with frozen tok2vec")
    parser.add_argument("--epochs", type=int, default=30, help="Max training epochs (default: 30)")
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint")
    parser.add_argument("--check-only", action="store_true", help="Only check prerequisites, don't train")
    args = parser.parse_args()

    print("spaCy NER Fine-Tuning (frozen tok2vec)")
    print("=" * 40)
    print(f"Config:  {CONFIG_PATH}")
    print(f"Output:  {OUTPUT_DIR}")
    print(f"Epochs:  {args.epochs}")
    print()

    check_prerequisites()

    if args.check_only:
        print("\nPrerequisites OK. Ready to train.")
        return

    train(max_epochs=args.epochs, resume=args.resume)


if __name__ == "__main__":
    main()
