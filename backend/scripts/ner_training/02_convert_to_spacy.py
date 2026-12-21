"""
Step 2: Convert downloaded datasets to spaCy DocBin format (.spacy files).

Reads JSONL files from models/datasets/ and produces:
  - models/training_data/train.spacy
  - models/training_data/dev.spacy

Each JSONL record has: {"text": "...", "entities": [{"start": N, "end": N, "label": "..."}]}

Requirements:
  pip install spacy
  python -m spacy download en_core_web_sm
"""

import json
import random
from pathlib import Path

import spacy
from spacy.tokens import DocBin

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "datasets"
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "training_data"

# How many records to take per dataset (train split)
# OntoNotes provides ~30% of data to ensure DATE/MONEY/CARDINAL/GPE are well-represented
DATASET_LIMITS = {
    "ontonotes": 18500,  # Full train set — max DATE, MONEY, CARDINAL, GPE coverage
    "bc5cdr": 5000,
    "wikiann": 8000,
    "finer139": 2000,    # Reduced from 5000 — too many FIN labels caused interference
    "foodbase": 2000,
    "custom": 6000,      # Expanded: real estate + INR + standard + education + CS/tech + geo + industry + stock + scientific
    # New datasets (added Jan 2026)
    "crossner": 5000,    # CS/AI + Science entities
    "conll2003": 8000,   # General English NER benchmark
    "jnlpba": 5000,      # Biomedical (protein, DNA, RNA, cell types)
    # "inlegalner": 3000,  # Gated dataset — requires HuggingFace auth
    "multinerd": 10000,  # 15 entity types: ANIMAL, PLANT, VEHICLE, CELESTIAL_BODY, etc.
}

# Dev split ratio (what fraction of total to hold out for evaluation)
DEV_RATIO = 0.2

SEED = 42


def load_jsonl(path: Path, max_records: int = None) -> list[dict]:
    """Load JSONL file, optionally limiting to max_records."""
    records = []
    if not path.exists():
        return records
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if max_records and len(records) >= max_records:
                break
    return records


def build_doc(nlp, text: str, entities: list[dict]):
    """Build a spaCy Doc with entity annotations from char spans.

    Returns None if no valid entities could be aligned.
    """
    doc = nlp.make_doc(text)
    ents = []
    seen_tokens = set()

    # Sort entities by start position for consistent ordering
    sorted_ents = sorted(entities, key=lambda e: e["start"])

    for ent_data in sorted_ents:
        start = ent_data["start"]
        end = ent_data["end"]
        label = ent_data["label"]

        span = doc.char_span(start, end, label=label, alignment_mode="contract")
        if span is None:
            # Try expand mode as fallback
            span = doc.char_span(start, end, label=label, alignment_mode="expand")

        if span is None:
            continue

        # Check for token overlap
        token_indices = set(range(span.start, span.end))
        if token_indices & seen_tokens:
            continue  # Skip overlapping entities

        seen_tokens.update(token_indices)
        ents.append(span)

    doc.ents = ents
    return doc if ents else None


def collect_all_records() -> list[dict]:
    """Collect records from all dataset directories."""
    all_records = []

    for ds_name, limit in DATASET_LIMITS.items():
        ds_dir = DATASETS_DIR / ds_name
        if not ds_dir.exists():
            print(f"  [skip] {ds_name} not found at {ds_dir}")
            continue

        # Load train split (primary training data)
        train_file = ds_dir / "train.jsonl"
        records = load_jsonl(train_file, max_records=limit)

        # Also load validation if train is small
        if len(records) < limit:
            val_file = ds_dir / "validation.jsonl"
            remaining = limit - len(records)
            records.extend(load_jsonl(val_file, max_records=remaining))

        print(f"  {ds_name}: loaded {len(records)} records (limit: {limit})")
        all_records.extend(records)

    return all_records


def convert_to_docbin(records: list[dict], nlp) -> tuple[DocBin, DocBin, dict]:
    """Convert records to train/dev DocBin pair.

    Returns (train_db, dev_db, stats).
    """
    random.seed(SEED)
    random.shuffle(records)

    split_idx = int(len(records) * (1 - DEV_RATIO))
    train_records = records[:split_idx]
    dev_records = records[split_idx:]

    train_db = DocBin()
    dev_db = DocBin()
    stats = {
        "total_records": len(records),
        "train_records": 0,
        "dev_records": 0,
        "skipped": 0,
        "labels": {},
    }

    for rec in train_records:
        doc = build_doc(nlp, rec["text"], rec["entities"])
        if doc:
            train_db.add(doc)
            stats["train_records"] += 1
            for ent in doc.ents:
                stats["labels"][ent.label_] = stats["labels"].get(ent.label_, 0) + 1
        else:
            stats["skipped"] += 1

    for rec in dev_records:
        doc = build_doc(nlp, rec["text"], rec["entities"])
        if doc:
            dev_db.add(doc)
            stats["dev_records"] += 1
            for ent in doc.ents:
                stats["labels"][ent.label_] = stats["labels"].get(ent.label_, 0) + 1
        else:
            stats["skipped"] += 1

    return train_db, dev_db, stats


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading spaCy blank English model for tokenization...")
    nlp = spacy.blank("en")

    print("\nCollecting records from all datasets...")
    records = collect_all_records()

    if not records:
        print("\nERROR: No records found. Run 01_download_datasets.py first.")
        return

    print(f"\nTotal records collected: {len(records)}")
    print(f"Converting to spaCy DocBin format (dev ratio: {DEV_RATIO})...")

    train_db, dev_db, stats = convert_to_docbin(records, nlp)

    train_path = OUTPUT_DIR / "train.spacy"
    dev_path = OUTPUT_DIR / "dev.spacy"

    train_db.to_disk(train_path)
    dev_db.to_disk(dev_path)

    print(f"\n{'=' * 60}")
    print("Conversion Summary")
    print(f"{'=' * 60}")
    print(f"  Total input records: {stats['total_records']:,}")
    print(f"  Train docs:          {stats['train_records']:,}")
    print(f"  Dev docs:            {stats['dev_records']:,}")
    print(f"  Skipped (no valid entities): {stats['skipped']:,}")
    print(f"\n  Entity label distribution:")
    for label, count in sorted(stats["labels"].items(), key=lambda x: -x[1]):
        print(f"    {label:20s}  {count:,}")
    print(f"\n  Train output: {train_path}")
    print(f"  Dev output:   {dev_path}")
    print(f"\nNext step: python 03_generate_custom_data.py  (optional, then python 04_train.py)")


if __name__ == "__main__":
    main()
