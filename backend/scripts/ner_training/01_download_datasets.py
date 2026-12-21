"""
Step 1: Download NER training datasets from HuggingFace Hub.

Downloads 10 datasets:
  1. OntoNotes 5 — General English NER (DATE, MONEY, CARDINAL, GPE, ORG, PERSON, etc.)
  2. BC5CDR      — Medical (DISEASE + CHEMICAL), ~16.4K articles
  3. WikiANN     — English NER (PERSON, ORG, GPE), diverse names
  4. FiNER-139   — Financial entities, sample 5K
  5. FoodBase    — Nutrition/Food entities, ~3K sentences
  6. CrossNER    — CS/AI + Science entities (algorithm, protein, etc.)
  7. CoNLL-2003  — General English NER benchmark (PERSON, ORG, GPE, MISC)
  8. JNLPBA      — Biomedical entities (protein, DNA, RNA, cell types)
  9. InLegalNER  — Indian legal entities (court, statute, judge, etc.)
  10. MultiNERD  — 15 entity types from Wikipedia (ANIMAL, PLANT, VEHICLE, etc.)
  11. (Custom)   — Generated in 03_generate_custom_data.py

Requirements:
  pip install datasets
"""

import json
import os
import sys
from pathlib import Path

DATASETS_DIR = Path(__file__).resolve().parent.parent.parent / "models" / "datasets"


def download_bc5cdr():
    """Download BC5CDR biomedical NER dataset (DISEASE + CHEMICAL)."""
    from datasets import load_dataset

    out = DATASETS_DIR / "bc5cdr"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] BC5CDR already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading BC5CDR from HuggingFace...")

    ds = load_dataset("bigbio/bc5cdr", "bc5cdr_bigbio_kb", trust_remote_code=True)

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        records = []
        for item in split:
            passages = item.get("passages", [])
            entities = item.get("entities", [])

            # Reconstruct full text from passages
            text_parts = []
            for p in passages:
                text_parts.append(p["text"][0] if isinstance(p["text"], list) else p["text"])
            full_text = " ".join(text_parts)

            ents = []
            for ent in entities:
                offsets = ent.get("offsets", [])
                ent_type = ent.get("type", "")
                ent_text = ent.get("text", [])
                if isinstance(ent_text, list):
                    ent_text = ent_text[0] if ent_text else ""

                # Map BC5CDR types to our labels
                label = None
                if ent_type == "Disease" or ent_type == "disease":
                    label = "DISEASE"
                elif ent_type == "Chemical" or ent_type == "chemical":
                    label = "CHEMICAL"

                if label and offsets:
                    for offset in offsets:
                        start = offset[0] if isinstance(offset, list) else offset
                        end = offset[1] if isinstance(offset, list) else start + len(ent_text)
                        ents.append({
                            "start": start,
                            "end": end,
                            "label": label,
                            "text": ent_text,
                        })

            records.append({"text": full_text, "entities": ents})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  BC5CDR {split_name}: {len(records)} records → {out_file}")


def download_wikiann():
    """Download WikiANN English NER dataset (PERSON, ORG, LOC).

    Naamapadam only has Indian-script languages (Hindi, Tamil, etc.),
    not English. WikiANN has English NER with diverse names including
    Indian names that appear in English Wikipedia.
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "wikiann"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] WikiANN already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading WikiANN (English) from HuggingFace...")

    ds = load_dataset("wikiann", "en", trust_remote_code=True)

    # WikiANN BIO tags: O=0, B-PER=1, I-PER=2, B-ORG=3, I-ORG=4, B-LOC=5, I-LOC=6
    # NOTE: WikiANN "LOC" is mostly political entities (cities, countries) = GPE in spaCy
    bio_to_label = {
        1: "PERSON", 2: "PERSON",
        3: "ORG", 4: "ORG",
        5: "GPE", 6: "GPE",  # Changed from LOC to GPE — WikiANN locations are mostly political
    }
    bio_is_begin = {1, 3, 5}

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        # Sample 10K from train, use all validation/test
        max_samples = 10000 if split_name == "train" else len(split)
        indices = range(min(max_samples, len(split)))

        records = []
        for idx in indices:
            item = split[int(idx)]
            tokens = item["tokens"]
            ner_tags = item["ner_tags"]

            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            entities = []
            current_ent = None
            for i, tag in enumerate(ner_tags):
                label = bio_to_label.get(tag)
                if tag in bio_is_begin:
                    if current_ent:
                        entities.append(current_ent)
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif label and current_ent and current_ent["label"] == label:
                    current_ent["end"] = char_offsets[i][1]
                    current_ent["text"] += " " + tokens[i]
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  WikiANN {split_name}: {len(records)} records → {out_file}")


def download_finer139():
    """Download FiNER-139 financial NER dataset (5K sample)."""
    from datasets import load_dataset

    out = DATASETS_DIR / "finer139"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] FiNER-139 already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading FiNER-139 from HuggingFace...")

    ds = load_dataset("nlpaueb/finer-139", trust_remote_code=True)

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        max_samples = 5000 if split_name == "train" else len(split)
        indices = range(min(max_samples, len(split)))

        records = []
        for idx in indices:
            item = split[int(idx)]
            tokens = item["tokens"]
            ner_tags = item["ner_tags"]

            # The NER tags use numeric IDs; we need the tag names
            # FiNER-139 has 139 entity types in B-/I- format
            # We'll group them into a general FIN_ENTITY label
            tag_names = split.features["ner_tags"].feature.names if hasattr(split.features["ner_tags"], "feature") else None

            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            entities = []
            current_ent = None
            for i, tag_id in enumerate(ner_tags):
                if tag_names and tag_id > 0:
                    tag_name = tag_names[tag_id]
                elif tag_id == 0:
                    tag_name = "O"
                else:
                    tag_name = "O"

                if tag_name.startswith("B-"):
                    if current_ent:
                        entities.append(current_ent)
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": "FIN_ENTITY",
                        "text": tokens[i],
                        "original_label": tag_name[2:],
                    }
                elif tag_name.startswith("I-") and current_ent:
                    current_ent["end"] = char_offsets[i][1]
                    current_ent["text"] += " " + tokens[i]
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  FiNER-139 {split_name}: {len(records)} records → {out_file}")


def download_foodbase():
    """Download food entity dataset.

    FoodBase may not be directly on HuggingFace. We try multiple sources.
    Falls back to creating a placeholder with instructions.
    """
    out = DATASETS_DIR / "foodbase"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] FoodBase already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Attempting FoodBase download...")

    # Try HuggingFace first
    try:
        from datasets import load_dataset
        ds = load_dataset("FoodBase/FoodBase", trust_remote_code=True)
        # If this works, process it
        for split_name in ds:
            split = ds[split_name]
            records = []
            for item in split:
                tokens = item.get("tokens", [])
                ner_tags = item.get("ner_tags", [])
                if not tokens:
                    continue

                text = ""
                char_offsets = []
                for tok in tokens:
                    start = len(text)
                    text += tok
                    char_offsets.append((start, len(text)))
                    text += " "
                text = text.rstrip()

                entities = []
                current_ent = None
                for i, tag in enumerate(ner_tags):
                    tag_name = str(tag)
                    if tag_name.startswith("B-") or (isinstance(tag, int) and tag == 1):
                        if current_ent:
                            entities.append(current_ent)
                        current_ent = {
                            "start": char_offsets[i][0],
                            "end": char_offsets[i][1],
                            "label": "FOOD",
                            "text": tokens[i],
                        }
                    elif (tag_name.startswith("I-") or (isinstance(tag, int) and tag == 2)) and current_ent:
                        current_ent["end"] = char_offsets[i][1]
                        current_ent["text"] += " " + tokens[i]
                    else:
                        if current_ent:
                            entities.append(current_ent)
                            current_ent = None
                if current_ent:
                    entities.append(current_ent)

                if entities:
                    records.append({"text": text, "entities": entities})

            out_file = out / f"{split_name}.jsonl"
            with open(out_file, "w") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            print(f"  FoodBase {split_name}: {len(records)} records → {out_file}")
        return
    except Exception as e:
        print(f"  FoodBase HuggingFace download failed: {e}")

    # Generate synthetic food NER data as fallback
    print("  Generating synthetic food/nutrition NER data as fallback...")
    _generate_food_fallback(out)


def _generate_food_fallback(out_dir: Path):
    """Generate food/nutrition NER data from templates when dataset unavailable."""
    import random

    foods = [
        "quinoa", "chicken breast", "salmon", "brown rice", "avocado",
        "spinach", "blueberries", "sweet potato", "Greek yogurt", "almonds",
        "broccoli", "oatmeal", "lentils", "tofu", "kale", "eggs",
        "banana", "olive oil", "garlic", "turmeric", "ginger", "chia seeds",
        "walnuts", "chickpeas", "cauliflower", "bell pepper", "mushrooms",
        "cottage cheese", "tuna", "black beans", "edamame", "flaxseeds",
        "peanut butter", "mango", "beetroot", "asparagus", "coconut oil",
        "tempeh", "sardines", "Brussels sprouts", "pomegranate", "acai",
        "whey protein", "spirulina", "kimchi", "sauerkraut", "kombucha",
    ]

    nutrients = [
        "vitamin D", "omega-3", "iron", "calcium", "vitamin B12",
        "potassium", "magnesium", "zinc", "fiber", "protein",
        "vitamin C", "vitamin A", "folate", "selenium", "phosphorus",
        "vitamin E", "vitamin K", "thiamine", "riboflavin", "niacin",
        "biotin", "chromium", "manganese", "copper", "iodine",
    ]

    templates = [
        ("{food} is an excellent source of {nutrient}.", ["FOOD", "NUTRIENT"]),
        ("Adding {food} to your diet provides essential {nutrient}.", ["FOOD", "NUTRIENT"]),
        ("A serving of {food} contains high levels of {nutrient}.", ["FOOD", "NUTRIENT"]),
        ("{food} and {food2} are both rich in {nutrient}.", ["FOOD", "FOOD", "NUTRIENT"]),
        ("For {nutrient} deficiency, doctors recommend eating {food}.", ["NUTRIENT", "FOOD"]),
        ("The {nutrient} content of {food} makes it a superfood.", ["NUTRIENT", "FOOD"]),
        ("{food} is a popular choice for a healthy breakfast.", ["FOOD"]),
        ("Studies show {food} can boost {nutrient} absorption.", ["FOOD", "NUTRIENT"]),
        ("Replace processed snacks with {food} for better nutrition.", ["FOOD"]),
        ("A diet rich in {food} and {food2} supports overall health.", ["FOOD", "FOOD"]),
    ]

    random.seed(42)
    records = []
    for _ in range(2000):
        template, labels = random.choice(templates)
        food1 = random.choice(foods)
        food2 = random.choice([f for f in foods if f != food1])
        nutrient1 = random.choice(nutrients)

        text = template.replace("{food}", food1, 1)
        text = text.replace("{food2}", food2, 1)
        text = text.replace("{nutrient}", nutrient1, 1)

        entities = []
        for label in labels:
            if label == "FOOD":
                target = food1 if food1 in text else food2
                idx = text.find(target)
                if idx >= 0:
                    entities.append({
                        "start": idx,
                        "end": idx + len(target),
                        "label": "FOOD",
                        "text": target,
                    })
                    # Prevent double-matching the same occurrence
                    if target == food1:
                        food1 = "##USED##"
            elif label == "NUTRIENT":
                idx = text.find(nutrient1)
                if idx >= 0:
                    entities.append({
                        "start": idx,
                        "end": idx + len(nutrient1),
                        "label": "NUTRIENT",
                        "text": nutrient1,
                    })

        if entities:
            records.append({"text": text, "entities": entities})

    # 80/20 train/dev split
    split_idx = int(len(records) * 0.8)
    random.shuffle(records)
    train_records = records[:split_idx]
    dev_records = records[split_idx:]

    for split_name, recs in [("train", train_records), ("validation", dev_records)]:
        out_file = out_dir / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
        print(f"  FoodBase (synthetic) {split_name}: {len(recs)} records → {out_file}")


def download_ontonotes():
    """Download OntoNotes 5 NER dataset — the dataset en_core_web_sm was trained on.

    Contains ALL standard spaCy entity types:
    PERSON, ORG, GPE, LOC, DATE, TIME, MONEY, CARDINAL, ORDINAL,
    PERCENT, NORP, FAC, EVENT, WORK_OF_ART, LAW, LANGUAGE, QUANTITY
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "ontonotes"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] OntoNotes already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading OntoNotes 5 from HuggingFace (tner/ontonotes5)...")

    try:
        ds = load_dataset("tner/ontonotes5", trust_remote_code=True)
    except Exception as e:
        print(f"  tner/ontonotes5 failed: {e}")
        print("  Trying conll2012_ontonotesv5...")
        try:
            ds = load_dataset("conll2012_ontonotesv5", "english_v4", trust_remote_code=True)
        except Exception as e2:
            print(f"  conll2012_ontonotesv5 also failed: {e2}")
            print("  WARNING: OntoNotes unavailable. Will rely on synthetic data.")
            return

    # tner/ontonotes5 tag ID → BIO label mapping (from HuggingFace dataset card)
    TAG_ID_TO_LABEL = {
        0: "O",
        1: "B-CARDINAL", 2: "B-DATE", 3: "I-DATE",
        4: "B-PERSON", 5: "I-PERSON", 6: "B-NORP",
        7: "B-GPE", 8: "I-GPE", 9: "B-LAW", 10: "I-LAW",
        11: "B-ORG", 12: "I-ORG", 13: "B-PERCENT", 14: "I-PERCENT",
        15: "B-ORDINAL", 16: "B-MONEY", 17: "I-MONEY",
        18: "B-WORK_OF_ART", 19: "I-WORK_OF_ART",
        20: "B-FAC", 21: "B-TIME", 22: "I-CARDINAL",
        23: "B-LOC", 24: "B-QUANTITY", 25: "I-QUANTITY",
        26: "I-NORP", 27: "I-LOC", 28: "B-PRODUCT",
        29: "I-TIME", 30: "B-EVENT", 31: "I-EVENT",
        32: "I-FAC", 33: "B-LANGUAGE", 34: "I-PRODUCT",
        35: "I-ORDINAL", 36: "I-LANGUAGE",
    }

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        # Use full train set (up to 18.5K) for maximum DATE/MONEY/CARDINAL coverage
        max_samples = 18500 if split_name == "train" else min(5000, len(split))
        indices = range(min(max_samples, len(split)))

        records = []
        for idx in indices:
            item = split[int(idx)]
            tokens = item.get("tokens", [])
            ner_tags = item.get("tags", item.get("ner_tags", []))

            if not tokens or not ner_tags:
                continue

            # Build text from tokens
            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            # Convert BIO tags to entities
            entities = []
            current_ent = None

            for i, tag_id in enumerate(ner_tags):
                # Resolve tag name from integer ID or string
                if isinstance(tag_id, int):
                    tag_name = TAG_ID_TO_LABEL.get(tag_id, "O")
                elif isinstance(tag_id, str):
                    tag_name = tag_id
                else:
                    tag_name = "O"

                if tag_name.startswith("B-"):
                    if current_ent:
                        entities.append(current_ent)
                    label = tag_name[2:]
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif tag_name.startswith("I-") and current_ent:
                    current_label = tag_name[2:]
                    if current_label == current_ent["label"]:
                        current_ent["end"] = char_offsets[i][1]
                        current_ent["text"] += " " + tokens[i]
                    else:
                        entities.append(current_ent)
                        current_ent = None
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  OntoNotes {split_name}: {len(records)} records → {out_file}")

        # Print label distribution for train split
        if split_name == "train":
            label_counts = {}
            for rec in records:
                for ent in rec["entities"]:
                    label_counts[ent["label"]] = label_counts.get(ent["label"], 0) + 1
            print(f"  Label distribution (train):")
            for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
                print(f"    {label:20s}  {count:,}")


def download_crossner():
    """Download CrossNER dataset (CS/AI + Science entities).

    AI domain: algorithm, programminglanguage, task, field, conference, etc.
    Science domain: protein, chemicalcompound, enzyme, scientist, etc.
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "crossner"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] CrossNER already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading CrossNER from HuggingFace...")

    # Label mapping: CrossNER domain labels → standardized labels
    LABEL_MAP = {
        # Standard types
        "person": "PERSON", "researcher": "PERSON", "scientist": "PERSON",
        "organization": "ORG", "university": "ORG",
        "country": "GPE", "location": "LOC",
        "event": "EVENT", "conference": "EVENT", "award": "EVENT",
        "product": "PRODUCT",
        # CS/Tech domain
        "algorithm": "TECH_TERM", "programminglanguage": "TECH_TERM",
        "task": "TECH_TERM", "field": "TECH_TERM", "metrics": "TECH_TERM",
        # Science domain
        "protein": "PROTEIN", "enzyme": "CHEMICAL",
        "chemicalcompound": "CHEMICAL", "chemicalelement": "CHEMICAL",
        "astronomicalobject": "MISC", "academicjournal": "WORK_OF_ART",
        "discipline": "TECH_TERM", "theory": "TECH_TERM",
        "misc": "MISC",
    }

    # We want AI and Science domains
    configs = ["ai", "science"]
    all_records = {"train": [], "validation": [], "test": []}

    for config in configs:
        try:
            ds = load_dataset("DFKI-SLT/cross_ner", config, trust_remote_code=True)
        except Exception as e:
            print(f"  CrossNER config '{config}' failed: {e}")
            continue

        for split_name in ["train", "validation", "test"]:
            if split_name not in ds:
                continue
            split = ds[split_name]

            tag_names = None
            ner_feat = split.features.get("ner_tags")
            if ner_feat and hasattr(ner_feat, "feature"):
                tag_names = ner_feat.feature.names

            for item in split:
                tokens = item.get("tokens", [])
                ner_tags = item.get("ner_tags", [])
                if not tokens or not ner_tags:
                    continue

                text = ""
                char_offsets = []
                for tok in tokens:
                    start = len(text)
                    text += tok
                    char_offsets.append((start, len(text)))
                    text += " "
                text = text.rstrip()

                entities = []
                current_ent = None

                for i, tag_id in enumerate(ner_tags):
                    if tag_names and isinstance(tag_id, int) and tag_id > 0:
                        tag_name = tag_names[tag_id]
                    elif isinstance(tag_id, str):
                        tag_name = tag_id
                    else:
                        tag_name = "O"

                    if tag_name.startswith("B-"):
                        if current_ent:
                            entities.append(current_ent)
                        raw_label = tag_name[2:].lower()
                        label = LABEL_MAP.get(raw_label, raw_label.upper())
                        current_ent = {
                            "start": char_offsets[i][0],
                            "end": char_offsets[i][1],
                            "label": label,
                            "text": tokens[i],
                        }
                    elif tag_name.startswith("I-") and current_ent:
                        raw_label = tag_name[2:].lower()
                        mapped = LABEL_MAP.get(raw_label, raw_label.upper())
                        if mapped == current_ent["label"]:
                            current_ent["end"] = char_offsets[i][1]
                            current_ent["text"] += " " + tokens[i]
                        else:
                            entities.append(current_ent)
                            current_ent = None
                    else:
                        if current_ent:
                            entities.append(current_ent)
                            current_ent = None

                if current_ent:
                    entities.append(current_ent)

                if entities:
                    all_records[split_name].append({"text": text, "entities": entities})

        print(f"  CrossNER config '{config}' loaded successfully")

    for split_name, records in all_records.items():
        if not records:
            continue
        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  CrossNER {split_name}: {len(records)} records → {out_file}")

    if not any(all_records.values()):
        print("  WARNING: No CrossNER data could be loaded.")


def download_conll2003():
    """Download CoNLL-2003 NER dataset (PERSON, ORG, GPE, MISC).

    Standard English NER benchmark — ~14K training sentences.
    Reinforces core entity types with high-quality annotations.
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "conll2003"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] CoNLL-2003 already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading CoNLL-2003 from HuggingFace...")

    # CoNLL LOC includes cities/countries → map to GPE (like WikiANN)
    LABEL_MAP = {
        "PER": "PERSON",
        "ORG": "ORG",
        "LOC": "GPE",
        "MISC": "MISC",
    }

    try:
        ds = load_dataset("eriktks/conll2003", trust_remote_code=True)
    except Exception as e:
        print(f"  eriktks/conll2003 failed: {e}")
        try:
            ds = load_dataset("conll2003", trust_remote_code=True)
        except Exception as e2:
            print(f"  conll2003 also failed: {e2}")
            print("  WARNING: CoNLL-2003 unavailable.")
            return

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        tag_names = None
        ner_feat = split.features.get("ner_tags")
        if ner_feat and hasattr(ner_feat, "feature"):
            tag_names = ner_feat.feature.names

        records = []
        for item in split:
            tokens = item.get("tokens", [])
            ner_tags = item.get("ner_tags", [])
            if not tokens or not ner_tags:
                continue

            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            entities = []
            current_ent = None

            for i, tag_id in enumerate(ner_tags):
                if tag_names and isinstance(tag_id, int) and tag_id > 0:
                    tag_name = tag_names[tag_id]
                elif isinstance(tag_id, str):
                    tag_name = tag_id
                else:
                    tag_name = "O"

                if tag_name.startswith("B-"):
                    if current_ent:
                        entities.append(current_ent)
                    raw_label = tag_name[2:]
                    label = LABEL_MAP.get(raw_label, raw_label)
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif tag_name.startswith("I-") and current_ent:
                    raw_label = tag_name[2:]
                    mapped = LABEL_MAP.get(raw_label, raw_label)
                    if mapped == current_ent["label"]:
                        current_ent["end"] = char_offsets[i][1]
                        current_ent["text"] += " " + tokens[i]
                    else:
                        entities.append(current_ent)
                        current_ent = None
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  CoNLL-2003 {split_name}: {len(records)} records → {out_file}")


def download_jnlpba():
    """Download JNLPBA biomedical NER dataset.

    5 entity types: protein, DNA, RNA, cell_line, cell_type.
    ~18K training examples — complements BC5CDR for biomedical coverage.
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "jnlpba"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] JNLPBA already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading JNLPBA from HuggingFace...")

    LABEL_MAP = {
        "protein": "PROTEIN",
        "DNA": "BIO_ENTITY",
        "RNA": "BIO_ENTITY",
        "cell_line": "BIO_ENTITY",
        "cell_type": "BIO_ENTITY",
    }

    try:
        ds = load_dataset("jnlpba", trust_remote_code=True)
    except Exception as e:
        print(f"  jnlpba failed: {e}")
        try:
            ds = load_dataset("jnlpba/jnlpba", trust_remote_code=True)
        except Exception as e2:
            print(f"  jnlpba/jnlpba also failed: {e2}")
            print("  WARNING: JNLPBA unavailable.")
            return

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        tag_names = None
        ner_feat = split.features.get("ner_tags")
        if ner_feat and hasattr(ner_feat, "feature"):
            tag_names = ner_feat.feature.names

        max_samples = 10000 if split_name == "train" else len(split)
        indices = range(min(max_samples, len(split)))

        records = []
        for idx in indices:
            item = split[int(idx)]
            tokens = item.get("tokens", [])
            ner_tags = item.get("ner_tags", [])
            if not tokens or not ner_tags:
                continue

            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            entities = []
            current_ent = None

            for i, tag_id in enumerate(ner_tags):
                if tag_names and isinstance(tag_id, int) and tag_id > 0:
                    tag_name = tag_names[tag_id]
                elif isinstance(tag_id, str):
                    tag_name = tag_id
                else:
                    tag_name = "O"

                if tag_name.startswith("B-"):
                    if current_ent:
                        entities.append(current_ent)
                    raw_label = tag_name[2:]
                    label = LABEL_MAP.get(raw_label, raw_label.upper())
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif tag_name.startswith("I-") and current_ent:
                    raw_label = tag_name[2:]
                    mapped = LABEL_MAP.get(raw_label, raw_label.upper())
                    if mapped == current_ent["label"]:
                        current_ent["end"] = char_offsets[i][1]
                        current_ent["text"] += " " + tokens[i]
                    else:
                        entities.append(current_ent)
                        current_ent = None
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  JNLPBA {split_name}: {len(records)} records → {out_file}")


def download_inlegalner():
    """Download InLegalNER dataset (Indian legal NER).

    14 entity types from Indian legal documents: PETITIONER, RESPONDENT,
    JUDGE, COURT, STATUTE, PROVISION, PRECEDENT, CASE_NUMBER, DATE, etc.
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "inlegalner"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] InLegalNER already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading InLegalNER from HuggingFace...")

    # Map Indian legal entity types to broader categories
    LABEL_MAP = {
        "PETITIONER": "PERSON", "RESPONDENT": "PERSON",
        "JUDGE": "PERSON", "LAWYER": "PERSON",
        "WITNESS": "PERSON", "OTHER_PERSON": "PERSON",
        "COURT": "ORG", "ORG": "ORG",
        "GPE": "GPE",
        "STATUTE": "LAW", "PROVISION": "LAW", "PRECEDENT": "LAW",
        "CASE_NUMBER": "LEGAL_REF",
        "DATE": "DATE",
    }

    try:
        ds = load_dataset("opennyaiorg/InLegalNER", trust_remote_code=True)
    except Exception as e:
        print(f"  opennyaiorg/InLegalNER failed: {e}")
        try:
            ds = load_dataset("opennyaiorg/indian_legal_ner", trust_remote_code=True)
        except Exception as e2:
            print(f"  Alternative also failed: {e2}")
            print("  WARNING: InLegalNER unavailable.")
            return

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        tag_names = None
        ner_feat = split.features.get("ner_tags")
        if ner_feat and hasattr(ner_feat, "feature"):
            tag_names = ner_feat.feature.names

        max_samples = 5000 if split_name == "train" else len(split)
        indices = range(min(max_samples, len(split)))

        records = []
        for idx in indices:
            item = split[int(idx)]
            tokens = item.get("tokens", [])
            ner_tags = item.get("ner_tags", [])
            if not tokens or not ner_tags:
                continue

            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            entities = []
            current_ent = None

            for i, tag_id in enumerate(ner_tags):
                if tag_names and isinstance(tag_id, int) and tag_id > 0:
                    tag_name = tag_names[tag_id]
                elif isinstance(tag_id, str):
                    tag_name = tag_id
                else:
                    tag_name = "O"

                if tag_name.startswith("B-"):
                    if current_ent:
                        entities.append(current_ent)
                    raw_label = tag_name[2:]
                    label = LABEL_MAP.get(raw_label, raw_label)
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif tag_name.startswith("I-") and current_ent:
                    raw_label = tag_name[2:]
                    mapped = LABEL_MAP.get(raw_label, raw_label)
                    if mapped == current_ent["label"]:
                        current_ent["end"] = char_offsets[i][1]
                        current_ent["text"] += " " + tokens[i]
                    else:
                        entities.append(current_ent)
                        current_ent = None
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  InLegalNER {split_name}: {len(records)} records → {out_file}")


def download_multinerd():
    """Download MultiNERD dataset (8 new entity domains + reinforcement).

    Babelscape/multinerd — 2.2M examples, 15 entity types, Wikipedia/Wikinews.
    New types: ANIMAL, PLANT, VEHICLE, CELESTIAL_BODY, BIOLOGICAL_ENTITY,
               INSTRUMENT, MEDIA, MYTHOLOGICAL
    Reinforces: PERSON, ORG, LOC, DISEASE, EVENT, FOOD, TIME
    """
    from datasets import load_dataset

    out = DATASETS_DIR / "multinerd"
    if out.exists() and any(out.iterdir()):
        print(f"  [skip] MultiNERD already downloaded at {out}")
        return

    out.mkdir(parents=True, exist_ok=True)
    print("  Downloading MultiNERD from HuggingFace (Babelscape/multinerd)...")

    # MultiNERD BIO tag IDs → our labels
    # Odd IDs = B- (begin), Even IDs = I- (inside), 0 = O
    BIO_TO_LABEL = {
        1: "PERSON", 2: "PERSON",       # PER
        3: "ORG", 4: "ORG",             # ORG
        5: "LOC", 6: "LOC",             # LOC
        7: "ANIMAL", 8: "ANIMAL",        # ANIM
        9: "BIOLOGICAL_ENTITY", 10: "BIOLOGICAL_ENTITY",  # BIO
        11: "CELESTIAL_BODY", 12: "CELESTIAL_BODY",       # CEL
        13: "DISEASE", 14: "DISEASE",    # DIS
        15: "EVENT", 16: "EVENT",        # EVE
        17: "FOOD", 18: "FOOD",          # FOOD
        19: "INSTRUMENT", 20: "INSTRUMENT",  # INST
        21: "MEDIA", 22: "MEDIA",        # MEDIA
        23: "MYTHOLOGICAL", 24: "MYTHOLOGICAL",  # MYTH
        25: "PLANT", 26: "PLANT",        # PLANT
        27: "TIME", 28: "TIME",          # TIME
        29: "VEHICLE", 30: "VEHICLE",    # VEHI
    }
    BIO_IS_BEGIN = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29}

    try:
        ds = load_dataset(
            "Babelscape/multinerd",
            trust_remote_code=True,
            verification_mode="no_checks",
        )
    except Exception as e:
        print(f"  Babelscape/multinerd failed: {e}")
        print("  WARNING: MultiNERD unavailable.")
        return

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]

        # Filter English only, sample up to 15K train / 3K validation
        max_samples = 15000 if split_name == "train" else 3000

        records = []
        for item in split:
            if item.get("lang", "") != "en":
                continue

            tokens = item.get("tokens", [])
            ner_tags = item.get("ner_tags", [])
            if not tokens or not ner_tags:
                continue

            # Build text from tokens with char offsets
            text = ""
            char_offsets = []
            for tok in tokens:
                start = len(text)
                text += tok
                char_offsets.append((start, len(text)))
                text += " "
            text = text.rstrip()

            # Convert BIO tags to entities
            entities = []
            current_ent = None

            for i, tag in enumerate(ner_tags):
                label = BIO_TO_LABEL.get(tag)
                if tag in BIO_IS_BEGIN:
                    if current_ent:
                        entities.append(current_ent)
                    current_ent = {
                        "start": char_offsets[i][0],
                        "end": char_offsets[i][1],
                        "label": label,
                        "text": tokens[i],
                    }
                elif label and current_ent and current_ent["label"] == label:
                    current_ent["end"] = char_offsets[i][1]
                    current_ent["text"] += " " + tokens[i]
                else:
                    if current_ent:
                        entities.append(current_ent)
                        current_ent = None

            if current_ent:
                entities.append(current_ent)

            if entities:
                records.append({"text": text, "entities": entities})

            if len(records) >= max_samples:
                break

        out_file = out / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for rec in records:
                f.write(json.dumps(rec) + "\n")
        print(f"  MultiNERD {split_name}: {len(records)} English records → {out_file}")

        # Print label distribution for train split
        if split_name == "train":
            label_counts = {}
            for rec in records:
                for ent in rec["entities"]:
                    label_counts[ent["label"]] = label_counts.get(ent["label"], 0) + 1
            print(f"  Label distribution (train):")
            for label, count in sorted(label_counts.items(), key=lambda x: -x[1]):
                print(f"    {label:20s}  {count:,}")


def main():
    print(f"Dataset directory: {DATASETS_DIR}")
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1/10] OntoNotes 5 (General English NER: DATE, MONEY, CARDINAL, GPE, etc.)")
    download_ontonotes()

    print("\n[2/10] BC5CDR (Medical: DISEASE + CHEMICAL)")
    download_bc5cdr()

    print("\n[3/10] WikiANN (English NER: PERSON, ORG, GPE)")
    download_wikiann()

    print("\n[4/10] FiNER-139 (Financial entities)")
    download_finer139()

    print("\n[5/10] FoodBase (Food + Nutrition entities)")
    download_foodbase()

    print("\n[6/10] CrossNER (CS/AI + Science entities)")
    download_crossner()

    print("\n[7/10] CoNLL-2003 (General English NER: PERSON, ORG, GPE, MISC)")
    download_conll2003()

    print("\n[8/10] JNLPBA (Biomedical: protein, DNA, RNA, cell types)")
    download_jnlpba()

    print("\n[9/10] InLegalNER (Indian legal entities)")
    download_inlegalner()

    print("\n[10/10] MultiNERD (15 entity types: ANIMAL, PLANT, VEHICLE, etc.)")
    download_multinerd()

    # Print summary
    print("\n" + "=" * 60)
    print("Download Summary")
    print("=" * 60)
    total = 0
    for ds_dir in sorted(DATASETS_DIR.iterdir()):
        if not ds_dir.is_dir():
            continue
        count = 0
        for f in ds_dir.glob("*.jsonl"):
            with open(f) as fh:
                count += sum(1 for _ in fh)
        total += count
        print(f"  {ds_dir.name}: {count:,} records")
    print(f"  TOTAL: {total:,} records")
    print(f"\nDatasets saved to: {DATASETS_DIR}")
    print("Next step: python 02_convert_to_spacy.py")


if __name__ == "__main__":
    main()
