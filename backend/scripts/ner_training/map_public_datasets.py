"""
Map external NER dataset labels to our 200-type entity taxonomy.

Reads downloaded raw datasets (JSONL files from download_datasets.py),
converts their native labels to our taxonomy using label maps from
entity_taxonomy.py, and outputs unified annotation format.

Unified output format (per line):
{
    "tokens": ["The", "patient", "has", "diabetes"],
    "labels": ["O", "O", "O", "B-disease"],
    "source": "bc5cdr"
}

Usage:
    python -m backend.scripts.ner_training.map_public_datasets [--input-dir DIR] [--output-dir DIR]
"""

import argparse
import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from backend.scripts.ner_training.entity_taxonomy import (
    ALL_LABEL_MAPS,
    ENTITY_TYPES,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_INPUT_DIR = Path(__file__).parent / "data" / "raw"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "mapped"


def _map_bio_tags(
    tokens: List[str],
    ner_tags: List,
    label_map: Dict[str, str],
    tag_names: Optional[List[str]] = None,
) -> Optional[Tuple[List[str], List[str]]]:
    """Convert BIO-tagged sequence using label map.

    Args:
        tokens: Token list.
        ner_tags: Tag list (either string labels or integer indices).
        label_map: External label → our label.
        tag_names: If ner_tags are integers, map via this list first.

    Returns:
        (tokens, mapped_labels) or None if no entities after mapping.
    """
    if len(tokens) != len(ner_tags):
        return None

    mapped_labels = []
    has_entity = False
    prev_mapped_label = None

    for tag in ner_tags:
        # Convert integer tags to string
        if isinstance(tag, int):
            if tag_names and 0 <= tag < len(tag_names):
                tag = tag_names[tag]
            else:
                mapped_labels.append("O")
                prev_mapped_label = None
                continue

        tag = str(tag)

        # Parse BIO prefix
        if tag == "O" or tag == "0":
            mapped_labels.append("O")
            prev_mapped_label = None
            continue

        prefix = ""
        label = tag
        if tag.startswith(("B-", "I-", "S-", "E-")):
            prefix = tag[:2]
            label = tag[2:]
        elif tag.startswith("B_") or tag.startswith("I_"):
            prefix = tag[0] + "-"
            label = tag[2:]

        # Map to our taxonomy
        if label in label_map:
            our_label = label_map[label]
            if our_label in ENTITY_TYPES:
                # Fix orphan I- tags: if I- but mapped label differs from prev, promote to B-
                if prefix == "I-" and our_label != prev_mapped_label:
                    prefix = "B-"
                # S- and E- from BIOES schemes → B- (single-token entity)
                if prefix in ("S-", "E-"):
                    prefix = "B-"
                mapped_labels.append(f"{prefix}{our_label}" if prefix else f"B-{our_label}")
                has_entity = True
                prev_mapped_label = our_label
            else:
                mapped_labels.append("O")
                prev_mapped_label = None
        else:
            mapped_labels.append("O")
            prev_mapped_label = None

    if not has_entity:
        return None

    return tokens, mapped_labels


def map_few_nerd(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map Few-NERD fine-grained labels to our taxonomy."""
    from backend.scripts.ner_training.entity_taxonomy import FEW_NERD_LABEL_MAP

    dataset_dir = input_dir / "few_nerd"
    if not dataset_dir.exists():
        logger.warning("Few-NERD not found. Run download_datasets.py first.")
        return {}

    stats = {}
    for split_file in dataset_dir.glob("*.jsonl"):
        split_name = split_file.stem
        mapped = []

        with open(split_file) as f:
            for line in f:
                data = json.loads(line)
                tokens = data["tokens"]
                # Few-NERD uses fine_ner_tags (string labels)
                tags = data.get("fine_ner_tags", data.get("ner_tags", []))

                # Few-NERD tags are string labels directly (not BIO-prefixed in some versions)
                mapped_labels = []
                has_entity = False
                prev_mapped_label = None

                for i, tag in enumerate(tags):
                    tag = str(tag)
                    if tag == "O" or tag == "0":
                        mapped_labels.append("O")
                        prev_mapped_label = None
                        continue

                    # Handle BIO prefix if present
                    if tag.startswith(("B-", "I-")):
                        prefix = tag[:2]
                        label = tag[2:]
                    else:
                        label = tag
                        prefix = None  # Will be determined after mapping

                    if label in FEW_NERD_LABEL_MAP:
                        our_label = FEW_NERD_LABEL_MAP[label]
                        # Determine BIO prefix based on mapped label continuity
                        if prefix is None:
                            prefix = "I-" if our_label == prev_mapped_label else "B-"
                        elif prefix == "I-" and our_label != prev_mapped_label:
                            # Orphan I- after label mapping changed the type
                            prefix = "B-"
                        mapped_labels.append(f"{prefix}{our_label}")
                        has_entity = True
                        prev_mapped_label = our_label
                    else:
                        mapped_labels.append("O")
                        prev_mapped_label = None

                if has_entity and len(tokens) == len(mapped_labels):
                    mapped.append({
                        "tokens": tokens,
                        "labels": mapped_labels,
                        "source": "few_nerd",
                    })

        out_file = output_dir / f"few_nerd_{split_name}.jsonl"
        with open(out_file, "w") as f:
            for m in mapped:
                f.write(json.dumps(m) + "\n")
        stats[split_name] = len(mapped)
        logger.info(f"  Few-NERD {split_name}: {len(mapped)} mapped samples")

    return stats


def map_token_dataset(
    input_dir: Path,
    output_dir: Path,
    dataset_name: str,
    label_map: Dict[str, str],
    tag_names: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Generic mapper for token-level BIO-tagged datasets (CoNLL, WNUT, etc.)."""
    dataset_dir = input_dir / dataset_name
    if not dataset_dir.exists():
        logger.warning(f"{dataset_name} not found. Run download_datasets.py first.")
        return {}

    stats = {}
    for split_file in dataset_dir.glob("*.jsonl"):
        split_name = split_file.stem
        mapped = []

        with open(split_file) as f:
            for line in f:
                data = json.loads(line)
                tokens = data["tokens"]
                tags = data.get("ner_tags", data.get("tags", []))

                result = _map_bio_tags(tokens, tags, label_map, tag_names)
                if result:
                    mapped.append({
                        "tokens": result[0],
                        "labels": result[1],
                        "source": dataset_name,
                    })

        out_file = output_dir / f"{dataset_name}_{split_name}.jsonl"
        with open(out_file, "w") as f:
            for m in mapped:
                f.write(json.dumps(m) + "\n")
        stats[split_name] = len(mapped)
        logger.info(f"  {dataset_name} {split_name}: {len(mapped)} mapped samples")

    return stats


def map_span_dataset(
    input_dir: Path,
    output_dir: Path,
    dataset_name: str,
    label_map: Dict[str, str],
) -> Dict[str, int]:
    """Map span-annotated datasets (text + entity spans) to token-level BIO format."""
    dataset_dir = input_dir / dataset_name
    if not dataset_dir.exists():
        logger.warning(f"{dataset_name} not found. Run download_datasets.py first.")
        return {}

    stats = {}
    for split_file in dataset_dir.glob("*.jsonl"):
        split_name = split_file.stem
        mapped = []

        with open(split_file) as f:
            for line in f:
                data = json.loads(line)
                text = data.get("text", "")
                entities = data.get("entities", [])

                if not text or not entities:
                    continue

                # Simple whitespace tokenization
                tokens = text.split()
                labels = ["O"] * len(tokens)

                # Build character → token index mapping
                char_to_token = {}
                char_pos = 0
                for i, token in enumerate(tokens):
                    start = text.find(token, char_pos)
                    if start == -1:
                        start = char_pos
                    for c in range(start, start + len(token)):
                        char_to_token[c] = i
                    char_pos = start + len(token)

                has_entity = False
                for ent in entities:
                    ent_label = ent.get("label", ent.get("type", ""))
                    if ent_label not in label_map:
                        continue
                    our_label = label_map[ent_label]
                    if our_label not in ENTITY_TYPES:
                        continue

                    start = ent.get("start", 0)
                    end = ent.get("end", 0)

                    # Find token indices for this span
                    token_indices = sorted(set(
                        char_to_token[c] for c in range(start, end)
                        if c in char_to_token
                    ))

                    if token_indices:
                        labels[token_indices[0]] = f"B-{our_label}"
                        for idx in token_indices[1:]:
                            labels[idx] = f"I-{our_label}"
                        has_entity = True

                if has_entity:
                    mapped.append({
                        "tokens": tokens,
                        "labels": labels,
                        "source": dataset_name,
                    })

        out_file = output_dir / f"{dataset_name}_{split_name}.jsonl"
        with open(out_file, "w") as f:
            for m in mapped:
                f.write(json.dumps(m) + "\n")
        stats[split_name] = len(mapped)
        logger.info(f"  {dataset_name} {split_name}: {len(mapped)} mapped samples")

    return stats


def map_indian_legal(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map Indian Legal NER dataset — handles multiple possible formats."""
    from backend.scripts.ner_training.entity_taxonomy import INDIAN_LEGAL_LABEL_MAP

    dataset_dir = input_dir / "indian_legal"
    if not dataset_dir.exists():
        logger.warning("Indian Legal NER not found. Run download_datasets.py first.")
        return {}

    stats = {}
    for split_file in dataset_dir.glob("*.jsonl"):
        split_name = split_file.stem
        mapped = []

        with open(split_file) as f:
            for line in f:
                data = json.loads(line)

                # Handle different formats
                if "tokens" in data and ("ner_tags" in data or "tags" in data or "labels" in data):
                    # Token-level format
                    tokens = data["tokens"]
                    tags = data.get("ner_tags", data.get("tags", data.get("labels", [])))
                    result = _map_bio_tags(tokens, tags, INDIAN_LEGAL_LABEL_MAP)
                    if result:
                        mapped.append({
                            "tokens": result[0],
                            "labels": result[1],
                            "source": "indian_legal",
                        })
                elif "text" in data and "entities" in data:
                    # Span-level format — handled by map_span_dataset
                    pass  # Will be caught by the span mapper
                elif "data" in data:
                    # Nested format
                    text = data["data"]
                    annotations = data.get("annotations", data.get("label", []))
                    if isinstance(text, str) and annotations:
                        tokens = text.split()
                        labels = ["O"] * len(tokens)
                        has_entity = False

                        for ann in annotations:
                            if isinstance(ann, (list, tuple)) and len(ann) >= 3:
                                start, end, label = ann[0], ann[1], ann[2]
                                if label in INDIAN_LEGAL_LABEL_MAP:
                                    our_label = INDIAN_LEGAL_LABEL_MAP[label]
                                    # Find token range for this annotation
                                    ann_token_indices = []
                                    char_pos_inner = 0
                                    for i, token in enumerate(tokens):
                                        t_start = text.find(token, char_pos_inner)
                                        if t_start == -1:
                                            t_start = char_pos_inner
                                        t_end = t_start + len(token)
                                        if t_start >= start and t_end <= end:
                                            ann_token_indices.append(i)
                                        char_pos_inner = t_end
                                    if ann_token_indices:
                                        labels[ann_token_indices[0]] = f"B-{our_label}"
                                        for idx in ann_token_indices[1:]:
                                            labels[idx] = f"I-{our_label}"
                                        has_entity = True

                        if has_entity:
                            mapped.append({
                                "tokens": tokens,
                                "labels": labels,
                                "source": "indian_legal",
                            })

        out_file = output_dir / f"indian_legal_{split_name}.jsonl"
        with open(out_file, "w") as f:
            for m in mapped:
                f.write(json.dumps(m) + "\n")
        stats[split_name] = len(mapped)
        logger.info(f"  Indian Legal {split_name}: {len(mapped)} mapped samples")

    return stats


# CoNLL-2003 tag names (integer → string mapping)
CONLL_TAG_NAMES = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

# WNUT-2017 tag names
WNUT_TAG_NAMES = [
    "O",
    "B-corporation", "I-corporation",
    "B-creative-work", "I-creative-work",
    "B-group", "I-group",
    "B-location", "I-location",
    "B-person", "I-person",
    "B-product", "I-product",
]


def map_ontonotes(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map OntoNotes 5 — UPPERCASE labels pass through as-is.

    OntoNotes native labels (B-PERSON, B-DATE, B-MONEY, etc.) are already
    in the correct UPPERCASE format matching en_core_web_lg pretrained weights.
    No label mapping needed — just reformat to our unified output format.
    """
    from backend.scripts.ner_training.entity_taxonomy import TRAINING_LABEL_REMAP

    # Valid UPPERCASE OntoNotes labels (values of our remap + LOC which isn't remapped)
    valid_upper = set(TRAINING_LABEL_REMAP.values()) | {"LOC"}

    dataset_dir = input_dir / "ontonotes"
    if not dataset_dir.exists():
        logger.warning("OntoNotes not found. Run: download_datasets.py --datasets ontonotes")
        return {}

    stats = {}
    for split_file in dataset_dir.glob("*.jsonl"):
        split_name = split_file.stem
        mapped = []

        with open(split_file) as f:
            for line in f:
                data = json.loads(line)
                tokens = data.get("tokens", [])
                tags = data.get("ner_tags", data.get("tags", []))

                if not tokens or not tags or len(tokens) != len(tags):
                    continue

                # Pass through UPPERCASE BIO tags, drop unknown labels
                labels = []
                has_entity = False
                for tag in tags:
                    tag = str(tag)
                    if tag == "O":
                        labels.append("O")
                    elif tag.startswith(("B-", "I-")):
                        entity_type = tag[2:]
                        if entity_type in valid_upper:
                            labels.append(tag)
                            if tag.startswith("B-"):
                                has_entity = True
                        else:
                            labels.append("O")
                    else:
                        labels.append("O")

                if has_entity and len(tokens) == len(labels):
                    mapped.append({
                        "tokens": tokens,
                        "labels": labels,
                        "source": "ontonotes",
                    })

        out_file = output_dir / f"ontonotes_{split_name}.jsonl"
        with open(out_file, "w") as f:
            for m in mapped:
                f.write(json.dumps(m) + "\n")
        stats[split_name] = len(mapped)
        logger.info(f"  OntoNotes {split_name}: {len(mapped)} mapped samples")

    return stats


def map_ncbi_disease(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map NCBI-Disease dataset to our taxonomy."""
    from backend.scripts.ner_training.entity_taxonomy import NCBI_DISEASE_LABEL_MAP

    dataset_dir = input_dir / "ncbi_disease"
    if not dataset_dir.exists():
        logger.warning("NCBI-Disease not found. Run download_datasets.py first.")
        return {}

    return map_token_dataset(input_dir, output_dir, "ncbi_disease", NCBI_DISEASE_LABEL_MAP)


def map_jnlpba(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map JNLPBA biomedical NER dataset to our taxonomy."""
    from backend.scripts.ner_training.entity_taxonomy import JNLPBA_LABEL_MAP

    dataset_dir = input_dir / "jnlpba"
    if not dataset_dir.exists():
        logger.warning("JNLPBA not found. Run download_datasets.py first.")
        return {}

    return map_token_dataset(input_dir, output_dir, "jnlpba", JNLPBA_LABEL_MAP)


def map_crossner(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map CrossNER 5-domain dataset to our taxonomy.

    Each domain has its own label map. All domains are concatenated
    into per-split output files.
    """
    from backend.scripts.ner_training.entity_taxonomy import (
        CROSSNER_AI_LABEL_MAP,
        CROSSNER_LITERATURE_LABEL_MAP,
        CROSSNER_MUSIC_LABEL_MAP,
        CROSSNER_POLITICS_LABEL_MAP,
        CROSSNER_SCIENCE_LABEL_MAP,
    )

    dataset_dir = input_dir / "crossner"
    if not dataset_dir.exists():
        logger.warning("CrossNER not found. Run download_datasets.py first.")
        return {}

    domain_maps = {
        "science": CROSSNER_SCIENCE_LABEL_MAP,
        "politics": CROSSNER_POLITICS_LABEL_MAP,
        "music": CROSSNER_MUSIC_LABEL_MAP,
        "literature": CROSSNER_LITERATURE_LABEL_MAP,
        "ai": CROSSNER_AI_LABEL_MAP,
    }

    stats: Dict[str, int] = {}
    for domain, label_map in domain_maps.items():
        for split_file in dataset_dir.glob(f"{domain}_*.jsonl"):
            split_name = split_file.stem.replace(f"{domain}_", "")
            mapped = []

            with open(split_file) as f:
                for line in f:
                    data = json.loads(line)
                    tokens = data.get("tokens", [])
                    tags = data.get("ner_tags", data.get("tags", []))

                    result = _map_bio_tags(tokens, tags, label_map)
                    if result:
                        mapped.append({
                            "tokens": result[0],
                            "labels": result[1],
                            "source": f"crossner_{domain}",
                        })

            out_file = output_dir / f"crossner_{domain}_{split_name}.jsonl"
            with open(out_file, "w") as f:
                for m in mapped:
                    f.write(json.dumps(m) + "\n")

            key = f"{domain}_{split_name}"
            stats[key] = len(mapped)
            logger.info(f"  CrossNER {domain}/{split_name}: {len(mapped)} mapped samples")

    return stats


def map_multiconer(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map MultiCoNER v2 dataset to our taxonomy."""
    from backend.scripts.ner_training.entity_taxonomy import MULTICONER_LABEL_MAP

    dataset_dir = input_dir / "multiconer"
    if not dataset_dir.exists():
        logger.warning("MultiCoNER not found. Run download_datasets.py first.")
        return {}

    return map_token_dataset(input_dir, output_dir, "multiconer", MULTICONER_LABEL_MAP)


def map_hifi_kpi(input_dir: Path, output_dir: Path) -> Dict[str, int]:
    """Map HiFi-KPI dataset to our taxonomy.

    Uses HIFI_KPI_LABEL_MAP for known labels, defaults unknown us-gaap
    labels to financial_metric.
    """
    from backend.scripts.ner_training.entity_taxonomy import HIFI_KPI_LABEL_MAP

    dataset_dir = input_dir / "hifi_kpi"
    if not dataset_dir.exists():
        logger.warning("HiFi-KPI not found. Run download_datasets.py first.")
        return {}

    # HiFi-KPI has 1000+ XBRL labels — unmapped ones default to financial_metric
    hifi_map = dict(HIFI_KPI_LABEL_MAP)

    # Scan data files for labels not in the map, default them to financial_metric
    for split_file in dataset_dir.glob("*.jsonl"):
        with open(split_file) as f:
            for line in f:
                data = json.loads(line)
                for tag in data.get("ner_tags", []):
                    if tag != "O":
                        label = tag.split("-", 1)[-1] if "-" in tag else tag
                        if label not in hifi_map:
                            hifi_map[label] = "financial_metric"

    return map_token_dataset(input_dir, output_dir, "hifi_kpi", hifi_map)


def map_all(input_dir: Path, output_dir: Path, datasets: Optional[List[str]] = None) -> Dict[str, Dict]:
    """Map all (or selected) downloaded datasets to our taxonomy.

    Args:
        input_dir: Directory containing raw downloaded datasets.
        output_dir: Directory for mapped output files.
        datasets: Optional list of dataset names. Maps all if None.

    Returns:
        Dict mapping dataset name → split stats.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    target_datasets = datasets or [
        "few_nerd", "conll2003", "wnut17", "bc5cdr", "finer_139", "hifi_kpi",
        "indian_legal", "ontonotes",
        "ncbi_disease", "jnlpba", "crossner", "multiconer",
    ]

    for name in target_datasets:
        logger.info(f"Mapping {name}...")
        try:
            if name == "few_nerd":
                results[name] = map_few_nerd(input_dir, output_dir)
            elif name == "conll2003":
                results[name] = map_token_dataset(
                    input_dir, output_dir, "conll2003",
                    {"PER": "person", "ORG": "organization", "LOC": "location", "MISC": "miscellaneous"},
                    tag_names=CONLL_TAG_NAMES,
                )
            elif name == "wnut17":
                results[name] = map_token_dataset(
                    input_dir, output_dir, "wnut17",
                    {"person": "person", "location": "location", "corporation": "organization",
                     "product": "product", "creative-work": "work_of_art", "group": "organization"},
                    tag_names=WNUT_TAG_NAMES,
                )
            elif name == "bc5cdr":
                from backend.scripts.ner_training.entity_taxonomy import BC5CDR_LABEL_MAP
                # BC5CDR may be token or span format depending on download source
                if (input_dir / "bc5cdr" / "train.jsonl").exists():
                    with open(input_dir / "bc5cdr" / "train.jsonl") as f:
                        first_line = json.loads(f.readline())
                    if "tokens" in first_line:
                        results[name] = map_token_dataset(
                            input_dir, output_dir, "bc5cdr", BC5CDR_LABEL_MAP)
                    else:
                        results[name] = map_span_dataset(
                            input_dir, output_dir, "bc5cdr", BC5CDR_LABEL_MAP)
                else:
                    results[name] = {"error": "No data files found"}
            elif name == "finer_139":
                from backend.scripts.ner_training.entity_taxonomy import FINER_LABEL_MAP
                # FiNER-139 XBRL labels are ALL financial — unmapped ones default to financial_metric
                finer_map = dict(FINER_LABEL_MAP)
                # Build extended map from actual data
                for split_file in (input_dir / "finer_139").glob("*.jsonl"):
                    with open(split_file) as f:
                        for line in f:
                            data = json.loads(line)
                            for tag in data.get("ner_tags", []):
                                if tag != "O":
                                    label = tag.split("-", 1)[-1] if "-" in tag else tag
                                    if label not in finer_map:
                                        finer_map[label] = "financial_metric"
                results[name] = map_token_dataset(
                    input_dir, output_dir, "finer_139", finer_map)
            elif name == "hifi_kpi":
                results[name] = map_hifi_kpi(input_dir, output_dir)
            elif name == "indian_legal":
                results[name] = map_indian_legal(input_dir, output_dir)
            elif name == "ontonotes":
                results[name] = map_ontonotes(input_dir, output_dir)
            elif name == "ncbi_disease":
                results[name] = map_ncbi_disease(input_dir, output_dir)
            elif name == "jnlpba":
                results[name] = map_jnlpba(input_dir, output_dir)
            elif name == "crossner":
                results[name] = map_crossner(input_dir, output_dir)
            elif name == "multiconer":
                results[name] = map_multiconer(input_dir, output_dir)
            else:
                logger.warning(f"No mapper for {name}")
                results[name] = {"error": "No mapper"}
        except Exception as e:
            logger.error(f"Error mapping {name}: {e}")
            results[name] = {"error": str(e)}

    # Summary
    logger.info("\n=== Mapping Summary ===")
    total = 0
    label_counts: Counter = Counter()
    for name, stats in results.items():
        if "error" in stats:
            logger.info(f"  {name}: FAILED — {stats['error']}")
        else:
            subtotal = sum(stats.values())
            total += subtotal
            logger.info(f"  {name}: {subtotal:,} mapped samples")

    # Count labels across all mapped files
    for f in output_dir.glob("*.jsonl"):
        with open(f) as fh:
            for line in fh:
                data = json.loads(line)
                for label in data.get("labels", []):
                    if label != "O":
                        # Strip BIO prefix
                        clean = label.split("-", 1)[-1] if "-" in label else label
                        label_counts[clean] += 1

    logger.info(f"\n  TOTAL mapped samples: {total:,}")
    logger.info(f"  Unique entity types found: {len(label_counts)}")
    logger.info(f"  Top 20 entity types:")
    for label, count in label_counts.most_common(20):
        logger.info(f"    {label}: {count:,}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Map public NER datasets to our taxonomy")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", help="Specific datasets to map")
    args = parser.parse_args()

    map_all(args.input_dir, args.output_dir, args.datasets)


if __name__ == "__main__":
    main()
