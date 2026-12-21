"""
Merge NER annotation sources into unified spaCy training files.

v3.9.0: Domain-specific training data via --domain flag.
Supports --domain medical|financial to produce domain-only training data
for lightweight chained models (e.g., en_leepi_medical_sm).

v3.8.0: Per-type entity balancing + source caps.
Caps each entity TYPE at --type-cap (default 15K) mentions to prevent any type
from dominating. Oversamples rare types to --type-floor (default 3K) minimum.
Fixes PERSON 195K vs QUANTITY 572 imbalance (1625:1 ratio → ~5:1).

Sources: Few-NERD, FiNER-139, HiFi-KPI, BC5CDR, JNLPBA, NCBI-Disease,
         MultiCoNER, CrossNER (5 domains), Indian Legal, OntoNotes
Excluded: CoNLL-2003, WNUT-2017, numeric_augment (redundant with OntoNotes)

Outputs: train.spacy, dev.spacy, test.spacy (80/10/10 split)

Usage:
    python -m backend.scripts.ner_training.prepare_training_data \
        [--data-dir DIR] [--output-dir DIR] [--type-cap N] [--type-floor N] \
        [--domain medical|financial]
"""

import argparse
import json
import logging
import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path(__file__).parent / "data"
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data"

# Entity types from our taxonomy
from backend.scripts.ner_training.entity_taxonomy import (
    ENTITY_TYPES,
    TRAINING_LABEL_REMAP,
    get_all_training_labels,
    get_training_label,
)


def _load_jsonl(path: Path) -> List[Dict]:
    """Load samples from a JSONL file."""
    samples = []
    if not path.exists():
        return samples
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    samples.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return samples


def _validate_sample(sample: Dict) -> bool:
    """Validate a training sample has required fields and valid BIO tags.

    Checks:
    - tokens and labels are non-empty and same length
    - All labels are O, B-type, or I-type with valid entity types
    - No orphan I- tags (I- must follow B- or I- of the same type)
    """
    tokens = sample.get("tokens", [])
    labels = sample.get("labels", [])

    if not tokens or not labels:
        return False
    if len(tokens) != len(labels):
        return False

    # Accept both original lowercase labels AND remapped UPPERCASE labels
    # (validation runs before _remap_labels in the pipeline)
    valid_labels = set(ENTITY_TYPES.keys()) | get_all_training_labels()
    prev_entity_type = None

    for label in labels:
        if label == "O":
            prev_entity_type = None
            continue
        if label.startswith("B-"):
            entity_type = label[2:]
            if entity_type not in valid_labels:
                return False
            prev_entity_type = entity_type
        elif label.startswith("I-"):
            entity_type = label[2:]
            if entity_type not in valid_labels:
                return False
            # I- must follow B- or I- of the same entity type
            if prev_entity_type != entity_type:
                return False
            prev_entity_type = entity_type
        else:
            return False

    return True



# Phase 2: Include OntoNotes as 10% anchor for safe tok2vec unfreeze.
# Exclude CoNLL/WNUT (redundant with OntoNotes for core types).
EXCLUDED_SOURCES = {"conll2003", "wnut17", "numeric_augment"}

# ── Domain-specific type sets for --domain flag ──
# Used to filter training data to only domain-relevant entity types.
# These are lowercase taxonomy labels (pre-remap).
DOMAIN_TYPE_SETS: Dict[str, set] = {
    "medical": {
        "disease", "drug", "gene", "protein", "anatomy",
        "cell", "cell_type", "medical_procedure", "symptom",
        "chemical_compound",
    },
    "financial": {
        "stock_ticker", "stock_exchange", "currency",
        "financial_metric", "fiscal_period", "financial_instrument",
        "financial_ratio", "financial_event", "insurance_term",
    },
    "legal": {
        "legal_citation", "statute", "judge", "legal_precedent",
        "provision", "indian_court",
    },
    "scitech": {
        "scientific_term", "scientific_journal", "species",
        "natural_phenomenon", "chemical_element",
        "programming_language", "software", "algorithm",
        "academic_field",
    },
    "culture": {
        "media", "book_title", "film", "music_genre", "artist",
        "cultural_heritage", "degree", "university",
        "island", "mountain", "ocean", "national_park",
        "battle", "federal_agency",
    },
}

# Source caps and oversampling per domain
DOMAIN_SOURCE_CAPS: Dict[str, Dict[str, int]] = {
    "medical": {},
    "financial": {
        "hifi_kpi": 12000,
        "finer_139": 12000,
    },
    "legal": {},
    "scitech": {},
    "culture": {
        "few_nerd": 25000,  # few_nerd dominates culture types
    },
}

DOMAIN_OVERSAMPLE: Dict[str, Dict[str, int]] = {
    "medical": {
        "bc5cdr": 3,         # 3K → 9K (disease + chemical_compound)
        "ncbi_disease": 2,   # 3K → 6K (disease)
    },
    "financial": {},
    "legal": {
        "indian_legal": 2,   # ~9K → 18K (only real legal dataset)
    },
    "scitech": {
        "crossner_science": 2,  # ~5K → 10K
    },
    "culture": {
        "crossner_music": 2,
        "crossner_literature": 2,
    },
}

# Sources excluded per domain (skip irrelevant datasets to speed up loading)
DOMAIN_EXCLUDED_SOURCES: Dict[str, set] = {
    "medical": EXCLUDED_SOURCES | {
        "finer_139", "hifi_kpi", "indian_legal", "ontonotes",
        "crossner_politics", "crossner_music", "crossner_literature",
        "crossner_ai",
    },
    "financial": EXCLUDED_SOURCES | {
        "bc5cdr", "ncbi_disease", "jnlpba", "indian_legal", "ontonotes",
        "crossner_science", "crossner_politics", "crossner_music",
        "crossner_literature", "crossner_ai",
    },
    "legal": EXCLUDED_SOURCES | {
        "bc5cdr", "ncbi_disease", "jnlpba", "finer_139", "hifi_kpi",
        "crossner_science", "crossner_ai", "crossner_music",
        "crossner_literature", "crossner_politics", "ontonotes",
    },
    "scitech": EXCLUDED_SOURCES | {
        "bc5cdr", "ncbi_disease", "jnlpba", "finer_139", "hifi_kpi",
        "indian_legal", "ontonotes",
        "crossner_politics", "crossner_music", "crossner_literature",
    },
    "culture": EXCLUDED_SOURCES | {
        "bc5cdr", "ncbi_disease", "jnlpba", "finer_139", "hifi_kpi",
        "indian_legal", "ontonotes",
        "crossner_science", "crossner_ai", "crossner_politics",
    },
}


def _filter_domain_entities(
    samples: List[Dict],
    domain_types: set,
) -> List[Dict]:
    """Filter samples to only keep domain-relevant entity types.

    For each sample:
    1. Replace non-domain BIO tags with "O"
    2. Keep sample only if it still has at least one domain entity

    This produces clean domain-only training data — the model only learns
    domain types, not core OntoNotes types it would inherit from sm base.
    """
    filtered = []
    for s in samples:
        new_labels = []
        has_domain_entity = False
        for label in s.get("labels", []):
            if label == "O":
                new_labels.append("O")
            elif label.startswith("B-") or label.startswith("I-"):
                entity_type = label[2:]
                if entity_type in domain_types:
                    new_labels.append(label)
                    if label.startswith("B-"):
                        has_domain_entity = True
                else:
                    new_labels.append("O")
            else:
                new_labels.append("O")

        if has_domain_entity:
            filtered.append({**s, "labels": new_labels})

    return filtered


def _collect_all_samples(
    data_dir: Path,
    excluded_sources: Optional[set] = None,
) -> List[Dict]:
    """Collect samples from datasets (exclude specified sources)."""
    if excluded_sources is None:
        excluded_sources = EXCLUDED_SOURCES

    all_samples = []

    mapped_dir = data_dir / "mapped"
    if mapped_dir.exists():
        for jsonl_file in sorted(mapped_dir.glob("*.jsonl")):
            # Skip excluded datasets
            source_name = jsonl_file.stem  # e.g. "ontonotes_train"
            source_base = source_name.rsplit("_", 1)[0]  # e.g. "ontonotes"
            if source_base in excluded_sources or source_name in excluded_sources:
                logger.info(f"  SKIPPED {jsonl_file.name} (excluded)")
                continue

            samples = _load_jsonl(jsonl_file)
            valid = [s for s in samples if _validate_sample(s)]
            all_samples.extend(valid)
            logger.info(f"  Mapped {jsonl_file.name}: {len(valid)}/{len(samples)} valid samples")

    return all_samples


def _deduplicate(samples: List[Dict]) -> List[Dict]:
    """Remove duplicate samples based on token + label sequence.

    Uses both tokens and labels as the dedup key so that different
    annotations for the same text are preserved (e.g., from different sources).
    """
    seen = set()
    unique = []
    for s in samples:
        key = (tuple(s["tokens"]), tuple(s["labels"]))
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def _balance_by_source(
    samples: List[Dict],
    max_per_source: Optional[int] = None,
    source_caps: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    """Cap samples per source to prevent dataset imbalance.

    Args:
        samples: All training samples.
        max_per_source: Global max per source (applied to sources without specific caps).
        source_caps: Per-source max overrides (e.g., {"finer": 5000}). Takes priority
            over max_per_source for the named sources.
    """
    if max_per_source is None and not source_caps:
        return samples

    by_source: Dict[str, List[Dict]] = {}
    for s in samples:
        source = s.get("source", "unknown")
        if source not in by_source:
            by_source[source] = []
        by_source[source].append(s)

    balanced = []
    for source, source_samples in by_source.items():
        # Per-source cap takes priority, then global max_per_source
        cap = (source_caps or {}).get(source, max_per_source)
        if cap is not None and len(source_samples) > cap:
            random.shuffle(source_samples)
            balanced.extend(source_samples[:cap])
            logger.info(f"  Capped {source}: {len(source_samples)} → {cap}")
        else:
            balanced.extend(source_samples)

    return balanced


def _oversample_sources(
    samples: List[Dict],
    oversample_sources: Optional[Dict[str, int]] = None,
) -> List[Dict]:
    """Duplicate samples from specific sources to reinforce underrepresented types.

    Args:
        samples: All training samples (after dedup).
        oversample_sources: Source name → multiplier (e.g., {"ontonotes": 2}).
            Multiplier of 2 means total = 2× originals (1 extra copy).

    Returns:
        Samples with oversampled sources duplicated.
    """
    if not oversample_sources:
        return samples

    by_source: Dict[str, List[Dict]] = {}
    for s in samples:
        source = s.get("source", "unknown")
        if source not in by_source:
            by_source[source] = []
        by_source[source].append(s)

    result = list(samples)  # Start with all originals
    for source, multiplier in oversample_sources.items():
        if source in by_source and multiplier > 1:
            copies_needed = multiplier - 1  # Already have 1× in result
            source_samples = by_source[source]
            for _ in range(copies_needed):
                result.extend(source_samples)
            logger.info(f"  Oversampled {source}: {len(source_samples)} → "
                        f"{len(source_samples) * multiplier} ({multiplier}×)")

    return result


def _balance_by_entity_type(
    samples: List[Dict],
    type_cap: int = 15000,
    type_floor: int = 3000,
) -> List[Dict]:
    """Balance samples so no entity type dominates or starves.

    Two-pass approach:
    1. Downsample: Skip samples where ALL entity types already hit cap
    2. Upsample: Duplicate samples containing rare types to reach floor

    Args:
        samples: All training samples (after source balancing/oversampling).
        type_cap: Max entity mentions per type (default 15K).
        type_floor: Min entity mentions per type (default 3K). Types with
            fewer total mentions than this get oversampled.

    Returns:
        Rebalanced samples.
    """
    def _sample_mention_counts(sample: Dict) -> Counter:
        counts: Counter = Counter()
        for label in sample.get("labels", []):
            if label.startswith("B-"):
                counts[label[2:]] += 1
        return counts

    # Initial mention counts
    initial_counts: Counter = Counter()
    for s in samples:
        initial_counts.update(_sample_mention_counts(s))

    over_cap = {t: c for t, c in initial_counts.items() if c > type_cap}
    under_floor = {t: c for t, c in initial_counts.items() if c < type_floor}
    logger.info(f"\n=== Per-type entity balancing (cap={type_cap}, floor={type_floor}) ===")
    logger.info(f"  Types over cap: {len(over_cap)} — "
                f"{', '.join(f'{t}={c}' for t, c in sorted(over_cap.items(), key=lambda x: -x[1])[:8])}")
    logger.info(f"  Types under floor: {len(under_floor)}")

    if not over_cap and not under_floor:
        logger.info("  All types within bounds — no rebalancing needed")
        return samples

    # PASS 1: Downsample — greedy selection, keep sample if ANY type below cap
    random.shuffle(samples)
    running_counts: Counter = Counter()
    selected = []

    for s in samples:
        mentions = _sample_mention_counts(s)
        if not mentions:
            # O-only sample — keep (teaches model to not label everything)
            selected.append(s)
            continue

        # Include if ANY type in this sample is still below cap
        any_below_cap = any(
            running_counts[t] < type_cap for t in mentions
        )

        if any_below_cap:
            selected.append(s)
            running_counts.update(mentions)

    dropped = len(samples) - len(selected)
    logger.info(f"  Downsample: {len(samples)} → {len(selected)} (dropped {dropped})")

    # PASS 2: Upsample — duplicate samples with rare types to reach floor
    final_counts: Counter = Counter()
    for s in selected:
        final_counts.update(_sample_mention_counts(s))

    below_floor = {t: c for t, c in final_counts.items() if c < type_floor}
    if below_floor:
        # Index: type → list of samples containing that type
        type_to_samples: Dict[str, List[Dict]] = {}
        for s in selected:
            for t in _sample_mention_counts(s):
                if t in below_floor:
                    if t not in type_to_samples:
                        type_to_samples[t] = []
                    type_to_samples[t].append(s)

        extra = []
        for t, current_count in sorted(below_floor.items(), key=lambda x: x[1]):
            available = type_to_samples.get(t, [])
            if not available:
                logger.warning(f"  Cannot upsample {t}: no samples contain it")
                continue

            # Average mentions of this type per sample
            total_mentions = sum(
                _sample_mention_counts(s).get(t, 0) for s in available
            )
            avg_mentions = total_mentions / len(available)
            if avg_mentions <= 0:
                continue

            needed = type_floor - current_count
            samples_to_add = int(needed / avg_mentions) + 1
            # Cap at 5× the original count to avoid extreme duplication
            max_copies = len(available) * 5
            samples_to_add = min(samples_to_add, max_copies)

            for _ in range(samples_to_add):
                extra.append(random.choice(available))

            logger.info(f"  Upsample {t}: {current_count} → ~{current_count + int(samples_to_add * avg_mentions)} "
                        f"(+{samples_to_add} samples)")

        selected.extend(extra)
        logger.info(f"  Total after upsample: {len(selected)} (+{len(extra)} samples for {len(below_floor)} rare types)")

    # Final counts
    result_counts: Counter = Counter()
    for s in selected:
        result_counts.update(_sample_mention_counts(s))

    logger.info(f"  Final type range: {min(result_counts.values())} — {max(result_counts.values())} mentions")
    return selected


def _compute_label_stats(samples: List[Dict]) -> Dict[str, int]:
    """Count entity type occurrences across all samples."""
    counts: Counter = Counter()
    for s in samples:
        for label in s.get("labels", []):
            if label.startswith("B-"):
                counts[label[2:]] += 1
    return dict(counts.most_common())


def _remap_labels(samples: List[Dict]) -> List[Dict]:
    """Remap BIO tags from lowercase to UPPERCASE OntoNotes where applicable.

    Transforms: B-person → B-PERSON, I-organization → I-ORG, etc.
    Domain-specific labels not in TRAINING_LABEL_REMAP stay unchanged.
    """
    remapped_count = 0
    total_tags = 0

    for sample in samples:
        new_labels = []
        for label in sample.get("labels", []):
            if label == "O":
                new_labels.append(label)
                continue

            prefix = label[:2]  # "B-" or "I-"
            entity_type = label[2:]
            total_tags += 1

            remapped_type = TRAINING_LABEL_REMAP.get(entity_type)
            if remapped_type is not None:
                new_labels.append(f"{prefix}{remapped_type}")
                remapped_count += 1
            else:
                new_labels.append(label)

        sample["labels"] = new_labels

    logger.info(f"Label remap: {remapped_count}/{total_tags} tags remapped "
                f"({len(TRAINING_LABEL_REMAP)} types: lowercase → UPPERCASE)")
    return samples


def _split_data(
    samples: List[Dict],
    train_ratio: float = 0.8,
    dev_ratio: float = 0.1,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """Split samples into train/dev/test sets.

    Stratified by source to ensure each split has representative data.
    """
    by_source: Dict[str, List[Dict]] = {}
    for s in samples:
        source = s.get("source", "unknown")
        if source not in by_source:
            by_source[source] = []
        by_source[source].append(s)

    train, dev, test = [], [], []

    for source, source_samples in by_source.items():
        random.shuffle(source_samples)
        n = len(source_samples)
        n_train = int(n * train_ratio)
        n_dev = int(n * dev_ratio)

        train.extend(source_samples[:n_train])
        dev.extend(source_samples[n_train:n_train + n_dev])
        test.extend(source_samples[n_train + n_dev:])

    # Shuffle each split
    random.shuffle(train)
    random.shuffle(dev)
    random.shuffle(test)

    return train, dev, test


def _samples_to_spacy(
    samples: List[Dict],
    output_path: Path,
) -> int:
    """Convert BIO-tagged samples to spaCy DocBin format.

    Args:
        samples: List of {"tokens": [...], "labels": [...]} dicts.
        output_path: Path to write .spacy file.

    Returns:
        Number of docs written.
    """
    try:
        import spacy
        from spacy.tokens import DocBin
    except ImportError:
        logger.error("spaCy not installed. Run: pip install spacy")
        return 0

    nlp = spacy.blank("en")
    doc_bin = DocBin()
    written = 0

    for sample in samples:
        tokens = sample["tokens"]
        labels = sample["labels"]

        # Filter out empty tokens (spaCy rejects them)
        clean_tokens = []
        clean_labels = []
        for tok, lab in zip(tokens, labels):
            if tok and tok.strip():
                clean_tokens.append(tok)
                clean_labels.append(lab)
        if not clean_tokens:
            continue
        tokens = clean_tokens
        labels = clean_labels

        doc = spacy.tokens.Doc(nlp.vocab, words=tokens)

        # Convert BIO tags to entity spans
        entities = []
        i = 0
        while i < len(labels):
            if labels[i].startswith("B-"):
                entity_type = labels[i][2:]
                start = i
                end = i + 1
                while end < len(labels) and labels[end] == f"I-{entity_type}":
                    end += 1
                span = doc.char_span(
                    doc[start].idx,
                    doc[end - 1].idx + len(doc[end - 1]),
                    label=entity_type,
                )
                if span is not None:
                    entities.append(span)
                i = end
            else:
                i += 1

        # Filter overlapping spans (keep first)
        filtered = []
        occupied = set()
        for span in entities:
            token_range = set(range(span.start, span.end))
            if not token_range & occupied:
                filtered.append(span)
                occupied.update(token_range)

        try:
            doc.ents = filtered
            doc_bin.add(doc)
            written += 1
        except ValueError as e:
            logger.debug(f"Skipped sample (entity conflict): {e}")

    doc_bin.to_disk(output_path)
    return written


def _samples_to_jsonl(samples: List[Dict], output_path: Path) -> int:
    """Write samples as JSONL (fallback when spaCy not available)."""
    with open(output_path, "w") as f:
        for s in samples:
            f.write(json.dumps({
                "tokens": s["tokens"],
                "labels": s["labels"],
            }) + "\n")
    return len(samples)


def prepare(
    data_dir: Path,
    output_dir: Path,
    max_samples: Optional[int] = None,
    max_per_source: Optional[int] = None,
    seed: int = 42,
    spacy_format: bool = True,
    source_caps: Optional[Dict[str, int]] = None,
    oversample: Optional[Dict[str, int]] = None,
    type_cap: int = 15000,
    type_floor: int = 3000,
    domain: Optional[str] = None,
) -> Dict[str, int]:
    """Prepare unified training data from all sources.

    v3.9.0: Domain-specific training via domain parameter.
    When domain is set (e.g., "medical", "financial"), only keeps samples
    with domain entity types, strips non-domain entities, and skips
    OntoNotes label remapping (domain models use lowercase labels).

    v3.8.0: Per-type entity balancing.
    Source caps control dataset sizes, but entity TYPE distribution is what
    the model learns from. Caps each type at type_cap, oversamples rare
    types to type_floor. Fixes PERSON 195K vs QUANTITY 572 (1625:1 → ~5:1).

    Args:
        data_dir: Base directory containing raw annotation subdirectories.
        output_dir: Output directory for train/dev/test files.
        max_samples: Maximum total samples (None = unlimited).
        max_per_source: Maximum samples per source (None = unlimited).
        seed: Random seed for reproducibility.
        spacy_format: Write .spacy files (True) or .jsonl (False).
        source_caps: Per-source max overrides (e.g., {"finer": 5000}).
        oversample: Source → multiplier (e.g., {"ontonotes": 2}).
        type_cap: Max entity mentions per type (default 15K).
        type_floor: Min entity mentions per type (default 3K).
        domain: Domain filter ("medical", "financial", or None for all).

    Returns:
        Dict with split counts and label statistics.
    """
    # Domain-specific configuration
    if domain:
        if domain not in DOMAIN_TYPE_SETS:
            raise ValueError(f"Unknown domain '{domain}'. Available: {list(DOMAIN_TYPE_SETS.keys())}")
        domain_types = DOMAIN_TYPE_SETS[domain]
        excluded_sources = DOMAIN_EXCLUDED_SOURCES.get(domain, EXCLUDED_SOURCES)
        if source_caps is None:
            source_caps = DOMAIN_SOURCE_CAPS.get(domain, {})
        if oversample is None:
            oversample = DOMAIN_OVERSAMPLE.get(domain, {})
        logger.info(f"\n=== DOMAIN MODE: {domain} ===")
        logger.info(f"  Target types: {sorted(domain_types)}")
        logger.info(f"  Excluded sources: {sorted(excluded_sources)}")
    else:
        excluded_sources = EXCLUDED_SOURCES
        domain_types = None

    # v3.8.0: Per-type entity balancing replaces aggressive source-level caps.
    # Source caps do coarse balancing, then _balance_by_entity_type() does
    # fine-grained per-TYPE capping at 15K and flooring at 3K.
    if source_caps is None:
        source_caps = {
            # FINANCE — cap to prevent 60% dominance
            "hifi_kpi": 12000,
            "finer_139": 12000,
            # EDUCATION + DOMAIN
            "few_nerd": 35000,
            # RESEARCH
            "crossner_science": 5000,
            "crossner_ai": 5000,
            "crossner_politics": 5000,
            "crossner_music": 3000,
            "crossner_literature": 3000,
            # No cap on: ontonotes (~42K), bc5cdr (~3K), jnlpba (~20K),
            # ncbi_disease (~6K), multiconer (~17K), indian_legal (~9K)
        }
    if oversample is None:
        oversample = {
            "bc5cdr": 3,         # 3K → 9K (disease + chemical_compound)
            "ncbi_disease": 2,   # 3K → 6K (disease)
            "indian_legal": 2,   # 9K → 18K (legal + India types)
            "ontonotes": 5,      # 42K → 210K (core types anchor — boost recall)
        }

    random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("=== Collecting samples from all sources ===")
    all_samples = _collect_all_samples(data_dir, excluded_sources)
    logger.info(f"Total raw samples: {len(all_samples)}")

    # Domain filtering: strip non-domain entities, keep only relevant samples
    if domain_types:
        all_samples = _filter_domain_entities(all_samples, domain_types)
        logger.info(f"After domain filtering ({domain}): {len(all_samples)}")

    # Deduplicate
    all_samples = _deduplicate(all_samples)
    logger.info(f"After deduplication: {len(all_samples)}")

    # Balance by source (caps + global max)
    all_samples = _balance_by_source(all_samples, max_per_source, source_caps)
    logger.info(f"After balancing: {len(all_samples)}")

    # Oversample underrepresented sources (after dedup, before remap)
    all_samples = _oversample_sources(all_samples, oversample)
    logger.info(f"After oversampling: {len(all_samples)}")

    # Per-type entity balancing — cap common types, boost rare types
    all_samples = _balance_by_entity_type(all_samples, type_cap, type_floor)
    logger.info(f"After type balancing: {len(all_samples)}")

    # Remap lowercase → UPPERCASE for OntoNotes core types
    # SKIP for domain models — they use lowercase labels only
    if not domain:
        logger.info("\n=== Remapping labels (lowercase → UPPERCASE OntoNotes) ===")
        all_samples = _remap_labels(all_samples)
    else:
        logger.info(f"\n=== Skipping label remap (domain={domain}, labels stay lowercase) ===")

    # Cap total
    if max_samples and len(all_samples) > max_samples:
        random.shuffle(all_samples)
        all_samples = all_samples[:max_samples]
        logger.info(f"After capping: {len(all_samples)}")

    # Compute label statistics
    label_stats = _compute_label_stats(all_samples)
    logger.info(f"\n=== Label Distribution ({len(label_stats)} types) ===")
    for label, count in sorted(label_stats.items(), key=lambda x: -x[1])[:30]:
        logger.info(f"  {label}: {count}")
    if len(label_stats) > 30:
        logger.info(f"  ... and {len(label_stats) - 30} more types")

    # Split
    train, dev, test = _split_data(all_samples)
    logger.info(f"\n=== Split: train={len(train)}, dev={len(dev)}, test={len(test)} ===")

    # Write output
    results = {}
    if spacy_format:
        try:
            results["train"] = _samples_to_spacy(train, output_dir / "train.spacy")
            results["dev"] = _samples_to_spacy(dev, output_dir / "dev.spacy")
            results["test"] = _samples_to_spacy(test, output_dir / "test.spacy")
            logger.info(f"Wrote .spacy files: train={results['train']}, "
                        f"dev={results['dev']}, test={results['test']}")
        except ImportError:
            logger.warning("spaCy not available, falling back to JSONL format")
            spacy_format = False

    if not spacy_format:
        results["train"] = _samples_to_jsonl(train, output_dir / "train.jsonl")
        results["dev"] = _samples_to_jsonl(dev, output_dir / "dev.jsonl")
        results["test"] = _samples_to_jsonl(test, output_dir / "test.jsonl")
        logger.info(f"Wrote JSONL files: train={results['train']}, "
                    f"dev={results['dev']}, test={results['test']}")

    # Write metadata
    metadata = {
        "total_samples": len(all_samples),
        "splits": results,
        "label_types": len(label_stats),
        "label_distribution": label_stats,
        "seed": seed,
        "format": "spacy" if spacy_format else "jsonl",
        "domain": domain,
    }
    meta_path = output_dir / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.info(f"Metadata written to {meta_path}")

    results["label_types"] = len(label_stats)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified NER training data")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help="Base directory with raw annotation subdirectories")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Output directory for train/dev/test files (default: data/ or data/<domain>/)")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Maximum total samples (default: unlimited)")
    parser.add_argument("--max-per-source", type=int, default=None,
                        help="Maximum samples per source dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--jsonl", action="store_true",
                        help="Output JSONL instead of .spacy format")
    parser.add_argument("--type-cap", type=int, default=15000,
                        help="Max entity mentions per type (default: 15000)")
    parser.add_argument("--type-floor", type=int, default=3000,
                        help="Min entity mentions per type (default: 3000)")
    parser.add_argument("--domain", type=str, default=None,
                        choices=list(DOMAIN_TYPE_SETS.keys()),
                        help="Train domain-specific model (medical, financial, legal, scitech, culture)")
    args = parser.parse_args()

    # Default output dir: data/ for universal, data/<domain>/ for domain-specific
    output_dir = args.output_dir
    if output_dir is None:
        if args.domain:
            output_dir = args.data_dir / args.domain
        else:
            output_dir = DEFAULT_OUTPUT_DIR

    prepare(
        args.data_dir, output_dir,
        args.max_samples, args.max_per_source,
        args.seed, spacy_format=not args.jsonl,
        type_cap=args.type_cap, type_floor=args.type_floor,
        domain=args.domain,
    )


if __name__ == "__main__":
    main()
