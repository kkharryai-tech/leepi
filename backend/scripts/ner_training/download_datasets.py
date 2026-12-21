"""
Download public NER datasets from HuggingFace and GitHub.

Datasets:
1.  Few-NERD (HuggingFace: DFKI-SLT/few-nerd) — 188K sentences, 66 types
2.  FiNER-139 (HuggingFace: nlpaueb/finer-139) — 1.1M financial sentences
3.  CoNLL-2003 (HuggingFace: eriktks/conll2003) — 22K sentences, 4 types
4.  WNUT-2017 (HuggingFace: wnut_17) — 5.7K sentences, 6 types
5.  BC5CDR (HuggingFace: bigbio/bc5cdr) — 1.5K PubMed articles
6.  Indian Legal NER (GitHub: Legal-NLP-EkStep/legal_NER) — 46K entities
7.  OntoNotes 5 (HuggingFace: tner/ontonotes5) — 15K sentences, 18 types
8.  NCBI-Disease (HuggingFace: ncbi/ncbi_disease) — 7K abstracts
9.  JNLPBA (HuggingFace: jnlpba) — 22K biomedical sentences
10. CrossNER (HuggingFace: DFKI-SLT/cross_ner) — 25K sentences, 5 domains
11. MultiCoNER v2 (HuggingFace: MultiCoNER/multiconer_v2) — 15K English

Usage:
    python -m backend.scripts.ner_training.download_datasets [--output-dir DIR] [--datasets NAMES]
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Base output directory
DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "raw"


def _ensure_datasets_lib() -> None:
    """Ensure HuggingFace datasets library is installed."""
    try:
        import datasets  # noqa: F401
    except ImportError:
        logger.error("HuggingFace `datasets` library not installed. Run: pip install datasets")
        sys.exit(1)


def download_few_nerd(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download Few-NERD dataset — 188K sentences, 66 fine-grained entity types.

    Decodes integer tag IDs to string labels using dataset features.
    """
    from datasets import load_dataset

    logger.info("Downloading Few-NERD from HuggingFace...")
    ds = load_dataset("DFKI-SLT/few-nerd", "supervised")

    # Get tag name lists from features to decode integer IDs
    features = ds["train"].features
    fine_tag_names = features["fine_ner_tags"].feature.names

    out_path = output_dir / "few_nerd"
    out_path.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break
            # Decode integer IDs to string labels
            fine_tags = [
                fine_tag_names[t] if 0 <= t < len(fine_tag_names) else "O"
                for t in example.get("fine_ner_tags", example["ner_tags"])
            ]
            samples.append({
                "tokens": example["tokens"],
                "fine_ner_tags": fine_tags,
            })
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"Few-NERD: {stats}")
    return stats


def download_finer_139(output_dir: Path, max_samples: Optional[int] = 200000) -> Dict:
    """Download FiNER-139 — financial NER with 139 XBRL entity types.

    Note: Full dataset is 1.1M sentences. Default caps at 50K to keep
    training data balanced across domains.
    Decodes integer tag IDs to string labels using dataset features.
    """
    from datasets import load_dataset

    logger.info("Downloading FiNER-139 from HuggingFace...")
    ds = load_dataset("nlpaueb/finer-139")

    # Get tag name list to decode integer IDs
    features = ds["train"].features
    tag_names = features["ner_tags"].feature.names

    out_path = output_dir / "finer_139"
    out_path.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break
            # Decode integer IDs to string labels
            tags = [
                tag_names[t] if 0 <= t < len(tag_names) else "O"
                for t in example["ner_tags"]
            ]
            samples.append({
                "tokens": example["tokens"],
                "ner_tags": tags,
            })
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"FiNER-139: {stats}")
    return stats


def download_conll2003(output_dir: Path) -> Dict:
    """Download CoNLL-2003 — standard NER benchmark, 4 types.

    Decodes integer tag IDs to string labels using dataset features.
    """
    from datasets import load_dataset

    logger.info("Downloading CoNLL-2003 from HuggingFace...")
    ds = load_dataset("eriktks/conll2003")

    # Get tag name list to decode integer IDs
    features = ds["train"].features
    tag_names = features["ner_tags"].feature.names

    out_path = output_dir / "conll2003"
    out_path.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for example in split:
            # Decode integer IDs to string labels
            tags = [
                tag_names[t] if 0 <= t < len(tag_names) else "O"
                for t in example["ner_tags"]
            ]
            samples.append({
                "tokens": example["tokens"],
                "ner_tags": tags,
            })
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"CoNLL-2003: {stats}")
    return stats


def download_wnut17(output_dir: Path) -> Dict:
    """Download WNUT-2017 — emerging entities in social media, 6 types.

    Downloads raw CoNLL-format data from GitHub since HuggingFace dataset
    scripts are deprecated in datasets v4+.
    """
    import urllib.request

    logger.info("Downloading WNUT-2017 from GitHub...")
    out_path = output_dir / "wnut17"
    out_path.mkdir(parents=True, exist_ok=True)

    # WNUT-2017 raw data from the official shared task repo
    base_url = "https://raw.githubusercontent.com/leondz/emerging_entities_17/master"
    split_files = {
        "train": "wnut17train.conll",
        "dev": "emerging.dev.conll",
        "test": "emerging.test.annotated",
    }

    # WNUT-2017 tag mapping (integer IDs used by HuggingFace)
    wnut_tags = ["O", "B-corporation", "I-corporation", "B-creative-work", "I-creative-work",
                 "B-group", "I-group", "B-location", "I-location", "B-person", "I-person",
                 "B-product", "I-product"]

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name, filename in split_files.items():
        url = f"{base_url}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
        except Exception as e:
            logger.warning(f"Failed to download WNUT-2017 {split_name}: {e}")
            continue

        # Parse CoNLL format: token\ttag per line, blank line = sentence boundary
        samples = []
        tokens = []
        tags = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": tags})
                    tokens, tags = [], []
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                tokens.append(parts[0])
                tags.append(parts[-1])
        if tokens:
            samples.append({"tokens": tokens, "ner_tags": tags})

        stats[split_name] = len(samples)
        out_file = out_path / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"WNUT-2017: {stats}")
    return stats


def download_bc5cdr(output_dir: Path) -> Dict:
    """Download BC5CDR — chemical + disease NER from PubMed abstracts.

    This is scispaCy's training data for en_ner_bc5cdr_md.
    Uses bigbio/bc5cdr from HuggingFace.
    """
    from datasets import load_dataset

    logger.info("Downloading BC5CDR from HuggingFace...")
    try:
        ds = load_dataset("bigbio/bc5cdr", "bc5cdr_bigbio_kb")
    except Exception as e:
        logger.warning(f"Failed to download BC5CDR via bigbio: {e}")
        logger.info("Trying alternative: tner/bc5cdr...")
        try:
            ds = load_dataset("tner/bc5cdr")
            return _download_tner_format(ds, output_dir / "bc5cdr", "BC5CDR")
        except Exception as e2:
            logger.error(f"BC5CDR download failed: {e2}. Skipping.")
            return {"train": 0, "dev": 0, "test": 0}

    out_path = output_dir / "bc5cdr"
    out_path.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for example in split:
            # bigbio_kb format: entities are in passages
            for passage in example.get("passages", []):
                text = passage.get("text", [""])[0] if isinstance(passage.get("text"), list) else passage.get("text", "")
                entities = []
                for ent in example.get("entities", []):
                    for offset in ent.get("offsets", []):
                        entities.append({
                            "start": offset[0],
                            "end": offset[1],
                            "label": ent.get("type", ""),
                            "text": ent.get("text", [""])[0] if isinstance(ent.get("text"), list) else ent.get("text", ""),
                        })
                if text and entities:
                    samples.append({"text": text, "entities": entities})
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"BC5CDR: {stats}")
    return stats


def _download_tner_format(ds, out_path: Path, name: str) -> Dict:
    """Handle tner-format datasets (token-level BIO tags)."""
    out_path.mkdir(parents=True, exist_ok=True)
    stats = {"train": 0, "dev": 0, "test": 0}

    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for example in split:
            samples.append({
                "tokens": example["tokens"],
                "ner_tags": example["tags"] if "tags" in example else example.get("ner_tags", []),
            })
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"{name}: {stats}")
    return stats


def download_indian_legal_ner(output_dir: Path) -> Dict:
    """Download Indian Legal NER dataset from GitHub.

    Source: Legal-NLP-EkStep/legal_NER (AI4Bharat)
    Data is in spaCy DocBin format (.spacy files). We download the .spacy files
    and convert to JSONL (tokens + BIO tags) for our pipeline.
    """
    import urllib.request

    logger.info("Downloading Indian Legal NER from GitHub...")
    out_path = output_dir / "indian_legal"
    out_path.mkdir(parents=True, exist_ok=True)

    base_url = ("https://raw.githubusercontent.com/Legal-NLP-EkStep/legal_NER/"
                "main/training/Combined_Data_Judgement_Preamble_spacy_format")
    stats = {"train": 0, "dev": 0, "test": 0}

    for split_name, filename in [("train", "train.spacy"), ("dev", "dev.spacy")]:
        url = f"{base_url}/{filename}"
        spacy_file = out_path / filename
        out_file = out_path / f"{split_name}.jsonl"

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                with open(spacy_file, "wb") as f:
                    f.write(resp.read())
            logger.info(f"  Downloaded {filename} ({spacy_file.stat().st_size / 1024:.0f} KB)")

            # Convert .spacy to JSONL
            try:
                import spacy
                from spacy.tokens import DocBin

                nlp = spacy.blank("en")
                doc_bin = DocBin().from_disk(spacy_file)
                docs = list(doc_bin.get_docs(nlp.vocab))

                samples = []
                for doc in docs:
                    tokens = [t.text for t in doc]
                    labels = ["O"] * len(tokens)

                    for ent in doc.ents:
                        for i, token in enumerate(doc):
                            if token.idx >= ent.start_char and token.idx < ent.end_char:
                                prefix = "B-" if token.idx == ent.start_char else "I-"
                                labels[i] = f"{prefix}{ent.label_}"

                    samples.append({"tokens": tokens, "ner_tags": labels})

                with open(out_file, "w") as f:
                    for s in samples:
                        f.write(json.dumps(s) + "\n")
                stats[split_name] = len(samples)
                logger.info(f"  {split_name}: {len(samples)} samples, "
                            f"labels: {set(l for s in samples for l in s['ner_tags'] if l != 'O')}")
            except ImportError:
                logger.error("spaCy required to convert .spacy files")

        except Exception as e:
            logger.warning(f"Failed to download {split_name}: {e}")

    logger.info(f"Indian Legal NER: {stats}")
    return stats


def download_ontonotes(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download OntoNotes 5 NER dataset — ~15K sentences, 18 UPPERCASE types.

    Source: tner/ontonotes5 on HuggingFace (preprocessed BIO format).
    Native UPPERCASE labels (B-PERSON, B-DATE, B-MONEY, B-CARDINAL, etc.)
    that align directly with en_core_web_lg pretrained weights.

    These 8 types are critical for reinforcing pretrained weights:
    DATE, TIME, MONEY, PERCENT, CARDINAL, ORDINAL, QUANTITY, NORP
    """
    from datasets import load_dataset

    logger.info("Downloading OntoNotes 5 from HuggingFace (tner/ontonotes5)...")
    try:
        ds = load_dataset("tner/ontonotes5")
    except Exception as e:
        logger.warning(f"tner/ontonotes5 failed ({e}), trying conll2012_ontonotesv5...")
        try:
            ds = load_dataset("conll2012_ontonotesv5", "english_v4")
        except Exception as e2:
            logger.error(f"Both OntoNotes sources failed: {e2}")
            return {"error": str(e2)}

    out_path = output_dir / "ontonotes"
    out_path.mkdir(parents=True, exist_ok=True)

    # tner/ontonotes5 tag mapping (37 BIO tags, from dataset README label2id)
    ONTONOTES_TAG_NAMES = [
        "O",             # 0
        "B-CARDINAL",    # 1
        "B-DATE",        # 2
        "I-DATE",        # 3
        "B-PERSON",      # 4
        "I-PERSON",      # 5
        "B-NORP",        # 6
        "B-GPE",         # 7
        "I-GPE",         # 8
        "B-LAW",         # 9
        "I-LAW",         # 10
        "B-ORG",         # 11
        "I-ORG",         # 12
        "B-PERCENT",     # 13
        "I-PERCENT",     # 14
        "B-ORDINAL",     # 15
        "B-MONEY",       # 16
        "I-MONEY",       # 17
        "B-WORK_OF_ART", # 18
        "I-WORK_OF_ART", # 19
        "B-FAC",         # 20
        "B-TIME",        # 21
        "I-CARDINAL",    # 22
        "B-LOC",         # 23
        "B-QUANTITY",    # 24
        "I-QUANTITY",    # 25
        "I-NORP",        # 26
        "I-LOC",         # 27
        "B-PRODUCT",     # 28
        "I-TIME",        # 29
        "B-EVENT",       # 30
        "I-EVENT",       # 31
        "I-FAC",         # 32
        "B-LANGUAGE",    # 33
        "I-PRODUCT",     # 34
        "I-ORDINAL",     # 35
        "I-LANGUAGE",    # 36
    ]

    features = ds["train"].features
    tag_col = "tags" if "tags" in features else "ner_tags"

    # Check if tags are integers that need decoding
    tag_feature = features[tag_col]
    has_names = hasattr(tag_feature, "feature") and hasattr(tag_feature.feature, "names")
    if has_names:
        tag_names = tag_feature.feature.names
    else:
        tag_names = ONTONOTES_TAG_NAMES

    # Detect if first sample has integer tags
    first_example = ds["train"][0]
    first_tags = first_example.get(tag_col, [])
    needs_decode = len(first_tags) > 0 and isinstance(first_tags[0], int)
    logger.info(f"OntoNotes tag format: {'integer (decoding)' if needs_decode else 'string'}, "
                f"{len(tag_names)} tag names")

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break

            tokens = example.get("tokens", [])
            raw_tags = example.get(tag_col, [])

            if needs_decode:
                tags = [
                    tag_names[t] if 0 <= t < len(tag_names) else "O"
                    for t in raw_tags
                ]
            else:
                tags = list(raw_tags)

            if tokens and tags and len(tokens) == len(tags):
                samples.append({
                    "tokens": tokens,
                    "ner_tags": tags,
                })

        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

        logger.info(f"  {out_split}: {len(samples)} samples")

    logger.info(f"OntoNotes: {stats}")
    return stats


def download_ncbi_disease(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download NCBI-Disease — disease NER from PubMed abstracts.

    ~7K abstracts with disease entity annotations (B-Disease / I-Disease).
    Downloads raw CoNLL-format TSV from spyysalo/ncbi-disease GitHub repo
    (HuggingFace dataset scripts are deprecated in datasets v4+).
    """
    import urllib.request

    logger.info("Downloading NCBI-Disease from GitHub (spyysalo/ncbi-disease)...")
    out_path = output_dir / "ncbi_disease"
    out_path.mkdir(parents=True, exist_ok=True)

    base_url = "https://raw.githubusercontent.com/spyysalo/ncbi-disease/master/conll"
    split_files = {"train": "train.tsv", "dev": "devel.tsv", "test": "test.tsv"}

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name, filename in split_files.items():
        url = f"{base_url}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                text = resp.read().decode("utf-8")
        except Exception as e:
            logger.warning(f"Failed to download NCBI-Disease {split_name}: {e}")
            continue

        # Parse CoNLL/TSV format: token\ttag per line, blank line = sentence boundary
        samples = []
        tokens: List[str] = []
        tags: List[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line:
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": tags})
                    tokens, tags = [], []
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                tokens.append(parts[0])
                tags.append(parts[1])
        if tokens:
            samples.append({"tokens": tokens, "ner_tags": tags})

        if max_samples:
            samples = samples[:max_samples]

        stats[split_name] = len(samples)
        out_file = out_path / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"NCBI-Disease: {stats}")
    return stats


def download_jnlpba(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download JNLPBA — biomedical NER with 5 entity types.

    Protein, DNA, RNA, cell_line, cell_type from PubMed abstracts.
    """
    from datasets import load_dataset

    logger.info("Downloading JNLPBA from HuggingFace...")
    try:
        ds = load_dataset("jnlpba")
    except Exception as e:
        logger.error(f"JNLPBA download failed: {e}")
        return {"train": 0, "dev": 0, "test": 0}

    out_path = output_dir / "jnlpba"
    out_path.mkdir(parents=True, exist_ok=True)

    # Get tag names
    features = ds["train"].features
    tag_names = None
    if hasattr(features.get("ner_tags", None), "feature") and hasattr(features["ner_tags"].feature, "names"):
        tag_names = features["ner_tags"].feature.names

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break
            tokens = example.get("tokens", [])
            tags = example.get("ner_tags", [])
            if not tokens or not tags:
                continue

            if tag_names and len(tags) > 0 and isinstance(tags[0], int):
                tags = [tag_names[t] if 0 <= t < len(tag_names) else "O" for t in tags]

            samples.append({"tokens": tokens, "ner_tags": [str(t) for t in tags]})
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"JNLPBA: {stats}")
    return stats


def download_crossner(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download CrossNER — 5 cross-domain NER datasets.

    Domains: science, politics, music, literature, AI.
    Each domain has its own entity types.
    Tries HuggingFace first, falls back to GitHub raw CoNLL files.
    """
    import urllib.request
    from datasets import load_dataset

    logger.info("Downloading CrossNER...")
    out_path = output_dir / "crossner"
    out_path.mkdir(parents=True, exist_ok=True)

    domains = ["science", "politics", "music", "literature", "ai"]
    total_stats = {"train": 0, "dev": 0, "test": 0}

    for domain in domains:
        logger.info(f"  CrossNER domain: {domain}")

        # Try HuggingFace first
        ds = None
        try:
            ds = load_dataset("DFKI-SLT/cross_ner", domain)
        except Exception:
            pass

        if ds is not None:
            # HuggingFace path
            features = ds["train"].features
            tag_col = "ner_tags" if "ner_tags" in features else "tags"
            tag_feature = features.get(tag_col)
            tag_names = None
            if hasattr(tag_feature, "feature") and hasattr(tag_feature.feature, "names"):
                tag_names = tag_feature.feature.names

            for split_name in ["train", "validation", "test"]:
                if split_name not in ds:
                    continue
                split = ds[split_name]
                out_split = "dev" if split_name == "validation" else split_name

                samples = []
                for i, example in enumerate(split):
                    if max_samples and i >= max_samples:
                        break
                    tokens = example.get("tokens", [])
                    tags = example.get(tag_col, [])
                    if not tokens or not tags:
                        continue
                    if tag_names and len(tags) > 0 and isinstance(tags[0], int):
                        tags = [tag_names[t] if 0 <= t < len(tag_names) else "O" for t in tags]
                    samples.append({
                        "tokens": tokens,
                        "ner_tags": [str(t) for t in tags],
                        "domain": domain,
                    })
                total_stats[out_split] += len(samples)
                out_file = out_path / f"{domain}_{out_split}.jsonl"
                with open(out_file, "w") as f:
                    for s in samples:
                        f.write(json.dumps(s) + "\n")
                logger.info(f"    {domain}/{out_split}: {len(samples)} samples (HuggingFace)")
        else:
            # Fallback: download raw CoNLL from GitHub
            logger.info(f"    HuggingFace unavailable, trying GitHub...")
            base_url = f"https://raw.githubusercontent.com/zliucr/CrossNER/main/ner_data/{domain}"
            split_files = {"train": "train.txt", "dev": "dev.txt", "test": "test.txt"}

            for split_name, filename in split_files.items():
                url = f"{base_url}/{filename}"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
                    with urllib.request.urlopen(req, timeout=60) as resp:
                        text = resp.read().decode("utf-8")
                except Exception as e:
                    logger.warning(f"    Failed {domain}/{split_name}: {e}")
                    continue

                # Parse CoNLL: token\ttag per line, blank = sentence boundary
                samples = []
                tokens: List[str] = []
                tags: List[str] = []
                for line in text.strip().split("\n"):
                    line = line.strip()
                    if not line:
                        if tokens:
                            samples.append({"tokens": tokens, "ner_tags": tags, "domain": domain})
                            tokens, tags = [], []
                        continue
                    parts = line.split("\t")
                    if len(parts) >= 2:
                        tokens.append(parts[0])
                        tags.append(parts[1])
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": tags, "domain": domain})

                if max_samples:
                    samples = samples[:max_samples]

                total_stats[split_name] += len(samples)
                out_file = out_path / f"{domain}_{split_name}.jsonl"
                with open(out_file, "w") as f:
                    for s in samples:
                        f.write(json.dumps(s) + "\n")
                logger.info(f"    {domain}/{split_name}: {len(samples)} samples (GitHub)")

    logger.info(f"CrossNER total: {total_stats}")
    return total_stats


def download_multiconer(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download MultiCoNER v2 — complex NER in noisy text.

    Medical, creative works, groups, people, locations, products.
    English subset only. Downloads raw CoNLL files directly from HuggingFace
    (HuggingFace dataset scripts are deprecated in datasets v4+).

    CoNLL format: `token _ _ BIO-tag` per line, blank lines = sentence boundaries,
    lines starting with `# id` are metadata.
    """
    import urllib.request

    logger.info("Downloading MultiCoNER v2 (English) from HuggingFace raw files...")
    out_path = output_dir / "multiconer"
    out_path.mkdir(parents=True, exist_ok=True)

    base_url = "https://huggingface.co/datasets/MultiCoNER/multiconer_v2/resolve/main/EN-English"
    split_files = {"train": "en_train.conll", "dev": "en_dev.conll", "test": "en_test.conll"}

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name, filename in split_files.items():
        url = f"{base_url}/{filename}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                text = resp.read().decode("utf-8")
        except Exception as e:
            logger.warning(f"Failed to download MultiCoNER {split_name}: {e}")
            continue

        # Parse CoNLL format: token _ _ tag per line
        # Lines starting with # are metadata, blank lines = sentence boundaries
        samples = []
        tokens: List[str] = []
        tags: List[str] = []
        for line in text.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("# "):
                if tokens:
                    samples.append({"tokens": tokens, "ner_tags": tags})
                    tokens, tags = [], []
                continue
            parts = line.split()
            if len(parts) >= 4:
                tokens.append(parts[0])
                tags.append(parts[3])  # 4th column is the NER tag
            elif len(parts) >= 2:
                tokens.append(parts[0])
                tags.append(parts[-1])
        if tokens:
            samples.append({"tokens": tokens, "ner_tags": tags})

        if max_samples:
            samples = samples[:max_samples]

        stats[split_name] = len(samples)
        out_file = out_path / f"{split_name}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
        logger.info(f"  {split_name}: {len(samples)} samples")

    # Log entity type summary from train
    if stats["train"] > 0:
        train_file = out_path / "train.jsonl"
        entity_types = set()
        with open(train_file) as f:
            for line in f:
                sample = json.loads(line)
                for tag in sample["ner_tags"]:
                    if tag != "O":
                        # Strip B-/I- prefix
                        entity_types.add(tag.split("-", 1)[1] if "-" in tag else tag)
        logger.info(f"  Entity types: {sorted(entity_types)}")

    logger.info(f"MultiCoNER: {stats}")
    return stats


# ─────────────────────────────────────────────────
# Registry of all downloadable datasets
# ─────────────────────────────────────────────────

def download_hifi_kpi(output_dir: Path, max_samples: Optional[int] = 200000) -> Dict:
    """Download HiFi-KPI — financial KPI extraction from SEC 10-K/10-Q filings.

    Span-based format: each example has 'text' + 'entities' list with character
    offsets and XBRL labels like 'us-gaap:ShareBasedCompensation'. We tokenize
    the text and convert character spans to BIO tags. Only 'us-gaap:' labels
    are kept (standard XBRL taxonomy). Company-specific prefixes are skipped.
    """
    from datasets import load_dataset
    import re

    logger.info("Downloading HiFi-KPI from HuggingFace...")
    try:
        ds = load_dataset("AAU-NLP/HiFi-KPI")
    except Exception as e:
        logger.warning(f"HiFi-KPI download failed: {e}. Trying with trust_remote_code=True...")
        ds = load_dataset("AAU-NLP/HiFi-KPI", trust_remote_code=True)

    out_path = output_dir / "hifi_kpi"
    out_path.mkdir(parents=True, exist_ok=True)

    # Simple whitespace tokenizer that tracks character offsets
    def _tokenize_with_offsets(text: str):
        tokens = []
        offsets = []
        for m in re.finditer(r'\S+', text):
            tokens.append(m.group())
            offsets.append((m.start(), m.end()))
        return tokens, offsets

    stats = {"train": 0, "dev": 0, "test": 0}
    skipped = 0
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break
            text = example.get("text", "")
            entities = example.get("entities", [])
            if not text or not entities:
                continue

            # Filter to us-gaap labels only (standard XBRL taxonomy)
            filtered_ents = []
            for ent in entities:
                label = ent.get("Label", "")
                if label.startswith("us-gaap:"):
                    # Strip namespace prefix: us-gaap:ShareBasedCompensation → ShareBasedCompensation
                    clean_label = label.split(":", 1)[1]
                    start_char = ent.get("Start character", -1)
                    end_char = ent.get("End character", -1)
                    if start_char >= 0 and end_char > start_char:
                        filtered_ents.append((start_char, end_char, clean_label))

            if not filtered_ents:
                skipped += 1
                continue

            # Tokenize and assign BIO tags
            tokens, offsets = _tokenize_with_offsets(text)
            if not tokens:
                continue
            tags = ["O"] * len(tokens)

            # Sort entities by start position
            filtered_ents.sort(key=lambda x: x[0])

            for ent_start, ent_end, label in filtered_ents:
                first_token = True
                for j, (tok_start, tok_end) in enumerate(offsets):
                    # Token overlaps with entity span
                    if tok_start < ent_end and tok_end > ent_start:
                        if tags[j] == "O":  # Don't overwrite existing tags
                            if first_token:
                                tags[j] = f"B-{label}"
                                first_token = False
                            else:
                                tags[j] = f"I-{label}"

            samples.append({"tokens": tokens, "ner_tags": tags})

            if (i + 1) % 50000 == 0:
                logger.info(f"  HiFi-KPI {out_split}: processed {i+1} examples...")

        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"HiFi-KPI: {stats} (skipped {skipped} non-us-gaap examples)")
    return stats


def download_inlegalner(output_dir: Path, max_samples: Optional[int] = None) -> Dict:
    """Download InLegalNER — 46K legal named entities, 14 entity types.

    Types: JUDGE, COURT, STATUTE, PETITIONER, RESPONDENT, LAWYER, DATE,
    ORG, GPE, CASE_NUMBER, PROVISION, WITNESS, PRECEDENT, ACT.
    """
    from datasets import load_dataset

    logger.info("Downloading InLegalNER from HuggingFace...")
    try:
        ds = load_dataset("opennyaiorg/InLegalNER")
    except Exception as e:
        logger.warning(f"InLegalNER download failed: {e}. Trying with trust_remote_code=True...")
        ds = load_dataset("opennyaiorg/InLegalNER", trust_remote_code=True)

    out_path = output_dir / "inlegalner"
    out_path.mkdir(parents=True, exist_ok=True)

    stats = {"train": 0, "dev": 0, "test": 0}
    for split_name in ["train", "validation", "test"]:
        if split_name not in ds:
            continue
        split = ds[split_name]
        out_split = "dev" if split_name == "validation" else split_name

        # Get tag names from features if available
        features = split.features
        tag_feature = features.get("ner_tags") or features.get("labels")
        tag_names = None
        if tag_feature and hasattr(tag_feature, "feature") and hasattr(tag_feature.feature, "names"):
            tag_names = tag_feature.feature.names

        samples = []
        for i, example in enumerate(split):
            if max_samples and i >= max_samples:
                break
            tokens = example.get("tokens") or example.get("words", [])
            raw_tags = example.get("ner_tags") or example.get("labels", [])
            if not tokens:
                continue
            if tag_names and raw_tags and isinstance(raw_tags[0], int):
                tags = [tag_names[t] if 0 <= t < len(tag_names) else "O" for t in raw_tags]
            else:
                tags = [str(t) for t in raw_tags]
            samples.append({"tokens": tokens, "ner_tags": tags})
        stats[out_split] = len(samples)

        out_file = out_path / f"{out_split}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")

    logger.info(f"InLegalNER: {stats}")
    return stats


DATASET_REGISTRY = {
    "few_nerd": download_few_nerd,
    "finer_139": download_finer_139,
    "conll2003": download_conll2003,
    "wnut17": download_wnut17,
    "bc5cdr": download_bc5cdr,
    "indian_legal": download_indian_legal_ner,
    "ontonotes": download_ontonotes,
    "ncbi_disease": download_ncbi_disease,
    "jnlpba": download_jnlpba,
    "crossner": download_crossner,
    "multiconer": download_multiconer,
    "hifi_kpi": download_hifi_kpi,
    "inlegalner": download_inlegalner,
}


def download_all(output_dir: Path, datasets: Optional[List[str]] = None) -> Dict[str, Dict]:
    """Download all (or selected) datasets.

    Args:
        output_dir: Base directory for raw dataset files.
        datasets: Optional list of dataset names to download. Downloads all if None.

    Returns:
        Dict mapping dataset name → split stats.
    """
    _ensure_datasets_lib()
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = datasets or list(DATASET_REGISTRY.keys())
    results = {}

    for name in targets:
        if name not in DATASET_REGISTRY:
            logger.warning(f"Unknown dataset: {name}. Available: {list(DATASET_REGISTRY.keys())}")
            continue
        try:
            results[name] = DATASET_REGISTRY[name](output_dir)
        except Exception as e:
            logger.error(f"Failed to download {name}: {e}")
            results[name] = {"error": str(e)}

    # Summary
    logger.info("\n=== Download Summary ===")
    total_samples = 0
    for name, stats in results.items():
        if "error" in stats:
            logger.info(f"  {name}: FAILED — {stats['error']}")
        else:
            total = sum(stats.values())
            total_samples += total
            logger.info(f"  {name}: {total:,} samples ({stats})")
    logger.info(f"  TOTAL: {total_samples:,} samples")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Download public NER datasets")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Output directory for raw dataset files")
    parser.add_argument("--datasets", nargs="+", choices=list(DATASET_REGISTRY.keys()),
                        help="Specific datasets to download (default: all)")
    args = parser.parse_args()

    download_all(args.output_dir, args.datasets)


if __name__ == "__main__":
    main()
