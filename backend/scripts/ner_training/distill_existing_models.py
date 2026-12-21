"""
Knowledge distillation from existing 3 NER models.

Runs en_custom_ner + en_ner_bc5cdr_md + en_ner_bionlp13cg_md on Wikipedia
medical/science articles, collects their entity annotations as BIO-tagged
training data. This ensures zero regression on the current 63 entity types.

Usage:
    python -m backend.scripts.ner_training.distill_existing_models \
        [--output-dir DIR] [--max-passages N]
"""

import argparse
import json
import logging
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "raw" / "distilled"

# Wikipedia articles rich in medical/science entities (domains the 3 models cover)
DISTILLATION_TOPICS = {
    "medical": [
        "Diabetes mellitus", "Hypertension", "Aspirin", "Metformin",
        "COVID-19", "Breast cancer", "Alzheimer's disease", "Insulin",
        "Chemotherapy", "Antibiotic", "Parkinson's disease", "Malaria",
        "Tuberculosis", "HIV/AIDS", "Pneumonia", "Hepatitis B",
        "Myocardial infarction", "Stroke", "Asthma", "Epilepsy",
    ],
    "chemistry": [
        "Benzene", "Ethanol", "Ammonia", "Sulfuric acid",
        "Acetic acid", "Sodium chloride", "Caffeine", "Glucose",
        "Penicillin", "Paracetamol", "Ibuprofen", "Morphine",
    ],
    "biology": [
        "DNA", "RNA", "Protein", "Cell (biology)",
        "Mitochondrion", "Enzyme", "Gene expression", "Photosynthesis",
        "CRISPR", "Immunoglobulin", "Ribosome", "Chromosome",
        "Apoptosis", "Stem cell", "T cell", "Antibody",
    ],
    "general_science": [
        "Periodic table", "Organic chemistry", "Biochemistry",
        "Molecular biology", "Pharmacology", "Epidemiology",
        "Clinical trial", "Pathology", "Toxicology", "Virology",
    ],
}

# Label map from scispaCy/custom model labels → our taxonomy
# (Subset of entity_taxonomy.py maps, focused on current model outputs)
DISTILL_LABEL_MAP = {
    # en_custom_ner labels
    "PERSON": "person",
    "ORG": "organization",
    "GPE": "location",
    "LOC": "location",
    "DATE": "date",
    "TIME": "time",
    "MONEY": "money",
    "PERCENT": "percent",
    "CARDINAL": "cardinal",
    "ORDINAL": "ordinal",
    "QUANTITY": "quantity",
    "LANGUAGE": "language",
    "NORP": "nationality",
    "FAC": "facility",
    "EVENT": "event",
    "WORK_OF_ART": "work_of_art",
    "LAW": "law",
    "PRODUCT": "product",
    # en_ner_bc5cdr_md labels
    "CHEMICAL": "chemical_compound",
    "DISEASE": "disease",
    # en_ner_bionlp13cg_md labels
    "AMINO_ACID": "amino_acid",
    "ANATOMICAL_SYSTEM": "anatomy",
    "CANCER": "cancer",
    "CELL": "cell",
    "CELLULAR_COMPONENT": "cell_type",
    "DEVELOPING_ANATOMICAL_STRUCTURE": "anatomy",
    "GENE_OR_GENE_PRODUCT": "gene",
    "IMMATERIAL_ANATOMICAL_ENTITY": "anatomy",
    "MULTI-TISSUE_STRUCTURE": "anatomy",
    "ORGAN": "anatomy",
    "ORGANISM": "organism",
    "ORGANISM_SUBDIVISION": "anatomy",
    "ORGANISM_SUBSTANCE": "anatomy",
    "PATHOLOGICAL_FORMATION": "disease",
    "SIMPLE_CHEMICAL": "chemical_compound",
    "TISSUE": "anatomy",
}


def _fetch_wikipedia_text(topic: str) -> Optional[str]:
    """Fetch plain text extract from Wikipedia API."""
    encoded = urllib.parse.quote(topic)
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            extract = data.get("extract", "")
            if len(extract) < 100:
                url2 = (
                    f"https://en.wikipedia.org/w/api.php?action=query&titles={encoded}"
                    f"&prop=extracts&explaintext=1&format=json"
                )
                req2 = urllib.request.Request(url2, headers={"User-Agent": "LeepiNERTrainer/1.0"})
                with urllib.request.urlopen(req2, timeout=30) as resp2:
                    data2 = json.loads(resp2.read().decode())
                    pages = data2.get("query", {}).get("pages", {})
                    for page in pages.values():
                        full_extract = page.get("extract", "")
                        if full_extract:
                            return full_extract[:3000]
            return extract if extract else None
    except Exception as e:
        logger.warning(f"Failed to fetch Wikipedia text for '{topic}': {e}")
        return None


def _load_spacy_model(model_name: str):
    """Load a spaCy model, returning None on failure."""
    try:
        import spacy
        nlp = spacy.load(model_name)
        logger.info(f"Loaded model: {model_name} ({len(nlp.pipe_names)} components)")
        return nlp
    except Exception as e:
        logger.warning(f"Failed to load {model_name}: {e}")
        return None


def _extract_entities_multi_model(
    text: str,
    models: List,
) -> List[Dict]:
    """Run multiple spaCy models on text, merge and deduplicate entities."""
    all_entities = []
    seen_spans = set()

    for nlp in models:
        try:
            doc = nlp(text)
            for ent in doc.ents:
                span_key = (ent.start_char, ent.end_char)
                if span_key not in seen_spans:
                    mapped_label = DISTILL_LABEL_MAP.get(ent.label_)
                    if mapped_label:
                        all_entities.append({
                            "text": ent.text,
                            "start": ent.start_char,
                            "end": ent.end_char,
                            "label": mapped_label,
                            "original_label": ent.label_,
                        })
                        seen_spans.add(span_key)
        except Exception as e:
            logger.warning(f"Model inference error: {e}")

    # Sort by start position
    all_entities.sort(key=lambda x: x["start"])
    return all_entities


def _entities_to_bio(
    text: str,
    entities: List[Dict],
) -> Optional[Tuple[List[str], List[str]]]:
    """Convert character-offset entities to token-level BIO tags."""
    tokens = text.split()
    labels = ["O"] * len(tokens)

    if not entities:
        return None

    # Build char → token mapping
    char_to_token: Dict[int, int] = {}
    pos = 0
    for i, token in enumerate(tokens):
        idx = text.find(token, pos)
        if idx == -1:
            idx = pos
        for c in range(idx, idx + len(token)):
            char_to_token[c] = i
        pos = idx + len(token)

    has_entity = False
    for ent in entities:
        start = ent.get("start", 0)
        end = ent.get("end", 0)
        label = ent.get("label", "")

        if not label or start >= end:
            continue

        token_indices = sorted(set(
            char_to_token.get(c, -1) for c in range(start, min(end, len(text)))
        ))
        token_indices = [i for i in token_indices if i >= 0]

        if token_indices:
            labels[token_indices[0]] = f"B-{label}"
            for idx in token_indices[1:]:
                labels[idx] = f"I-{label}"
            has_entity = True

    if not has_entity:
        return None

    return tokens, labels


def distill(
    output_dir: Path,
    max_passages: int = 200,
    model_names: Optional[List[str]] = None,
) -> Dict[str, int]:
    """Run knowledge distillation from existing models.

    Args:
        output_dir: Output directory for distilled annotations.
        max_passages: Maximum total passages to process.
        model_names: List of spaCy model names to load.

    Returns:
        Dict mapping domain → sample count.
    """
    if model_names is None:
        model_names = [
            "en_custom_ner",
            "en_ner_bc5cdr_md",
            "en_ner_bionlp13cg_md",
        ]

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load models
    models = []
    for name in model_names:
        nlp = _load_spacy_model(name)
        if nlp:
            models.append(nlp)

    if not models:
        logger.error("No models loaded. Install at least one: pip install en_custom_ner")
        return {}

    logger.info(f"Loaded {len(models)} models for distillation")

    results = {}
    total_passages = 0

    for domain, topics in DISTILLATION_TOPICS.items():
        samples = []

        for topic in topics:
            if total_passages >= max_passages:
                break

            text = _fetch_wikipedia_text(topic)
            if not text or len(text) < 50:
                continue

            # Split into ~500 char passages
            passages = []
            if len(text) > 600:
                sentences = re.split(r'(?<=[.!?])\s+', text)
                current = ""
                for sent in sentences:
                    if len(current) + len(sent) > 500 and current:
                        passages.append(current.strip())
                        current = sent
                    else:
                        current += " " + sent
                if current.strip():
                    passages.append(current.strip())
            else:
                passages = [text]

            for passage in passages:
                if total_passages >= max_passages:
                    break

                entities = _extract_entities_multi_model(passage, models)
                result = _entities_to_bio(passage, entities)
                if result:
                    tokens, labels = result
                    samples.append({
                        "tokens": tokens,
                        "labels": labels,
                        "source": f"distilled_{domain}",
                        "raw_entities": entities,
                    })
                    total_passages += 1

        # Write output
        out_file = output_dir / f"distilled_{domain}.jsonl"
        with open(out_file, "w") as f:
            for s in samples:
                # Strip raw_entities for training output (keep tokens + labels)
                f.write(json.dumps({
                    "tokens": s["tokens"],
                    "labels": s["labels"],
                    "source": s["source"],
                }) + "\n")

        results[domain] = len(samples)
        logger.info(f"  {domain}: {len(samples)} passages → {out_file.name}")

    logger.info(f"\n=== Distillation Summary ===")
    total = sum(results.values())
    for domain, count in results.items():
        logger.info(f"  {domain}: {count} passages")
    logger.info(f"  TOTAL: {total} passages")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill annotations from existing NER models")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-passages", type=int, default=200,
                        help="Max total passages to process (default: 200)")
    parser.add_argument("--models", nargs="+",
                        default=["en_custom_ner", "en_ner_bc5cdr_md", "en_ner_bionlp13cg_md"],
                        help="spaCy model names to distill from")
    args = parser.parse_args()

    distill(args.output_dir, args.max_passages, args.models)


if __name__ == "__main__":
    main()
