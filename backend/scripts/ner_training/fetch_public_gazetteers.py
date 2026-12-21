"""
Fetch entity lists from public knowledge bases for NER gazetteers.

Sources:
    - Wikidata SPARQL (universities, mountains, rivers, islands, lakes,
      national parks, landmarks, vaccines, drugs, job titles, degrees,
      certifications, flowers, trees, minerals)
    - GeoNames search API (geographic features)

Outputs JSON files to gazetteers/public/ which build_gazetteers.py loads.

Usage:
    python -m backend.scripts.ner_training.fetch_public_gazetteers [--output-dir DIR]
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Set
from urllib.parse import quote

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "gazetteers" / "public"

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

# Wikidata entity type IDs (P31 = "instance of")
# Using P31/P279* to include subclasses
WIKIDATA_QUERIES: Dict[str, Dict] = {
    "university": {
        "qid": "Q3918",
        "label": "university",
        "limit": 2000,
        "min_len": 4,
        "description": "Universities worldwide",
    },
    "mountain": {
        "qid": "Q8502",
        "label": "mountain",
        "limit": 1000,
        "min_len": 4,
        "description": "Mountains and peaks",
    },
    "river": {
        "qid": "Q4022",
        "label": "river",
        "limit": 1000,
        "min_len": 4,
        "description": "Rivers worldwide",
    },
    "island": {
        "qid": "Q23442",
        "label": "island",
        "limit": 1000,
        "min_len": 4,
        "description": "Islands worldwide",
    },
    "lake": {
        "qid": "Q23397",
        "label": "lake",
        "limit": 500,
        "min_len": 4,
        "description": "Lakes worldwide",
    },
    "national_park": {
        "qid": "Q46169",
        "label": "national_park",
        "limit": 500,
        "min_len": 5,
        "description": "National parks worldwide",
    },
    "landmark": {
        "qid": "Q570116",
        "label": "landmark",
        "limit": 500,
        "min_len": 4,
        "description": "Tourist attractions and landmarks",
    },
    "vaccine": {
        "qid": "Q134808",
        "label": "vaccine",
        "limit": 300,
        "min_len": 4,
        "description": "Vaccines",
    },
    "medication": {
        "qid": "Q12140",
        "label": "drug_brand",
        "limit": 2000,
        "min_len": 4,
        "description": "Medications and drug brands",
    },
    "academic_degree": {
        "qid": "Q189533",
        "label": "degree",
        "limit": 200,
        "min_len": 2,
        "description": "Academic degrees (PhD, MBA, etc.)",
    },
    "occupation": {
        "qid": "Q12737",  # occupation (cleaner than profession)
        "label": "job_title",
        "limit": 1000,
        "min_len": 4,
        "description": "Job titles and occupations",
    },
    "flower": {
        "qid": "Q506",
        "label": "flower",
        "limit": 300,
        "min_len": 4,
        "description": "Flowers",
    },
    "tree": {
        "qid": "Q10884",
        "label": "tree_species",
        "limit": 500,
        "min_len": 4,
        "description": "Tree species",
    },
    "mineral": {
        "qid": "Q7946",
        "label": "mineral",
        "limit": 500,
        "min_len": 4,
        "description": "Minerals",
    },
    "medical_specialty": {
        "qid": "Q930752",
        "label": "medical_specialty",
        "limit": 200,
        "min_len": 4,
        "description": "Medical specialties",
    },
    "certification": {
        "qid": "Q5442838",  # professional certification
        "label": "certification",
        "limit": 300,
        "min_len": 2,
        "description": "Professional certifications",
    },
    "desert": {
        "qid": "Q8514",
        "label": "desert",
        "limit": 300,
        "min_len": 4,
        "description": "Deserts",
    },
    "volcano": {
        "qid": "Q8072",
        "label": "volcano",
        "limit": 500,
        "min_len": 4,
        "description": "Volcanoes",
    },
    "world_heritage_site": {
        "qid": "Q9259",
        "label": "landmark",
        "limit": 1200,
        "min_len": 4,
        "description": "UNESCO World Heritage Sites",
    },
    "medical_device": {
        "qid": "Q131130",  # medical device (simpler QID)
        "label": "medical_device",
        "limit": 300,
        "min_len": 4,
        "description": "Medical devices",
    },
    "drug_class": {
        "qid": "Q4915012",  # pharmacological class (therapeutic)
        "label": "drug_class",
        "limit": 300,
        "min_len": 4,
        "description": "Drug classes (SSRI, benzodiazepine, etc.)",
    },
    "alloy": {
        "qid": "Q37756",
        "label": "alloy",
        "limit": 100,
        "min_len": 4,
        "description": "Metal alloys",
    },
    "crop": {
        "qid": "Q235352",
        "label": "crop",
        "limit": 300,
        "min_len": 4,
        "description": "Agricultural crops",
    },
    "herb": {
        "qid": "Q207123",  # culinary herb
        "label": "herb",
        "limit": 200,
        "min_len": 4,
        "description": "Culinary herbs",
    },
}

# Terms to exclude globally (too ambiguous as single words)
GLOBAL_EXCLUDES: Set[str] = {
    # Common English words that happen to be entity names
    "the", "a", "an", "it", "us", "or", "in", "on", "at", "to", "of",
    "is", "am", "are", "was", "were", "be", "do", "go", "no", "so",
    "up", "if", "as", "by", "my", "he", "we", "me",
    # Single letters/numbers
    "c", "r", "v", "d", "i", "o", "x",
    # Ambiguous short words
    "bay", "may", "can", "will", "ash", "ivy", "eve", "dawn",
    "grace", "joy", "hope", "faith", "rose", "lily", "sage", "basil",
    "herb", "reed", "dale", "glen", "heath", "holly", "hazel",
}

# Per-type excludes (names that are too common in other contexts)
TYPE_EXCLUDES: Dict[str, Set[str]] = {
    "job_title": {"worker", "agent", "associate", "member", "leader", "head"},
    "flower": {"rose", "lily", "violet", "iris", "daisy", "poppy", "jasmine", "heather"},
    "herb": {"basil", "sage", "rosemary", "mint"},
    "tree_species": {"ash", "elm", "holly", "hazel", "cedar"},
    "crop": {"rice", "wheat", "corn", "bean"},
}


def _query_wikidata(
    qid: str,
    limit: int = 1000,
    lang: str = "en",
) -> List[str]:
    """Query Wikidata SPARQL endpoint for entity names of a given type.

    Args:
        qid: Wikidata item ID (e.g., "Q3918" for university).
        limit: Max results to return.
        lang: Language filter for labels.

    Returns:
        List of entity name strings.
    """
    import urllib.request

    # SPARQL query: get English labels for instances of the given type
    # P31 = "instance of", P279* = "subclass of" (transitive)
    sparql = f"""
    SELECT DISTINCT ?itemLabel WHERE {{
      ?item wdt:P31/wdt:P279* wd:{qid} .
      ?item rdfs:label ?itemLabel .
      FILTER(LANG(?itemLabel) = "{lang}")
    }}
    LIMIT {limit}
    """

    url = f"{WIKIDATA_SPARQL_URL}?query={quote(sparql)}&format=json"

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "LeepiNERGazetteerBot/1.0 (https://leepi.ai)",
            "Accept": "application/sparql-results+json",
        },
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            results = data.get("results", {}).get("bindings", [])
            names = [r["itemLabel"]["value"] for r in results if "itemLabel" in r]
            return names
    except Exception as e:
        logger.error(f"Wikidata query failed for {qid}: {e}")
        return []


def _clean_names(
    names: List[str],
    min_len: int = 4,
    entity_type: Optional[str] = None,
) -> List[str]:
    """Clean and filter entity names.

    Removes:
        - Names shorter than min_len
        - Names that are purely numeric
        - Names with special characters (parentheses, brackets)
        - Names in the global/per-type exclude lists
        - Duplicate names (case-insensitive)

    Returns:
        Sorted list of unique, clean names.
    """
    seen_lower: Set[str] = set()
    cleaned: List[str] = []

    type_excludes = TYPE_EXCLUDES.get(entity_type or "", set())

    for name in names:
        name = name.strip()

        # Skip short names
        if len(name) < min_len:
            continue

        # Skip purely numeric
        if name.replace(" ", "").replace("-", "").isdigit():
            continue

        # Skip names with disambiguation markers or noise characters
        if any(c in name for c in "()[]{}#@"):
            continue

        # Skip names that look like descriptions (too many words)
        if len(name.split()) > 6:
            continue

        # Skip names containing "vaccine" noise patterns
        if any(noise in name.lower() for noise in [
            "crisis", "given to", "primary health", "virus-like",
            "vaccine candidate", "covid-19 vaccine",
        ]):
            continue

        # Skip names starting with Q (Wikidata IDs that leaked)
        if name.startswith("Q") and name[1:].isdigit():
            continue

        # Skip global excludes
        if name.lower() in GLOBAL_EXCLUDES:
            continue

        # Skip per-type excludes
        if name.lower() in type_excludes:
            continue

        # Case-insensitive dedup
        lower = name.lower()
        if lower in seen_lower:
            continue
        seen_lower.add(lower)

        cleaned.append(name)

    return sorted(cleaned)


def fetch_all(output_dir: Path) -> Dict[str, int]:
    """Fetch all entity types from Wikidata and write JSON files.

    Returns:
        Dict mapping entity type → count of fetched names.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, int] = {}

    # Merge results for types that map to the same label
    label_names: Dict[str, List[str]] = {}
    label_min_len: Dict[str, int] = {}

    for type_key, config in WIKIDATA_QUERIES.items():
        label = config["label"]
        qid = config["qid"]
        limit = config["limit"]
        min_len = config["min_len"]
        desc = config["description"]

        logger.info(f"Fetching {type_key} ({desc}, Q{qid.replace('Q', '')})...")

        names = _query_wikidata(qid, limit=limit)
        logger.info(f"  Raw: {len(names)} results from Wikidata")

        if label not in label_names:
            label_names[label] = []
            label_min_len[label] = min_len

        label_names[label].extend(names)
        # Use the smallest min_len if multiple types map to same label
        label_min_len[label] = min(label_min_len[label], min_len)

        # Respect Wikidata rate limits (be nice)
        time.sleep(2)

    # Clean and write per-label files
    for label, raw_names in label_names.items():
        min_len = label_min_len[label]
        cleaned = _clean_names(raw_names, min_len=min_len, entity_type=label)

        out_file = output_dir / f"{label}.json"
        with open(out_file, "w") as f:
            json.dump(cleaned, f, indent=2, ensure_ascii=False)

        stats[label] = len(cleaned)
        logger.info(f"  {label}: {len(cleaned)} entries → {out_file.name}")

    # Summary
    total = sum(stats.values())
    logger.info(f"\nTotal: {total} entries across {len(stats)} types")
    logger.info(f"Output: {output_dir}")

    return stats


def main():
    parser = argparse.ArgumentParser(description="Fetch public gazetteers from Wikidata")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory for JSON files",
    )
    args = parser.parse_args()

    logger.info("=== Fetching Public Gazetteers from Wikidata ===")
    stats = fetch_all(args.output_dir)

    logger.info("\n=== Summary ===")
    for label, count in sorted(stats.items(), key=lambda x: -x[1]):
        logger.info(f"  {label:25s}: {count:>6d} entries")


if __name__ == "__main__":
    main()
