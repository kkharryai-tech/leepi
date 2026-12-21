"""
Claude Opus-powered NER annotation for gap entity types.

Annotates Wikipedia text with entity types not covered by public datasets:
India-specific, US-specific, accounting, niche science/biology.

Uses Anthropic API (Claude Opus 4.6) for highest quality structured extraction.

Usage:
    python -m backend.scripts.ner_training.llm_annotate \
        --api-key YOUR_KEY [--output-dir DIR] [--max-passages N]
"""

import argparse
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "data" / "raw" / "llm_annotated"

# Entity types that need LLM annotation (not in any public dataset)
GAP_TYPES_BY_DOMAIN = {
    "india": {
        "types": ["indian_state", "indian_city", "indian_district", "pin_code",
                   "indian_festival", "indian_language", "indian_law", "indian_court"],
        "wiki_topics": [
            "States and union territories of India", "List of cities in India",
            "Districts of India", "Indian festivals", "Languages of India",
            "Indian Penal Code", "Supreme Court of India",
            "Constitution of India", "List of Indian states and union territories by area",
            "Postal Index Number", "Goods and Services Tax (India)",
        ],
    },
    "us": {
        "types": ["us_state", "us_city", "federal_agency", "us_law",
                   "us_court", "congressional_district"],
        "wiki_topics": [
            "List of states and territories of the United States",
            "Federal government of the United States",
            "United States federal executive departments",
            "List of United States federal agencies",
            "Federal judiciary of the United States",
            "United States congressional district",
        ],
    },
    "accounting": {
        "types": ["gaap_term", "ifrs_term", "account_type",
                   "depreciation_method", "cost_center", "ledger_entry"],
        "wiki_topics": [
            "Generally Accepted Accounting Principles (United States)",
            "International Financial Reporting Standards",
            "Chart of accounts", "Depreciation", "Double-entry bookkeeping",
            "General ledger", "Trial balance", "Cost accounting",
        ],
    },
    "niche_science": {
        "types": ["tectonic_plate", "physical_constant", "ph_value",
                   "natural_phenomenon", "ecosystem"],
        "wiki_topics": [
            "Plate tectonics", "Physical constant", "pH",
            "List of natural phenomena", "Ecosystem",
            "List of tectonic plates", "Fundamental constants",
        ],
    },
    "niche_biology": {
        "types": ["animal_behavior", "animal_habitat", "fungus", "herb",
                   "endangered_species", "crop"],
        "wiki_topics": [
            "Animal behavior", "Habitat", "Fungus", "Herb",
            "List of endangered species", "List of staple foods",
            "IUCN Red List", "Medicinal plants",
        ],
    },
}

# System prompt for Claude
ANNOTATION_SYSTEM_PROMPT = """You are an expert NER annotator. Given a text passage and a list of entity types, annotate ALL entities in the text.

Return a JSON array of annotations. Each annotation must have:
- "text": the exact text span from the passage
- "start": character offset where the entity starts
- "end": character offset where the entity ends
- "label": the entity type from the provided list

Rules:
1. Only annotate entities that match the provided entity types
2. Character offsets must be exact — verify start/end against the text
3. Do not overlap annotations
4. Include ALL instances, even if the same entity appears multiple times
5. Be precise — "Mumbai" is an indian_city, not just a location
6. Return ONLY valid JSON, no explanation text

Example:
Text: "Maharashtra has a PIN code starting with 4, and Mumbai's code is 400001."
Types: ["indian_state", "indian_city", "pin_code"]
Response: [
  {"text": "Maharashtra", "start": 0, "end": 11, "label": "indian_state"},
  {"text": "Mumbai", "start": 46, "end": 52, "label": "indian_city"},
  {"text": "400001", "start": 62, "end": 68, "label": "pin_code"}
]"""


def _fetch_wikipedia_text(topic: str) -> Optional[str]:
    """Fetch plain text extract from Wikipedia API."""
    encoded = urllib.parse.quote(topic)
    url = (
        f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "LeepiNERTrainer/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            extract = data.get("extract", "")
            if len(extract) < 100:
                # Try full extract
                url2 = f"https://en.wikipedia.org/w/api.php?action=query&titles={encoded}&prop=extracts&explaintext=1&format=json"
                req2 = urllib.request.Request(url2, headers={"User-Agent": "LeepiNERTrainer/1.0"})
                with urllib.request.urlopen(req2, timeout=30) as resp2:
                    data2 = json.loads(resp2.read().decode())
                    pages = data2.get("query", {}).get("pages", {})
                    for page in pages.values():
                        full_extract = page.get("extract", "")
                        if full_extract:
                            # Take first 2000 chars to keep manageable
                            return full_extract[:2000]
            return extract if extract else None
    except Exception as e:
        logger.warning(f"Failed to fetch Wikipedia text for '{topic}': {e}")
        return None


def _annotate_with_claude(
    text: str,
    entity_types: List[str],
    api_key: str,
    model: str = "claude-opus-4-6",
) -> List[Dict]:
    """Send text to Claude for NER annotation."""
    prompt = f"""Annotate the following text with these entity types: {json.dumps(entity_types)}

Text:
\"\"\"{text}\"\"\"

Return ONLY a JSON array of annotations."""

    payload = json.dumps({
        "model": model,
        "max_tokens": 4096,
        "system": ANNOTATION_SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": prompt}],
    }).encode()

    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=payload,
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
            content = data.get("content", [{}])[0].get("text", "")

            # Extract JSON array from response (non-greedy to avoid matching beyond array)
            json_match = re.search(r'\[[\s\S]*?\](?=\s*$|\s*```)', content)
            if not json_match:
                # Fallback: try greedy match if no trailing content
                json_match = re.search(r'\[.*\]', content, re.DOTALL)
            if json_match:
                annotations = json.loads(json_match.group())
                if isinstance(annotations, list):
                    return annotations
            return []
    except Exception as e:
        logger.error(f"Claude API error: {e}")
        return []


def _annotations_to_bio(text: str, annotations: List[Dict]) -> Optional[Tuple[List[str], List[str]]]:
    """Convert character-offset annotations to token-level BIO tags."""
    tokens = text.split()
    labels = ["O"] * len(tokens)

    if not annotations:
        return None

    # Build char → token mapping
    char_to_token = {}
    pos = 0
    for i, token in enumerate(tokens):
        idx = text.find(token, pos)
        if idx == -1:
            idx = pos
        for c in range(idx, idx + len(token)):
            char_to_token[c] = i
        pos = idx + len(token)

    has_entity = False
    for ann in annotations:
        start = ann.get("start", 0)
        end = ann.get("end", 0)
        label = ann.get("label", "")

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


def annotate_domain(
    domain: str,
    config: Dict,
    api_key: str,
    output_dir: Path,
    max_passages: int = 50,
    model: str = "claude-opus-4-6",
) -> int:
    """Annotate a single domain using Wikipedia + Claude."""
    entity_types = config["types"]
    wiki_topics = config["wiki_topics"]

    logger.info(f"Annotating domain: {domain} ({len(entity_types)} types, {len(wiki_topics)} topics)")

    samples = []
    for topic in wiki_topics:
        if len(samples) >= max_passages:
            break

        text = _fetch_wikipedia_text(topic)
        if not text or len(text) < 50:
            continue

        # Split long texts into ~500 char passages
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
            if len(samples) >= max_passages:
                break

            annotations = _annotate_with_claude(passage, entity_types, api_key, model)
            result = _annotations_to_bio(passage, annotations)
            if result:
                tokens, labels = result
                samples.append({
                    "tokens": tokens,
                    "labels": labels,
                    "source": f"claude_{domain}",
                    "raw_annotations": annotations,
                })

            # Rate limit: ~1 request per second
            time.sleep(1.0)

    # Write output
    out_file = output_dir / f"claude_{domain}.jsonl"
    with open(out_file, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")

    logger.info(f"  {domain}: {len(samples)} annotated passages → {out_file.name}")
    return len(samples)


def annotate_all(
    api_key: str,
    output_dir: Path,
    domains: Optional[List[str]] = None,
    max_passages: int = 50,
    model: str = "claude-opus-4-6",
) -> Dict[str, int]:
    """Annotate all gap domains with Claude.

    Args:
        api_key: Anthropic API key.
        output_dir: Output directory for annotated files.
        domains: Optional list of domains to annotate. All if None.
        max_passages: Max passages per domain.
        model: Claude model to use.

    Returns:
        Dict mapping domain → sample count.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    targets = domains or list(GAP_TYPES_BY_DOMAIN.keys())
    results = {}

    for domain in targets:
        if domain not in GAP_TYPES_BY_DOMAIN:
            logger.warning(f"Unknown domain: {domain}")
            continue
        results[domain] = annotate_domain(
            domain, GAP_TYPES_BY_DOMAIN[domain],
            api_key, output_dir, max_passages, model,
        )

    logger.info(f"\n=== Claude Annotation Summary ===")
    total = sum(results.values())
    for domain, count in results.items():
        logger.info(f"  {domain}: {count} passages")
    logger.info(f"  TOTAL: {total} passages")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Claude-powered NER annotation for gap types")
    parser.add_argument("--api-key", type=str,
                        default=os.environ.get("ANTHROPIC_API_KEY", ""),
                        help="Anthropic API key (prefer ANTHROPIC_API_KEY env var)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--domains", nargs="+", choices=list(GAP_TYPES_BY_DOMAIN.keys()))
    parser.add_argument("--max-passages", type=int, default=50,
                        help="Max passages per domain (default: 50)")
    parser.add_argument("--model", type=str, default="claude-opus-4-6",
                        help="Claude model (default: claude-opus-4-6)")
    args = parser.parse_args()

    if not args.api_key:
        logger.error("No API key. Set ANTHROPIC_API_KEY or pass --api-key")
        return

    annotate_all(args.api_key, args.output_dir, args.domains, args.max_passages, args.model)


if __name__ == "__main__":
    main()
