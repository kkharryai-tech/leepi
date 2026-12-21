"""
Build regex-only patterns for EntityRuler component.

v3.6.0: ALL domain knowledge comes from trained NER weights.
EntityRuler reduced to ~10 anchored regex patterns for structured IDs
(SSN, EIN, CUSIP, phone, PIN, PAN, etc.) that are purely format-based.

No exact-match gazetteers — eliminates false positives from v3.5.0.

Usage:
    python -m backend.scripts.ner_training.build_gazetteers [--output-dir DIR]
"""

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = Path(__file__).parent / "gazetteers"


def build_regex_patterns() -> list[dict]:
    """Build regex-only EntityRuler patterns from entity_taxonomy.

    Returns list of spaCy EntityRuler pattern dicts with TEXT.REGEX.
    All patterns are anchored (^...$) — spaCy uses re.search() internally.
    """
    from backend.scripts.ner_training.entity_taxonomy import get_regex_types

    regex_types = get_regex_types()
    patterns = []

    for entity_type, regex in sorted(regex_types.items()):
        patterns.append({
            "label": entity_type,
            "pattern": [{"TEXT": {"REGEX": regex}}],
        })
        logger.info(f"  {entity_type}: {regex}")

    return patterns


def build(output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Build regex_patterns.jsonl for EntityRuler injection."""
    output_dir.mkdir(parents=True, exist_ok=True)

    patterns = build_regex_patterns()

    output_path = output_dir / "regex_patterns.jsonl"
    with open(output_path, "w") as f:
        for p in patterns:
            f.write(json.dumps(p) + "\n")

    logger.info(f"\nWrote {len(patterns)} regex patterns to {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build regex-only EntityRuler patterns")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Output directory for regex_patterns.jsonl")
    args = parser.parse_args()

    build(args.output_dir)


if __name__ == "__main__":
    main()
