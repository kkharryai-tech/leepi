#!/usr/bin/env python3
"""CLI script for one-time reference pack ingestion into Qdrant ref_global.

Downloads public reference data (ICD-10, FDA drugs, CFR, etc.), embeds all
text via OpenAI embeddings, and upserts into a single ref_global
Qdrant collection with pack_name metadata filtering.

Usage:
    python backend/scripts/ingest_ref_packs.py --all
    python backend/scripts/ingest_ref_packs.py --packs icd10 fda_drugs
    python backend/scripts/ingest_ref_packs.py --all --dry-run
    python backend/scripts/ingest_ref_packs.py --all --verify
    python backend/scripts/ingest_ref_packs.py --packs icd10 --skip-existing
"""

import argparse
import asyncio
import logging
import sys
import os
import time

# Add backend to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# Load .env BEFORE any app imports to avoid pydantic-settings parse errors
from dotenv import load_dotenv

env_path = os.path.join(os.path.dirname(__file__), "..", "..", ".env")
load_dotenv(env_path)

from app.features.agents.reference.collection_setup import ensure_ref_global_collection
from app.features.agents.reference.chunker import RefPackChunker
from app.features.agents.reference.ingestor import RefPackIngestor
from app.features.agents.reference.fetchers.icd10 import ICD10Fetcher
from app.features.agents.reference.fetchers.fda_drugs import FDADrugsFetcher
from app.features.agents.reference.fetchers.cfr_real_estate import CFRRealEstateFetcher
from app.features.agents.reference.fetchers.state_disclosures import StateDisclosuresFetcher
from app.features.agents.reference.fetchers.openstax import OpenStaxFetcher
from app.features.agents.reference.fetchers.us_tax_code import USTaxCodeFetcher
from app.features.agents.reference.fetchers.naics import NAICSFetcher
from app.features.agents.reference.fetchers.snomed_ct import SNOMEDCTFetcher
from app.features.agents.reference.fetchers.rxnorm import RxNormFetcher
from app.features.agents.reference.fetchers.loinc import LOINCFetcher

logger = logging.getLogger("ref_packs")

# Default values
DEFAULT_COLLECTION = "ref_global"
DEFAULT_VECTOR_SIZE = int(os.environ.get("QDRANT_VECTOR_SIZE", "1536"))
DEFAULT_EMBEDDING_MODEL = os.environ.get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-large")

# Registry of all available fetchers
AVAILABLE_FETCHERS = {
    "icd10": ICD10Fetcher,
    "fda_drugs": FDADrugsFetcher,
    "cfr_real_estate": CFRRealEstateFetcher,
    "state_disclosures": StateDisclosuresFetcher,
    "openstax": OpenStaxFetcher,
    "us_tax_code": USTaxCodeFetcher,
    "naics": NAICSFetcher,
    "snomed_ct": SNOMEDCTFetcher,
    "rxnorm": RxNormFetcher,
    "loinc": LOINCFetcher,
}


def setup_logging(verbose: bool = False) -> None:
    """Configure logging for the ingestion script."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(name)s] %(message)s",
        handlers=[logging.StreamHandler()],
    )


def get_env_config() -> dict:
    """Read required config from environment variables.

    Returns:
        Dict with qdrant_url, qdrant_api_key, openai_api_key,
        openai_embedding_model, collection_name, vector_size.

    Raises:
        SystemExit: If required env vars are missing.
    """
    qdrant_url = os.environ.get("QDRANT_URL")
    if not qdrant_url:
        print("Error: QDRANT_URL environment variable is required")
        sys.exit(1)

    openai_api_key = os.environ.get("OPENAI_API_KEY")
    if not openai_api_key:
        print("Error: OPENAI_API_KEY environment variable is required")
        sys.exit(1)

    return {
        "qdrant_url": qdrant_url,
        "qdrant_api_key": os.environ.get("QDRANT_API_KEY", ""),
        "openai_api_key": openai_api_key,
        "openai_embedding_model": os.environ.get(
            "OPENAI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        ),
        "collection_name": os.environ.get(
            "REF_GLOBAL_COLLECTION", DEFAULT_COLLECTION
        ),
        "vector_size": int(
            os.environ.get("QDRANT_VECTOR_SIZE", str(DEFAULT_VECTOR_SIZE))
        ),
    }


async def get_qdrant_client(config: dict):
    """Create Qdrant async client from config."""
    from qdrant_client import AsyncQdrantClient

    return AsyncQdrantClient(
        url=config["qdrant_url"],
        api_key=config["qdrant_api_key"] or None,
        timeout=120,  # 120s — prevents WriteTimeout on large batches
    )


async def get_embedding_provider(config: dict):
    """Create OpenAI embedding provider from config."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=config["openai_api_key"])
    model = config["openai_embedding_model"]

    class EmbeddingProvider:
        """Thin wrapper around OpenAI async embeddings."""

        async def get_embeddings(self, texts: list) -> list:
            """Embed a batch of texts via OpenAI API.

            Args:
                texts: List of strings to embed.

            Returns:
                List of embedding vectors (list of floats).
            """
            dims = int(os.environ.get("OPENAI_EMBEDDING_DIMENSIONS", "0")) or None
            kwargs = {"input": texts, "model": model}
            if dims:
                kwargs["dimensions"] = dims
            response = await client.embeddings.create(**kwargs)
            return [item.embedding for item in response.data]

    return EmbeddingProvider()


async def verify_packs(qdrant_client, collection_name: str, pack_names: list) -> None:
    """Count and display vectors per pack after ingestion."""
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    print(f"\n{'='*50}")
    print("Verification — Vector counts per pack:")
    print(f"{'='*50}")
    total = 0
    for pack_name in pack_names:
        try:
            result = await qdrant_client.count(
                collection_name=collection_name,
                count_filter=Filter(
                    must=[
                        FieldCondition(
                            key="pack_name",
                            match=MatchValue(value=pack_name),
                        )
                    ]
                ),
                exact=True,
            )
            count = result.count
            total += count
            print(f"  {pack_name:25s} {count:>10,} vectors")
        except Exception as e:
            print(f"  {pack_name:25s} ERROR: {e}")

    print(f"  {'TOTAL':25s} {total:>10,} vectors")
    print(f"{'='*50}\n")


async def main(args: argparse.Namespace) -> int:
    """Main ingestion entry point."""
    config = get_env_config()
    collection_name = config["collection_name"]

    # Determine which packs to ingest
    if args.all:
        pack_names = list(AVAILABLE_FETCHERS.keys())
    else:
        pack_names = args.packs or []

    if not pack_names:
        print("Error: Specify --all or --packs PACK [PACK ...]")
        return 1

    # Validate pack names
    invalid = [p for p in pack_names if p not in AVAILABLE_FETCHERS]
    if invalid:
        print(f"Error: Unknown packs: {invalid}")
        print(f"Available: {list(AVAILABLE_FETCHERS.keys())}")
        return 1

    print(f"[ref_packs] Starting ingestion of {len(pack_names)} pack(s) "
          f"into {collection_name}...")
    if args.dry_run:
        print("[ref_packs] DRY RUN — no embedding or upserting")

    # Connect to Qdrant
    qdrant_client = await get_qdrant_client(config)

    try:
        # Ensure collection exists
        if not args.dry_run:
            await ensure_ref_global_collection(
                qdrant_client,
                collection_name=collection_name,
                vector_size=config["vector_size"],
            )

        # Create embedding provider (skip for dry run)
        embedding_provider = None
        if not args.dry_run:
            embedding_provider = await get_embedding_provider(config)

        # Build fetchers
        fetchers = [AVAILABLE_FETCHERS[name]() for name in pack_names]
        chunker = RefPackChunker(chunk_size=500, chunk_overlap=50)

        # Create ingestor
        ingestor = RefPackIngestor(
            qdrant_client=qdrant_client,
            embedding_provider=embedding_provider,
            collection_name=collection_name,
            batch_size=args.batch_size,
        )

        # Run ingestion
        start_time = time.time()
        result = await ingestor.ingest_all(fetchers, chunker, dry_run=args.dry_run)
        elapsed = time.time() - start_time

        # Print results
        print(f"\n[ref_packs] Done in {elapsed:.1f}s!")
        for pack_result in result["packs"]:
            name = pack_result["pack_name"]
            if "error" in pack_result and pack_result["error"]:
                print(f"  {name}: FAILED — {pack_result['error']}")
            else:
                fetched = pack_result["records_fetched"]
                chunks = pack_result["chunks_total"]
                vectors = pack_result["vectors_upserted"]
                print(f"  {name}: {fetched} records → {chunks} chunks → {vectors} vectors")

        print(f"  TOTAL: {result['total_vectors']} vectors")

        # Verify if requested
        if args.verify and not args.dry_run:
            await verify_packs(qdrant_client, collection_name, pack_names)

        return 0

    finally:
        await qdrant_client.close()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Ingest reference packs into Qdrant ref_global collection",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--all",
        action="store_true",
        help="Ingest all available reference packs",
    )
    group.add_argument(
        "--packs",
        nargs="+",
        help="Ingest specific packs (space-separated names)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch and chunk only, print stats without embedding/upserting",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="After ingestion, count and display vectors per pack",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Upsert batch size (default: 100)",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip packs that already have vectors",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug-level logging",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    setup_logging(args.verbose)
    exit_code = asyncio.run(main(args))
    sys.exit(exit_code)
