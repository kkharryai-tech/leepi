"""ref_global Qdrant collection setup for reference pack vectors.

Creates the shared ref_global collection with COSINE distance and a pack_name
KEYWORD payload index for filtered search. Vector size read from settings.
Idempotent — safe to call on every app startup.

Typical usage:
    await ensure_ref_global_collection(qdrant_client)
"""

import logging
from typing import Any, Optional

from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    VectorParams,
)

from app.platform.config import get_settings

logger = logging.getLogger(__name__)


async def ensure_ref_global_collection(
    qdrant_client: Any,
    collection_name: str = "ref_global",
    vector_size: Optional[int] = None,
) -> None:
    """Create ref_global Qdrant collection if it does not exist.

    Creates the collection with COSINE distance metric and a pack_name
    KEYWORD payload index for efficient per-pack filtered search.
    Idempotent — skips creation if collection already exists.

    Args:
        qdrant_client: Qdrant async client instance.
        collection_name: Collection name (default "ref_global").
        vector_size: Vector dimension size. Defaults to settings.qdrant_vector_size.
    """
    if vector_size is None:
        vector_size = get_settings().qdrant_vector_size
    collections = await qdrant_client.get_collections()
    existing_names = [c.name for c in collections.collections]

    if collection_name in existing_names:
        logger.info(f"ref_global_collection_exists collection={collection_name}")
        return

    await qdrant_client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )

    await qdrant_client.create_payload_index(
        collection_name=collection_name,
        field_name="pack_name",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    logger.info(
        f"ref_global_collection_created collection={collection_name} "
        f"vector_size={vector_size} index=pack_name"
    )
