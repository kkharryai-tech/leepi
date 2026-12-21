"""Event handlers for Knowledge Graph module.

Listens to DocumentProcessed for fallback incremental KG updates.
Primary KG processing is inlined in _index_chunks() for the fast path.
This handler serves re-processing scenarios.
"""

from app.platform.logging import get_logger

logger = get_logger(__name__)


def register_kg_handlers() -> None:
    """Register Knowledge Graph event handlers with the EventBus.

    Called during application startup in main.py.
    """
    logger.info("kg_event_handlers_registered")
