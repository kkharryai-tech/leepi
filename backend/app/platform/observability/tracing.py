"""
Langfuse tracing initialization and helpers.

Provides centralized initialization/shutdown hooks and metadata helpers
for Langfuse observability integration.
"""

from typing import Optional

from app.platform.logging import get_logger

logger = get_logger(__name__)

_initialized = False
_langfuse_client = None  # Global client instance


def init_tracing() -> None:
    """
    Initialize Langfuse tracing. Called once at application startup.

    This is a no-op if LANGFUSE_ENABLED=false or if already initialized.
    """
    global _initialized
    if _initialized:
        return

    from app.platform.config import get_settings
    settings = get_settings()

    if not settings.langfuse_enabled:
        logger.info("langfuse_disabled", message="Tracing disabled via LANGFUSE_ENABLED=false")
        return

    try:
        from langfuse import Langfuse

        # Initialize Langfuse client with ASYNC flush configuration
        # CRITICAL: threads > 1 enables async batching, flush_at controls batch size
        global _langfuse_client
        _langfuse_client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_base_url,
            # Async flush configuration - prevent blocking
            threads=4,  # Use 4 background threads for async uploads
            flush_at=50,  # Buffer up to 50 items before flushing
            flush_interval=5.0,  # Flush every 5 seconds at minimum
            max_retries=2,  # Reduce retries to avoid long blocking on errors
            timeout=10,  # 10 second timeout on network calls
        )

        _initialized = True
        logger.info(
            "langfuse_initialized",
            host=settings.langfuse_base_url,
            sample_rate=settings.langfuse_sample_rate,
        )
    except ImportError:
        logger.warning(
            "langfuse_import_failed",
            message="LANGFUSE_ENABLED=true but langfuse package not installed"
        )
    except Exception as e:
        logger.error(
            "langfuse_init_failed",
            error=str(e),
            error_type=type(e).__name__,
        )


def get_langfuse_client():
    """
    Get the global Langfuse client instance.

    Returns:
        Langfuse client if initialized, None otherwise
    """
    return _langfuse_client


def shutdown_tracing() -> None:
    """
    Flush pending traces on application shutdown.

    Ensures all queued traces are sent to Langfuse before shutdown.
    """
    global _initialized
    if not _initialized:
        return

    try:
        from langfuse.decorators import langfuse_context
        langfuse_context.flush()
        logger.info("langfuse_shutdown", message="Flushed pending traces")
    except Exception as e:
        logger.error(
            "langfuse_shutdown_failed",
            error=str(e),
            error_type=type(e).__name__,
        )


def trace_metadata(
    org_id: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    **kwargs,
) -> None:
    """
    Helper to set common metadata on the current trace.

    Args:
        org_id: Organization ID for multi-tenant filtering
        user_id: User ID for per-user analytics
        session_id: Session ID for conversation tracking
        **kwargs: Additional custom metadata fields

    Example:
        trace_metadata(org_id=org.id, user_id=user.id, session_id=session.id)
    """
    from app.platform.config import get_settings
    settings = get_settings()

    if not settings.langfuse_enabled:
        return

    try:
        from langfuse.decorators import langfuse_context

        # Build metadata dict, filtering out None values
        metadata = {
            k: v for k, v in {
                "org_id": org_id,
                "user_id": user_id,
                "session_id": session_id,
                **kwargs,
            }.items() if v is not None
        }

        if metadata:
            langfuse_context.update_current_trace(metadata=metadata)
    except Exception as e:
        logger.warning(
            "trace_metadata_failed",
            error=str(e),
            error_type=type(e).__name__,
        )
