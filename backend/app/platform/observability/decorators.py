"""
Langfuse decorator wrappers with no-op safety.

Provides traced() decorator that gracefully falls back to no-op
when Langfuse is disabled or unavailable.
"""

import logging
from typing import Callable, Optional, TypeVar, Any

from app.platform.config import get_settings

logger = logging.getLogger(__name__)

F = TypeVar('F', bound=Callable[..., Any])


def traced(name: Optional[str] = None, as_type: Optional[str] = None) -> Callable[[F], F]:
    """
    Langfuse @observe wrapper. No-op if langfuse not installed/configured.

    This decorator provides graceful degradation:
    - If LANGFUSE_ENABLED=false: Returns identity decorator (zero overhead)
    - If langfuse package missing: Logs warning and returns identity decorator
    - If langfuse fails: Logs error and returns identity decorator

    Args:
        name: Optional span name (defaults to function name)
        as_type: Optional span type ("generation", "span", "event")

    Returns:
        Decorator that wraps the function with Langfuse tracing

    Example:
        @traced("rag_query")
        async def query(self, query: str):
            ...

        @traced(as_type="generation")
        async def generate(self, messages):
            ...
    """
    settings = get_settings()

    # No-op if tracing disabled
    if not settings.langfuse_enabled:
        return lambda func: func  # Identity decorator - zero overhead

    # Try to import and use Langfuse observe decorator
    try:
        from langfuse.decorators import observe
        return observe(name=name, as_type=as_type)
    except ImportError:
        settings = get_settings()
        if settings.debug:
            logger.warning(
                "LANGFUSE_ENABLED=true but langfuse package not installed. "
                "Install with: pip install langfuse>=2.0.0,<3.0.0"
            )
        return lambda func: func  # Fallback to no-op
    except Exception as e:
        logger.error(
            f"langfuse_decorator_failed error={str(e)} error_type={type(e).__name__}"
        )
        return lambda func: func  # Fallback to no-op
