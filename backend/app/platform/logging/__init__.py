"""Logging module for Leepi.ai."""

import logging

# Check if structlog is available
# Check if structlog is available
import structlog
_structlog_available = True


def setup_logging(level=None, format=None):
    """Configure logging (requires structlog for full functionality)."""
    if _structlog_available:
        from app.platform.logging.setup import setup_logging as _setup_logging
        _setup_logging(level, format)
    else:
        # Basic fallback logging setup
        logging.basicConfig(
            level=getattr(logging, (level or "INFO").upper()),
            format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        )


def get_logger(name=None):
    """Get a logger instance."""
    if _structlog_available:
        from app.platform.logging.setup import get_logger as _get_logger
        return _get_logger(name)
    else:
        return logging.getLogger(name)


def bind_context(**kwargs):
    """Bind context variables (requires structlog)."""
    if _structlog_available:
        from app.platform.logging.setup import bind_context as _bind_context
        _bind_context(**kwargs)


def clear_context():
    """Clear context variables (requires structlog)."""
    if _structlog_available:
        from app.platform.logging.setup import clear_context as _clear_context
        _clear_context()


__all__ = [
    "setup_logging",
    "get_logger",
    "bind_context",
    "clear_context",
]
