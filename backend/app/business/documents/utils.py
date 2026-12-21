"""
Utility functions for document processing.
"""

from typing import Any, Dict, Optional


def flatten_metadata_json(
    metadata_json: Optional[Dict[str, Any]],
    prefix: str = "meta_",
    max_depth: int = 2,
) -> Dict[str, Any]:
    """
    Flatten a nested metadata_json dict into a flat dict with prefixed keys.

    Qdrant payloads must be flat (no nested objects for filtering).
    This converts nested dicts into prefixed flat keys.

    Args:
        metadata_json: The nested metadata dict to flatten.
        prefix: Prefix for flattened keys (default: "meta_").
        max_depth: Maximum nesting depth to flatten.

    Returns:
        Flat dict with prefixed keys. Values that are dicts beyond
        max_depth are skipped. Lists are kept as-is.

    Examples:
        >>> flatten_metadata_json({"language": "en", "author": "Jane"})
        {"meta_language": "en", "meta_author": "Jane"}

        >>> flatten_metadata_json({"stats": {"pages": 5}})
        {"meta_stats_pages": 5}
    """
    if not metadata_json:
        return {}

    result: Dict[str, Any] = {}
    _flatten_recursive(metadata_json, prefix, result, current_depth=0, max_depth=max_depth)
    return result


def _flatten_recursive(
    obj: Dict[str, Any],
    prefix: str,
    result: Dict[str, Any],
    current_depth: int,
    max_depth: int,
) -> None:
    """Recursively flatten dict into result."""
    for key, value in obj.items():
        flat_key = f"{prefix}{key}"

        if isinstance(value, dict):
            if current_depth < max_depth:
                _flatten_recursive(
                    value,
                    f"{flat_key}_",
                    result,
                    current_depth + 1,
                    max_depth,
                )
            # Skip dicts beyond max_depth
        elif isinstance(value, (str, int, float, bool)):
            result[flat_key] = value
        elif isinstance(value, list):
            # Keep lists of primitives (Qdrant supports keyword[] payloads)
            if all(isinstance(v, (str, int, float, bool)) for v in value):
                result[flat_key] = value
        # Skip other types (None, complex objects)
