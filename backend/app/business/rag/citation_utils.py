"""Shared citation converter for Chat and Research APIs."""

from typing import Any, Dict, List

from app.business.rag.schemas import Citation


def citations_to_dicts(
    citations: List[Citation],
    snippet_max_length: int = 500,
) -> List[Dict[str, Any]]:
    """Convert RAG Citation objects to standardized dicts.

    Preserves ALL original fields from model_dump() (backward compat for Chat)
    AND adds:
      - type: "document" (enables frontend web/doc rendering switch)
      - Truncated text field (prevents oversized payloads)
    """
    result = []
    for c in citations:
        d = c.model_dump()
        d["type"] = "document"
        if d.get("text") and len(d["text"]) > snippet_max_length:
            d["text"] = d["text"][:snippet_max_length]
        result.append(d)
    return result
