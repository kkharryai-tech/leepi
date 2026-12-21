"""
meta_query_handler.py — DB-backed answers for collection-introspection queries.

Intercepts queries classified as META by QueryRouter and answers them directly
from PostgreSQL (DocumentRepository) instead of routing through Qdrant vector search.

Public API:
  handle_meta_query(query, org_id, user_id, doc_repo, fast_llm) -> Optional[str]
  extract_filters(query, fast_llm) -> Optional[dict]   (exported for unit testing)
  _format_size(bytes) -> str                            (exported for unit testing)

Returns None when:
  - LLM extraction fails
  - DB query returns 0 results for a filtered query (signals: fall through to RAG)
  - 0 total docs in org for count/stats queries

Returning None lets the QueryOrchestrator fall through to RAG, which handles
ambiguous cases like "list documents about AI" (filters find nothing → RAG
may still surface relevant content).
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.platform.llm import ILLMProvider, Message
from app.platform.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EXTRACTION_PROMPT = """Extract structured parameters from this document collection query.

Query: "{query}"

Respond with JSON ONLY (no markdown, no extra text):
{{
  "action": "count" | "list" | "stats" | "recent",
  "filters": {{
    "file_type": string | null,
    "status": "completed" | "processing" | "failed" | null,
    "created_by": "self" | "others" | null,
    "search_term": string | null
  }}
}}

Rules:
- count: user wants a number ("how many", "total", "count")
- list: user wants titles/names of files ("list", "show", "what files")
- stats: user wants storage/overview ("statistics", "stats", "storage", "usage")
- recent: user wants latest uploads ("recently", "latest", "newest", "last")
- created_by "others": "someone else", "other users", "not me", "my team", "others"
- created_by "self": "I uploaded", "my uploads", "I added"
- created_by null: unspecified (return all)
- file_type: extract ONLY if a specific format is mentioned ("PDFs" → "pdf", "Word docs" → "docx", "text files" → "txt"). Generic words like "files", "documents", "uploads" are NOT file types — set null.
- status: extract if mentioned ("failed", "processing", "completed", "ready")
- search_term: ONLY set if the user is searching for documents about a specific topic or keyword (e.g., "show documents about AI" → "AI", "files mentioning Q4" → "Q4"). Set null for general listing requests like "show my files", "list all documents", "what have I uploaded" — these are not topic searches."""

_LIST_PAGE_SIZE = 20
_RECENT_PAGE_SIZE = 5


# ---------------------------------------------------------------------------
# Utilities (exported for unit tests)
# ---------------------------------------------------------------------------

def _format_size(total_bytes: int) -> str:
    """Convert bytes to human-readable string (B/KB/MB/GB)."""
    if total_bytes < 1024:
        return f"{int(total_bytes)} B"
    value = float(total_bytes)
    for unit in ("KB", "MB", "GB"):
        value /= 1024
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
    return f"{value:.1f} GB"


def _format_date(dt: Optional[datetime]) -> str:
    """Format a datetime to 'Jan 5, 2025' — avoids %-d Linux-only flag."""
    if dt is None:
        return ""
    # Remove zero-padding portably
    return dt.strftime("%b %d, %Y").replace(" 0", " ")


def _status_label(status: str) -> str:
    """Human-readable label for non-completed document status."""
    labels = {
        "processing": "processing",
        "failed": "failed",
        "pending": "pending",
    }
    return labels.get(status, status)


# ---------------------------------------------------------------------------
# LLM filter extraction (exported for unit tests)
# ---------------------------------------------------------------------------

async def extract_filters(
    query: str,
    fast_llm: ILLMProvider,
) -> Optional[Dict[str, Any]]:
    """
    Use Groq 8b-instant to extract structured action + filters from the query.

    Returns a dict with keys: action, filters (file_type, status, created_by, search_term).
    Returns None on any failure — caller should fall through to RAG.
    """
    prompt = _EXTRACTION_PROMPT.format(query=query)
    try:
        response = await fast_llm.generate(
            messages=[Message.user(prompt)],
            max_tokens=120,
            temperature=0.0,
        )
        text = response.content.strip()
        # Strip markdown fences if present
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        return json.loads(text)
    except Exception as exc:
        logger.warning("meta_filter_extraction_failed", query=query, error=str(exc))
        return None


# ---------------------------------------------------------------------------
# Response formatters
# ---------------------------------------------------------------------------

def _format_count(stats: Dict[str, Any], filters: Dict[str, Any]) -> Optional[str]:
    """
    Build a count response string.
    Returns None if the filtered count is 0 (let orchestrator fall through to RAG).
    """
    file_type = (filters.get("file_type") or "").lower()
    status = (filters.get("status") or "").lower()

    if file_type:
        by_type = stats.get("by_file_type", {})
        count = by_type.get(file_type, 0)
        ext = file_type.upper()
        # Return "0" answer rather than falling through to RAG — user asked a clear
        # count question with an explicit filter and deserves a direct DB answer.
        return f"You have {count} {ext} {'file' if count == 1 else 'files'}."
    elif status:
        by_status = stats.get("by_status", {})
        count = by_status.get(status, 0)
        label = _status_label(status)
        return f"You have {count} {label} {'document' if count == 1 else 'documents'}."
    else:
        total = stats.get("total_documents", 0)
        if total == 0:
            return None
        by_status = stats.get("by_status", {})
        ready = by_status.get("completed", 0)
        processing = by_status.get("processing", 0)
        failed = by_status.get("failed", 0)

        parts = []
        if ready:
            parts.append(f"{ready} ready")
        if processing:
            parts.append(f"{processing} processing")
        if failed:
            parts.append(f"{failed} failed")

        status_str = f" ({', '.join(parts)})" if parts else ""
        return f"You have {total} {'document' if total == 1 else 'documents'}{status_str}."


def _format_list(
    items: List[Any],
    total: int,
    filters: Dict[str, Any],
) -> Optional[str]:
    """
    Build a list response showing document titles.
    Returns None if total == 0 (let orchestrator fall through to RAG).
    """
    if total == 0:
        return None

    lines = []
    for doc in items:
        date_str = _format_date(getattr(doc, "created_at", None))
        file_type = (getattr(doc, "file_type", "") or "").upper()
        status = getattr(doc, "status", "completed")
        status_suffix = f" *({_status_label(status)})*" if status != "completed" else ""
        line = f"- **{doc.title}**"
        if file_type:
            line += f" ({file_type})"
        if date_str:
            line += f" — {date_str}"
        line += status_suffix
        lines.append(line)

    header = f"You have {total} {'document' if total == 1 else 'documents'}"
    # Apply filter context to header
    file_type = (filters.get("file_type") or "").upper()
    status = (filters.get("status") or "").lower()
    created_by = filters.get("created_by")
    if file_type:
        header += f" ({file_type})"
    if status:
        header += f" with status '{status}'"
    if created_by == "others":
        header += " uploaded by others"
    header += ":"

    result = header + "\n" + "\n".join(lines)

    remaining = total - len(items)
    if remaining > 0:
        result += f"\n\n…and {remaining} more. Open **Documents** to see all."

    return result


def _format_stats(stats: Dict[str, Any]) -> Optional[str]:
    """Build a stats overview response."""
    total = stats.get("total_documents", 0)
    if total == 0:
        return None

    by_status = stats.get("by_status", {})
    by_type = stats.get("by_file_type", {})
    size_bytes = stats.get("total_size_bytes", 0)
    chunks = stats.get("total_chunks", 0)

    ready = by_status.get("completed", 0)
    processing = by_status.get("processing", 0)
    failed = by_status.get("failed", 0)

    status_parts = []
    if ready:
        status_parts.append(f"{ready} ready")
    if processing:
        status_parts.append(f"{processing} processing")
    if failed:
        status_parts.append(f"{failed} failed")
    status_str = ", ".join(status_parts) if status_parts else str(total)

    type_parts = [f"{cnt} {ext.upper()}" for ext, cnt in sorted(by_type.items()) if cnt]
    type_str = "  |  ".join(type_parts) if type_parts else ""

    lines = [
        "**Library stats**",
        f"- {total} {'document' if total == 1 else 'documents'} ({status_str})",
        f"- {_format_size(size_bytes)} storage",
    ]
    if type_str:
        lines[-1] += f"  |  {type_str}"
    if chunks:
        lines.append(f"- {chunks:,} indexed chunks")

    return "\n".join(lines)


def _format_recent(items: List[Any], total: int) -> Optional[str]:
    """Build a 'recent uploads' response."""
    if total == 0 or not items:
        return None

    lines = []
    for doc in items:
        date_str = _format_date(getattr(doc, "created_at", None))
        file_type = (getattr(doc, "file_type", "") or "").upper()
        status = getattr(doc, "status", "completed")
        status_suffix = f" *({_status_label(status)})*" if status != "completed" else ""
        line = f"- **{doc.title}**"
        if file_type:
            line += f" ({file_type})"
        if date_str:
            line += f" — {date_str}"
        line += status_suffix
        lines.append(line)

    header = f"Your {len(items)} most recent {'upload' if len(items) == 1 else 'uploads'}:"
    return header + "\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

async def handle_meta_query(
    query: str,
    org_id: str,
    user_id: str,
    doc_repo: Any,
    fast_llm: ILLMProvider,
) -> Optional[str]:
    """
    Answer a META-classified query directly from PostgreSQL.

    Returns:
      str  — formatted answer ready for display (Markdown)
      None — when DB returns 0 results or extraction fails; orchestrator
             should fall through to RAG in this case.
    """
    from app.business.documents.schemas import DocumentListRequest, SortByEnum, SortOrderEnum

    # Step 1: LLM extraction of action + filters
    extracted = await extract_filters(query, fast_llm)
    if extracted is None:
        logger.warning("meta_query_extraction_none", query=query)
        return None

    _raw_action = (extracted.get("action") or "list").lower()
    _valid_actions = {"count", "list", "stats", "recent"}
    if _raw_action in _valid_actions:
        action = _raw_action
    else:
        # LLM returned garbage (e.g. the schema template "string") — infer from query
        q_lower = query.lower()
        if any(w in q_lower for w in ("statistics", "stats", "storage", "usage", "space", "size")):
            action = "stats"
        elif any(w in q_lower for w in ("recent", "latest", "newest", "last")):
            action = "recent"
        elif any(w in q_lower for w in ("how many", "count", "total", "number of")):
            action = "count"
        else:
            action = "list"
        logger.info("meta_action_inferred", original=_raw_action, inferred=action, query=query)

    filters = extracted.get("filters") or {}
    # Sanitize filters: reject non-null values that look like schema template garbage
    for _key in ("file_type", "status", "created_by", "search_term"):
        _v = filters.get(_key)
        if isinstance(_v, str) and ("|" in _v or _v == "string"):
            filters[_key] = None

    file_type = (filters.get("file_type") or "").lower() or None
    status = (filters.get("status") or "").lower() or None
    created_by = filters.get("created_by")  # "self" | "others" | None
    search_term = filters.get("search_term")

    # Step 2: Fetch from DB based on action
    try:
        if action in ("count", "stats"):
            stats = await doc_repo.get_stats(org_id)
            if action == "count":
                return _format_count(stats, filters)
            else:
                return _format_stats(stats)

        elif action in ("list", "list_filtered"):
            # Build exclude_user_id for "others" filter
            exclude_user_id = user_id if created_by == "others" else None

            list_request = DocumentListRequest(
                page=1,
                page_size=_LIST_PAGE_SIZE,
                status=status,
                file_type=file_type,
                search=search_term,
                sort_by=SortByEnum.CREATED_AT,
                sort_order=SortOrderEnum.DESC,
                exclude_user_id=exclude_user_id,
            )
            items, total = await doc_repo.list(org_id, list_request)
            return _format_list(items, total, filters)

        elif action == "recent":
            list_request = DocumentListRequest(
                page=1,
                page_size=_RECENT_PAGE_SIZE,
                sort_by=SortByEnum.CREATED_AT,
                sort_order=SortOrderEnum.DESC,
            )
            items, total = await doc_repo.list(org_id, list_request)
            return _format_recent(items, total)

        else:
            # Unknown action — fall through to RAG
            logger.warning("meta_query_unknown_action", action=action, query=query)
            return None

    except Exception as exc:
        logger.error("meta_query_db_error", query=query, error=str(exc))
        return None
