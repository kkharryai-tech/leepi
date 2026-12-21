"""
Reusable async utility to wait for documents to finish processing.

Polls document statuses via fresh DB sessions until all documents reach
COMPLETED or FAILED, or the configurable timeout expires.

Designed for background task contexts where session isolation is critical —
each poll iteration opens its own session via the provided context factory.

Usage:
    readiness = await await_documents_ready(
        document_ids=["doc-1", "doc-2"],
        org_id="org-1",
        db_context_factory=get_async_db_context,
        max_wait_seconds=120,
        poll_interval_seconds=3.0,
    )
    if readiness.failed_ids:
        raise AgentExecutionError(f"Documents failed: {readiness.failed_ids}")
    if readiness.timed_out:
        logger.warning("Some documents still processing, proceeding anyway")
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List

from app.platform.logging import get_logger

logger = get_logger(__name__)


@dataclass
class DocumentReadinessResult:
    """Result of waiting for documents to finish processing.

    Attributes:
        ready_ids: Document IDs that reached COMPLETED status.
        failed_ids: Document IDs that reached FAILED status.
        pending_ids: Document IDs still PROCESSING/PENDING at timeout.
        timed_out: True if max_wait_seconds was exceeded.
        wait_time_ms: Actual wall-clock time waited in milliseconds.
    """

    ready_ids: List[str] = field(default_factory=list)
    failed_ids: List[str] = field(default_factory=list)
    pending_ids: List[str] = field(default_factory=list)
    timed_out: bool = False
    wait_time_ms: int = 0


async def await_documents_ready(
    document_ids: List[str],
    org_id: str,
    db_context_factory: Callable[..., Any],
    max_wait_seconds: int = 120,
    poll_interval_seconds: float = 3.0,
) -> DocumentReadinessResult:
    """Poll document statuses until all are COMPLETED/FAILED or timeout.

    Each poll iteration opens a fresh DB session via db_context_factory to
    avoid session corruption in background task contexts.

    Args:
        document_ids: List of document IDs to wait for.
        org_id: Organization ID for tenant-isolated queries.
        db_context_factory: Async context manager factory (e.g. get_async_db_context).
        max_wait_seconds: Maximum seconds to wait. 0 = skip wait entirely.
        poll_interval_seconds: Seconds between status checks.

    Returns:
        DocumentReadinessResult with categorized document IDs and timing info.
    """
    if not document_ids:
        return DocumentReadinessResult()

    if max_wait_seconds <= 0:
        return DocumentReadinessResult(pending_ids=list(document_ids))

    from app.business.documents.models import DocumentStatus

    start = time.perf_counter()
    ready: List[str] = []
    failed: List[str] = []
    remaining = set(document_ids)

    while remaining:
        elapsed = time.perf_counter() - start
        if elapsed >= max_wait_seconds:
            logger.warning(
                f"document_readiness_timeout remaining={len(remaining)} "
                f"elapsed_s={elapsed:.1f} max_wait_s={max_wait_seconds}"
            )
            return DocumentReadinessResult(
                ready_ids=ready,
                failed_ids=failed,
                pending_ids=list(remaining),
                timed_out=True,
                wait_time_ms=int(elapsed * 1000),
            )

        # Poll with a fresh session each iteration
        try:
            async with db_context_factory() as db:
                from app.business.documents.repository import DocumentRepository
                doc_repo = DocumentRepository(db)

                resolved_this_cycle: List[str] = []
                for doc_id in remaining:
                    doc = await doc_repo.get_by_id(doc_id, org_id)
                    if doc is None:
                        # Document not found — treat as failed
                        failed.append(doc_id)
                        resolved_this_cycle.append(doc_id)
                    elif doc.status == DocumentStatus.COMPLETED:
                        ready.append(doc_id)
                        resolved_this_cycle.append(doc_id)
                    elif doc.status == DocumentStatus.FAILED:
                        failed.append(doc_id)
                        resolved_this_cycle.append(doc_id)

                remaining -= set(resolved_this_cycle)

        except Exception as e:
            logger.warning(f"document_readiness_poll_error error={e}")

        if not remaining:
            break

        # Sleep before next poll cycle
        await asyncio.sleep(poll_interval_seconds)

    elapsed_ms = int((time.perf_counter() - start) * 1000)

    logger.info(
        f"document_readiness_complete ready={len(ready)} "
        f"failed={len(failed)} wait_time_ms={elapsed_ms}"
    )

    return DocumentReadinessResult(
        ready_ids=ready,
        failed_ids=failed,
        pending_ids=list(remaining),
        timed_out=False,
        wait_time_ms=elapsed_ms,
    )
