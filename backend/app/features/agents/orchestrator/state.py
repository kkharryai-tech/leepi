"""WorkflowState — accumulated state container across workflow steps.

Tracks step results, provides chunk caching to avoid redundant DB loads,
RAG context propagation for retriever-enhanced workflows, and supports
checkpoint serialization for step progress persistence.
"""

from typing import Any, Optional


class WorkflowState:
    """Accumulated state container for workflow execution.

    Stores results from each completed step, provides document chunk
    caching (excluded from serialization), RAG context storage for
    retriever-enhanced workflows, and supports immutability for
    completed steps to prevent accidental overwrites.

    Attributes:
        query: User's original input query.
        document_ids: Document IDs being processed.
        current_step_index: Index of the current step in execution.
    """

    def __init__(self, query: str, document_ids: list[str], user_id: str = "") -> None:
        self._query = query
        self._document_ids = document_ids
        self._user_id = user_id
        self._results: dict[str, Any] = {}
        self._chunk_cache: dict[str, list] = {}
        self._rag_context: Optional[dict[str, Any]] = None
        self._current_step_index = 0

    @property
    def query(self) -> str:
        """User's original input query."""
        return self._query

    @property
    def user_id(self) -> str:
        """User ID for audit and ownership."""
        return self._user_id

    @property
    def document_ids(self) -> list[str]:
        """Document IDs being processed."""
        return self._document_ids

    @property
    def current_step_index(self) -> int:
        """Index of the current step in execution."""
        return self._current_step_index

    @property
    def rag_context(self) -> Optional[dict[str, Any]]:
        """RAG context from retriever agent, or None if not set."""
        return self._rag_context

    def set_rag_context(self, context: dict[str, Any]) -> None:
        """Store RAG retrieval context for downstream agents.

        Args:
            context: Dict with text, chunks, token_count, truncated,
                retrieval_stats keys from RetrieverAgent.
        """
        self._rag_context = context

    def increment_step(self) -> None:
        """Advance to the next step index."""
        self._current_step_index += 1

    def set_step_result(self, step_name: str, result: dict[str, Any]) -> None:
        """Store the result of a completed step.

        Args:
            step_name: Name of the completed step.
            result: Result dict from the agent execution.

        Raises:
            ValueError: If the step has already been completed.
        """
        if step_name in self._results:
            raise ValueError(
                f"Step '{step_name}' already completed — cannot overwrite. "
                f"Completed steps: {list(self._results.keys())}"
            )
        self._results[step_name] = result

    def get_step_result(self, step_name: str) -> Optional[dict[str, Any]]:
        """Get the result of a completed step.

        Args:
            step_name: Name of the step to retrieve.

        Returns:
            Result dict if step was completed, None otherwise.
        """
        return self._results.get(step_name)

    def to_dict(self) -> dict[str, Any]:
        """Convert state to a dict including query, doc_ids, and all step results.

        Includes _rag_context if present so downstream agents can access
        retrieved context via state dict.

        Returns:
            Dict with all accumulated state data.
        """
        result = {
            "query": self._query,
            "document_ids": self._document_ids,
            "user_id": self._user_id,
            **self._results,
        }
        if self._rag_context is not None:
            result["_rag_context"] = self._rag_context
        return result

    def to_checkpoint(self) -> dict[str, Any]:
        """Serialize state for checkpoint persistence.

        Returns all step results and input data but EXCLUDES the chunk
        cache and RAG context chunks (too large for JSON serialization).

        Returns:
            Serializable dict for WorkflowExecution.checkpoint_state.
        """
        checkpoint = {
            "query": self._query,
            "document_ids": self._document_ids,
            "current_step_index": self._current_step_index,
            **self._results,
        }
        # Include only RAG context text (not full chunks) in checkpoint
        if self._rag_context is not None:
            checkpoint["_rag_context_summary"] = {
                "token_count": self._rag_context.get("token_count", 0),
                "truncated": self._rag_context.get("truncated", False),
                "retrieval_stats": self._rag_context.get("retrieval_stats", {}),
            }
        return checkpoint

    def get_cached_chunks(self, doc_id: str) -> Optional[list]:
        """Get cached document chunks by document ID.

        Args:
            doc_id: Document ID to look up.

        Returns:
            Cached chunk list if available, None otherwise.
        """
        return self._chunk_cache.get(doc_id)

    def set_cached_chunks(self, doc_id: str, chunks: list) -> None:
        """Cache document chunks by document ID.

        Args:
            doc_id: Document ID to cache chunks for.
            chunks: List of chunk dicts to cache.
        """
        self._chunk_cache[doc_id] = chunks

    def get_partial_results(self) -> dict[str, Any]:
        """Get all completed step results for partial result reporting.

        Returns:
            Dict of step_name -> result for all completed steps.
        """
        return dict(self._results)
