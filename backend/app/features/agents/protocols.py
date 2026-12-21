"""Protocol interfaces for Agent Orchestrator module.

Defines contracts for agents, orchestrator, workflow routing, and
reference pack storage. All cross-domain access uses these Protocols.
"""

from typing import Protocol, Optional, Any, runtime_checkable


@runtime_checkable
class IAgent(Protocol):
    """Base contract for all core agents (A1-A5).

    Every agent receives a config dict (from YAML step), accumulated
    workflow state, and org_id. Returns a result dict merged into state.
    """

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        ...

    async def execute(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Execute the agent step with the given config and state.

        Args:
            config: Step configuration from YAML workflow definition.
            state: Accumulated workflow state from previous steps.
            org_id: Organization ID for multi-tenant isolation.

        Returns:
            Result dict to be merged into workflow state.
        """
        ...

    async def validate_config(self, config: dict[str, Any]) -> None:
        """Validate step configuration before execution.

        Args:
            config: Step configuration to validate.

        Raises:
            AgentConfigError: If configuration is invalid.
        """
        ...


@runtime_checkable
class IWorkflowOrchestrator(Protocol):
    """Chains agents into multi-step pipelines from YAML definitions."""

    async def execute(
        self,
        workflow_name: str,
        query: str,
        document_ids: list[str],
        org_id: str,
        user_id: str,
        idempotency_key: Optional[str] = None,
        tier: str = "free",
        execution_id: Optional[str] = None,
    ) -> dict[str, Any]:
        """Execute a complete workflow.

        Args:
            workflow_name: Name of the YAML workflow definition.
            query: User's input query.
            document_ids: Document IDs to process.
            org_id: Organization ID for multi-tenant isolation.
            user_id: User ID for audit tracking.
            idempotency_key: Optional dedup key for at-most-once execution.
            tier: Subscription tier for quota checking.
            execution_id: Pre-created execution record ID.

        Returns:
            Workflow result with structured content and citations.
        """
        ...


@runtime_checkable
class IWorkflowRouter(Protocol):
    """Single-stage LLM classifier: query -> {vertical, workflow_name, confidence}.

    One LLM call with all available workflows in the prompt.
    Returns None if confidence < threshold (query is not a workflow request).
    """

    async def classify(
        self,
        query: str,
        document_ids: list[str],
        org_id: str,
        vertical_hint: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Classify a query to determine the appropriate workflow.

        Args:
            query: User's input query.
            document_ids: Document IDs for context.
            org_id: Organization ID for tier-based workflow filtering.
            vertical_hint: Optional hint to narrow workflow selection.

        Returns:
            Dict with vertical, workflow_name, confidence, or None if
            confidence is below threshold.
        """
        ...


@runtime_checkable
class IRefPackStore(Protocol):
    """Reference pack storage — single ref_global Qdrant collection, filtered by pack_name metadata."""

    async def search(
        self,
        pack_name: str,
        query: str,
        org_id: str,
        top_k: int = 10,
    ) -> list[dict[str, Any]]:
        """Search a reference pack for matching entries.

        Args:
            pack_name: Name of the reference pack (e.g., "icd10").
            query: Search query text.
            org_id: Organization ID for logging.
            top_k: Maximum results to return.

        Returns:
            List of matching entries with content, score, and metadata.
        """
        ...

    async def search_batch(
        self,
        pack_name: str,
        queries: list[str],
        org_id: str,
        top_k: int = 10,
    ) -> list[list[dict[str, Any]]]:
        """Search a reference pack with multiple queries concurrently.

        Args:
            pack_name: Name of the reference pack.
            queries: List of search queries.
            org_id: Organization ID for logging.
            top_k: Maximum results per query.

        Returns:
            List of result lists, one per query.
        """
        ...


@runtime_checkable
class IBranchEngine(Protocol):
    """Evaluates transitions to determine the next step in a workflow.

    Supports two mechanisms:
    1. YAML conditions — simple field-level comparisons via simpleeval
    2. Python branch functions — registered by name for complex logic
    """

    def evaluate(
        self,
        transitions: list[dict[str, Any]],
        step_result: dict[str, Any],
        state: dict[str, Any],
    ) -> Optional[str]:
        """Evaluate transitions and return the name of the next step.

        Args:
            transitions: List of transition dicts from YAML.
            step_result: Result dict from the current step's agent execution.
            state: Full accumulated workflow state.

        Returns:
            Name of the next step to execute, or None if no transition
            matches (falls through to default behavior from settings).
        """
        ...


@runtime_checkable
class ILLMCircuitBreaker(Protocol):
    """Circuit breaker for LLM calls shared across all agent steps.

    Opens after N consecutive failures, skips calls for recovery_seconds,
    then probes with a single call to check recovery.
    """

    @property
    def is_open(self) -> bool:
        """Whether the circuit breaker is currently open (rejecting requests)."""
        ...

    def record_success(self) -> None:
        """Record a successful LLM call."""
        ...

    def record_failure(self) -> None:
        """Record a failed LLM call."""
        ...

    def should_allow_request(self) -> bool:
        """Check if a request should be allowed through.

        Returns:
            True if circuit is closed or half-open (probe), False if open.
        """
        ...


@runtime_checkable
class IAgentRetriever(Protocol):
    """Retrieval interface for agent workflows.

    Wraps the RAG pipeline's IRetriever + IContextBuilder into a single
    call that returns chunks + built context. Keeps the agent layer
    decoupled from RAG pipeline internals.
    """

    async def retrieve_context(
        self,
        query: str,
        org_id: str,
        document_ids: Optional[list[str]] = None,
        top_k: int = 10,
        rerank: bool = True,
        min_score: float = 0.5,
        max_context_tokens: int = 4000,
    ) -> dict[str, Any]:
        """Retrieve relevant chunks and build context.

        Args:
            query: Search query text.
            org_id: Organization ID for multi-tenant isolation.
            document_ids: Optional document IDs to scope search.
            top_k: Maximum chunks to retrieve.
            rerank: Whether to rerank results.
            min_score: Minimum relevance score threshold.
            max_context_tokens: Token budget for built context.

        Returns:
            Dict with keys: text, chunks, token_count, truncated,
            retrieval_stats.
        """
        ...


@runtime_checkable
class IBranchFunction(Protocol):
    """Contract for Python branch functions registered via @register_branch."""

    def __call__(
        self,
        step_result: dict[str, Any],
        state: dict[str, Any],
    ) -> str:
        """Evaluate complex branching logic and return the next step name.

        Args:
            step_result: Result dict from the current step.
            state: Full accumulated workflow state.

        Returns:
            Name of the next step to execute.
        """
        ...
