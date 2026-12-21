"""Exception hierarchy for Agent Orchestrator module.

Follows KGError pattern from backend/app/features/knowledge_graph/exceptions.py.
"""


class AgentError(Exception):
    """Base exception for all agent operations."""


class AgentConfigError(AgentError):
    """Invalid agent step configuration in YAML (422)."""


class AgentExecutionError(AgentError):
    """Agent step failed during execution (500)."""


class AgentTimeoutError(AgentError):
    """Agent step exceeded timeout (504)."""


class WorkflowNotFoundError(AgentError):
    """Workflow definition not found (404)."""


class WorkflowStepError(AgentError):
    """A step within a workflow failed (500).

    Attributes:
        step_name: Name of the failed step.
        step_index: Index of the failed step in the workflow.
        agent_name: Name of the agent that failed.
    """

    def __init__(self, message: str, step_name: str, step_index: int, agent_name: str):
        super().__init__(message)
        self.step_name = step_name
        self.step_index = step_index
        self.agent_name = agent_name


class WorkflowQuotaExceededError(AgentError):
    """User has exceeded their tier's workflow quota (429)."""


class WorkflowConcurrencyExceededError(AgentError):
    """Too many concurrent workflow executions for this org (429)."""


class RefPackNotFoundError(AgentError):
    """Reference pack not found or not loaded (404)."""


class WorkflowValidationError(AgentError):
    """Runtime validation failure — e.g., step references a schema file that doesn't exist (422).

    Distinct from AgentConfigError (YAML-level) and AgentExecutionError (runtime).
    Catches the gap where YAML is valid but referenced resources are missing.
    """


class BranchResolutionError(AgentError):
    """Branch function returned a target that doesn't exist, AND no default fallback (500).

    Attributes:
        branch_name: Name of the branch function that failed.
        returned_target: The invalid target step name returned.
    """

    def __init__(self, message: str, branch_name: str, returned_target: str):
        super().__init__(message)
        self.branch_name = branch_name
        self.returned_target = returned_target


class CircuitBreakerOpenError(AgentError):
    """LLM circuit breaker is open — too many consecutive failures (503)."""


class RefPackQueryError(AgentError):
    """Reference pack query failed (503)."""


class LLMRateLimitError(AgentError):
    """LLM provider returned a rate limit error (429).

    Used by tenacity retry logic to distinguish retryable from non-retryable errors.
    """
