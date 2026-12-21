"""Pydantic request/response schemas for Agent Orchestrator module.

Defines DTOs for workflow execution requests, responses, definitions,
transitions, and listing. All API boundary validation happens here.
"""

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class ExecuteWorkflowRequest(BaseModel):
    """Request to execute a workflow.

    Attributes:
        query: User's input query (1-10000 chars).
        workflow_name: Optional explicit workflow name (skips router classification).
        vertical_hint: Optional vertical hint to narrow workflow routing.
        document_ids: Document IDs to process (default empty).
        output_format: Output format — markdown, pdf, or json.
        idempotency_key: Client-provided dedup key for at-most-once execution.
    """

    query: str = Field(..., min_length=1, max_length=10000)
    workflow_name: Optional[str] = Field(None, max_length=100)
    vertical_hint: Optional[str] = Field(None, max_length=50)
    document_ids: list[str] = Field(default_factory=list)
    output_format: str = Field("markdown", pattern="^(markdown|pdf|json|structured_json)$")
    idempotency_key: Optional[str] = Field(
        None, max_length=64,
        description="Dedup key — duplicate requests within window return cached result",
    )


class WorkflowTransition(BaseModel):
    """A single transition rule for branching after a step completes.

    Attributes:
        when: YAML condition expression (e.g., "category == 'lab_report'").
        branch: Python branch function name registered via @register_branch.
        goto: Target step name to jump to (required when 'when' is specified).
        default: Fallback target if no 'when' or 'branch' matches.
    """

    when: Optional[str] = Field(
        None, description="YAML condition: 'field == value', 'field >= 0.8'",
    )
    branch: Optional[str] = Field(
        None, description="Python branch function name",
    )
    goto: Optional[str] = Field(
        None, description="Target step name to jump to",
    )
    default: Optional[str] = Field(
        None, description="Fallback target if no 'when' or 'branch' matches",
    )

    @model_validator(mode="after")
    def validate_when_requires_goto(self) -> "WorkflowTransition":
        """Ensure 'goto' is specified when 'when' condition is used."""
        if self.when is not None and self.goto is None:
            raise ValueError("'goto' is required when 'when' condition is specified")
        return self


class WorkflowStep(BaseModel):
    """A single step in a workflow definition.

    Attributes:
        agent: Agent name for dispatch (classifier, extractor, etc.).
        config: Step-specific configuration dict.
        name: Human-readable step name (used as state key).
        optional: If True, step failure doesn't abort the workflow.
        transitions: Branching rules evaluated after step completes.
    """

    agent: str = Field(
        ..., description="Agent name: classifier|extractor|cross_referencer|checklist|generator|retriever",
    )
    config: dict[str, Any] = Field(default_factory=dict)
    name: Optional[str] = Field(None, description="Human-readable step name")
    optional: bool = Field(False, description="If true, step failure doesn't abort workflow")
    transitions: list[WorkflowTransition] = Field(
        default_factory=list,
        description="Branching rules evaluated after step completes",
    )


class RAGConfig(BaseModel):
    """RAG pipeline configuration for agent workflows.

    Controls whether and how the RAG pipeline is used within workflow
    steps. Set at workflow level as default for all steps; individual
    steps override via config.use_rag_context.

    Attributes:
        enabled: Master switch. False = existing non-RAG flow.
        top_k: Default retrieval depth for retriever steps.
        rerank: Default reranking toggle.
        min_score: Default relevance floor.
        context_max_tokens: Default token budget for context window.
    """

    enabled: bool = Field(False, description="Master switch for RAG integration")
    top_k: int = Field(10, ge=1, le=100, description="Default retrieval depth")
    rerank: bool = Field(True, description="Enable reranking")
    min_score: float = Field(0.3, ge=0.0, le=1.0, description="Relevance floor")
    context_max_tokens: int = Field(
        4000, ge=100, le=16000, description="Context token budget",
    )


class WorkflowDefinition(BaseModel):
    """Parsed JSON/YAML workflow definition.

    Attributes:
        name: Unique workflow name (1-100 chars).
        vertical: Content vertical — free-text, any industry (1-50 chars).
        description: Optional human-readable description.
        steps: Ordered list of workflow steps (1-10 steps).
        reference_packs: List of reference pack names for A3 cross-referencing.
        output_schema: Name of output schema JSON file for A2 extraction.
        rag_config: Optional RAG pipeline configuration.
    """

    name: str = Field(..., min_length=1, max_length=100)
    vertical: str = Field(..., min_length=1, max_length=50)
    description: str = Field("", max_length=500)
    steps: list[WorkflowStep] = Field(..., min_length=1, max_length=10)
    reference_packs: list[str] = Field(default_factory=list)
    output_schema: Optional[str] = Field(
        None, description="Name of output schema JSON file",
    )
    rag_config: RAGConfig = Field(
        default_factory=RAGConfig,
        description="RAG pipeline configuration (disabled by default)",
    )


class WorkflowMetadata(BaseModel):
    """Metadata for a workflow in the unified registry.

    Used by WorkflowRegistry to present a unified listing of both
    Python workflows and JSON/YAML-defined workflows.

    Attributes:
        name: Unique workflow name (1-100 chars).
        vertical: Content vertical — free-text, any industry (1-50 chars).
        description: Human-readable description.
        source: Origin of the workflow — "python" or "json".
    """

    name: str = Field(..., min_length=1, max_length=100)
    vertical: str = Field(..., min_length=1, max_length=50)
    description: str = Field("", max_length=500)
    source: str = Field(..., pattern="^(python|json)$")


class WorkflowResultResponse(BaseModel):
    """Response from a completed workflow execution.

    Attributes:
        workflow_name: Name of the executed workflow.
        vertical: Business vertical.
        title: Generated title for the output.
        content: Main output content (markdown/text).
        structured_data: JSON structured output from extraction.
        citations: Source references from documents.
        execution_time_ms: Total execution time.
        steps_completed: Number of steps completed.
        steps_total: Total steps in the workflow.
        partial_results: Data from completed steps when workflow fails.
    """

    workflow_name: str
    vertical: str
    title: str
    content: str
    structured_data: dict[str, Any]
    citations: list[dict[str, Any]]
    execution_time_ms: int
    steps_completed: int
    steps_total: int
    structured_sections: Optional[list[dict[str, Any]]] = Field(
        None,
        description="Typed sections array for SmartCardRenderer (format=structured_json)",
    )
    partial_results: Optional[dict[str, Any]] = Field(
        None,
        description="Data from completed steps when workflow fails mid-execution",
    )
    completeness: Optional[dict[str, Any]] = Field(
        None,
        description="Quantity completeness metadata (requested vs generated counts per type)",
    )


class WorkflowExecutionResponse(BaseModel):
    """Serialized workflow execution for API responses.

    Attributes:
        id: Execution ID.
        workflow_name: Workflow definition name.
        vertical: Business vertical.
        status: Execution status.
        steps_completed: Steps completed so far.
        steps_total: Total steps.
        execution_time_ms: Execution time (None if still running).
        checkpoint_state: Step-by-step results for proof verification.
        error_message: Error detail if execution failed.
        input_query: Original user query.
        document_ids: Document IDs processed.
        created_at: Creation timestamp.
        updated_at: Last update timestamp.
    """

    model_config = {"from_attributes": True}

    id: str
    workflow_name: str
    vertical: str
    status: str
    steps_completed: int
    steps_total: int
    execution_time_ms: Optional[int] = None
    checkpoint_state: Optional[dict[str, Any]] = None
    error_message: Optional[str] = None
    input_query: Optional[str] = None
    document_ids: Optional[list[str]] = None
    custom_workflow_id: Optional[str] = None
    structured_data: Optional[dict[str, Any]] = None
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class WorkflowListResponse(BaseModel):
    """Paginated list of workflow executions.

    Attributes:
        items: List of execution summaries.
        total: Total count across all pages.
        offset: Current offset.
        limit: Page size.
    """

    items: list[WorkflowExecutionResponse]
    total: int
    offset: int
    limit: int


# ===========================================================================
# Checkpoint / Resume / Approval Schemas (LangGraph Phases 3-5)
# ===========================================================================


class ResumeWorkflowRequest(BaseModel):
    """Request to resume a failed or interrupted workflow execution.

    Attributes:
        execution_id: ID of the execution to resume from checkpoint.
    """

    execution_id: str = Field(..., min_length=1, max_length=100)


class CheckpointEntry(BaseModel):
    """A single checkpoint in a workflow execution's history.

    Attributes:
        checkpoint_id: LangGraph checkpoint ID.
        step_name: Name of the step that produced this checkpoint.
        timestamp: When the checkpoint was created.
        step_number: Sequential step number in the workflow.
        source: Checkpoint source (e.g., 'loop', 'input').
    """

    checkpoint_id: str
    step_name: str
    timestamp: Optional[str] = None
    step_number: int = 0
    source: str = "unknown"


class CheckpointHistoryResponse(BaseModel):
    """Response with checkpoint history for a workflow execution.

    Attributes:
        execution_id: The execution these checkpoints belong to.
        checkpoints: Ordered list of checkpoint entries.
    """

    execution_id: str
    checkpoints: list[CheckpointEntry]


# ===========================================================================
# Custom Workflow Schemas (Phase 16 — Visual Builder Backend)
# ===========================================================================


class CreateCustomWorkflowRequest(BaseModel):
    """Request to create a custom workflow from the visual builder.

    Attributes:
        name: Unique workflow name within org (1-100 chars).
        vertical: Content vertical — free-text, any industry (1-50 chars).
        description: Human-readable description (0-500 chars).
        definition: Full workflow definition dict (steps, rag_config).
    """

    name: str = Field(..., min_length=1, max_length=100)
    vertical: str = Field(..., min_length=1, max_length=50)
    description: str = Field("", max_length=500)
    definition: dict[str, Any] = Field(
        ..., description="Full workflow definition (steps, rag_config, etc.)",
    )


class CustomWorkflowResponse(BaseModel):
    """Response for a single custom workflow.

    Attributes:
        id: Workflow ID.
        name: Workflow name.
        vertical: Business vertical.
        description: Human-readable description.
        definition: Full workflow definition dict.
        is_published: Visibility flag.
        created_at: Creation timestamp.
        updated_at: Last update timestamp.
    """

    model_config = {"from_attributes": True}

    id: str
    name: str
    vertical: str
    description: Optional[str] = ""
    definition: dict[str, Any]
    is_published: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class CustomWorkflowSlimResponse(BaseModel):
    """Lightweight response for list views — excludes heavy definition payload.

    Returns step_count instead of the full definition dict, reducing payload
    from ~2-20KB per workflow to ~200 bytes per workflow.

    Attributes:
        id: Workflow ID.
        name: Workflow name.
        description: Human-readable description.
        vertical: Business vertical.
        step_count: Number of steps in the workflow definition.
        is_published: Visibility flag.
        created_at: Creation timestamp.
        updated_at: Last update timestamp.
    """

    id: str
    name: str
    description: Optional[str] = None
    vertical: Optional[str] = None
    step_count: int = 0
    is_published: bool = False
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None


class CustomWorkflowListResponse(BaseModel):
    """Paginated list of custom workflows.

    Attributes:
        items: List of custom workflow summaries.
        total: Total count across all pages.
        offset: Current offset.
        limit: Page size.
    """

    items: list[CustomWorkflowResponse]
    total: int
    offset: int
    limit: int


# ===========================================================================
# NL Workflow Generation Schemas
# ===========================================================================


class GenerateWorkflowRequest(BaseModel):
    """Request to generate a workflow definition from natural language.

    Attributes:
        prompt: User's natural language description of the workflow.
        vertical_hint: Optional vertical to constrain generation.
    """

    prompt: str = Field(..., min_length=5, max_length=1000)
    vertical_hint: Optional[str] = Field(
        None, max_length=50,
        description="Optional vertical hint (healthcare, research, etc.)",
    )


class GenerateWorkflowResponse(BaseModel):
    """Response from workflow generation.

    Attributes:
        definition: Valid WorkflowDefinition dict.
        reasoning: LLM's explanation of step choices.
        validation: Validation result (valid, errors, warnings).
    """

    definition: dict[str, Any]
    reasoning: str = ""
    validation: dict[str, Any] = Field(default_factory=dict)


class GenerateAndRunRequest(BaseModel):
    """Request to generate a workflow from NL prompt and immediately execute it.

    Combines /generate + /custom (save) + /execute into a single endpoint.

    Attributes:
        prompt: User's natural language description of the workflow.
        vertical_hint: Optional vertical to constrain generation.
        document_ids: Document IDs to scope the execution.
    """

    prompt: str = Field(..., min_length=5, max_length=1000)
    vertical_hint: Optional[str] = Field(
        None, max_length=50,
        description="Optional vertical hint (healthcare, research, etc.)",
    )
    document_ids: list[str] = Field(default_factory=list)


class GenerateAndRunResponse(BaseModel):
    """Response from generate-and-run endpoint.

    Attributes:
        definition: Generated workflow definition dict.
        reasoning: LLM's explanation of step choices.
        validation: Validation result (valid, errors, warnings).
        execution_id: ID for polling execution status.
        custom_workflow_id: ID of the auto-saved custom workflow.
        workflow_name: The snake_case name of the workflow.
    """

    definition: dict[str, Any]
    reasoning: str = ""
    validation: dict[str, Any] = Field(default_factory=dict)
    execution_id: str
    custom_workflow_id: Optional[str] = None
    workflow_name: str


class ApprovalRequest(BaseModel):
    """Request to approve or reject a paused HITL workflow.

    Attributes:
        approved: True to approve and continue, False to reject.
        feedback: Optional reviewer feedback/notes.
    """

    approved: bool
    feedback: Optional[str] = Field(None, max_length=2000)


class ApprovalStatusResponse(BaseModel):
    """Status of a workflow awaiting human approval.

    Attributes:
        execution_id: The execution awaiting approval.
        status: Current status ('interrupted' if awaiting approval).
        prompt: The approval prompt shown to reviewers.
        step_name: Name of the approval gate step.
        timeout_hours: Hours before auto-rejection.
    """

    execution_id: str
    status: str
    prompt: str = ""
    step_name: str = ""
    timeout_hours: int = 24


# ===========================================================================
# Shareable Result Links Schemas
# ===========================================================================


class CreateShareRequest(BaseModel):
    """Request to create a shareable link for a workflow execution result.

    Attributes:
        expires_in_hours: Optional expiry in hours (1-720). None = never expires.
        list_in_gallery: Opt-in to public gallery listing (double opt-in: share + gallery).
        gallery_title: Optional display title override for gallery card.
        creator_display_name: Optional public display name for gallery card.
    """

    expires_in_hours: Optional[int] = Field(
        None, ge=1, le=720,
        description="Optional expiry in hours (1-720). null = never expires.",
    )
    list_in_gallery: bool = Field(
        False,
        description="Opt-in to public gallery listing. Default: off (privacy first).",
    )
    gallery_title: Optional[str] = Field(
        None, max_length=200,
        description="Display title for gallery card. Falls back to workflow_name.",
    )
    creator_display_name: Optional[str] = Field(
        None, max_length=100,
        description="Public display name. Falls back to 'Anonymous'.",
    )


class ShareResponse(BaseModel):
    """Response after creating or retrieving a share link.

    Attributes:
        share_token: The URL-safe share token.
        share_url: Full URL for the share page.
        expires_at: Expiry timestamp (null = never).
        access_count: Number of times the link has been accessed.
        created_at: When the share was created.
    """

    share_token: str
    share_url: str
    expires_at: Optional[datetime] = None
    access_count: int = 0
    created_at: Optional[datetime] = None


class SharedExecutionResponse(BaseModel):
    """Public response for a shared workflow execution result.

    Contains only safe-to-expose fields — no org_id, user_id,
    document_ids, or internal metadata.

    Attributes:
        workflow_name: Name of the workflow.
        vertical: Business vertical.
        status: Execution status.
        input_query: The query that generated these results.
        sections: Structured sections for SmartCardRenderer.
        execution_time_ms: Total execution time.
        created_at: When the execution was created.
        share_token: The share token (for export links).
    """

    workflow_name: str
    vertical: str
    status: str
    input_query: str = ""
    sections: list[dict[str, Any]] = Field(default_factory=list)
    execution_time_ms: Optional[int] = None
    created_at: Optional[datetime] = None
    share_token: str = ""


class ShareStatusResponse(BaseModel):
    """Share status for a single execution.

    Attributes:
        is_shared: Whether a share link exists and is active.
        share_token: The share token (empty if not shared).
        share_url: Full share URL (empty if not shared).
        access_count: Access count (0 if not shared).
    """

    is_shared: bool = False
    share_token: str = ""
    share_url: str = ""
    access_count: int = 0


class GalleryItemResponse(BaseModel):
    """A single gallery card — safe public fields only.

    No org_id, document_ids, created_by_id, or input_query.
    Section types are type names only (no actual content).
    """

    share_token: str
    title: str
    vertical: Optional[str] = None
    section_types: list[str] = Field(default_factory=list)
    access_count: int = 0
    creator_display_name: Optional[str] = None
    created_at: Optional[datetime] = None


class GalleryListResponse(BaseModel):
    """Paginated gallery listing."""

    items: list[GalleryItemResponse] = Field(default_factory=list)
    total: int = 0
    offset: int = 0
    limit: int = 24


class UpdateGalleryListingRequest(BaseModel):
    """Toggle gallery listing for a shared execution."""

    is_gallery_listed: bool
    gallery_title: Optional[str] = Field(None, max_length=200)
    creator_display_name: Optional[str] = Field(None, max_length=100)


class UpdateSectionRequest(BaseModel):
    """Request to update a single section's data in a nano-app.

    Attributes:
        data: New data payload for the section (replaces existing data). Max 5MB.
    """

    data: dict[str, Any] = Field(..., description="Section data payload")

    @model_validator(mode="after")
    def validate_data_size(self) -> "UpdateSectionRequest":
        """Reject payloads > 5MB to prevent abuse."""
        import json
        raw = json.dumps(self.data, default=str)
        if len(raw) > 5_242_880:
            raise ValueError("Section data exceeds 5MB limit")
        return self
