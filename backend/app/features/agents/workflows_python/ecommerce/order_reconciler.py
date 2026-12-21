"""Order Reconciler — match orders against fulfillment records.

# ARCHITECTURE DECISION (Feb 2026):
# This is an example Python workflow demonstrating the convention for
# all new workflows. Python workflows have full programmatic control
# over the LangGraph StateGraph — no YAML/JSON config layer.
#
# Convention:
#   1. WORKFLOW_META dict with name, vertical, description, step_count
#   2. build_graph() factory that returns a compiled StateGraph
#
# The build_graph() function receives the same dependencies as the
# GraphCompiler: agent registry, branch engine, circuit breaker, etc.
# This allows Python workflows to use existing agents (A1-A7) directly
# or define custom node functions inline.

Example workflow: extract order data from uploaded documents, cross-reference
against known product catalogs, check for discrepancies, and generate a
reconciliation report.
"""

from typing import Any, Optional

from langgraph.graph import StateGraph, START, END

from app.features.agents.orchestrator.langgraph.state import (
    LangGraphWorkflowState,
)
from app.features.agents.orchestrator.langgraph.nodes import make_agent_node


WORKFLOW_META = {
    "name": "order_reconciler",
    "vertical": "ecommerce",
    "description": "Extract order data from documents and generate a reconciliation report",
    "step_count": 4,
}


def build_graph(
    registry: Any,
    branch_engine: Any,
    circuit_breaker: Any,
    step_timeout: int = 30,
    checkpointer: Optional[Any] = None,
) -> Any:
    """Build the order_reconciler LangGraph StateGraph.

    Steps:
      1. classify — Identify document type (invoice, PO, packing slip)
      2. extract_order_data — Extract line items, totals, dates
      3. cross_reference — Match against product catalog reference pack
      4. generate_report — Produce reconciliation report

    Args:
        registry: AgentRegistry with A1-A7 agents.
        branch_engine: BranchEngine for conditional transitions.
        circuit_breaker: LLM circuit breaker.
        step_timeout: Per-step timeout in seconds.
        checkpointer: Optional LangGraph checkpointer for persistence.

    Returns:
        Compiled LangGraph StateGraph.
    """
    graph = StateGraph(LangGraphWorkflowState)

    # Step 1: Classify document type
    classify_node = make_agent_node(
        agent=registry.get("classifier"),
        step_config={"categories": ["invoice", "purchase_order", "packing_slip", "receipt"]},
        step_name="classify_document",
        circuit_breaker=circuit_breaker,
        step_timeout=step_timeout,
    )
    graph.add_node("classify_document", classify_node)

    # Step 2: Extract order data (line items, totals, dates)
    extract_node = make_agent_node(
        agent=registry.get("extractor"),
        step_config={"schema": "invoice_fields"},
        step_name="extract_order_data",
        circuit_breaker=circuit_breaker,
        step_timeout=step_timeout,
    )
    graph.add_node("extract_order_data", extract_node)

    # Step 3: Cross-reference against product catalog
    xref_node = make_agent_node(
        agent=registry.get("cross_referencer"),
        step_config={"reference_packs": ["product_catalog"]},
        step_name="cross_reference",
        circuit_breaker=circuit_breaker,
        step_timeout=step_timeout,
        optional=True,  # Don't fail workflow if ref pack unavailable
    )
    graph.add_node("cross_reference", xref_node)

    # Step 4: Generate reconciliation report
    report_node = make_agent_node(
        agent=registry.get("generator"),
        step_config={"template": "reconciliation_report", "format": "markdown"},
        step_name="generate_report",
        circuit_breaker=circuit_breaker,
        step_timeout=step_timeout,
    )
    graph.add_node("generate_report", report_node)

    # Wire edges: linear pipeline
    graph.add_edge(START, "classify_document")
    graph.add_edge("classify_document", "extract_order_data")
    graph.add_edge("extract_order_data", "cross_reference")
    graph.add_edge("cross_reference", "generate_report")
    graph.add_edge("generate_report", END)

    # Compile
    compile_kwargs = {}
    if checkpointer is not None:
        compile_kwargs["checkpointer"] = checkpointer

    return graph.compile(**compile_kwargs)
