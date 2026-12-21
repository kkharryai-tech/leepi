"""Python workflow modules — primary path for all new workflows.

# ARCHITECTURE DECISION (Feb 2026):
# All new workflows are pure Python using LangGraph StateGraph directly.
# Each module exports WORKFLOW_META (dict) and build_graph() (callable).
# JSON definitions in workflows/ are legacy only (for dropdown UI).
#
# Convention:
#   workflows_python/<vertical>/<workflow_name>.py
"""
