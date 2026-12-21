"""WorkflowRouter — single-stage LLM intent classifier.

Sends the user query plus the full list of available workflows (grouped by
vertical, with descriptions) to the LLM in one call. The LLM returns
{vertical, workflow, confidence}. If confidence is below the configurable
threshold, returns None (the query isn't a workflow request).

When vertical_hint is provided, only that vertical's workflows appear in the
prompt — reducing noise and improving classification accuracy.

Short-circuit: when workflow_name is provided directly, the router skips the
LLM entirely and returns {workflow, vertical, confidence: 1.0} after
validating the workflow exists via the parser.

Typical usage:
    router = WorkflowRouter(llm_provider, parser, confidence_threshold=0.7)
    result = await router.classify("Code the diagnosis", [], "org-1")
    # {"vertical": "healthcare", "workflow": "diagnosis_coder", "confidence": 0.92}
"""

import json
import logging
from typing import Any, Optional

from app.platform.config.verticals import VERTICAL_PROMPT_HINT
from app.platform.llm.protocol import Message

logger = logging.getLogger(__name__)

ROUTER_SYSTEM_PROMPT = (
    "You are a workflow classifier. Given a user query and a list of available "
    "workflows, determine which workflow best matches the query.\n\n"
    "Return ONLY a JSON object with exactly these fields:\n"
    f'- "vertical": {VERTICAL_PROMPT_HINT}\n'
    '- "workflow": the workflow name (e.g., "diagnosis_coder")\n'
    '- "confidence": a float between 0.0 and 1.0 indicating match confidence\n\n'
    "If no workflow matches, return confidence: 0.0.\n"
    "Return ONLY the JSON object, no other text."
)


class WorkflowRouter:
    """Single-stage LLM intent classifier for workflow routing.

    Builds a prompt with all available workflows (name + description per
    vertical), sends one LLM call, and parses the JSON response to determine
    which workflow best matches the user query.

    Attributes:
        _llm_provider: LLM provider for generate calls.
        _parser: YAML parser for listing available workflows.
        _confidence_threshold: Minimum confidence to return a result.
    """

    def __init__(
        self,
        llm_provider: Any,
        parser: Any,
        confidence_threshold: float = 0.7,
    ) -> None:
        """Initialize WorkflowRouter.

        Args:
            llm_provider: LLM provider with async generate() method.
            parser: YAML parser with list_workflows() and load_by_name().
            confidence_threshold: Min confidence to auto-route (0.0-1.0).
        """
        self._llm_provider = llm_provider
        self._parser = parser
        self._confidence_threshold = confidence_threshold

    async def classify(
        self,
        query: str,
        document_ids: list[str],
        org_id: str,
        vertical_hint: Optional[str] = None,
        workflow_name: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """Classify a query to determine the appropriate workflow.

        Args:
            query: User's input query.
            document_ids: Document IDs for context.
            org_id: Organization ID for tier-based workflow filtering.
            vertical_hint: Optional hint to narrow workflow selection.
            workflow_name: Optional explicit workflow name (skips LLM).

        Returns:
            Dict with vertical, workflow, confidence, or None if confidence
            is below threshold.

        Raises:
            WorkflowNotFoundError: If workflow_name is provided but not found.
        """
        # Short-circuit: skip LLM when workflow_name is provided
        if workflow_name:
            definition = self._parser.load_by_name(workflow_name)
            return {
                "vertical": definition.vertical,
                "workflow": workflow_name,
                "confidence": 1.0,
            }

        # Build prompt with available workflows
        prompt = self._build_prompt(query, vertical_hint)

        try:
            # Bug #1-2 fix: generate() expects List[Message], returns LLMResponse
            messages = [Message.user(prompt)]
            llm_response = await self._llm_provider.generate(
                messages, temperature=0.1, max_tokens=300
            )
            return self._parse_response(llm_response.content)
        except Exception as e:
            logger.warning(f"workflow_router_failed error={e}")
            return None

    def _build_prompt(
        self, query: str, vertical_hint: Optional[str] = None
    ) -> str:
        """Build the classification prompt with workflow catalog.

        Args:
            query: User's input query.
            vertical_hint: Optional vertical to filter workflows.

        Returns:
            Complete prompt string for the LLM.
        """
        workflows = self._parser.list_workflows()

        # Filter to single vertical if hint provided
        if vertical_hint and vertical_hint in workflows:
            workflows = {vertical_hint: workflows[vertical_hint]}

        # Build workflow catalog section
        catalog_lines = [ROUTER_SYSTEM_PROMPT, "\nAvailable workflows:\n"]
        for vertical, wf_list in workflows.items():
            catalog_lines.append(f"\n## {vertical}")
            for wf in wf_list:
                catalog_lines.append(f"- {wf['name']}: {wf['description']}")

        catalog_lines.append(f"\n\nUser query: {query}")
        return "\n".join(catalog_lines)

    def _parse_response(self, response: str) -> Optional[dict[str, Any]]:
        """Parse LLM JSON response and apply confidence threshold.

        Args:
            response: Raw LLM response string (expected JSON).

        Returns:
            Parsed result dict or None if below threshold / malformed.
        """
        try:
            parsed = json.loads(response)
        except (json.JSONDecodeError, TypeError):
            logger.warning(f"workflow_router_malformed_response response={response[:100]}")
            return None

        confidence = parsed.get("confidence", 0.0)
        if confidence < self._confidence_threshold:
            return None

        return {
            "vertical": parsed.get("vertical", ""),
            "workflow": parsed.get("workflow", ""),
            "confidence": confidence,
        }
