"""A9 Design Agent — layout intelligence for structured output sections.

Single LLM call (~$0.002) that optimizes:
1. Section ordering (hook → context → data → insights → action)
2. Visual variety (no 2+ consecutive same-type sections)
3. layout_hint per section: "full_width" | "half_width" | "compact" | "hero"
4. emphasis per section: "primary" | "secondary" | "subtle"
5. image_query for sections that benefit from a visual (1-3 word search)

Feature-flagged via ``enable_design_agent`` (default: False).
"""

import json
import logging
from typing import Any, Optional

from app.features.agents.core.base import BaseAgent
from app.platform.llm.message import Message

logger = logging.getLogger(__name__)

DESIGN_SYSTEM_PROMPT = """You are a document design expert. Given a list of content sections, optimize their visual presentation.

For each section, assign:
1. "layout_hint": one of "full_width" (default), "half_width" (pair with adjacent), "compact" (reduced padding), "hero" (prominent, accent background)
2. "emphasis": one of "primary" (key findings), "secondary" (supporting), "subtle" (background info)
3. "image_query": a 1-3 word stock photo search query IF the section would benefit from a visual, or null

Rules:
- Use "hero" for the first header or most important metric (max 1 per output)
- Use "half_width" for adjacent key_value or metric pairs that are related
- Use "compact" for alerts, citations, and small lists
- No 2+ consecutive sections should have the same type AND same layout_hint
- Order sections: hook (header/alert) → context (key_value/text) → data (table/chart) → insights (metric/list) → action (checklist/alert)
- Only suggest image_query for header, text, or hero sections (max 3 total)

Return a JSON array where each element has: {"id": "section_X", "layout_hint": "...", "emphasis": "...", "image_query": "..."|null}
Return ONLY the JSON array — no markdown, no explanation."""


class DesignAgent(BaseAgent):
    """A9 — Design intelligence for structured section output.

    Attributes:
        REQUIRED_CONFIG_KEYS: No required config keys — works on section data.
    """

    REQUIRED_CONFIG_KEYS: list[str] = []

    def __init__(
        self,
        llm_provider: Any,
        circuit_breaker: Any,
        prompt_guard: Optional[Any] = None,
        llm_timeout: int = 15,
        step_timeout: Optional[int] = 30,
    ):
        """Initialize design agent.

        Args:
            llm_provider: LLM provider implementing ILLMProvider.
            circuit_breaker: Shared LLM circuit breaker.
            prompt_guard: Optional prompt injection detector.
            llm_timeout: Timeout for LLM call (default 15s — small output).
            step_timeout: Timeout for entire step.
        """
        super().__init__(
            llm_provider=llm_provider,
            circuit_breaker=circuit_breaker,
            prompt_guard=prompt_guard,
            llm_timeout=llm_timeout,
            step_timeout=step_timeout,
        )

    @property
    def name(self) -> str:
        """Agent name used for registry lookup and logging."""
        return "design"

    async def _execute_impl(
        self,
        config: dict[str, Any],
        state: dict[str, Any],
        org_id: str,
    ) -> dict[str, Any]:
        """Apply design intelligence to structured sections.

        Args:
            config: Step config (unused — design agent reads from state).
            state: Workflow state containing structured_sections.
            org_id: Organization ID.

        Returns:
            Dict with design_hints list and sections_optimized count.
        """
        sections = state.get("structured_sections", [])
        if not sections:
            logger.info("design_agent_skip reason=no_sections")
            return {"design_hints": [], "sections_optimized": 0}

        return await self._optimize_layout(sections)

    async def _optimize_layout(
        self, sections: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Run single LLM call to get layout hints for sections.

        Args:
            sections: List of structured section dicts.

        Returns:
            Dict with design_hints applied to sections.
        """
        # Build compact section summary for LLM
        section_summary = []
        for s in sections:
            summary = {
                "id": s.get("id", ""),
                "type": s.get("type", ""),
                "title": s.get("title", ""),
                "order": s.get("order", 0),
            }
            # Add item count hints
            data = s.get("data", {})
            if isinstance(data, dict):
                if "cards" in data:
                    summary["item_count"] = len(data["cards"])
                elif "questions" in data:
                    summary["item_count"] = len(data["questions"])
                elif "items" in data:
                    summary["item_count"] = len(data["items"])
                elif "rows" in data:
                    summary["item_count"] = len(data["rows"])
            section_summary.append(summary)

        user_prompt = (
            f"Optimize the layout for these {len(sections)} sections:\n\n"
            f"```json\n{json.dumps(section_summary, indent=2)}\n```"
        )

        try:
            messages = [
                Message.system(DESIGN_SYSTEM_PROMPT),
                Message.user(user_prompt),
            ]
            result = await self._llm.generate(messages, max_tokens=1500)
            raw = result.content if hasattr(result, "content") else str(result)

            # Parse design hints
            try:
                hints = json.loads(raw)
            except json.JSONDecodeError:
                # Try extracting JSON from markdown fences
                import re
                match = re.search(r"\[[\s\S]*\]", raw)
                if match:
                    hints = json.loads(match.group(0))
                else:
                    hints = []

            if not isinstance(hints, list):
                hints = []

            # Apply hints to sections
            hint_map = {h["id"]: h for h in hints if isinstance(h, dict) and "id" in h}
            applied = 0
            for section in sections:
                sid = section.get("id", "")
                if sid in hint_map:
                    hint = hint_map[sid]
                    section["layout_hint"] = hint.get("layout_hint", "full_width")
                    section["emphasis"] = hint.get("emphasis", "secondary")
                    section["image_query"] = hint.get("image_query")
                    applied += 1

            logger.info(
                f"design_agent_complete sections={len(sections)} "
                f"hints_received={len(hints)} applied={applied}"
            )

            return {
                "design_hints": hints,
                "sections_optimized": applied,
            }

        except Exception as e:
            logger.warning(f"design_agent_failed error={e}")
            return {"design_hints": [], "sections_optimized": 0}
