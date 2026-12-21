"""SmartCards generator for RAG chat responses.

Generates structured output sections (table, metric, timeline, etc.) from
a completed RAG text response. Runs as a SECOND LLM call after synthesis —
the user sees the text response streaming first, then SmartCards appear.

Only triggered when QueryRouter detects a format_hint (comparison, list,
timeline, metric, chart). Regular queries skip this entirely.

IMPORTANT: SmartCards must provide a GENUINELY DIFFERENT visual representation
than the text response. A comparison table from prose = good. A bulleted list
from a text that already lists items = bad (duplication).
"""

import json
import logging
from typing import Any, Dict, List, Optional

from app.platform.llm import ILLMProvider, Message
from app.platform.utils.structured_json import (
    extract_json_from_llm_response,
    parse_sections_from_json,
)

logger = logging.getLogger(__name__)

# Section types allowed in RAG chat (exclude Studio-only: flashcard, quiz, checklist, citation)
RAG_SECTION_TYPES = frozenset({
    "table", "metric", "key_value", "list", "timeline",
    "chart_bar", "chart_pie", "chart_line", "alert", "header", "text",
})

# Format hints that genuinely benefit from structured cards.
# "list" is excluded — text responses already handle lists well,
# and SmartCards just duplicate the same items as bullet points.
ELIGIBLE_FORMAT_HINTS = frozenset({"table", "timeline", "metric", "chart"})

MAX_SECTIONS = 4

_SYSTEM_PROMPT = """You transform a prose RAG response into structured JSON sections that provide a DIFFERENT visual representation than the original text.

CRITICAL RULES:
- DO NOT simply reformat the text into bullets or lists — the user already sees the text.
- Each section must present the data in a GENUINELY DIFFERENT way than the prose (e.g. a comparison TABLE with columns, METRIC cards with numbers, a TIMELINE with dates).
- If you cannot add a different structure beyond what the text already shows, output an empty array: []

Output a JSON array of 1-3 sections. Each section:
{"id": "section_1", "type": "<type>", "title": "Section Title", "order": 1, "data": {...}}

Section types and data shapes:

- **table**: {"headers": ["Col1", "Col2"], "rows": [["v1", "v2"]], "footer": "optional"}
  USE FOR: side-by-side comparisons, feature matrices, multi-attribute data
- **metric**: {"value": "95%", "label": "Metric Name", "unit": "%", "trend": {"direction": "up"|"down"|"flat", "delta": "+5%"}}
  USE FOR: extracting key numbers/statistics from prose into prominent cards
- **key_value**: {"items": [{"label": "Name", "value": "Value", "highlight": false}], "columns": 2}
  USE FOR: structured attribute grids (specs, properties, demographics)
- **timeline**: {"events": [{"date": "2024-01-15", "title": "Event", "description": "optional"}]}
  USE FOR: chronological events extracted from narrative text
- **chart_bar**: {"series": [{"name": "Category", "value": 120}], "x_label": "X", "y_label": "Y"}
  USE FOR: comparing quantities mentioned in text
- **chart_pie**: {"slices": [{"name": "Category", "value": 45}], "show_legend": true, "donut": false}
  USE FOR: proportional breakdowns mentioned in text
- **alert**: {"variant": "info"|"warning"|"success"|"error", "message": "Alert text"}
  USE FOR: important caveats or warnings buried in the prose

Rules:
1. Output ONLY a JSON array. No markdown, no explanation.
2. Maximum 3 sections. Prefer 1-2 high-quality sections over 3 mediocre ones.
3. Extract data from the response text — do not invent new information.
4. Use concrete values from the text, not placeholders.
5. If the text is already well-structured (e.g. already a list), return [].
6. Section IDs must be sequential: section_1, section_2, etc."""


async def generate_smart_cards(
    query: str,
    response_text: str,
    format_hint: str,
    llm_provider: ILLMProvider,
    max_tokens: int = 1500,
) -> Optional[List[Dict[str, Any]]]:
    """Generate SmartCard sections from a completed RAG response.

    Args:
        query: The original user query.
        response_text: The completed RAG text response.
        format_hint: Detected format intent (table, list, timeline, metric, chart).
        llm_provider: LLM provider for generation.
        max_tokens: Maximum tokens for the LLM response.

    Returns:
        List of section dicts for SmartCardRenderer, or None on failure.
    """
    if not response_text or not response_text.strip():
        return None

    # Skip format hints that don't benefit from SmartCards
    if format_hint not in ELIGIBLE_FORMAT_HINTS:
        logger.info(f"smart_cards_skipped format_hint={format_hint} reason=not_eligible")
        return None

    user_prompt = (
        f"Query: {query}\n\n"
        f"Response text:\n{response_text}\n\n"
        f"Format hint: {format_hint}\n\n"
        f"Generate 1-3 structured sections that show this data DIFFERENTLY than the text above. "
        f"If the text already presents the data clearly, return []."
    )

    messages = [
        Message(role="system", content=_SYSTEM_PROMPT),
        Message(role="user", content=user_prompt),
    ]

    try:
        llm_response = await llm_provider.generate(
            messages=messages,
            temperature=0.3,
            max_tokens=max_tokens,
        )
    except TimeoutError:
        logger.warning("smart_cards_llm_timeout")
        return None
    except ValueError as e:
        logger.warning(f"smart_cards_llm_error error={e}")
        return None

    response_text_raw = llm_response.content if hasattr(llm_response, 'content') else str(llm_response)

    # Extract JSON from LLM response
    raw_json = extract_json_from_llm_response(response_text_raw)
    if raw_json is None:
        logger.warning("smart_cards_no_json_extracted")
        return None

    # Parse sections
    sections = parse_sections_from_json(raw_json)
    if sections is None or len(sections) == 0:
        logger.info("smart_cards_llm_returned_empty reason=no_added_value")
        return None

    # Filter to allowed types and cap count
    filtered = [
        s for s in sections
        if isinstance(s, dict) and s.get("type") in RAG_SECTION_TYPES
    ][:MAX_SECTIONS]

    if not filtered:
        logger.warning("smart_cards_no_valid_sections_after_filter")
        return None

    logger.info(
        f"smart_cards_generated count={len(filtered)} "
        f"types={[s.get('type') for s in filtered]} "
        f"format_hint={format_hint}"
    )

    return filtered
