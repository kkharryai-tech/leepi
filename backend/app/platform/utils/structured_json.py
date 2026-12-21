"""Pure utility functions for extracting and validating structured JSON from LLM responses.

Extracted from features/agents/core/structured_output.py to platform/ so that
both business/rag/ and features/agents/ can import without violating domain
boundaries. These functions have zero business-logic dependencies.

Typical flow:
    LLM text → extract_json_from_llm_response() → json.loads() → validate sections
"""

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import logging

logger = logging.getLogger(__name__)


def extract_json_from_llm_response(text: str) -> Optional[str]:
    """Extract JSON from an LLM response that may include markdown fences or preamble.

    LLMs commonly wrap JSON in triple backtick fences or add explanatory text
    before/after the JSON. This function handles those cases.

    Args:
        text: Raw LLM response text.

    Returns:
        Extracted JSON string, or None if no valid JSON found.
    """
    if not text or not text.strip():
        return None

    stripped = text.strip()

    # Case 1: Response is already clean JSON (starts with { or [)
    if stripped.startswith("{") or stripped.startswith("["):
        try:
            json.loads(stripped)
            return stripped
        except json.JSONDecodeError:
            pass

    # Case 2: JSON wrapped in markdown fences (```json ... ``` or ``` ... ```)
    fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    match = re.search(fence_pattern, stripped, re.DOTALL)
    if match:
        candidate = match.group(1).strip()
        if candidate.startswith("{") or candidate.startswith("["):
            try:
                json.loads(candidate)
                return candidate
            except json.JSONDecodeError:
                pass

    # Case 3: Preamble text followed by JSON — find outermost delimiters
    first_bracket = stripped.find("[")
    last_bracket = stripped.rfind("]")
    if first_bracket != -1 and last_bracket > first_bracket:
        candidate = stripped[first_bracket:last_bracket + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    first_brace = stripped.find("{")
    last_brace = stripped.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidate = stripped[first_brace:last_brace + 1]
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            pass

    return None


def parse_sections_from_json(raw_json: str) -> Optional[List[Dict[str, Any]]]:
    """Parse a JSON string into a list of section dicts.

    Handles two formats:
    - Array of sections: [{...}, {...}]
    - Object with "sections" key: {"sections": [{...}, {...}]}

    Args:
        raw_json: JSON string from extract_json_from_llm_response().

    Returns:
        List of section dicts, or None on parse failure.
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        logger.warning(f"structured_json_parse_failed error={e}")
        return None

    if isinstance(data, list):
        return data
    if isinstance(data, dict) and "sections" in data:
        sections = data["sections"]
        if isinstance(sections, list):
            return sections

    logger.warning("structured_json_unexpected_format")
    return None


def wrap_as_text_section(content: str) -> List[Dict[str, Any]]:
    """Wrap raw markdown in a single text section for graceful degradation.

    Args:
        content: Raw markdown content.

    Returns:
        List with one text section dict.
    """
    return [
        {
            "id": "section_1",
            "type": "text",
            "title": "Summary",
            "order": 1,
            "data": {"content": content},
        }
    ]
