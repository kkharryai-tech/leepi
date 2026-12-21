"""Prompt Analyzer — regex-based extraction of quantities and directives.

Extracts structured directives from natural language prompts without any
LLM call (~0ms, $0). Used by the Smart Studio pipeline to enforce quantity
targets and detail-level preferences.

Patterns detected:
- Quantities: "10 flashcards", "8 questions", "15 slides"
- Page targets: "2-page report", "3 page summary"
- Detail levels: "brief", "detailed", "comprehensive", "in-depth"

Usage:
    from app.features.agents.prompt_analyzer import analyze_prompt
    directives = analyze_prompt("Create 10 flashcards about biology")
    # directives.quantities == {"flashcard": 10}
    # directives.total_items == 10
"""

import re
from dataclasses import dataclass, field


# Item types recognized for quantity extraction
_ITEM_TYPES = (
    "flashcard", "card", "quiz", "question", "slide", "page",
    "chart", "section", "item", "point", "topic",
)

# Compile quantity pattern: (\d+)\s*(type)s?
_QUANTITY_PATTERN = re.compile(
    r"(\d+)\s*(" + "|".join(_ITEM_TYPES) + r")s?\b",
    re.IGNORECASE,
)

# Page target pattern: (\d+)[-\s]?page
_PAGE_TARGET_PATTERN = re.compile(
    r"(\d+)[-\s]?page\b",
    re.IGNORECASE,
)

# Detail level keywords
_DETAIL_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("brief", re.compile(r"\b(brief|briefly|short)\b", re.IGNORECASE)),
    ("detailed", re.compile(r"\b(detailed)\b", re.IGNORECASE)),
    ("comprehensive", re.compile(
        r"\b(comprehensive|in-depth|in depth|thorough)\b", re.IGNORECASE
    )),
]


@dataclass
class PromptDirectives:
    """Structured extraction from a user's natural language prompt.

    Attributes:
        quantities: Map of item type to requested count (e.g. {"flashcard": 10}).
        total_items: Sum of all quantities, or None if no quantities found.
        page_target: Number of pages requested, or None.
        detail_level: "brief" | "detailed" | "comprehensive" | "default".
        raw_prompt: The original prompt string.
    """

    quantities: dict[str, int] = field(default_factory=dict)
    total_items: int | None = None
    page_target: int | None = None
    detail_level: str = "default"
    raw_prompt: str = ""


def analyze_prompt(prompt: str) -> PromptDirectives:
    """Parse quantity targets and detail hints from a natural language prompt.

    Args:
        prompt: User's natural language prompt.

    Returns:
        PromptDirectives with extracted quantities, page targets, and detail level.
    """
    directives = PromptDirectives(raw_prompt=prompt)

    if not prompt:
        return directives

    # Extract quantities
    for match in _QUANTITY_PATTERN.finditer(prompt):
        count = int(match.group(1))
        item_type = match.group(2).lower()
        # Normalize "cards" → "card", "questions" → "question" (pattern already strips 's')
        directives.quantities[item_type] = count

    # Calculate total items
    if directives.quantities:
        directives.total_items = sum(directives.quantities.values())

    # Extract page target
    page_match = _PAGE_TARGET_PATTERN.search(prompt)
    if page_match:
        directives.page_target = int(page_match.group(1))
    elif "page" in directives.quantities:
        directives.page_target = directives.quantities.pop("page")
        # Recalculate total after removing page from quantities
        if directives.quantities:
            directives.total_items = sum(directives.quantities.values())
        else:
            directives.total_items = None

    # Extract detail level (first match wins — most specific first)
    for level, pattern in _DETAIL_PATTERNS:
        if pattern.search(prompt):
            directives.detail_level = level
            break

    return directives
