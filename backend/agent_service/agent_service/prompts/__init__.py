"""Centralized prompt templates for all agent-service agents.

Every LLM prompt lives here — not inline in agent code. This makes prompts
easy to find, review, tweak, and A/B test without touching agent logic.
"""

from .flashcard import build_card_prompt
from .flashcard import build_topic_plan_prompt as build_flashcard_topic_prompt
from .presentation import (
    build_all_slides_prompt,
    build_data_map_prompt,
    build_expansion_prompt,
    build_outline_prompt,
    build_slide_prompt,
)
from .quiz import build_question_prompt
from .quiz import build_topic_plan_prompt as build_quiz_topic_prompt
from .shared import get_domain_persona, parse_domain

__all__ = [
    # Presentation
    "build_all_slides_prompt",
    "build_data_map_prompt",
    "build_expansion_prompt",
    "build_outline_prompt",
    "build_slide_prompt",
    # Quiz
    "build_quiz_topic_prompt",
    "build_question_prompt",
    # Flashcard
    "build_flashcard_topic_prompt",
    "build_card_prompt",
    # Shared utilities
    "get_domain_persona",
    "parse_domain",
]
