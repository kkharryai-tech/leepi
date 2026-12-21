"""Central vertical configuration for Leepi.ai.

The platform is vertical-agnostic — workflows, classification, and
generation accept ANY lowercase vertical string. This module provides
shared defaults and prompt text so no file hardcodes vertical values.
"""

# Default vertical when none is detected or provided.
DEFAULT_VERTICAL = "general"

# Prompt instruction for LLM-generated workflow definitions.
# Used in generation.py SYSTEM_PROMPT, METADATA_AWARE_BASE_PROMPT,
# orchestrator/router.py, and intent examples.
VERTICAL_PROMPT_HINT = (
    "lowercase vertical that fits the content "
    "(e.g., healthcare, culinary, architecture, finance, education, music, engineering, legal)"
)

# Example verticals for prompts and documentation.
VERTICAL_EXAMPLES = [
    "healthcare", "culinary", "architecture", "finance",
    "education", "music", "engineering", "legal",
    "science", "real_estate", "retail", "manufacturing",
]
