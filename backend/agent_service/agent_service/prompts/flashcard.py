"""Flashcard agent prompt templates.

2 prompt pairs for the flashcard generation pipeline:
  1. Topic planning — identify topics and distribute card counts
  2. Card generation — create Q&A flashcards per topic
"""

from __future__ import annotations


def build_topic_plan_prompt(
    card_count: int,
    focus: str,
    prompt: str,
    context: str,
) -> tuple[str, str]:
    """Plan flashcard topics and distribute card counts across them.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are a study material planner. Analyze the source content and identify "
        "the key topics for flashcard generation. Return ONLY a JSON array.\n\n"
        'Each topic object: {"topic": str, "card_count": int, "key_concepts": [str, ...]}\n\n'
        "Rules:\n"
        "- Distribute cards across topics proportionally to content coverage\n"
        "- Each topic should have at least 3 cards\n"
        "- key_concepts should list the specific facts/terms to test\n"
        "- Return ONLY the JSON array, no other text"
    )

    user_prompt = f"Generate {card_count} flashcards total.\n"
    if focus:
        user_prompt += f"Focus on: {focus}\n"
    if prompt:
        user_prompt += f"Instructions: {prompt}\n"
    user_prompt += f"\nSource content:\n{context[:30000]}\n\nReturn the JSON topic plan."

    return system_prompt, user_prompt


def build_card_prompt(
    card_count: int,
    topic_name: str,
    difficulty_instruction: str,
    key_concepts: list[str],
    prompt: str,
    context: str,
) -> tuple[str, str]:
    """Generate study flashcards for a single topic.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are a flashcard generator. Create high-quality study flashcards.\n"
        'Return ONLY a JSON object: {"cards": [...]}\n\n'
        'Each card: {"id": int, "question": str, "answer": str, '
        '"topic": str, "difficulty": "easy"|"medium"|"hard"}\n\n'
        "Rules:\n"
        "- Questions should test understanding, not just recall\n"
        "- Answers should be concise but complete (1-3 sentences)\n"
        "- Each card must have a unique question\n"
        f"- {difficulty_instruction}\n"
        "- Use facts from the source content only — do not invent\n"
        "- Return ONLY valid JSON, no other text"
    )

    concepts_hint = ""
    if key_concepts:
        concepts_hint = f"Key concepts to cover: {', '.join(key_concepts)}\n"

    user_prompt = (
        f'Generate exactly {card_count} flashcards for topic: "{topic_name}"\n'
        f"{concepts_hint}"
    )
    if prompt:
        user_prompt += f"Additional instructions: {prompt}\n"
    user_prompt += f"\nSource content:\n{context[:20000]}\n\nReturn the JSON."

    return system_prompt, user_prompt
