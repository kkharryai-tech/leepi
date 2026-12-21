"""Quiz agent prompt templates.

2 prompt pairs for the quiz generation pipeline:
  1. Topic planning — identify topics and distribute questions
  2. Question generation — create multiple-choice questions per topic
"""

from __future__ import annotations


def build_topic_plan_prompt(
    question_count: int,
    focus: str,
    prompt: str,
    context: str,
) -> tuple[str, str]:
    """Plan quiz topics and distribute question counts across them.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are a quiz planner. Analyze the source content and identify "
        "the key topics for quiz question generation. Return ONLY a JSON array.\n\n"
        'Each topic: {"topic": str, "question_count": int, "key_facts": [str, ...]}\n\n'
        "Rules:\n"
        "- Distribute questions across topics proportionally to content coverage\n"
        "- Each topic should have at least 2 questions\n"
        "- key_facts should list the specific facts to test\n"
        "- Return ONLY the JSON array, no other text"
    )

    user_prompt = f"Generate {question_count} quiz questions total.\n"
    if focus:
        user_prompt += f"Focus on: {focus}\n"
    if prompt:
        user_prompt += f"Instructions: {prompt}\n"
    user_prompt += f"\nSource content:\n{context[:30000]}\n\nReturn the JSON topic plan."

    return system_prompt, user_prompt


def build_question_prompt(
    question_count: int,
    topic_name: str,
    difficulty_instruction: str,
    key_facts: list[str],
    prompt: str,
    context: str,
) -> tuple[str, str]:
    """Generate multiple-choice quiz questions for a single topic.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are a quiz generator. Create high-quality multiple-choice questions.\n"
        'Return ONLY a JSON object: {"questions": [...]}\n\n'
        'Each question: {"id": int, "question": str, '
        '"choices": {"A": str, "B": str, "C": str, "D": str}, '
        '"correct_answer": "A"|"B"|"C"|"D", "explanation": str}\n\n'
        "Rules:\n"
        "- Exactly 4 choices (A, B, C, D) per question\n"
        "- Distractors must be plausible (not obviously wrong)\n"
        "- Explanation should explain WHY the correct answer is right\n"
        "- Each question must be unique\n"
        f"- {difficulty_instruction}\n"
        "- Use facts from the source content only — do not invent\n"
        "- Return ONLY valid JSON, no other text"
    )

    facts_hint = ""
    if key_facts:
        facts_hint = f"Key facts to test: {', '.join(key_facts)}\n"

    user_prompt = (
        f'Generate exactly {question_count} quiz questions for topic: "{topic_name}"\n'
        f"{facts_hint}"
    )
    if prompt:
        user_prompt += f"Additional instructions: {prompt}\n"
    user_prompt += f"\nSource content:\n{context[:20000]}\n\nReturn the JSON."

    return system_prompt, user_prompt
