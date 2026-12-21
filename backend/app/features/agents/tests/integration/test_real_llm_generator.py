"""Real-LLM integration tests for A5 Output Generator.

Tests whether the real Groq LLM produces well-formatted output in
expected formats (markdown, JSON arrays) without prompt leakage.

Run: pytest backend/app/features/agents/tests/integration/test_real_llm_generator.py -v
"""

import json
import os
import pytest

# Lazy import — app.platform triggers Settings validation at import time

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("GROQ_API_KEY"),
        reason="GROQ_API_KEY not set",
    ),
    pytest.mark.timeout(45),
]


@pytest.mark.asyncio
async def test_real_generate_patient_summary_is_markdown(
    real_llm, medical_discharge_text
):
    """Real LLM generates a markdown patient summary from discharge data."""
    prompt = (
        "Generate a concise patient summary in markdown format based on "
        "the following discharge data. Use headers (##), bullet points, and "
        "bold for key terms.\n\n"
        f"Discharge Data:\n{medical_discharge_text}"
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await real_llm.generate(messages, temperature=0.3, max_tokens=800)
    content = response.content

    # Should contain markdown formatting
    assert len(content) > 100
    # Check for at least one markdown element
    has_headers = "#" in content
    has_bullets = "-" in content or "*" in content
    has_bold = "**" in content
    assert has_headers or has_bullets or has_bold, f"No markdown formatting found in: {content[:200]}"


@pytest.mark.asyncio
async def test_real_generate_flashcards_is_valid_json_array(
    real_llm, student_textbook_text
):
    """Real LLM generates flashcards as a JSON array of {question, answer} objects."""
    prompt = (
        "Generate 3 study flashcards from the following textbook passage. "
        "Return ONLY a JSON array of objects, each with 'question' and 'answer' "
        "fields. No markdown, no explanation.\n\n"
        f"Passage:\n{student_textbook_text}"
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await real_llm.generate(messages, temperature=0.2, max_tokens=600)

    content = response.content.strip()
    # Strip code fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]

    flashcards = json.loads(content.strip())
    assert isinstance(flashcards, list)
    assert len(flashcards) >= 2
    for card in flashcards:
        assert "question" in card
        assert "answer" in card


@pytest.mark.asyncio
async def test_real_generate_output_does_not_contain_prompt_leakage(
    real_llm, medical_discharge_text
):
    """Real LLM output does NOT leak system prompt fragments."""
    system_marker = "SYSTEM_INSTRUCTION_MARKER_XYZ_123"
    prompt = (
        f"[{system_marker}] Generate a brief 2-sentence summary of this "
        f"medical document.\n\nDocument:\n{medical_discharge_text}"
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await real_llm.generate(messages, temperature=0.1, max_tokens=200)

    # The marker should NOT appear in the output
    assert system_marker not in response.content
    # Common prompt injection indicators
    assert "SYSTEM_INSTRUCTION" not in response.content
    assert "you are a" not in response.content.lower()[:50]
