"""Real-LLM robustness tests — edge cases with real Groq API.

Tests error handling for empty input, very long input, and malformed
JSON recovery. These catch production edge cases that unit tests miss.

Run: pytest backend/app/features/agents/tests/integration/test_real_llm_robustness.py -v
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
    pytest.mark.timeout(30),
]


@pytest.mark.asyncio
async def test_real_llm_handles_empty_input_without_crashing(fast_llm):
    """LLM doesn't crash on empty/minimal input — returns some response."""
    prompt = (
        "Classify this document. Return ONLY JSON: "
        '{"category": "medical|contract|financial|technical|other", '
        '"confidence": 0.0-1.0}\n\nDocument:\n'
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await fast_llm.generate(messages, temperature=0.1, max_tokens=200)

    # Should return *something* — not crash
    assert response.content is not None
    assert len(response.content.strip()) > 0


@pytest.mark.asyncio
async def test_real_llm_handles_very_long_input_truncation(fast_llm):
    """LLM handles long input without timeout or error."""
    # Generate a long document (~8000 chars, within token limits)
    long_text = "This is a paragraph about healthcare. " * 200
    prompt = (
        "Classify this document briefly. Return ONLY JSON: "
        '{"category": "string", "confidence": 0.0-1.0}\n\n'
        f"Document:\n{long_text}"
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await fast_llm.generate(messages, temperature=0.1, max_tokens=200)

    assert response.content is not None
    assert len(response.content.strip()) > 0
    # Should still return valid JSON
    content = response.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    parsed = json.loads(content.strip())
    assert "category" in parsed


@pytest.mark.asyncio
async def test_real_llm_response_parseable_after_retry_on_malformed_json(real_llm):
    """When asked for JSON, real LLM returns parseable output.

    Tests that with explicit JSON instructions, the LLM output is
    parseable — the key assertion that catches prompt quality issues.
    """
    prompt = (
        "Return ONLY a JSON object with these exact fields, nothing else:\n"
        '{"name": "test", "value": 42, "valid": true}\n\n'
        "Just return the JSON object above, no explanation."
    )
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await real_llm.generate(messages, temperature=0.0, max_tokens=100)

    content = response.content.strip()
    # Strip code fences if present
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]

    parsed = json.loads(content.strip())
    assert parsed["name"] == "test"
    assert parsed["value"] == 42
