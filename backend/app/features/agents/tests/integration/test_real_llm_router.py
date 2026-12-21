"""Real-LLM integration tests for Workflow Router.

Tests whether the real Groq LLM correctly routes queries to the
appropriate workflow vertical using a single-stage classifier prompt.

Run: pytest backend/app/features/agents/tests/integration/test_real_llm_router.py -v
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

ROUTER_PROMPT = (
    "You are a workflow classifier. Given a user query and a list of available "
    "workflows, determine which workflow best matches the query.\n\n"
    "Return ONLY a JSON object with exactly these fields:\n"
    '- "vertical": the vertical category\n'
    '- "workflow": the workflow name\n'
    '- "confidence": a float between 0.0 and 1.0\n\n'
    "Available workflows:\n\n"
    "## healthcare\n"
    "- diagnosis_coder: Extract symptoms, match ICD-10 codes\n"
    "- patient_summary: Summarize patient records\n"
    "- medication_review: Review medications for interactions\n\n"
    "## student\n"
    "- flashcard_generator: Generate study flashcards\n"
    "- study_guide: Create study guides from material\n"
    "- quiz_generator: Generate quizzes from content\n\n"
    "## personal\n"
    "- tax_prep: Prepare tax documents\n"
    "- budget_planner: Create budget plans\n\n"
    "## real_estate\n"
    "- contract_review: Review purchase agreements\n"
    "- property_appraisal: Assess property value\n\n"
    "User query: {query}"
)


async def route_query(provider, query: str) -> dict:
    """Helper — route a query via real LLM and parse JSON response."""
    from app.platform.llm.protocol import Message
    prompt = ROUTER_PROMPT.format(query=query)
    messages = [Message.user(prompt)]
    response = await provider.generate(messages, temperature=0.1, max_tokens=200)
    content = response.content.strip()
    # Strip markdown code fences if LLM wraps output
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    return json.loads(content.strip())


@pytest.mark.asyncio
async def test_real_router_medical_query_routes_to_healthcare_workflow(real_llm):
    """Medical query routes to healthcare vertical."""
    result = await route_query(real_llm, "Code the diagnosis from this discharge summary")

    assert result["vertical"] == "healthcare"
    assert result["confidence"] >= 0.7
    assert result["workflow"] in ("diagnosis_coder", "patient_summary")


@pytest.mark.asyncio
async def test_real_router_study_query_routes_to_student_workflow(real_llm):
    """Study-related query routes to student vertical."""
    result = await route_query(real_llm, "Generate flashcards from my biology notes")

    assert result["vertical"] == "student"
    assert result["workflow"] == "flashcard_generator"
    assert result["confidence"] >= 0.7


@pytest.mark.asyncio
async def test_real_router_vague_query_returns_low_confidence(real_llm):
    """Vague unrelated query gets low confidence."""
    result = await route_query(
        real_llm, "What is the meaning of life and why is the sky blue?"
    )

    # Should have low confidence for any workflow
    assert result["confidence"] < 0.7


@pytest.mark.asyncio
async def test_real_router_returns_valid_json_with_all_three_fields(real_llm):
    """Router response contains all three required fields."""
    result = await route_query(real_llm, "Review this real estate contract")

    assert "vertical" in result
    assert "workflow" in result
    assert "confidence" in result
    assert isinstance(result["confidence"], (int, float))
    assert 0.0 <= result["confidence"] <= 1.0
