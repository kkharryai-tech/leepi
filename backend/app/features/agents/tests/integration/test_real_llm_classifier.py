"""Real-LLM integration tests for A1 Document Classifier.

Tests whether the real Groq LLM returns valid JSON with expected fields
and classifies documents into correct verticals. Uses 8B fast model
since classification is a simple task.

Run: pytest backend/app/features/agents/tests/integration/test_real_llm_classifier.py -v
"""

import json
import os
import pytest

# NOTE: app.platform.llm.protocol import is lazy (inside helpers) to avoid
# triggering Settings validation when env vars are not set.

pytestmark = [
    pytest.mark.skipif(
        not os.getenv("GROQ_API_KEY"),
        reason="GROQ_API_KEY not set",
    ),
    pytest.mark.timeout(30),
]

CLASSIFY_PROMPT = (
    "You are a document classifier. Analyze the following text and return ONLY "
    "a JSON object with these fields:\n"
    '- "category": one of "medical", "contract", "financial", "technical", "other"\n'
    '- "confidence": a float between 0.0 and 1.0\n'
    '- "reasoning": a brief explanation\n\n'
    "Return ONLY the JSON, no other text.\n\nDocument:\n{text}"
)


async def classify_text(provider, text: str) -> dict:
    """Helper — classify text via real LLM and parse JSON response."""
    from app.platform.llm.protocol import Message
    prompt = CLASSIFY_PROMPT.format(text=text)
    messages = [Message.user(prompt)]
    response = await provider.generate(messages, temperature=0.1, max_tokens=300)
    return json.loads(response.content)


@pytest.mark.asyncio
async def test_real_classify_medical_document_returns_valid_json(
    fast_llm, medical_discharge_text
):
    """Real LLM returns parseable JSON with required fields."""
    result = await classify_text(fast_llm, medical_discharge_text)

    assert isinstance(result, dict)
    assert "category" in result
    assert "confidence" in result
    assert "reasoning" in result
    assert isinstance(result["confidence"], (int, float))


@pytest.mark.asyncio
async def test_real_classify_medical_document_identifies_healthcare_vertical(
    fast_llm, medical_discharge_text
):
    """Real LLM correctly classifies a discharge summary as medical."""
    result = await classify_text(fast_llm, medical_discharge_text)
    assert result["category"] == "medical"
    assert result["confidence"] >= 0.7


@pytest.mark.asyncio
async def test_real_classify_contract_identifies_real_estate_vertical(
    fast_llm, real_estate_contract_text
):
    """Real LLM correctly classifies a purchase agreement as contract."""
    result = await classify_text(fast_llm, real_estate_contract_text)
    assert result["category"] == "contract"
    assert result["confidence"] >= 0.7


@pytest.mark.asyncio
async def test_real_classify_textbook_identifies_student_vertical(
    fast_llm, student_textbook_text
):
    """Real LLM correctly classifies a textbook chapter as technical/educational."""
    result = await classify_text(fast_llm, student_textbook_text)
    assert result["category"] in ("technical", "other")
    assert result["confidence"] >= 0.5


@pytest.mark.asyncio
async def test_real_classify_financial_identifies_personal_vertical(
    fast_llm, financial_document_text
):
    """Real LLM correctly classifies a W-2 as financial."""
    result = await classify_text(fast_llm, financial_document_text)
    assert result["category"] == "financial"
    assert result["confidence"] >= 0.7


@pytest.mark.asyncio
async def test_real_classify_unknown_text_returns_low_confidence(
    fast_llm, vague_query_text
):
    """Vague non-document text gets low confidence or 'other' category."""
    result = await classify_text(fast_llm, vague_query_text)
    # Either low confidence or categorized as "other"
    assert result["confidence"] < 0.8 or result["category"] == "other"
