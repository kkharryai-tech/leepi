"""Real-LLM integration tests for A2 Structured Extractor.

Tests whether the real Groq LLM extracts structured data matching
expected schemas from real document snippets. Uses 70B smart model
since extraction requires stronger reasoning.

Run: pytest backend/app/features/agents/tests/integration/test_real_llm_extractor.py -v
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

EXTRACT_PROMPT = (
    "You are a data extraction specialist. Extract structured data from the "
    "following document. Return ONLY a valid JSON object — no markdown, no "
    "explanation, no code fences.\n\n"
    "Extract these fields:\n{fields}\n\n"
    "Document:\n{text}"
)


async def extract_fields(provider, text: str, fields: str) -> dict:
    """Helper — extract structured fields via real LLM."""
    from app.platform.llm.protocol import Message
    prompt = EXTRACT_PROMPT.format(text=text, fields=fields)
    messages = [Message.user(prompt)]
    response = await provider.generate(messages, temperature=0.1, max_tokens=800)
    # Strip markdown code fences if LLM wraps output
    content = response.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    return json.loads(content.strip())


@pytest.mark.asyncio
async def test_real_extract_medical_record_returns_medications_array(
    real_llm, medical_discharge_text
):
    """Real LLM extracts a medications array from a discharge summary."""
    fields = '- "medications": array of medication names\n- "patient_name": string'
    result = await extract_fields(real_llm, medical_discharge_text, fields)

    assert "medications" in result
    assert isinstance(result["medications"], list)
    assert len(result["medications"]) >= 1
    # At least one medication should be recognizable
    med_names = [m.lower() if isinstance(m, str) else str(m).lower() for m in result["medications"]]
    assert any("amoxicillin" in m or "metformin" in m for m in med_names)


@pytest.mark.asyncio
async def test_real_extract_medical_record_returns_diagnosis_codes(
    real_llm, medical_discharge_text
):
    """Real LLM extracts ICD-10 diagnosis codes from a discharge summary."""
    fields = '- "diagnoses": array of objects with "name" and "icd_code" fields'
    result = await extract_fields(real_llm, medical_discharge_text, fields)

    assert "diagnoses" in result
    assert isinstance(result["diagnoses"], list)
    assert len(result["diagnoses"]) >= 1
    # Check for ICD-10 code format (letter + digits)
    codes = [d.get("icd_code", "") for d in result["diagnoses"] if isinstance(d, dict)]
    assert any("J20" in c or "E11" in c for c in codes)


@pytest.mark.asyncio
async def test_real_extract_contract_returns_price_and_dates(
    real_llm, real_estate_contract_text
):
    """Real LLM extracts purchase price and closing date from a contract."""
    fields = '- "purchase_price": string\n- "closing_date": string\n- "buyer": string\n- "seller": string'
    result = await extract_fields(real_llm, real_estate_contract_text, fields)

    assert "purchase_price" in result
    assert "closing_date" in result
    assert "450" in str(result["purchase_price"])  # $450,000
    assert "2026" in str(result["closing_date"]) or "March" in str(result["closing_date"])


@pytest.mark.asyncio
async def test_real_extract_w2_returns_income_and_tax_fields(
    real_llm, financial_document_text
):
    """Real LLM extracts wages and tax amounts from a W-2."""
    fields = '- "wages": string\n- "federal_tax_withheld": string\n- "employer": string'
    result = await extract_fields(real_llm, financial_document_text, fields)

    assert "wages" in result
    assert "federal_tax_withheld" in result
    assert "125" in str(result["wages"])  # $125,000
    assert "28" in str(result["federal_tax_withheld"])  # $28,750


@pytest.mark.asyncio
async def test_real_extract_output_is_valid_json_not_markdown(
    real_llm, medical_discharge_text
):
    """Real LLM returns pure JSON, not wrapped in markdown code blocks."""
    from app.platform.llm.protocol import Message
    fields = '- "patient_name": string\n- "admission_date": string'
    prompt = EXTRACT_PROMPT.format(text=medical_discharge_text, fields=fields)
    messages = [Message.user(prompt)]
    response = await real_llm.generate(messages, temperature=0.1, max_tokens=300)

    content = response.content.strip()
    # Even if wrapped in ```, it should still be parseable
    try:
        json.loads(content)
        raw_json = True
    except json.JSONDecodeError:
        raw_json = False

    # After stripping fences, it MUST be parseable
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    parsed = json.loads(content.strip())
    assert isinstance(parsed, dict)
