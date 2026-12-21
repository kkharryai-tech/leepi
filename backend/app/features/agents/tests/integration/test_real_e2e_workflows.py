"""Real-LLM end-to-end workflow integration tests.

Tests full workflow pipelines: classify → extract → generate, all
using real Groq LLM calls. These are the most critical integration
tests — they catch real-world failures that unit tests miss.

Run: pytest backend/app/features/agents/tests/integration/test_real_e2e_workflows.py -v --timeout=120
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
    pytest.mark.timeout(90),
]

CLASSIFY_PROMPT = (
    "Classify this document. Return ONLY JSON: "
    '{{ "category": "medical|contract|financial|technical|other", '
    '"confidence": 0.0-1.0 }}\n\nDocument:\n{text}'
)

EXTRACT_PROMPT = (
    "Extract structured data. Return ONLY JSON, no markdown.\n"
    "Fields: {fields}\n\nDocument:\n{text}"
)

GENERATE_PROMPT = (
    "Based on the extracted data below, {instruction}\n\n"
    "Extracted Data:\n{data}"
)


async def pipeline_call(provider, prompt: str, max_tokens: int = 600) -> str:
    """Helper — single LLM call returning content string."""
    from app.platform.llm.protocol import Message
    messages = [Message.user(prompt)]
    response = await provider.generate(messages, temperature=0.2, max_tokens=max_tokens)
    return response.content.strip()


def strip_fences(content: str) -> str:
    """Strip markdown code fences from LLM output."""
    if content.startswith("```"):
        content = content.split("\n", 1)[1] if "\n" in content else content[3:]
        if content.endswith("```"):
            content = content[:-3]
    return content.strip()


@pytest.mark.asyncio
async def test_real_e2e_flashcard_workflow_produces_flashcards(
    real_llm, student_textbook_text
):
    """Full pipeline: classify textbook → extract key concepts → generate flashcards."""
    # Step 1: Classify
    classify_response = await pipeline_call(
        real_llm,
        CLASSIFY_PROMPT.format(text=student_textbook_text),
        max_tokens=200,
    )
    classification = json.loads(strip_fences(classify_response))
    assert classification["confidence"] >= 0.5

    # Step 2: Extract key concepts
    extract_response = await pipeline_call(
        real_llm,
        EXTRACT_PROMPT.format(
            text=student_textbook_text,
            fields='"key_concepts": array of strings, "equations": array of strings',
        ),
    )
    extracted = json.loads(strip_fences(extract_response))
    assert "key_concepts" in extracted

    # Step 3: Generate flashcards from extracted data
    generate_response = await pipeline_call(
        real_llm,
        GENERATE_PROMPT.format(
            instruction="generate 3 study flashcards as a JSON array of {question, answer} objects. Return ONLY JSON.",
            data=json.dumps(extracted),
        ),
    )
    flashcards = json.loads(strip_fences(generate_response))
    assert isinstance(flashcards, list)
    assert len(flashcards) >= 2
    assert "question" in flashcards[0]
    assert "answer" in flashcards[0]


@pytest.mark.asyncio
async def test_real_e2e_document_triage_classifies_and_extracts(
    real_llm, financial_document_text
):
    """Full pipeline: classify W-2 → extract financial fields."""
    # Step 1: Classify
    classify_response = await pipeline_call(
        real_llm,
        CLASSIFY_PROMPT.format(text=financial_document_text),
        max_tokens=200,
    )
    classification = json.loads(strip_fences(classify_response))
    assert classification["category"] == "financial"

    # Step 2: Extract
    extract_response = await pipeline_call(
        real_llm,
        EXTRACT_PROMPT.format(
            text=financial_document_text,
            fields='"employee_name": string, "wages": string, "federal_tax": string, "employer": string',
        ),
    )
    extracted = json.loads(strip_fences(extract_response))
    assert "wages" in extracted or "employee_name" in extracted
    assert "125" in str(extracted.get("wages", ""))


@pytest.mark.asyncio
async def test_real_e2e_patient_summary_full_pipeline(
    real_llm, medical_discharge_text
):
    """Full pipeline: classify → extract → generate patient summary."""
    # Step 1: Classify
    classify_response = await pipeline_call(
        real_llm,
        CLASSIFY_PROMPT.format(text=medical_discharge_text),
        max_tokens=200,
    )
    classification = json.loads(strip_fences(classify_response))
    assert classification["category"] == "medical"

    # Step 2: Extract structured data
    extract_response = await pipeline_call(
        real_llm,
        EXTRACT_PROMPT.format(
            text=medical_discharge_text,
            fields='"patient_name": string, "diagnoses": array, "medications": array, "follow_up": string',
        ),
    )
    extracted = json.loads(strip_fences(extract_response))
    assert "diagnoses" in extracted or "medications" in extracted

    # Step 3: Generate summary
    summary = await pipeline_call(
        real_llm,
        GENERATE_PROMPT.format(
            instruction="generate a concise patient summary in markdown format with headers and bullet points.",
            data=json.dumps(extracted),
        ),
        max_tokens=800,
    )
    assert len(summary) > 50
    # Should contain markdown elements
    assert "#" in summary or "-" in summary or "**" in summary
