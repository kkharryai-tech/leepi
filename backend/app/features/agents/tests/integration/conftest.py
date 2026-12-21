"""Shared fixtures for real-LLM integration tests.

Real document snippets, real Groq LLM provider, and helper utilities.
Requires GROQ_API_KEY to be set. All tests in this directory are skipped
if the key is missing.

NOTE: LLM factory imports are LAZY (inside fixtures) to avoid triggering
Settings validation when GROQ_API_KEY / database_url are not set.
"""

import os
import pytest

# Skip all tests in this directory if no API key
collect_ignore_glob = []
if not os.getenv("GROQ_API_KEY"):
    collect_ignore_glob = ["test_*.py"]

# These tests only need GROQ_API_KEY. Provide dummy values for other
# required Settings fields so app.platform imports don't fail during
# fixture setup (app.platform.__init__ eagerly imports database module).
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://x:x@localhost/x")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("QDRANT_URL", "http://localhost:6333")


@pytest.fixture
def real_llm():
    """Real Groq LLM provider (smart tier — 70B model). NOT mocked."""
    from app.platform.llm.factory import get_llm_provider
    return get_llm_provider(provider="groq", mode="smart")


@pytest.fixture
def fast_llm():
    """Real Groq LLM provider (fast tier — 8B model). NOT mocked."""
    from app.platform.llm.factory import get_fast_llm_provider
    return get_fast_llm_provider(provider="groq")


@pytest.fixture
def medical_discharge_text():
    """Real medical discharge summary for classification and extraction tests."""
    return """DISCHARGE SUMMARY
    Patient: Jane Doe  DOB: 03/15/1985  MRN: 12345
    Admission Date: 01/15/2026  Discharge Date: 01/20/2026
    Principal Diagnosis: Acute bronchitis (J20.9)
    Secondary Diagnoses: Type 2 diabetes mellitus (E11.9)
    Medications at Discharge:
    - Amoxicillin 500mg TID x 7 days
    - Metformin 1000mg BID (continued)
    Follow-up: PCP in 7 days"""


@pytest.fixture
def real_estate_contract_text():
    """Real estate purchase agreement for classification and extraction tests."""
    return """PURCHASE AND SALE AGREEMENT
    Property Address: 123 Oak Street, Portland OR 97201
    Buyer: John Smith  Seller: Acme Properties LLC
    Purchase Price: $450,000
    Earnest Money: $15,000 deposited within 3 business days
    Closing Date: March 15, 2026
    Contingencies: Financing (21 days), Inspection (10 days)
    Seller Disclosures: Lead-based paint disclosure attached"""


@pytest.fixture
def student_textbook_text():
    """Textbook chapter for classification and flashcard generation tests."""
    return """Chapter 5: Photosynthesis
    Photosynthesis is the process by which plants convert light energy into chemical energy.
    The overall equation: 6CO2 + 6H2O + light → C6H12O6 + 6O2
    Two main stages:
    1. Light-dependent reactions (thylakoid membrane)
    2. Calvin cycle (stroma)
    Key molecules: chlorophyll a, chlorophyll b, NADPH, ATP"""


@pytest.fixture
def financial_document_text():
    """W-2 tax form for classification and extraction tests."""
    return """W-2 Wage and Tax Statement 2025
    Employee: Sarah Johnson  SSN: XXX-XX-1234
    Employer: TechCorp Inc  EIN: 12-3456789
    Wages: $125,000.00
    Federal tax withheld: $28,750.00
    State tax withheld: $8,125.00
    Social Security wages: $125,000.00
    Medicare wages: $125,000.00"""


@pytest.fixture
def vague_query_text():
    """Intentionally vague text that doesn't clearly fit any workflow vertical."""
    return "Tell me something interesting about the weather today."
