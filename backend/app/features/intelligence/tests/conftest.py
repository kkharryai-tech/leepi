"""
Pytest fixtures for Document Intelligence module tests.
"""

import pytest
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession


@pytest.fixture
def org_id() -> str:
    """Test organization ID."""
    return str(uuid4())


@pytest.fixture
def user_id() -> str:
    """Test user ID."""
    return str(uuid4())


@pytest.fixture
def document_id() -> str:
    """Test document ID."""
    return str(uuid4())


@pytest.fixture
def mock_session() -> AsyncMock:
    """Mock async database session."""
    session = AsyncMock(spec=AsyncSession)
    session.add = MagicMock()  # .add() is sync even on AsyncSession
    session.commit = AsyncMock()
    session.refresh = AsyncMock()
    session.execute = AsyncMock()
    return session


@pytest.fixture
def mock_event_bus() -> AsyncMock:
    """Mock event bus."""
    event_bus = AsyncMock()
    event_bus.publish = AsyncMock()
    return event_bus


# Sample text with various entity types
@pytest.fixture
def sample_text_with_entities() -> str:
    """Sample text containing various entity types for testing."""
    return """
    John Smith is the CEO of Acme Corporation. He joined the company on March 15, 2020.
    The company headquarters is located in San Francisco, California.
    Contact him at john.smith@acme.com or call +1-555-123-4567.
    The annual revenue was $50,000,000 last year.
    Visit our website at https://www.acme-corp.com for more information.
    """


@pytest.fixture
def sample_text_no_entities() -> str:
    """Sample text with no extractable entities."""
    return "This is a simple text with no specific entities to extract."


@pytest.fixture
def sample_invoice_text() -> str:
    """Sample invoice document text for classification and form extraction."""
    return """
    INVOICE

    Invoice Number: INV-2024-001234
    Date: January 15, 2024
    Due Date: February 15, 2024

    Bill To:
    Jane Doe
    123 Main Street
    New York, NY 10001

    Item Description         Qty    Unit Price    Total
    Widget A                 10     $25.00        $250.00
    Widget B                 5      $50.00        $250.00
    Service Fee              1      $100.00       $100.00

    Subtotal: $600.00
    Tax (8%): $48.00
    Total: $648.00

    Payment Terms: Net 30
    Bank Account: 1234567890
    """


@pytest.fixture
def sample_contract_text() -> str:
    """Sample contract document text for classification."""
    return """
    SERVICE AGREEMENT

    This Service Agreement ("Agreement") is entered into as of January 1, 2024
    by and between:

    Party A: Acme Corporation, a Delaware corporation
    Party B: XYZ Services LLC, a California limited liability company

    WHEREAS, Party A desires to engage Party B to provide certain services;

    NOW, THEREFORE, in consideration of the mutual covenants and agreements
    hereinafter set forth, the parties agree as follows:

    1. TERM: This Agreement shall commence on January 1, 2024 and continue
       for a period of twelve (12) months unless terminated earlier.

    2. SERVICES: Party B agrees to provide consulting services as described
       in Exhibit A attached hereto.

    3. COMPENSATION: Party A shall pay Party B a monthly fee of $10,000.

    IN WITNESS WHEREOF, the parties have executed this Agreement as of the
    date first written above.
    """


@pytest.fixture
def sample_resume_text() -> str:
    """Sample resume/CV text for classification."""
    return """
    JOHN SMITH
    Software Engineer

    Contact Information:
    Email: john.smith@email.com
    Phone: (555) 123-4567
    LinkedIn: linkedin.com/in/johnsmith

    PROFESSIONAL SUMMARY
    Experienced software engineer with 8+ years of experience in
    developing scalable web applications using Python, JavaScript,
    and cloud technologies.

    WORK EXPERIENCE

    Senior Software Engineer
    Tech Company Inc., San Francisco, CA
    January 2020 - Present
    - Led development of microservices architecture
    - Managed team of 5 engineers

    Software Engineer
    Startup XYZ, New York, NY
    June 2016 - December 2019
    - Developed RESTful APIs using Python/Django

    EDUCATION

    Master of Science in Computer Science
    Stanford University, 2016

    Bachelor of Science in Computer Science
    MIT, 2014

    SKILLS
    Python, JavaScript, TypeScript, AWS, Docker, Kubernetes
    """


@pytest.fixture
def sample_form_text() -> str:
    """Sample form text for form recognition testing."""
    return """
    APPLICATION FORM

    First Name: John
    Last Name: Smith
    Date of Birth: 05/15/1990
    Email: john.smith@email.com
    Phone: (555) 123-4567

    Address:
    Street: 123 Main Street
    City: San Francisco
    State: CA
    Zip Code: 94102

    Employment Status: [X] Employed [ ] Self-employed [ ] Unemployed

    Annual Income: $75,000

    Have you applied before? [ ] Yes [X] No

    Signature: ________________
    Date: 01/15/2024
    """


@pytest.fixture
def sample_json_form() -> dict:
    """Sample JSON form data."""
    return {
        "form_type": "application",
        "fields": {
            "first_name": "John",
            "last_name": "Smith",
            "email": "john@example.com",
            "phone": "555-1234",
            "date_of_birth": "1990-05-15",
        },
        "checkboxes": {
            "employed": True,
            "self_employed": False,
            "unemployed": False,
        }
    }


@pytest.fixture
def expected_entities_from_sample() -> list:
    """Expected entities from sample_text_with_entities fixture."""
    return [
        {"type": "person", "value": "John Smith"},
        {"type": "organization", "value": "Acme Corporation"},
        {"type": "date", "value": "March 15, 2020"},
        {"type": "location", "value": "San Francisco, California"},
        {"type": "email", "value": "john.smith@acme.com"},
        {"type": "phone", "value": "+1-555-123-4567"},
        {"type": "money", "value": "$50,000,000"},
        {"type": "url", "value": "https://www.acme-corp.com"},
    ]


@pytest.fixture
def mock_llm_response_entities() -> dict:
    """Mock LLM response for entity extraction."""
    return {
        "persons": [
            {"value": "John Smith", "confidence": 0.95, "start": 5}
        ],
        "organizations": [
            {"value": "Acme Corporation", "confidence": 0.92, "start": 28}
        ],
        "dates": [
            {"value": "March 15, 2020", "confidence": 0.98, "start": 78}
        ],
        "money": [
            {"value": "$50,000,000", "confidence": 0.99, "start": 220}
        ],
        "locations": [
            {"value": "San Francisco, California", "confidence": 0.90, "start": 135}
        ],
        "emails": [
            {"value": "john.smith@acme.com", "confidence": 0.99, "start": 175}
        ],
        "phones": [
            {"value": "+1-555-123-4567", "confidence": 0.98, "start": 200}
        ],
        "urls": [
            {"value": "https://www.acme-corp.com", "confidence": 0.99, "start": 280}
        ]
    }


@pytest.fixture
def mock_llm_response_classification() -> dict:
    """Mock LLM response for document classification."""
    return {
        "primary_category": "invoice",
        "confidence": 0.95,
        "all_categories": [
            {"category": "invoice", "confidence": 0.95},
            {"category": "receipt", "confidence": 0.70},
            {"category": "financial", "confidence": 0.65},
        ],
        "reasoning": "Document contains invoice number, line items, subtotal, tax, and total - typical invoice structure."
    }


@pytest.fixture
def mock_llm_response_form_fields() -> dict:
    """Mock LLM response for form field extraction."""
    return {
        "fields": [
            {"field_name": "First Name", "field_value": "John", "field_type": "text", "confidence": 0.98},
            {"field_name": "Last Name", "field_value": "Smith", "field_type": "text", "confidence": 0.98},
            {"field_name": "Date of Birth", "field_value": "05/15/1990", "field_type": "date", "confidence": 0.95},
            {"field_name": "Email", "field_value": "john.smith@email.com", "field_type": "text", "confidence": 0.99},
            {"field_name": "Phone", "field_value": "(555) 123-4567", "field_type": "text", "confidence": 0.97},
            {"field_name": "Street", "field_value": "123 Main Street", "field_type": "text", "confidence": 0.96},
            {"field_name": "City", "field_value": "San Francisco", "field_type": "text", "confidence": 0.98},
            {"field_name": "State", "field_value": "CA", "field_type": "text", "confidence": 0.99},
            {"field_name": "Zip Code", "field_value": "94102", "field_type": "text", "confidence": 0.98},
            {"field_name": "Employment Status", "field_value": "Employed", "field_type": "checkbox", "confidence": 0.90},
            {"field_name": "Annual Income", "field_value": "$75,000", "field_type": "number", "confidence": 0.95},
            {"field_name": "Applied Before", "field_value": "No", "field_type": "checkbox", "confidence": 0.85},
            {"field_name": "Date", "field_value": "01/15/2024", "field_type": "date", "confidence": 0.97},
        ]
    }


@pytest.fixture
def mock_document_service() -> MagicMock:
    """Mock document service."""
    service = MagicMock()
    service.get_document = MagicMock()
    service.get_document_content = MagicMock()
    return service


@pytest.fixture
def mock_llm_provider() -> AsyncMock:
    """Mock LLM provider for extraction/classification."""
    provider = AsyncMock()
    provider.generate = AsyncMock()
    provider.generate_structured = AsyncMock()
    return provider


@pytest.fixture
def mock_embedding_provider() -> AsyncMock:
    """Mock embedding provider for classification."""
    provider = AsyncMock()
    provider.embed = AsyncMock()
    provider.embed_batch = AsyncMock()
    return provider
