"""
E2E Test Configuration and Fixtures for Leepi.ai.

Provides:
- Environment configuration (Railway prod vs Docker local)
- Authentication fixtures (login, tokens, headers)
- Test document management
- Session lifecycle management
"""

import os
import time
import pytest
import requests
from typing import Optional, Generator


# =============================================================================
# Environment Configuration
# =============================================================================

RAILWAY_URL = "https://api.example.com"
LOCAL_URL = "http://localhost:8001"  # Docker Compose port

# Test credentials (can be overridden via env vars)
TEST_EMAIL = os.getenv("TEST_EMAIL", "test@example.com")
TEST_PASSWORD = os.getenv("TEST_PASSWORD", "CHANGE_ME")


def pytest_addoption(parser):
    """Add custom CLI options for environment selection."""
    parser.addoption(
        "--prod",
        action="store_true",
        default=False,
        help="Run tests against Railway production"
    )
    parser.addoption(
        "--local",
        action="store_true",
        default=False,
        help="Run tests against local Docker environment"
    )


@pytest.fixture(scope="session")
def api_url(request) -> str:
    """
    Determine API URL based on CLI flags.
    
    Priority:
    1. TEST_API_URL environment variable
    2. --local flag -> localhost:8001
    3. --prod flag or default -> Railway
    """
    env_url = os.getenv("TEST_API_URL")
    if env_url:
        return env_url.rstrip("/")
    
    if request.config.getoption("--local"):
        return LOCAL_URL
    
    # Default to production
    return RAILWAY_URL


@pytest.fixture(scope="session")
def api_v1_url(api_url: str) -> str:
    """API v1 base URL."""
    return f"{api_url}/api/v1"


# =============================================================================
# Authentication Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def auth_token(api_v1_url: str) -> str:
    """
    Authenticate and return access token.
    
    This is session-scoped so we login once for all tests.
    """
    response = requests.post(
        f"{api_v1_url}/auth/login",
        json={
            "email": TEST_EMAIL,
            "password": TEST_PASSWORD
        },
        timeout=30
    )
    
    if response.status_code != 200:
        pytest.fail(f"Authentication failed: {response.status_code} - {response.text}")
    
    data = response.json()
    token = data.get("access_token")
    
    if not token:
        pytest.fail(f"No access_token in response: {data}")
    
    return token


@pytest.fixture(scope="session")
def user_context(api_v1_url: str, auth_token: str) -> dict:
    """
    Get current user context (user_id, org_id, is_superuser).
    
    Returns dict with:
    - id: User UUID
    - email: User email
    - org_id: Organization UUID
    - is_superuser: Boolean
    """
    response = requests.get(
        f"{api_v1_url}/auth/me",
        headers={"Authorization": f"Bearer {auth_token}"},
        timeout=30
    )
    
    if response.status_code != 200:
        pytest.fail(f"Failed to get user info: {response.status_code} - {response.text}")
    
    return response.json()


@pytest.fixture(scope="session")
def auth_headers(auth_token: str, user_context: dict) -> dict:
    """
    Complete authentication headers including user context.
    
    Includes:
    - Authorization: Bearer <token>
    - X-User-Id: <user_uuid>
    - X-Org-Id: <org_uuid> (if available)
    """
    headers = {
        "Authorization": f"Bearer {auth_token}",
        "Content-Type": "application/json",
        "X-User-Id": user_context["id"]
    }
    
    org_id = user_context.get("org_id")
    if org_id:
        headers["X-Org-Id"] = org_id
    
    return headers


@pytest.fixture(scope="session")
def auth_session(auth_headers: dict) -> requests.Session:
    """
    Pre-authenticated requests.Session for convenient API calls.
    
    Usage:
        def test_something(auth_session, api_url):
            response = auth_session.get(f"{api_url}/some-endpoint")
    """
    session = requests.Session()
    session.headers.update(auth_headers)
    session.timeout = 30
    return session


# =============================================================================
# Test Document Fixtures
# =============================================================================

@pytest.fixture
def sample_txt_content() -> str:
    """Sample text content for document upload tests."""
    return """# Leepi.ai Test Document

This is a sample document for E2E testing.

## Section 1: Introduction
Leepi.ai is an intelligent document processing platform with RAG capabilities.

## Section 2: Features
- Document upload and processing
- Chat-based RAG queries
- Research agent with web search
- Intelligent document analysis

## Section 3: Testing
This document is used to verify the document processing pipeline.
Keywords: test, sample, e2e, verification
"""


@pytest.fixture
def uploaded_document(
    api_v1_url: str,
    auth_headers: dict,
    sample_txt_content: str
) -> Generator[dict, None, None]:
    """
    Upload a test document and clean up after the test.
    
    Yields the document info dict and deletes the document after the test.
    """
    # Create temp file
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(sample_txt_content)
        temp_path = f.name
    
    try:
        # Upload
        with open(temp_path, "rb") as f:
            files = {"file": ("test_document.txt", f, "text/plain")}
            upload_headers = {k: v for k, v in auth_headers.items() if k != "Content-Type"}
            
            response = requests.post(
                f"{api_v1_url}/documents/",
                headers=upload_headers,
                files=files,
                timeout=60
            )
        
        if response.status_code not in [200, 201]:
            pytest.fail(f"Document upload failed: {response.status_code} - {response.text}")
        
        doc_info = response.json()
        doc_id = doc_info["id"]
        
        # Wait for processing (up to 60 seconds)
        for _ in range(30):
            status_response = requests.get(
                f"{api_v1_url}/documents/{doc_id}",
                headers=auth_headers,
                timeout=30
            )
            if status_response.status_code == 200:
                status = status_response.json().get("status")
                if status == "completed":
                    break
                if status == "failed":
                    pytest.fail(f"Document processing failed for {doc_id}")
            time.sleep(2)
        
        yield doc_info
        
        # Cleanup: Delete the document
        requests.delete(
            f"{api_v1_url}/documents/{doc_id}",
            headers=auth_headers,
            timeout=30
        )
    
    finally:
        # Remove temp file
        os.unlink(temp_path)


# =============================================================================
# Chat Session Fixtures
# =============================================================================

@pytest.fixture
def chat_session(api_v1_url: str, auth_headers: dict) -> Generator[dict, None, None]:
    """
    Create a chat session and clean up after the test.
    
    Yields session info dict.
    """
    response = requests.post(
        f"{api_v1_url}/chat/sessions",
        headers=auth_headers,
        json={"title": "E2E Test Session"},
        timeout=30
    )
    
    if response.status_code not in [200, 201]:
        pytest.fail(f"Failed to create chat session: {response.status_code} - {response.text}")
    
    session_info = response.json()
    
    yield session_info
    
    # Cleanup: Delete session (if endpoint exists)
    session_id = session_info.get("id")
    if session_id:
        requests.delete(
            f"{api_v1_url}/chat/sessions/{session_id}",
            headers=auth_headers,
            timeout=30
        )


# =============================================================================
# Utility Fixtures
# =============================================================================

@pytest.fixture(scope="session")
def is_superuser(user_context: dict) -> bool:
    """Check if test user is a superuser."""
    return user_context.get("is_superuser", False)


def skip_if_not_superuser(is_superuser: bool):
    """Skip test if user is not a superuser."""
    if not is_superuser:
        pytest.skip("Test requires superuser privileges")
