
import pytest
from unittest.mock import patch, MagicMock
from app.platform.llm.factory import get_llm_provider, get_fast_llm_provider, get_smart_llm_provider
from app.platform.config import Settings

@pytest.fixture
def mock_settings():
    with patch("app.platform.llm.factory.get_settings") as mock_get_settings:
        settings = MagicMock(spec=Settings)
        # Set up default provider behavior
        settings.llm_provider = "groq"
        # Set up hybrid model configuration
        settings.groq_fast_model = "llama-3.1-8b-instant"
        settings.groq_smart_model = "llama-3.3-70b-versatile"
        # Default/Legacy model settings
        settings.groq_model = "llama-3.3-70b-versatile"
        settings.openai_model = "gpt-4"
        settings.openai_embedding_model = "text-embedding-3-large"
        settings.groq_api_key = "test-key"
        settings.langfuse_enabled = False
        
        mock_get_settings.return_value = settings
        yield settings

def test_get_llm_provider_fast_mode(mock_settings):
    """Test that mode='fast' returns the fast model."""
    # We mock the actual provider classes to avoid network calls and focus on factory logic
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        provider = get_llm_provider(mode="fast")
        
        # Verify the correct model was passed to the provider
        # Note: Groq provider uses OpenAI client interface in this codebase
        call_args = MockProvider.call_args[1]
        assert call_args["model"] == "llama-3.1-8b-instant"

def test_get_llm_provider_smart_mode(mock_settings):
    """Test that mode='smart' (default) returns the smart model."""
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        provider = get_llm_provider(mode="smart")
        
        call_args = MockProvider.call_args[1]
        assert call_args["model"] == "llama-3.3-70b-versatile"

def test_helper_functions_use_correct_modes(mock_settings):
    """Test that helper functions call get_llm_provider with correct modes."""
    with patch("app.platform.llm.factory.get_llm_provider") as mock_factory:
        # Test fast helper — passes mode="fast" with explicit defaults
        get_fast_llm_provider()
        call_kwargs = mock_factory.call_args[1]
        assert call_kwargs["mode"] == "fast"

        # Test smart helper — passes mode="smart" with explicit defaults
        get_smart_llm_provider()
        call_kwargs = mock_factory.call_args[1]
        assert call_kwargs["mode"] == "smart"


def test_explicit_model_param(mock_settings):
    """Test that model= explicit param overrides the mode-based default."""
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        get_llm_provider(mode="fast", model="custom-model-override")

        call_args = MockProvider.call_args[1]
        assert call_args["model"] == "custom-model-override"


def test_explicit_timeout_param(mock_settings):
    """Test that timeout= explicit param is forwarded to the provider."""
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        get_llm_provider(timeout=120)

        call_args = MockProvider.call_args[1]
        assert call_args["timeout"] == 120


def test_explicit_api_key_param(mock_settings):
    """Test that api_key= explicit param overrides settings default."""
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        get_llm_provider(api_key="custom-key-override")

        call_args = MockProvider.call_args[1]
        assert call_args["api_key"] == "custom-key-override"


def test_rejects_unknown_kwargs():
    """Test that unknown keyword arguments raise TypeError.

    This is the key safety test: after removing **kwargs, the function
    should reject unknown params at call time rather than silently
    swallowing them. Prevents future WebSocket 403-style bugs.
    """
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        get_llm_provider(nonexistent_param="bad")


def test_helper_rejects_unknown_kwargs():
    """Test that helper functions also reject unknown kwargs."""
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        get_fast_llm_provider(nonexistent_param="bad")

    with pytest.raises(TypeError, match="unexpected keyword argument"):
        get_smart_llm_provider(nonexistent_param="bad")


def test_helper_accepts_provider_param(mock_settings):
    """Test that get_fast_llm_provider(provider=...) works with explicit param."""
    with patch("app.platform.llm.factory.OpenAIProvider") as MockProvider:
        get_fast_llm_provider(provider="groq")

        call_args = MockProvider.call_args[1]
        assert call_args["model"] == "llama-3.1-8b-instant"
