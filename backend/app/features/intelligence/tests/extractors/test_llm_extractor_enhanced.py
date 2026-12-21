import pytest
from unittest.mock import AsyncMock, MagicMock
from app.features.intelligence.models import EntityType
from app.features.intelligence.extractors.llm_extractor import LLMEntityExtractor
from app.platform.llm.protocol import Message, LLMResponse

@pytest.mark.asyncio
async def test_extract_enhanced_entities():
    # Mock LLM provider
    mock_llm = AsyncMock()
    
    # Mock response with new entity types
    mock_response_content = """
    {
        "cities": [{"value": "San Francisco", "confidence": 0.95}],
        "countries": [{"value": "United States", "confidence": 0.98}],
        "products": [{"value": "iPhone 15", "confidence": 0.9}],
        "events": [{"value": "WWDC 2024", "confidence": 0.85}],
        "skills": [{"value": "Python", "confidence": 0.92}],
        "languages": [{"value": "Spanish", "confidence": 0.99}],
        "quantities": [{"value": "10 kg", "confidence": 0.88}]
    }
    """
    
    mock_llm.generate.return_value = LLMResponse(
        content=mock_response_content,
        model="gpt-4",
        total_tokens=100
    )
    
    extractor = LLMEntityExtractor(llm_provider=mock_llm)
    
    text = "I went to San Francisco in the United States to see the iPhone 15 at WWDC 2024. I speak Spanish and code in Python. I bought 10 kg of apples."
    
    entities = await extractor.extract(text)
    
    # Verify extraction count
    assert len(entities) == 7
    
    # Verify specific types and values
    entity_map = {e.entity_type: e.value for e in entities}
    
    assert entity_map[EntityType.CITY] == "San Francisco"
    assert entity_map[EntityType.COUNTRY] == "United States"
    assert entity_map[EntityType.PRODUCT] == "iPhone 15"
    assert entity_map[EntityType.EVENT] == "WWDC 2024"
    assert entity_map[EntityType.SKILL] == "Python"
    assert entity_map[EntityType.LANGUAGE] == "Spanish"
    assert entity_map[EntityType.QUANTITY] == "10 kg"

@pytest.mark.asyncio
async def test_normalization():
    mock_llm = AsyncMock()
    mock_response_content = """
    {
        "cities": [{"value": "new york", "confidence": 0.9}],
        "countries": [{"value": "united kingdom", "confidence": 0.9}]
    }
    """
    mock_llm.generate.return_value = LLMResponse(
        content=mock_response_content,
        model="gpt-4",
        total_tokens=50
    )
    
    extractor = LLMEntityExtractor(llm_provider=mock_llm)
    entities = await extractor.extract("test")
    
    city = next(e for e in entities if e.entity_type == EntityType.CITY)
    country = next(e for e in entities if e.entity_type == EntityType.COUNTRY)
    
    assert city.normalized_value == "New York"
    assert country.normalized_value == "United Kingdom"
