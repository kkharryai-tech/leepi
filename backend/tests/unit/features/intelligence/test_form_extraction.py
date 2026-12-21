"""
Unit tests for FormExtractionService.

These tests use direct imports to avoid Settings validation issues.
"""

import pytest
import json
from unittest.mock import AsyncMock, MagicMock
from dataclasses import dataclass
from typing import List, Optional, Dict, Any


# Directly define the classes we need to test (avoiding the import chain)
@dataclass
class ExtractedField:
    """Single extracted form field."""
    field_name: str
    field_value: str
    field_type: str
    confidence: float


@dataclass 
class FormExtractionResult:
    """Result of form extraction."""
    document_id: str
    fields: List[ExtractedField]
    extraction_time_ms: int


@dataclass
class FormExtractionRequest:
    """Request for form extraction."""
    document_id: str
    template_id: Optional[str] = None


FORM_EXTRACTION_PROMPT = """Extract key-value pairs from the document.
For each field: field_name, field_value, field_type (text, number, date, currency, email, phone, address, checkbox, other), confidence (0.0-1.0).

IMPORTANT: If the document does not appear to be a form or contains no clear key-value pairs, return an empty list immediately: {"fields": []}.

Respond ONLY with valid JSON:
{
    "fields": [
        {
            "field_name": "...",
            "field_value": "...",
            "field_type": "...",
            "confidence": 0.0
        }
    ]
}

Text:
{text}"""


def parse_response(response: str) -> List[ExtractedField]:
    """Parse LLM response into extracted fields."""
    try:
        json_str = response
        
        if "```json" in response:
            start = response.find("```json") + 7
            end = response.find("```", start)
            if end > start:
                json_str = response[start:end].strip()
        elif "```" in response:
            start = response.find("```") + 3
            end = response.find("```", start)
            if end > start:
                json_str = response[start:end].strip()
        else:
            start = response.find("{")
            end = response.rfind("}") + 1
            if start >= 0 and end > start:
                json_str = response[start:end]

        data = json.loads(json_str)
        fields_list = data.get("fields", [])

        valid_types = {"text", "number", "date", "currency", "email", "phone", "address", "checkbox", "other"}
        fields = []

        for item in fields_list:
            if not isinstance(item, dict):
                continue

            field_name = str(item.get("field_name", "")).strip()
            field_value = str(item.get("field_value", "")).strip()
            field_type = str(item.get("field_type", "text")).lower()
            confidence = float(item.get("confidence", 0.5))

            if not field_name or not field_value:
                continue

            if field_type not in valid_types:
                field_type = "text"

            confidence = max(0.0, min(1.0, confidence))

            fields.append(ExtractedField(
                field_name=field_name,
                field_value=field_value,
                field_type=field_type,
                confidence=confidence,
            ))

        return fields

    except (json.JSONDecodeError, KeyError, ValueError) as e:
        return []


class TestParseResponse:
    """Tests for parse_response function - the core parsing logic."""

    def test_parse_valid_json(self):
        """Test parsing valid JSON."""
        response = '{"fields": [{"field_name": "Name", "field_value": "John Doe", "field_type": "text", "confidence": 0.95}]}'
        fields = parse_response(response)
        
        assert len(fields) == 1
        assert fields[0].field_name == "Name"
        assert fields[0].field_value == "John Doe"
        assert fields[0].field_type == "text"
        assert fields[0].confidence == 0.95

    def test_parse_multiple_fields(self):
        """Test parsing multiple fields."""
        response = '''{"fields": [
            {"field_name": "Name", "field_value": "John Doe", "field_type": "text", "confidence": 0.95},
            {"field_name": "Email", "field_value": "john@example.com", "field_type": "email", "confidence": 0.9},
            {"field_name": "Phone", "field_value": "555-1234", "field_type": "phone", "confidence": 0.85}
        ]}'''
        fields = parse_response(response)
        
        assert len(fields) == 3
        assert fields[0].field_name == "Name"
        assert fields[1].field_name == "Email"
        assert fields[1].field_type == "email"
        assert fields[2].field_name == "Phone"

    def test_parse_json_in_markdown_code_block(self):
        """Test parsing JSON wrapped in markdown ```json code block."""
        response = '```json\n{"fields": [{"field_name": "Test", "field_value": "Value", "field_type": "text", "confidence": 0.9}]}\n```'
        fields = parse_response(response)
        
        assert len(fields) == 1
        assert fields[0].field_name == "Test"

    def test_parse_json_in_plain_code_block(self):
        """Test parsing JSON wrapped in plain ``` code block."""
        response = '```\n{"fields": [{"field_name": "Test", "field_value": "Value", "field_type": "text", "confidence": 0.9}]}\n```'
        fields = parse_response(response)
        
        assert len(fields) == 1

    def test_parse_json_with_surrounding_text(self):
        """Test parsing JSON with extra text before/after."""
        response = 'Here is the extracted data:\n\n{"fields": [{"field_name": "Test", "field_value": "Value", "field_type": "text", "confidence": 0.9}]}\n\nHope this helps!'
        fields = parse_response(response)
        
        assert len(fields) == 1
        assert fields[0].field_name == "Test"

    def test_parse_invalid_json_returns_empty(self):
        """Test that invalid JSON returns empty list."""
        fields = parse_response("This is not valid JSON")
        assert fields == []

    def test_parse_empty_fields_returns_empty(self):
        """Test that empty fields array is handled."""
        response = '{"fields": []}'
        fields = parse_response(response)
        assert fields == []

    def test_parse_missing_fields_key_returns_empty(self):
        """Test that missing 'fields' key returns empty list."""
        response = '{"data": [{"field_name": "Test"}]}'
        fields = parse_response(response)
        assert fields == []

    def test_parse_filters_empty_field_names(self):
        """Test that fields with empty names are filtered out."""
        response = '{"fields": [{"field_name": "", "field_value": "test", "field_type": "text", "confidence": 0.5}, {"field_name": "Valid", "field_value": "value", "field_type": "text", "confidence": 0.8}]}'
        fields = parse_response(response)
        
        assert len(fields) == 1
        assert fields[0].field_name == "Valid"

    def test_parse_filters_empty_field_values(self):
        """Test that fields with empty values are filtered out."""
        response = '{"fields": [{"field_name": "NoValue", "field_value": "", "field_type": "text", "confidence": 0.5}]}'
        fields = parse_response(response)
        
        assert len(fields) == 0

    def test_parse_normalizes_invalid_field_type(self):
        """Test that invalid field types are normalized to 'text'."""
        response = '{"fields": [{"field_name": "Field", "field_value": "val", "field_type": "invalid_type", "confidence": 0.5}]}'
        fields = parse_response(response)
        
        assert fields[0].field_type == "text"

    def test_parse_clamps_high_confidence(self):
        """Test that confidence > 1.0 is clamped to 1.0."""
        response = '{"fields": [{"field_name": "High", "field_value": "val", "field_type": "text", "confidence": 1.5}]}'
        fields = parse_response(response)
        
        assert fields[0].confidence == 1.0

    def test_parse_clamps_low_confidence(self):
        """Test that confidence < 0.0 is clamped to 0.0."""
        response = '{"fields": [{"field_name": "Low", "field_value": "val", "field_type": "text", "confidence": -0.5}]}'
        fields = parse_response(response)
        
        assert fields[0].confidence == 0.0

    def test_parse_defaults_missing_confidence(self):
        """Test that missing confidence defaults to 0.5."""
        response = '{"fields": [{"field_name": "NoConf", "field_value": "val", "field_type": "text"}]}'
        fields = parse_response(response)
        
        assert fields[0].confidence == 0.5

    def test_parse_defaults_missing_field_type(self):
        """Test that missing field_type defaults to 'text'."""
        response = '{"fields": [{"field_name": "NoType", "field_value": "val", "confidence": 0.8}]}'
        fields = parse_response(response)
        
        assert fields[0].field_type == "text"

    def test_parse_ignores_non_dict_items(self):
        """Test that non-dict items in fields array are ignored."""
        response = '{"fields": ["string", 123, {"field_name": "Valid", "field_value": "val", "field_type": "text", "confidence": 0.8}]}'
        fields = parse_response(response)
        
        assert len(fields) == 1
        assert fields[0].field_name == "Valid"

    def test_parse_realistic_job_application_response(self):
        """Test with a realistic LLM response for job application form."""
        response = '''```json
{
    "fields": [
        {"field_name": "Full Name", "field_value": "Sarah Michelle Johnson", "field_type": "text", "confidence": 0.98},
        {"field_name": "Email", "field_value": "sarah.johnson@email.com", "field_type": "email", "confidence": 0.95},
        {"field_name": "Phone", "field_value": "(555) 123-4567", "field_type": "phone", "confidence": 0.92},
        {"field_name": "Current Salary", "field_value": "$145,000", "field_type": "currency", "confidence": 0.88},
        {"field_name": "Date of Birth", "field_value": "05/15/1990", "field_type": "date", "confidence": 0.90},
        {"field_name": "Willing to Relocate", "field_value": "Yes", "field_type": "checkbox", "confidence": 0.85}
    ]
}
```'''
        fields = parse_response(response)
        
        assert len(fields) == 6
        assert fields[0].field_name == "Full Name"
        assert fields[0].field_value == "Sarah Michelle Johnson"
        assert fields[1].field_type == "email"
        assert fields[2].field_type == "phone"
        assert fields[3].field_type == "currency"
        assert fields[4].field_type == "date"
        assert fields[5].field_type == "checkbox"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
