"""Tests for user_agents Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.features.agents.user_agents.schemas import (
    AgentSource,
    AgentSourceType,
    RunAgentRequest,
    RunAgentResponse,
)


class TestAgentSourceType:
    def test_youtube_url_value(self):
        assert AgentSourceType.YOUTUBE_URL == "youtube_url"

    def test_web_url_value(self):
        assert AgentSourceType.WEB_URL == "web_url"

    def test_file_value(self):
        assert AgentSourceType.FILE == "file"

    def test_text_value(self):
        assert AgentSourceType.TEXT == "text"


class TestAgentSource:
    def test_valid_youtube_source(self):
        s = AgentSource(type="youtube_url", value="https://youtube.com/watch?v=abc", label="Test video")
        assert s.type == AgentSourceType.YOUTUBE_URL
        assert s.value == "https://youtube.com/watch?v=abc"
        assert s.label == "Test video"

    def test_label_defaults_to_empty_string(self):
        s = AgentSource(type="web_url", value="https://example.com")
        assert s.label == ""

    def test_empty_value_rejected(self):
        with pytest.raises(ValidationError):
            AgentSource(type="text", value="")

    def test_file_source_with_document_id(self):
        s = AgentSource(type="file", value="550e8400-e29b-41d4-a716-446655440000", label="report.pdf")
        assert s.type == AgentSourceType.FILE

    def test_invalid_type_rejected(self):
        with pytest.raises(ValidationError):
            AgentSource(type="unknown_type", value="https://example.com")


class TestRunAgentRequest:
    def test_valid_request_with_sources(self):
        req = RunAgentRequest(
            sources=[{"type": "web_url", "value": "https://example.com"}],
            prompt="Create 10 slides",
            options={"slide_count": 10},
        )
        assert len(req.sources) == 1
        assert req.prompt == "Create 10 slides"
        assert req.options["slide_count"] == 10

    def test_empty_sources_list_rejected(self):
        with pytest.raises(ValidationError):
            RunAgentRequest(sources=[])

    def test_prompt_defaults_to_empty_string(self):
        req = RunAgentRequest(
            sources=[{"type": "text", "value": "some text"}],
        )
        assert req.prompt == ""

    def test_options_defaults_to_empty_dict(self):
        req = RunAgentRequest(
            sources=[{"type": "text", "value": "some text"}],
        )
        assert req.options == {}

    def test_multiple_sources(self):
        req = RunAgentRequest(
            sources=[
                {"type": "youtube_url", "value": "https://youtu.be/abc"},
                {"type": "web_url", "value": "https://example.com"},
            ],
        )
        assert len(req.sources) == 2

    def test_sources_required(self):
        with pytest.raises(ValidationError):
            RunAgentRequest()


class TestRunAgentResponse:
    def test_valid_response(self):
        resp = RunAgentResponse(
            execution_id="exec-123",
            sections=[{"type": "list", "title": "Agenda", "data": []}],
            metadata={"slide_count": 5},
        )
        assert resp.execution_id == "exec-123"
        assert len(resp.sections) == 1
        assert resp.metadata["slide_count"] == 5

    def test_metadata_defaults_to_empty_dict(self):
        resp = RunAgentResponse(
            execution_id="exec-456",
            sections=[],
        )
        assert resp.metadata == {}

    def test_sections_can_be_empty(self):
        resp = RunAgentResponse(execution_id="exec-789", sections=[])
        assert resp.sections == []

    def test_execution_id_required(self):
        with pytest.raises(ValidationError):
            RunAgentResponse(sections=[])
