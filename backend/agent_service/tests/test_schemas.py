"""Tests for Pydantic schemas — validation, defaults, and serialisation."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from agent_service.schemas import (
    AgentInfo,
    AgentRunRequest,
    AgentRunResponse,
    HealthResponse,
    HistoryResponse,
    InputField,
    InputFieldType,
    RecentSource,
    RunSummary,
    Source,
    SourceType,
)


class TestSourceType:
    def test_enum_values_match_strings(self):
        assert SourceType.YOUTUBE_URL == "youtube_url"
        assert SourceType.WEB_URL == "web_url"
        assert SourceType.FILE == "file"
        assert SourceType.TEXT == "text"

    def test_all_four_types_exist(self):
        assert len(list(SourceType)) == 4


class TestSource:
    def test_valid_youtube_source(self):
        source = Source(type=SourceType.YOUTUBE_URL, value="https://youtube.com/watch?v=abc")
        assert source.type == SourceType.YOUTUBE_URL
        assert source.value == "https://youtube.com/watch?v=abc"
        assert source.label == ""

    def test_label_defaults_to_empty_string(self):
        source = Source(type=SourceType.TEXT, value="hello")
        assert source.label == ""

    def test_label_can_be_set(self):
        source = Source(type=SourceType.TEXT, value="hello", label="My notes")
        assert source.label == "My notes"

    def test_empty_value_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Source(type=SourceType.TEXT, value="")

    def test_all_source_types_accepted(self):
        for stype in SourceType:
            s = Source(type=stype, value="some-value")
            assert s.type == stype

    def test_invalid_type_raises_validation_error(self):
        with pytest.raises(ValidationError):
            Source(type="invalid_type", value="hello")  # type: ignore[arg-type]


class TestAgentRunRequest:
    def test_valid_minimal_request(self):
        req = AgentRunRequest(
            user_id="user-123",
            org_id="org-456",
            sources=[Source(type=SourceType.TEXT, value="hello")],
        )
        assert req.user_id == "user-123"
        assert req.org_id == "org-456"
        assert len(req.sources) == 1
        assert req.prompt == ""
        assert req.options == {}

    def test_empty_sources_raises_validation_error(self):
        with pytest.raises(ValidationError):
            AgentRunRequest(user_id="u", org_id="o", sources=[])

    def test_prompt_and_options_can_be_set(self):
        req = AgentRunRequest(
            user_id="u",
            org_id="o",
            sources=[Source(type=SourceType.TEXT, value="hi")],
            prompt="Make slides for executives",
            options={"audience": "Executives", "slide_count": 12},
        )
        assert req.prompt == "Make slides for executives"
        assert req.options["audience"] == "Executives"
        assert req.options["slide_count"] == 12

    def test_multiple_sources_accepted(self):
        req = AgentRunRequest(
            user_id="u",
            org_id="o",
            sources=[
                Source(type=SourceType.YOUTUBE_URL, value="https://youtu.be/abc12345678"),
                Source(type=SourceType.TEXT, value="Extra notes"),
                Source(type=SourceType.FILE, value="doc-content"),
            ],
        )
        assert len(req.sources) == 3


class TestInputField:
    def test_select_field(self):
        field = InputField(
            key="audience",
            label="Target Audience",
            type=InputFieldType.SELECT,
            options=["General", "Executives", "Technical"],
            default="General",
        )
        assert field.key == "audience"
        assert field.options == ["General", "Executives", "Technical"]
        assert field.required is False
        assert field.default == "General"

    def test_number_field(self):
        field = InputField(
            key="slide_count",
            label="Number of Slides",
            type=InputFieldType.NUMBER,
            default=10,
        )
        assert field.default == 10
        assert field.placeholder == ""

    def test_text_field_with_placeholder(self):
        field = InputField(
            key="focus",
            label="Focus Areas",
            type=InputFieldType.TEXT,
            placeholder="e.g. ROI analysis",
        )
        assert field.placeholder == "e.g. ROI analysis"
        assert field.default is None

    def test_required_field(self):
        field = InputField(
            key="required_field",
            label="Required",
            type=InputFieldType.TEXT,
            required=True,
        )
        assert field.required is True


class TestAgentInfo:
    def test_agent_info_serialization(self):
        info = AgentInfo(
            slug="presentation",
            display_name="Presentation",
            description="Turn any video into slides",
            icon="presentation",
            category="content",
            accepted_sources=[SourceType.YOUTUBE_URL, SourceType.TEXT],
            input_fields=[],
            max_sources=10,
        )
        assert info.slug == "presentation"
        assert info.max_sources == 10
        assert SourceType.YOUTUBE_URL in info.accepted_sources

    def test_max_sources_default(self):
        info = AgentInfo(
            slug="test",
            display_name="Test",
            description="Test agent",
            icon="test",
            category="content",
            accepted_sources=[SourceType.TEXT],
            input_fields=[],
        )
        assert info.max_sources == 10


class TestAgentRunResponse:
    def test_valid_response(self):
        run_id = uuid.uuid4()
        resp = AgentRunResponse(
            run_id=run_id,
            sections=[{"type": "header", "title": "Slide 1", "data": {}}],
            metadata={"slide_count": 1},
        )
        assert resp.run_id == run_id
        assert len(resp.sections) == 1

    def test_metadata_defaults_to_empty_dict(self):
        resp = AgentRunResponse(run_id=uuid.uuid4(), sections=[])
        assert resp.metadata == {}


class TestRunSummary:
    def test_run_summary_without_similarity(self):
        summary = RunSummary(
            run_id=uuid.uuid4(),
            agent_slug="presentation",
            prompt="Make slides about AI",
            options={"audience": "General"},
            sections_count=10,
            sources_count=1,
            created_at=datetime.now(timezone.utc),
        )
        assert summary.similarity_score is None

    def test_run_summary_with_similarity(self):
        summary = RunSummary(
            run_id=uuid.uuid4(),
            agent_slug="presentation",
            prompt="AI presentation",
            options={},
            sections_count=5,
            sources_count=2,
            created_at=datetime.now(timezone.utc),
            similarity_score=0.87,
        )
        assert summary.similarity_score == 0.87


class TestHealthResponse:
    def test_health_response(self):
        resp = HealthResponse(status="ok", agents=["presentation"], db="connected")
        assert resp.status == "ok"
        assert "presentation" in resp.agents
        assert resp.db == "connected"
