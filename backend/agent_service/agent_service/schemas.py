"""Pydantic schemas for the agent service API."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


# ─── Source Types (universal across all agents) ───


class SourceType(str, Enum):
    YOUTUBE_URL = "youtube_url"
    WEB_URL = "web_url"
    FILE = "file"
    TEXT = "text"


class Source(BaseModel):
    type: SourceType
    value: str = Field(..., min_length=1, description="URL, document_id, or raw text")
    label: str = Field(default="", description="Display name (video title, filename)")


# ─── Agent Input Field Schema (drives frontend form rendering) ───


class InputFieldType(str, Enum):
    SELECT = "select"
    NUMBER = "number"
    TEXT = "text"
    TEXTAREA = "textarea"


class InputField(BaseModel):
    key: str
    label: str
    type: InputFieldType
    required: bool = False
    default: str | int | None = None
    options: list[str] = Field(default_factory=list)
    placeholder: str = ""


# ─── Agent Metadata ───


class AgentInfo(BaseModel):
    slug: str
    display_name: str
    description: str
    icon: str
    category: str
    accepted_sources: list[SourceType]
    input_fields: list[InputField]
    max_sources: int = 10


# ─── Request / Response ───


class AgentRunRequest(BaseModel):
    user_id: str
    org_id: str
    sources: list[Source] = Field(..., min_length=1)
    prompt: str = ""
    options: dict[str, Any] = Field(default_factory=dict)


class AgentRunResponse(BaseModel):
    run_id: UUID
    sections: list[dict[str, Any]]
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─── History / Similarity ───


class RunSummary(BaseModel):
    run_id: UUID
    agent_slug: str
    prompt: str
    options: dict[str, Any]
    sections_count: int
    sources_count: int
    created_at: datetime
    similarity_score: float | None = None


class RecentSource(BaseModel):
    type: SourceType
    value: str
    label: str
    last_used_at: datetime
    use_count: int


class HistoryResponse(BaseModel):
    runs: list[RunSummary]
    total: int


class SimilarRunsResponse(BaseModel):
    runs: list[RunSummary]


class RecentSourcesResponse(BaseModel):
    sources: list[RecentSource]


class HealthResponse(BaseModel):
    status: str
    agents: list[str]
    db: str
