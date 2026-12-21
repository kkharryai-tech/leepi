"""Pydantic schemas for the user-facing agents proxy endpoints."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class AgentSourceType(str, Enum):
    YOUTUBE_URL = "youtube_url"
    WEB_URL = "web_url"
    FILE = "file"
    TEXT = "text"


class AgentSource(BaseModel):
    type: AgentSourceType
    value: str = Field(..., min_length=1)
    label: str = ""


class RunAgentRequest(BaseModel):
    """Request to run an agent — mirrors agent-service AgentRunRequest."""

    sources: list[AgentSource] = Field(..., min_length=1)
    prompt: str = ""
    options: dict[str, Any] = Field(default_factory=dict)
    # FILE sources: frontend sends document_id here; backend resolves to text
    # before forwarding to agent-service.


class RunAgentResponse(BaseModel):
    """Lightweight response — sections + the backend execution_id for tracking."""

    execution_id: str
    sections: list[dict[str, Any]]
    metadata: dict[str, Any] = Field(default_factory=dict)
