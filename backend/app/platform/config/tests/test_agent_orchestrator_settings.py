"""Tests for Agent Orchestrator configuration settings extraction.

Validates that all 5 previously-hardcoded orchestrator config values
are now exposed as Settings fields with correct defaults, env var
override support, and validation bounds.
"""

import pytest
from pydantic import ValidationError


class TestAgentOrchestratorSettingsDefaults:
    """Verify all 5 settings have defaults matching previous hardcoded values."""

    def test_circuit_breaker_failure_threshold_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_circuit_breaker_failure_threshold == 3

    def test_circuit_breaker_recovery_seconds_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_circuit_breaker_recovery_seconds == 60

    def test_workflow_step_timeout_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_step_timeout == 30

    def test_workflow_timeout_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_timeout == 120

    def test_workflow_max_branch_depth_default(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_max_branch_depth == 20


class TestAgentOrchestratorSettingsEnvOverride:
    """Verify settings can be overridden via environment variables."""

    def test_circuit_breaker_failure_threshold_override(self, monkeypatch):
        monkeypatch.setenv("AGENT_CIRCUIT_BREAKER_FAILURE_THRESHOLD", "5")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_circuit_breaker_failure_threshold == 5

    def test_circuit_breaker_recovery_seconds_override(self, monkeypatch):
        monkeypatch.setenv("AGENT_CIRCUIT_BREAKER_RECOVERY_SECONDS", "120")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_circuit_breaker_recovery_seconds == 120

    def test_workflow_step_timeout_override(self, monkeypatch):
        monkeypatch.setenv("AGENT_WORKFLOW_STEP_TIMEOUT", "60")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_step_timeout == 60

    def test_workflow_timeout_override(self, monkeypatch):
        monkeypatch.setenv("AGENT_WORKFLOW_TIMEOUT", "300")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_timeout == 300

    def test_workflow_max_branch_depth_override(self, monkeypatch):
        monkeypatch.setenv("AGENT_WORKFLOW_MAX_BRANCH_DEPTH", "50")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.agent_workflow_max_branch_depth == 50


class TestAgentOrchestratorSettingsValidation:
    """Verify validation bounds reject invalid values."""

    def test_failure_threshold_below_min_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_circuit_breaker_failure_threshold=0)

    def test_failure_threshold_above_max_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_circuit_breaker_failure_threshold=51)

    def test_recovery_seconds_below_min_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_circuit_breaker_recovery_seconds=0)

    def test_recovery_seconds_above_max_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_circuit_breaker_recovery_seconds=601)

    def test_step_timeout_below_min_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_step_timeout=0)

    def test_step_timeout_above_max_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_step_timeout=301)

    def test_workflow_timeout_below_min_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_timeout=0)

    def test_workflow_timeout_above_max_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_timeout=3601)

    def test_max_branch_depth_below_min_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_max_branch_depth=0)

    def test_max_branch_depth_above_max_raises(self):
        from app.platform.config.settings import Settings
        with pytest.raises(ValidationError):
            Settings(agent_workflow_max_branch_depth=101)


class TestMetadataAwareGenerationFlag:
    """Verify the metadata-aware generation feature flag."""

    def test_metadata_aware_generation_default_enabled(self):
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.enable_metadata_aware_generation is True

    def test_metadata_aware_generation_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("ENABLE_METADATA_AWARE_GENERATION", "false")
        from app.platform.config.settings import Settings
        s = Settings()
        assert s.enable_metadata_aware_generation is False
