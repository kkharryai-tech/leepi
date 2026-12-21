"""Tests for generator retry loop with quality verification (Part 4).

Tests OutputQualityVerifier integration into OutputGeneratorAgent.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.features.agents.core.output_verifier import (
    OutputQualityVerifier,
    SectionVerdict,
    VerificationResult,
)


# --- Helpers ---


def _make_section(sid: str, stype: str = "key_value", title: str = "Test", data: dict | None = None) -> dict:
    return {
        "id": sid, "type": stype, "title": title, "order": 1,
        "data": data or {"items": [{"label": "X", "value": "$100"}]},
    }


def _make_bad_section(sid: str) -> dict:
    return _make_section(sid, data={"items": [{"label": "Revenue", "value": "Reported on page 11"}]})


def _good_verification() -> VerificationResult:
    return VerificationResult(
        verdicts=[SectionVerdict("section_1", 5)],
        overall_score=5.0,
        needs_retry=False,
    )


def _bad_verification(retry_instructions: str = "Fix page refs") -> VerificationResult:
    return VerificationResult(
        verdicts=[SectionVerdict("section_1", 1, issues=["Page reference"])],
        overall_score=1.0,
        needs_retry=True,
        retry_instructions=retry_instructions,
        rule_issues={"section_1": ["Page reference: 'Reported on page 11'"]},
    )


def _mock_settings(**overrides) -> MagicMock:
    settings = MagicMock()
    settings.enable_studio_quality_verification = overrides.get("enable_verification", True)
    settings.studio_max_augment_retries = overrides.get("max_retries", 1)
    settings.studio_augment_deficit_threshold = 0.3
    settings.enable_studio_validation = False
    settings.enable_section_images = False
    settings.studio_max_output_tokens_cap = 16384
    settings.studio_default_flashcard_per_section = 5
    settings.studio_default_quiz_per_section = 5
    return settings


# --- Tests ---


class TestRetryLoopInAssemble:
    """Test retry loop in _assemble_from_blueprint."""

    @pytest.mark.asyncio
    async def test_no_verifier_single_call(self) -> None:
        """Without verifier, _generate_llm_sections called once."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(return_value=MagicMock(content="[]"))
        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(enable_verification=True),
            output_verifier=None,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        assert mock_llm.generate.call_count == 1

    @pytest.mark.asyncio
    async def test_verifier_passes_no_retry(self) -> None:
        """Verifier scores 5.0 → no retry."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        good_section = json.dumps([_make_section("section_1")])
        mock_llm.generate = AsyncMock(return_value=MagicMock(content=good_section))

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(return_value=_good_verification())

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        assert mock_llm.generate.call_count == 1
        mock_verifier.verify.assert_called_once()

    @pytest.mark.asyncio
    async def test_verifier_fails_triggers_retry(self) -> None:
        """Verifier scores 1.0 → retries → accepts improved result."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        # First call returns bad data, second call returns good data
        bad_section = json.dumps([_make_bad_section("section_1")])
        good_section = json.dumps([_make_section("section_1")])
        mock_llm.generate = AsyncMock(side_effect=[
            MagicMock(content=bad_section),
            MagicMock(content=good_section),
        ])

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(side_effect=[
            _bad_verification(),
            _good_verification(),
        ])

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(max_retries=1),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        assert mock_llm.generate.call_count == 2
        assert mock_verifier.verify.call_count == 2

    @pytest.mark.asyncio
    async def test_max_retries_exhausted(self) -> None:
        """Max retries exhausted → returns last attempt."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        bad_section = json.dumps([_make_bad_section("section_1")])
        mock_llm.generate = AsyncMock(return_value=MagicMock(content=bad_section))

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(return_value=_bad_verification())

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(max_retries=2),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        # 1 initial + 2 retries = 3 calls
        assert mock_llm.generate.call_count == 3

    @pytest.mark.asyncio
    async def test_verification_disabled(self) -> None:
        """Feature flag disabled → no verification."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(return_value=MagicMock(content="[]"))

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(enable_verification=False),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        mock_verifier.verify.assert_not_called()

    @pytest.mark.asyncio
    async def test_verifier_error_graceful_degradation(self) -> None:
        """Verifier throws → graceful degradation, no crash."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(return_value=MagicMock(content="[]"))

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(side_effect=RuntimeError("verifier crashed"))

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        # Should not crash — returns whatever was generated
        assert "structured_sections" in result

    @pytest.mark.asyncio
    async def test_quality_verification_metadata_in_result(self) -> None:
        """quality_verification metadata appears in result."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        good_section = json.dumps([_make_section("section_1")])
        mock_llm.generate = AsyncMock(return_value=MagicMock(content=good_section))

        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(return_value=_good_verification())

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        result = await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )
        assert "quality_verification" in result
        qv = result["quality_verification"]
        assert qv["overall_score"] == 5.0
        assert qv["attempts"] == 1

    @pytest.mark.asyncio
    async def test_retry_context_injected_into_prompt(self) -> None:
        """retry_context from verifier is passed to _generate_llm_sections."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        bad_section = json.dumps([_make_bad_section("section_1")])
        good_section = json.dumps([_make_section("section_1")])
        mock_llm.generate = AsyncMock(side_effect=[
            MagicMock(content=bad_section),
            MagicMock(content=good_section),
        ])

        retry_text = "Section section_1: Extract actual dollar amounts"
        mock_verifier = AsyncMock(spec=OutputQualityVerifier)
        mock_verifier.verify = AsyncMock(side_effect=[
            _bad_verification(retry_instructions=retry_text),
            _good_verification(),
        ])

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(max_retries=1),
            output_verifier=mock_verifier,
        )

        blueprint = [{"type": "key_value", "title": "Test", "source": "llm"}]
        await agent._assemble_from_blueprint(
            blueprint, {}, "prompt", "test_template", "general", False,
        )

        # Second LLM call should contain retry instructions in the prompt
        assert mock_llm.generate.call_count == 2
        second_call_args = mock_llm.generate.call_args_list[1]
        messages = second_call_args[0][0]
        user_msg = next(m for m in messages if hasattr(m, "role") and m.role == "user")
        assert "QUALITY FEEDBACK" in user_msg.content or retry_text in user_msg.content

    @pytest.mark.asyncio
    async def test_deterministic_sections_not_verified(self) -> None:
        """Data sections (source != 'llm') bypass verification."""
        from app.features.agents.core.generator import OutputGeneratorAgent

        mock_llm = AsyncMock()
        mock_verifier = AsyncMock(spec=OutputQualityVerifier)

        agent = OutputGeneratorAgent(
            llm_provider=mock_llm,
            template_renderer=MagicMock(),
            circuit_breaker=MagicMock(),
            settings=_mock_settings(),
            output_verifier=mock_verifier,
        )

        # Only deterministic sections — no LLM requests
        blueprint = [
            {"type": "key_value", "title": "Test", "source": "state.extractor_output"},
        ]
        result = await agent._assemble_from_blueprint(
            blueprint, {"extractor_output": {"items": []}}, "prompt", "t", "g", False,
        )
        # No LLM sections → no verification
        mock_verifier.verify.assert_not_called()
        mock_llm.generate.assert_not_called()
