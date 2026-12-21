"""Tests for OutputQualityVerifier (Part 3).

Tests the 3-layer quality cascade: L1 regex, L2 density, L3 LLM judge.
"""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.features.agents.core.output_verifier import (
    OutputQualityVerifier,
    SectionVerdict,
    VerificationResult,
    _PAGE_REF_PATTERNS,
    _PLACEHOLDER_PATTERN,
    _VAGUE_REF_PATTERN,
)


# --- Helpers ---


def _section(
    sid: str = "section_1",
    stype: str = "key_value",
    title: str = "Test Section",
    data: dict | None = None,
) -> dict:
    """Build a section dict for testing."""
    return {
        "id": sid,
        "type": stype,
        "title": title,
        "order": 1,
        "data": data or {},
    }


def _kv_section(items: list[dict], sid: str = "section_1") -> dict:
    return _section(sid=sid, stype="key_value", data={"items": items})


def _table_section(headers: list[str], rows: list[list], sid: str = "section_1") -> dict:
    return _section(sid=sid, stype="table", data={"headers": headers, "rows": rows})


def _text_section(content: str, title: str = "Summary", sid: str = "section_1") -> dict:
    return _section(sid=sid, stype="text", title=title, data={"content": content})


def _metric_section(value: str, label: str = "Total", sid: str = "section_1") -> dict:
    return _section(sid=sid, stype="metric", data={"value": value, "label": label})


# --- L1: Page Reference Detection ---


class TestL1PageReferences:
    """L1 regex catches page references in section values."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_reported_on_page(self) -> None:
        sections = [_kv_section([{"label": "Revenue", "value": "Reported on page 11"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Page reference" in i for i in issues["section_1"])

    def test_see_page(self) -> None:
        sections = [_kv_section([{"label": "Details", "value": "See page 5 for details"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Page reference" in i for i in issues["section_1"])

    def test_shown_in_box(self) -> None:
        sections = [_kv_section([{"label": "Data", "value": "Shown in Box 4A"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_refer_to_page(self) -> None:
        sections = [_kv_section([{"label": "Info", "value": "Refer to page 3"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_found_on_page(self) -> None:
        sections = [_kv_section([{"label": "Amount", "value": "Found on page 22"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_listed_on_page(self) -> None:
        sections = [_kv_section([{"label": "Items", "value": "Listed on page 7"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_as_shown_on_page(self) -> None:
        sections = [_kv_section([{"label": "Rate", "value": "As shown on page 14"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_page_ref_in_table_cell(self) -> None:
        sections = [_table_section(["Name", "Value"], [["Revenue", "See page 3"]])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_page_ref_in_metric(self) -> None:
        sections = [_metric_section("Reported on page 11")]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_page_ref_case_insensitive(self) -> None:
        sections = [_kv_section([{"label": "X", "value": "REPORTED ON PAGE 5"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues


# --- L1: Placeholder Detection ---


class TestL1Placeholders:
    """L1 regex catches placeholder values."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    @pytest.mark.parametrize("placeholder", [
        "N/A", "n/a", "NA", "TBD", "tbd",
        "To be determined", "Not specified", "Not available",
        "Various", "Multiple", "Unknown", "Pending",
        "\u2014",  # em-dash
        "-",
    ])
    def test_placeholder_detected(self, placeholder: str) -> None:
        sections = [_kv_section([{"label": "Field", "value": placeholder}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Placeholder" in i for i in issues["section_1"])

    def test_real_value_not_flagged(self) -> None:
        sections = [_kv_section([{"label": "Revenue", "value": "$4,231.50"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" not in issues


# --- L1: Vague References ---


class TestL1VagueReferences:
    """L1 regex catches vague document references."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_see_the_document(self) -> None:
        sections = [_kv_section([{"label": "Info", "value": "See the document"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Vague reference" in i for i in issues["section_1"])

    def test_according_to_report(self) -> None:
        sections = [_kv_section([{"label": "Info", "value": "According to the report"}])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_long_text_with_vague_ref_not_flagged(self) -> None:
        """Vague ref in long text (>60 chars) is not flagged — it's likely narrative."""
        long_val = "According to the report, the company achieved significant milestones across all departments"
        sections = [_kv_section([{"label": "Summary", "value": long_val}])]
        issues = self.verifier._check_anti_patterns(sections)
        # Should NOT be flagged because len > 60
        vague_issues = [i for i in issues.get("section_1", []) if "Vague reference" in i]
        assert len(vague_issues) == 0


# --- L1: Empty Data Checks ---


class TestL1EmptyData:
    """L1 catches empty tables, charts, key_value sections."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_empty_table(self) -> None:
        sections = [_section(stype="table", data={"headers": ["A", "B"], "rows": []})]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Empty table" in i for i in issues["section_1"])

    def test_empty_key_value(self) -> None:
        sections = [_section(stype="key_value", data={"items": []})]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Empty key_value" in i for i in issues["section_1"])

    def test_chart_single_point(self) -> None:
        sections = [_section(stype="chart_bar", data={"series": [{"name": "Q1", "value": 10}]})]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues
        assert any("Chart with <=1" in i for i in issues["section_1"])

    def test_pie_chart_single_slice(self) -> None:
        sections = [_section(stype="chart_pie", data={"slices": [{"name": "A", "value": 100}]})]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" in issues

    def test_nonempty_table_passes(self) -> None:
        sections = [_table_section(["A", "B"], [["v1", "v2"]])]
        issues = self.verifier._check_anti_patterns(sections)
        assert "section_1" not in issues


# --- L1: Clean Data ---


class TestL1CleanData:
    """L1 passes clean, high-quality sections."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_clean_kv(self) -> None:
        sections = [_kv_section([
            {"label": "Revenue", "value": "$4.2M"},
            {"label": "Employees", "value": "1,250"},
        ])]
        issues = self.verifier._check_anti_patterns(sections)
        assert len(issues) == 0

    def test_clean_table(self) -> None:
        sections = [_table_section(
            ["Item", "Amount"],
            [["Widget A", "$250.00"], ["Service B", "$500.00"]],
        )]
        issues = self.verifier._check_anti_patterns(sections)
        assert len(issues) == 0

    def test_clean_text(self) -> None:
        sections = [_text_section("The company reported revenue of $4.2M in Q3 2025.")]
        issues = self.verifier._check_anti_patterns(sections)
        assert len(issues) == 0

    def test_non_dict_data_skipped(self) -> None:
        sections = [_section(data="not a dict")]  # type: ignore
        issues = self.verifier._check_anti_patterns(sections)
        assert len(issues) == 0


# --- L2: Information Density ---


class TestL2Density:
    """L2 catches low-quality content patterns."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_title_repeated_as_content(self) -> None:
        sections = [_text_section(content="Financial Summary", title="Financial Summary")]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" in issues
        assert any("title repeated" in i for i in issues["section_1"])

    def test_title_repeated_with_trailing_dot(self) -> None:
        sections = [_text_section(content="Financial Summary.", title="Financial Summary")]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" in issues

    def test_short_kv_values(self) -> None:
        sections = [_kv_section([
            {"label": "Name", "value": "A"},
            {"label": "Type", "value": "B"},
        ])]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" in issues
        assert any("very short values" in i for i in issues["section_1"])

    def test_normal_kv_values_pass(self) -> None:
        sections = [_kv_section([
            {"label": "Name", "value": "Jane Doe"},
            {"label": "Amount", "value": "$1,234.56"},
        ])]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" not in issues

    def test_mostly_empty_table(self) -> None:
        sections = [_table_section(
            ["A", "B", "C"],
            [["val", "", ""], ["", "", ""], ["x", "", ""]],
        )]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" in issues
        assert any(">50% empty cells" in i for i in issues["section_1"])

    def test_full_table_passes(self) -> None:
        sections = [_table_section(
            ["A", "B"],
            [["v1", "v2"], ["v3", "v4"]],
        )]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" not in issues

    def test_header_title_repeated(self) -> None:
        sections = [_section(
            stype="header", title="Overview", data={"content": "Overview"},
        )]
        issues = self.verifier._check_info_density(sections)
        assert "section_1" in issues


# --- L3: LLM Judge ---


class TestL3LLMJudge:
    """L3 LLM judge with mocked LLM provider."""

    def setup_method(self) -> None:
        self.mock_llm = AsyncMock()
        self.verifier = OutputQualityVerifier(llm_provider=self.mock_llm, judge_timeout=5)

    @pytest.mark.asyncio
    async def test_judge_parses_response(self) -> None:
        judge_response = MagicMock()
        judge_response.content = json.dumps({
            "scores": [
                {"id": "section_1", "score": 4, "issue": "minor gap", "fix": "add detail"},
                {"id": "section_2", "score": 2, "issue": "vague", "fix": "extract values"},
            ]
        })
        self.mock_llm.generate = AsyncMock(return_value=judge_response)

        sections = [
            _kv_section([{"label": "X", "value": "See the document"}], sid="section_1"),
            _kv_section([{"label": "Y", "value": "Some data"}], sid="section_2"),
        ]
        rule_issues = {"section_1": ["Vague reference: 'See the document'"]}

        result = await self.verifier._llm_quality_judge(sections, "source text", rule_issues)
        assert len(result.verdicts) == 2
        s1 = next(v for v in result.verdicts if v.section_id == "section_1")
        assert s1.score == 4

    @pytest.mark.asyncio
    async def test_judge_timeout_graceful_degradation(self) -> None:
        async def slow_generate(*args, **kwargs):
            await asyncio.sleep(10)

        self.mock_llm.generate = slow_generate
        self.verifier._judge_timeout = 0.1

        sections = [_kv_section([{"label": "X", "value": "See the document"}])]
        rule_issues = {"section_1": ["Vague reference: 'See the document'"]}

        result = await self.verifier._llm_quality_judge(sections, "ctx", rule_issues)
        # Falls back to rule-based result
        assert len(result.verdicts) == 1

    @pytest.mark.asyncio
    async def test_judge_error_graceful_degradation(self) -> None:
        self.mock_llm.generate = AsyncMock(side_effect=RuntimeError("LLM down"))

        sections = [_kv_section([{"label": "X", "value": "See the document"}])]
        rule_issues = {"section_1": ["Vague reference: 'See the document'"]}

        result = await self.verifier._llm_quality_judge(sections, "ctx", rule_issues)
        assert len(result.verdicts) == 1

    @pytest.mark.asyncio
    async def test_judge_bad_json_graceful(self) -> None:
        judge_response = MagicMock()
        judge_response.content = "This is not JSON at all!"
        self.mock_llm.generate = AsyncMock(return_value=judge_response)

        sections = [_kv_section([{"label": "X", "value": "data"}], sid="section_1")]
        rule_issues = {"section_1": ["some issue"]}

        result = await self.verifier._llm_quality_judge(sections, "ctx", rule_issues)
        # Falls back — section_1 has issues so score = 2
        assert len(result.verdicts) == 1
        assert result.verdicts[0].score == 2

    @pytest.mark.asyncio
    async def test_judge_fills_unjudged_sections(self) -> None:
        judge_response = MagicMock()
        judge_response.content = json.dumps({
            "scores": [{"id": "section_1", "score": 5}]
        })
        self.mock_llm.generate = AsyncMock(return_value=judge_response)

        sections = [
            _kv_section([{"label": "A", "value": "good"}], sid="section_1"),
            _kv_section([{"label": "B", "value": "also good"}], sid="section_2"),
        ]
        rule_issues = {"section_1": ["minor issue"]}

        result = await self.verifier._llm_quality_judge(sections, "ctx", rule_issues)
        assert len(result.verdicts) == 2
        s2 = next(v for v in result.verdicts if v.section_id == "section_2")
        assert s2.score == 4  # No issues → score 4


# --- Integration: verify() ---


class TestVerifyIntegration:
    """Integration tests for the full verify() method."""

    @pytest.mark.asyncio
    async def test_empty_sections(self) -> None:
        verifier = OutputQualityVerifier()
        result = await verifier.verify([], "context")
        assert result.overall_score == 5.0
        assert not result.needs_retry

    @pytest.mark.asyncio
    async def test_clean_sections_pass(self) -> None:
        verifier = OutputQualityVerifier()
        sections = [
            _kv_section([
                {"label": "Revenue", "value": "$4.2M"},
                {"label": "Profit", "value": "$1.1M"},
            ]),
            _table_section(["Item", "Amount"], [["Widget", "$250"], ["Service", "$500"]]),
        ]
        result = await verifier.verify(sections, "source context")
        assert result.overall_score == 5.0
        assert not result.needs_retry
        assert len(result.verdicts) == 2

    @pytest.mark.asyncio
    async def test_page_references_trigger_retry(self) -> None:
        verifier = OutputQualityVerifier()
        sections = [
            _kv_section([
                {"label": "Gain", "value": "Reported on page 11"},
                {"label": "Loss", "value": "See page 5"},
            ]),
        ]
        result = await verifier.verify(sections, "source context")
        assert result.needs_retry is True
        assert result.overall_score <= 2.0
        assert len(result.rule_issues) > 0

    @pytest.mark.asyncio
    async def test_placeholders_trigger_retry(self) -> None:
        verifier = OutputQualityVerifier(min_score=2.5)
        sections = [
            _kv_section([
                {"label": "Revenue", "value": "N/A"},
                {"label": "Profit", "value": "TBD"},
            ]),
        ]
        result = await verifier.verify(sections, "ctx")
        assert result.needs_retry is True

    @pytest.mark.asyncio
    async def test_critical_issues_skip_llm(self) -> None:
        """Page references are critical — LLM judge is NOT called."""
        mock_llm = AsyncMock()
        verifier = OutputQualityVerifier(llm_provider=mock_llm)
        sections = [_kv_section([{"label": "X", "value": "See page 3"}])]

        result = await verifier.verify(sections, "ctx")
        assert result.needs_retry is True
        mock_llm.generate.assert_not_called()

    @pytest.mark.asyncio
    async def test_minor_issues_call_llm(self) -> None:
        """Non-critical issues (vague refs) DO trigger LLM judge."""
        judge_response = MagicMock()
        judge_response.content = json.dumps({
            "scores": [{"id": "section_1", "score": 3, "fix": "be specific"}]
        })
        mock_llm = AsyncMock()
        mock_llm.generate = AsyncMock(return_value=judge_response)
        verifier = OutputQualityVerifier(llm_provider=mock_llm)

        sections = [_kv_section([{"label": "Info", "value": "See the document"}])]
        result = await verifier.verify(sections, "ctx")
        mock_llm.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_no_llm_provider_uses_rules_only(self) -> None:
        verifier = OutputQualityVerifier(llm_provider=None)
        # Vague ref (non-critical) — without LLM, falls back to rule-based scoring
        sections = [_kv_section([{"label": "Info", "value": "See the document"}])]
        result = await verifier.verify(sections, "ctx")
        # Rule-based: vague ref is "other issue" → score 3
        assert len(result.verdicts) == 1
        assert result.verdicts[0].score == 3

    @pytest.mark.asyncio
    async def test_retry_instructions_contain_specifics(self) -> None:
        verifier = OutputQualityVerifier()
        sections = [
            _kv_section([{"label": "Gain", "value": "Reported on page 11"}], sid="s1"),
            _kv_section([{"label": "Revenue", "value": "$4.2M"}], sid="s2"),
        ]
        result = await verifier.verify(sections, "ctx")
        assert result.needs_retry is True
        assert "s1" in result.retry_instructions
        assert "Page reference" in result.retry_instructions

    @pytest.mark.asyncio
    async def test_mixed_good_and_bad_sections(self) -> None:
        verifier = OutputQualityVerifier()
        sections = [
            _kv_section([{"label": "Revenue", "value": "$4.2M"}], sid="good"),
            _kv_section([{"label": "Loss", "value": "See page 5"}], sid="bad"),
        ]
        result = await verifier.verify(sections, "ctx")
        assert result.needs_retry is True
        good_v = next(v for v in result.verdicts if v.section_id == "good")
        bad_v = next(v for v in result.verdicts if v.section_id == "bad")
        assert good_v.score >= 4
        assert bad_v.score <= 1


# --- Extract Checkable Values ---


class TestExtractCheckableValues:
    """Test _extract_checkable_values for all section types."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_key_value(self) -> None:
        vals = self.verifier._extract_checkable_values(
            "key_value", {"items": [{"label": "A", "value": "V1"}, {"label": "B", "value": "V2"}]}
        )
        assert vals == ["V1", "V2"]

    def test_table(self) -> None:
        vals = self.verifier._extract_checkable_values(
            "table", {"headers": ["H"], "rows": [["c1", "c2"], ["c3", "c4"]]}
        )
        assert vals == ["c1", "c2", "c3", "c4"]

    def test_metric(self) -> None:
        vals = self.verifier._extract_checkable_values("metric", {"value": "95%", "label": "Rate"})
        assert vals == ["95%"]

    def test_text(self) -> None:
        vals = self.verifier._extract_checkable_values("text", {"content": "Hello world"})
        assert vals == ["Hello world"]

    def test_alert(self) -> None:
        vals = self.verifier._extract_checkable_values("alert", {"message": "Warning!"})
        assert vals == ["Warning!"]

    def test_list_with_dicts(self) -> None:
        vals = self.verifier._extract_checkable_values(
            "list", {"items": [{"text": "Item 1"}, {"text": "Item 2"}]}
        )
        assert vals == ["Item 1", "Item 2"]

    def test_list_with_strings(self) -> None:
        vals = self.verifier._extract_checkable_values(
            "list", {"items": ["Str 1", "Str 2"]}
        )
        assert vals == ["Str 1", "Str 2"]

    def test_unknown_type_returns_empty(self) -> None:
        vals = self.verifier._extract_checkable_values("unknown_type", {"x": 1})
        assert vals == []


# --- Compute Result ---


class TestComputeResult:
    """Test _compute_result scoring logic."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier(min_score=2.5)

    def test_all_score_5_no_retry(self) -> None:
        verdicts = [SectionVerdict("s1", 5), SectionVerdict("s2", 5)]
        result = self.verifier._compute_result(verdicts, {})
        assert result.overall_score == 5.0
        assert not result.needs_retry

    def test_score_1_triggers_retry(self) -> None:
        verdicts = [SectionVerdict("s1", 5), SectionVerdict("s2", 1)]
        result = self.verifier._compute_result(verdicts, {})
        assert result.needs_retry is True

    def test_low_average_triggers_retry(self) -> None:
        verdicts = [SectionVerdict("s1", 2), SectionVerdict("s2", 2)]
        result = self.verifier._compute_result(verdicts, {})
        assert result.overall_score == 2.0
        assert result.needs_retry is True

    def test_empty_verdicts(self) -> None:
        result = self.verifier._compute_result([], {})
        assert result.overall_score == 5.0
        assert not result.needs_retry

    def test_retry_instructions_from_hints(self) -> None:
        verdicts = [
            SectionVerdict("s1", 1, issues=["Page reference: 'See page 3'"], improvement_hint="Extract actual values"),
            SectionVerdict("s2", 5),
        ]
        result = self.verifier._compute_result(verdicts, {})
        assert "s1" in result.retry_instructions
        assert "Extract actual values" in result.retry_instructions

    def test_retry_instructions_from_issues_when_no_hint(self) -> None:
        verdicts = [
            SectionVerdict("s1", 2, issues=["Placeholder: 'N/A'"]),
        ]
        result = self.verifier._compute_result(verdicts, {})
        assert "Placeholder" in result.retry_instructions


# --- Build Result From Rules ---


class TestBuildResultFromRules:
    """Test _build_result_from_rules scoring tiers."""

    def setup_method(self) -> None:
        self.verifier = OutputQualityVerifier()

    def test_page_ref_gets_score_1(self) -> None:
        sections = [_section(sid="s1")]
        issues = {"s1": ["Page reference: 'See page 5'"]}
        result = self.verifier._build_result_from_rules(sections, issues)
        assert result.verdicts[0].score == 1

    def test_empty_gets_score_1(self) -> None:
        sections = [_section(sid="s1")]
        issues = {"s1": ["Empty table (0 rows)"]}
        result = self.verifier._build_result_from_rules(sections, issues)
        assert result.verdicts[0].score == 1

    def test_placeholder_gets_score_2(self) -> None:
        sections = [_section(sid="s1")]
        issues = {"s1": ["Placeholder: 'N/A'"]}
        result = self.verifier._build_result_from_rules(sections, issues)
        assert result.verdicts[0].score == 2

    def test_other_issue_gets_score_3(self) -> None:
        sections = [_section(sid="s1")]
        issues = {"s1": ["Key-value items have very short values (avg 1 chars)"]}
        result = self.verifier._build_result_from_rules(sections, issues)
        assert result.verdicts[0].score == 3

    def test_no_issues_gets_score_4(self) -> None:
        sections = [_section(sid="s1")]
        result = self.verifier._build_result_from_rules(sections, {})
        assert result.verdicts[0].score == 4


# --- Regex Pattern Unit Tests ---


class TestRegexPatterns:
    """Direct tests on compiled regex patterns."""

    def test_page_ref_patterns_count(self) -> None:
        assert len(_PAGE_REF_PATTERNS) == 7

    def test_placeholder_matches(self) -> None:
        assert _PLACEHOLDER_PATTERN.match("N/A")
        assert _PLACEHOLDER_PATTERN.match("TBD")
        assert _PLACEHOLDER_PATTERN.match("n/a")
        assert _PLACEHOLDER_PATTERN.match("-")
        assert _PLACEHOLDER_PATTERN.match("\u2014")  # em-dash

    def test_placeholder_rejects_real_values(self) -> None:
        assert _PLACEHOLDER_PATTERN.match("$4,231.50") is None
        assert _PLACEHOLDER_PATTERN.match("Jane Doe") is None
        assert _PLACEHOLDER_PATTERN.match("2025-01-15") is None

    def test_vague_ref_matches(self) -> None:
        assert _VAGUE_REF_PATTERN.search("See the document")
        assert _VAGUE_REF_PATTERN.search("refer to the report")
        assert _VAGUE_REF_PATTERN.search("as per the filing")

    def test_vague_ref_rejects(self) -> None:
        assert _VAGUE_REF_PATTERN.search("Revenue was $4.2M") is None
        assert _VAGUE_REF_PATTERN.search("The company grew 23%") is None
