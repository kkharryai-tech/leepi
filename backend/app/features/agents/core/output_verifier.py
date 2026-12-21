"""Output quality verifier for structured JSON sections.

3-layer cascade:
  L1: Regex anti-pattern detection (~0ms, $0)
  L2: Information density heuristics (~5ms, $0)
  L3: LLM quality judge (~200ms, ~$0.00005/call, only when L1/L2 flag issues)

Pattern: follows SummaryGroundingService (intelligence/summary_grounding.py).
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Optional

logger = logging.getLogger(__name__)


# --- L1: Compiled regex patterns (module-level for performance) ---

_PAGE_REF_PATTERNS: list[re.Pattern] = [
    re.compile(r"(?i)reported\s+on\s+page\s+\d+"),
    re.compile(r"(?i)see\s+page\s+\d+"),
    re.compile(r"(?i)shown\s+in\s+(?:box|table|figure|section)\s+\w+"),
    re.compile(r"(?i)refer\s+to\s+(?:page|section|appendix)\s+"),
    re.compile(r"(?i)found\s+on\s+page\s+\d+"),
    re.compile(r"(?i)(?:listed|detailed|described)\s+(?:on|in)\s+page\s+\d+"),
    re.compile(r"(?i)as\s+(?:shown|noted|indicated)\s+(?:on|in)\s+page\s+\d+"),
]

_PLACEHOLDER_PATTERN = re.compile(
    r"^(?:N/?A|TBD|To be determined|Not specified|Not available|Various|Multiple|Unknown|Pending|\u2014|-)$",
    re.IGNORECASE,
)

_VAGUE_REF_PATTERN = re.compile(
    r"(?i)(?:see|refer to|as per|according to|per)\s+(?:the\s+)?(?:document|report|statement|filing|form)",
)


# --- Data classes ---


@dataclass
class SectionVerdict:
    """Quality verdict for a single section."""

    section_id: str
    score: int  # 1-5 (1=useless, 5=excellent)
    issues: list[str] = field(default_factory=list)
    improvement_hint: str = ""


@dataclass
class VerificationResult:
    """Aggregate quality result for all sections."""

    verdicts: list[SectionVerdict] = field(default_factory=list)
    overall_score: float = 5.0
    needs_retry: bool = False
    retry_instructions: str = ""
    rule_issues: dict[str, list[str]] = field(default_factory=dict)


# --- LLM Judge Prompt ---

_QUALITY_JUDGE_SYSTEM = (
    "You are a quality judge for structured document outputs. "
    "For each section, score 1-5:\n"
    "5 = Excellent: specific extracted data, actual values, grounded in source\n"
    "4 = Good: mostly specific with minor gaps\n"
    "3 = Acceptable: some useful data mixed with generic content\n"
    "2 = Poor: mostly page references, placeholders, or generic descriptions\n"
    "1 = Useless: no real data — just page pointers, stubs, or repeated titles\n\n"
    "CRITICAL ANTI-PATTERNS (auto-score 1):\n"
    "- 'Reported on page X' instead of actual values\n"
    "- 'See page X' or 'Shown in Box X'\n"
    "- Placeholder text: 'TBD', 'N/A', 'Not specified'\n"
    "- Section content is just the section title repeated\n\n"
    "Return ONLY valid JSON: "
    '{"scores": [{"id": "section_1", "score": 3, "issue": "...", "fix": "Extract actual values from source"}]}'
)


class OutputQualityVerifier:
    """Post-generation quality verifier. 3-layer cascade.

    Follows SummaryGroundingService pattern:
    - Constructor accepts ILLMProvider (fast tier, optional)
    - Graceful degradation on timeout/error
    - asyncio.wait_for(timeout) safety wrapper

    Args:
        llm_provider: Fast-tier LLM (Groq 8B) for L3 judge. Optional.
        settings: App settings for feature flags.
        judge_timeout: Timeout for L3 LLM judge call (seconds).
        min_score: Minimum average score before retry triggers.
    """

    def __init__(
        self,
        llm_provider: Optional[Any] = None,
        settings: Optional[Any] = None,
        judge_timeout: int = 15,
        min_score: float = 2.5,
    ) -> None:
        self._llm = llm_provider
        self._settings = settings
        self._judge_timeout = judge_timeout
        self._min_score = min_score

    async def verify(
        self,
        sections: list[dict[str, Any]],
        source_context: str,
    ) -> VerificationResult:
        """Run 3-layer quality cascade on generated sections.

        Args:
            sections: Generated section dicts from _generate_llm_sections.
            source_context: Rendered prompt / source material for grounding.

        Returns:
            VerificationResult with per-section scores and retry guidance.
        """
        if not sections:
            return VerificationResult()

        # L1: Regex anti-pattern detection (~0ms)
        rule_issues = self._check_anti_patterns(sections)

        # L2: Information density heuristics (~5ms)
        density_issues = self._check_info_density(sections)

        # Merge L1 + L2 issues
        all_issues: dict[str, list[str]] = {}
        for sid, issues in rule_issues.items():
            all_issues.setdefault(sid, []).extend(issues)
        for sid, issues in density_issues.items():
            all_issues.setdefault(sid, []).extend(issues)

        # If L1+L2 found critical issues, build result immediately (skip LLM)
        critical_sections = [
            sid for sid, issues in all_issues.items()
            if any("Page reference" in i or "Empty" in i for i in issues)
        ]
        if critical_sections:
            return self._build_result_from_rules(sections, all_issues)

        # If L1+L2 found some issues and we have LLM, run L3 judge
        if all_issues and self._llm:
            return await self._llm_quality_judge(sections, source_context, all_issues)

        # If L1+L2 found issues but no LLM, use rule-based scoring
        if all_issues:
            return self._build_result_from_rules(sections, all_issues)

        # No issues found — pass
        return VerificationResult(
            verdicts=[SectionVerdict(section_id=s.get("id", "?"), score=5) for s in sections],
            overall_score=5.0,
            needs_retry=False,
            rule_issues=all_issues,
        )

    # --- L1: Regex checks ---

    def _check_anti_patterns(self, sections: list[dict]) -> dict[str, list[str]]:
        """L1: Regex anti-pattern detection. $0, <1ms."""
        issues: dict[str, list[str]] = {}

        for section in sections:
            section_id = section.get("id", "?")
            data = section.get("data", {})
            stype = section.get("type", "")
            if not isinstance(data, dict):
                continue

            section_issues: list[str] = []
            values = self._extract_checkable_values(stype, data)

            for val in values:
                val_str = str(val).strip()
                if not val_str:
                    continue
                for pat in _PAGE_REF_PATTERNS:
                    if pat.search(val_str):
                        section_issues.append(f"Page reference: '{val_str[:80]}'")
                        break
                if _PLACEHOLDER_PATTERN.match(val_str):
                    section_issues.append(f"Placeholder: '{val_str}'")
                if _VAGUE_REF_PATTERN.search(val_str) and len(val_str) < 60:
                    section_issues.append(f"Vague reference: '{val_str[:80]}'")

            # Empty data checks
            if stype == "table" and len(data.get("rows", [])) == 0:
                section_issues.append("Empty table (0 rows)")
            if stype in ("chart_bar", "chart_pie") and len(data.get("series", data.get("slices", []))) <= 1:
                section_issues.append("Chart with <=1 data point")
            if stype == "key_value" and len(data.get("items", [])) == 0:
                section_issues.append("Empty key_value (0 items)")

            if section_issues:
                issues[section_id] = section_issues
        return issues

    # --- L2: Information density ---

    def _check_info_density(self, sections: list[dict]) -> dict[str, list[str]]:
        """L2: Information density heuristics. $0, ~5ms."""
        issues: dict[str, list[str]] = {}

        for section in sections:
            section_id = section.get("id", "?")
            data = section.get("data", {})
            stype = section.get("type", "")
            title = section.get("title", "")
            if not isinstance(data, dict):
                continue

            section_issues: list[str] = []

            # Check: content is just the title repeated
            if stype in ("text", "header"):
                content = str(data.get("content", "")).strip()
                if content and title and content.lower().strip(".") == title.lower().strip("."):
                    section_issues.append("Content is just the section title repeated")

            # Check: key_value items with very short values (< 3 chars average)
            if stype == "key_value":
                items = data.get("items", [])
                if items:
                    avg_len = sum(len(str(i.get("value", ""))) for i in items) / len(items)
                    if avg_len < 3:
                        section_issues.append(f"Key-value items have very short values (avg {avg_len:.0f} chars)")

            # Check: table with mostly empty cells
            if stype == "table":
                rows = data.get("rows", [])
                if rows:
                    total_cells = sum(len(row) for row in rows)
                    empty_cells = sum(1 for row in rows for cell in row if not str(cell).strip())
                    if total_cells > 0 and empty_cells / total_cells > 0.5:
                        section_issues.append(f"Table has >50% empty cells ({empty_cells}/{total_cells})")

            if section_issues:
                issues[section_id] = section_issues
        return issues

    # --- L3: LLM judge ---

    async def _llm_quality_judge(
        self,
        sections: list[dict],
        source_context: str,
        rule_issues: dict[str, list[str]],
    ) -> VerificationResult:
        """L3: LLM quality judge. ~200ms, ~$0.00005/call.

        Only invoked when L1/L2 found issues. Uses fast-tier (Groq 8B).
        Graceful degradation: returns rule-based result on timeout/error.
        """
        from app.platform.llm.protocol import Message

        # Build concise section summary for judge
        section_summary = json.dumps(
            [{"id": s.get("id"), "type": s.get("type"), "title": s.get("title"),
              "data_preview": str(s.get("data", {}))[:500]}
             for s in sections],
            indent=None,
        )

        user_prompt = (
            f"Score these sections:\n{section_summary}\n\n"
            f"Source context (first 2000 chars):\n{source_context[:2000]}\n\n"
            f"Known issues found by automated checks:\n{json.dumps(rule_issues, indent=None)}"
        )

        try:
            messages = [
                Message.system(_QUALITY_JUDGE_SYSTEM),
                Message.user(user_prompt),
            ]
            result = await asyncio.wait_for(
                self._llm.generate(messages, max_tokens=500, temperature=0.1),
                timeout=self._judge_timeout,
            )
            raw = result.content if hasattr(result, "content") else str(result)
            return self._parse_judge_response(raw, sections, rule_issues)

        except asyncio.TimeoutError:
            logger.warning(f"output_quality_judge_timeout timeout={self._judge_timeout}s")
            return self._build_result_from_rules(sections, rule_issues)
        except Exception as e:
            logger.warning(f"output_quality_judge_error error={e}")
            return self._build_result_from_rules(sections, rule_issues)

    # --- Helpers ---

    def _extract_checkable_values(self, stype: str, data: dict) -> list[str]:
        """Extract user-facing values from section data for L1 checking."""
        values: list[str] = []
        if stype == "key_value":
            for item in data.get("items", []):
                values.append(str(item.get("value", "")))
        elif stype == "table":
            for row in data.get("rows", []):
                values.extend(str(cell) for cell in row)
        elif stype == "metric":
            values.append(str(data.get("value", "")))
        elif stype in ("text", "header"):
            values.append(str(data.get("content", "")))
        elif stype == "alert":
            values.append(str(data.get("message", "")))
        elif stype == "list":
            for item in data.get("items", []):
                values.append(str(item.get("text", "") if isinstance(item, dict) else item))
        return values

    def _parse_judge_response(
        self,
        raw: str,
        sections: list[dict],
        rule_issues: dict[str, list[str]],
    ) -> VerificationResult:
        """Parse LLM judge JSON response into VerificationResult."""
        from app.features.agents.core.structured_output import extract_json_from_llm_response

        verdicts: list[SectionVerdict] = []
        try:
            extracted = extract_json_from_llm_response(raw)
            if extracted:
                data = json.loads(extracted)
                scores = data.get("scores", [])
                for score_entry in scores:
                    verdicts.append(SectionVerdict(
                        section_id=str(score_entry.get("id", "?")),
                        score=int(score_entry.get("score", 3)),
                        issues=rule_issues.get(str(score_entry.get("id", "")), []),
                        improvement_hint=str(score_entry.get("fix", "")),
                    ))
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            logger.warning(f"output_quality_judge_parse_failed error={e}")

        # Fill in any sections not covered by judge
        judged_ids = {v.section_id for v in verdicts}
        for section in sections:
            sid = section.get("id", "?")
            if sid not in judged_ids:
                has_issues = sid in rule_issues
                verdicts.append(SectionVerdict(
                    section_id=sid,
                    score=2 if has_issues else 4,
                    issues=rule_issues.get(sid, []),
                ))

        return self._compute_result(verdicts, rule_issues)

    def _build_result_from_rules(
        self,
        sections: list[dict],
        rule_issues: dict[str, list[str]],
    ) -> VerificationResult:
        """Build VerificationResult from L1/L2 issues only (no LLM)."""
        verdicts: list[SectionVerdict] = []
        for section in sections:
            sid = section.get("id", "?")
            issues = rule_issues.get(sid, [])
            if any("Page reference" in i for i in issues):
                score = 1
            elif any("Empty" in i for i in issues):
                score = 1
            elif any("Placeholder" in i for i in issues):
                score = 2
            elif issues:
                score = 3
            else:
                score = 4
            hint = "; ".join(issues) if issues else ""
            verdicts.append(SectionVerdict(
                section_id=sid, score=score, issues=issues, improvement_hint=hint,
            ))
        return self._compute_result(verdicts, rule_issues)

    def _compute_result(
        self,
        verdicts: list[SectionVerdict],
        rule_issues: dict[str, list[str]],
    ) -> VerificationResult:
        """Compute aggregate score and retry decision."""
        if not verdicts:
            return VerificationResult()
        overall = sum(v.score for v in verdicts) / len(verdicts)
        needs_retry = overall < self._min_score or any(v.score <= 1 for v in verdicts)
        # Build retry instructions from improvement hints
        retry_parts: list[str] = []
        for v in verdicts:
            if v.score <= 2 and v.improvement_hint:
                retry_parts.append(f"Section {v.section_id}: {v.improvement_hint}")
            elif v.score <= 2 and v.issues:
                retry_parts.append(f"Section {v.section_id}: Fix — {'; '.join(v.issues)}")
        retry_instructions = "\n".join(retry_parts)

        logger.info(
            f"output_quality_verified overall_score={overall:.1f} "
            f"needs_retry={needs_retry} sections_scored={len(verdicts)} "
            f"sections_failed={sum(1 for v in verdicts if v.score <= 2)}"
        )

        return VerificationResult(
            verdicts=verdicts,
            overall_score=round(overall, 2),
            needs_retry=needs_retry,
            retry_instructions=retry_instructions,
            rule_issues=rule_issues,
        )
