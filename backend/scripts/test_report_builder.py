#!/usr/bin/env python3
"""
Shared HTML report builder for all Leepi.ai test agents.

Provides:
  - load_env_file()   — replaces 31 duplicate definitions
  - pretty()          — replaces 22 duplicate definitions
  - resolve_base_url() — centralized env→URL mapping
  - HTMLReportBuilder — auto-detecting renderer for proof entries

The builder scans each proof entry's `data` dict, auto-detects patterns
(response content, citations, timing, metadata, entities, chunks), and
renders them as rich HTML sections alongside a collapsible raw JSON viewer.

A RunCostSummary section at the top aggregates per-test resource metrics:
total latency, API call count, tokens used, models used, chunks retrieved.

CSS theme: investor-grade light theme with Leepi.ai branding.

Usage (per agent, ~8 lines):
    from test_report_builder import load_env_file, pretty, HTMLReportBuilder

    builder = HTMLReportBuilder(
        title="Chat API E2E",
        env=self.env,
        base_url=self.base_url,
        uid=self.uid,
    )
    html_path = builder.build(
        results=self.results,
        output_prefix="chat_report",
        duration_s=elapsed,
        extra_meta={"topic": self.topic},
    )
"""

from __future__ import annotations

import html
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Shared utilities (replace 31+22 duplicate definitions)
# ---------------------------------------------------------------------------

def load_env_file(filepath: str) -> None:
    """Load key=value pairs from an env file into os.environ."""
    try:
        with open(filepath) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, val = line.split("=", 1)
                os.environ[key] = val.strip('"').strip("'")
    except FileNotFoundError:
        pass


def pretty(data: Any) -> str:
    """Pretty-print JSON-serializable data."""
    try:
        return json.dumps(data, indent=2, default=str)
    except Exception:
        return str(data)


def resolve_base_url(env: str) -> str:
    """Map environment name to base URL.

    Args:
        env: One of 'local', 'docker', 'prod'.

    Returns:
        Base URL string.
    """
    urls = {
        "local": "http://localhost:8001",
        "docker": "http://localhost:8001",
        "prod": "https://api.example.com",
    }
    return urls.get(env, urls["local"])


# ---------------------------------------------------------------------------
# Run cost summary
# ---------------------------------------------------------------------------

@dataclass
class RunCostSummary:
    """Aggregated resource metrics across all proof entries."""

    total_latency_ms: float = 0.0
    total_tokens: int = 0
    api_call_count: int = 0
    models_used: Set[str] = field(default_factory=set)
    chunks_retrieved_total: int = 0
    chunks_used_total: int = 0
    per_step_timing: List[Tuple[str, float]] = field(default_factory=list)
    external_api_calls: int = 0

    @classmethod
    def from_results(cls, results: List[Dict[str, Any]]) -> "RunCostSummary":
        """Scan all proof entries and aggregate resource metrics.

        Args:
            results: List of proof entry dicts with step/status/summary/data/ts.

        Returns:
            Populated RunCostSummary.
        """
        summary = cls()
        for r in results:
            data = r.get("data")
            if not isinstance(data, dict):
                continue

            # Latency — check multiple key patterns
            latency = (
                data.get("latency_ms")
                or data.get("total_latency_ms")
                or data.get("elapsed_ms")
                or 0
            )
            if latency:
                summary.total_latency_ms += float(latency)
                summary.per_step_timing.append((r.get("step", "?"), float(latency)))

            # Tokens
            tokens = data.get("tokens_used") or data.get("total_tokens") or 0
            if tokens:
                summary.total_tokens += int(tokens)

            # Model
            model = data.get("model_used") or data.get("model")
            if model and isinstance(model, str):
                summary.models_used.add(model)

            # Chunks
            cr = data.get("chunks_retrieved") or data.get("chunk_count") or 0
            if cr:
                summary.chunks_retrieved_total += int(cr)
            cu = data.get("chunks_used") or 0
            if cu:
                summary.chunks_used_total += int(cu)

            # Nested metadata_full
            meta = data.get("metadata_full") or data.get("metadata") or {}
            if isinstance(meta, dict):
                if meta.get("tokens_used"):
                    summary.total_tokens += int(meta["tokens_used"])
                if meta.get("model_used"):
                    summary.models_used.add(meta["model_used"])
                if meta.get("chunks_retrieved"):
                    summary.chunks_retrieved_total += int(meta["chunks_retrieved"])
                if meta.get("chunks_used"):
                    summary.chunks_used_total += int(meta["chunks_used"])
                for timing_key in ("retrieval_latency_ms", "generation_latency_ms"):
                    if meta.get(timing_key):
                        summary.per_step_timing.append(
                            (f"{r.get('step', '?')}.{timing_key.replace('_ms', '')}",
                             float(meta[timing_key]))
                        )

            # Count API calls (steps with latency > 0 or API-like step names)
            step = r.get("step", "")
            is_api = any(kw in step for kw in (
                ".RAG", ".Chat", ".Upload", ".Search", ".Query",
                ".E2E", ".Health", ".Auth", "Login",
            ))
            if latency > 0 or is_api:
                summary.api_call_count += 1

        # External API = steps that clearly hit the backend
        summary.external_api_calls = summary.api_call_count
        # Sort timing by latency descending
        summary.per_step_timing.sort(key=lambda x: x[1], reverse=True)
        return summary


# ---------------------------------------------------------------------------
# CSS theme
# ---------------------------------------------------------------------------

_CSS = """
:root {
  --bg: #fafbfc; --card: #ffffff; --border: #e5e7eb;
  --text: #111827; --muted: #6b7280; --accent: #3b82f6;
  --success: #059669; --danger: #dc2626; --warn: #d97706;
  --dark: #0f172a; --darker: #1e293b;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: var(--bg); color: var(--text);
  max-width: 1200px; margin: 0 auto; padding: 0 24px 40px;
  line-height: 1.5; font-size: 14px; }
a { color: var(--accent); }
.container { max-width: 1200px; margin: 0 auto; }

/* Branded header */
.report-header {
  background: linear-gradient(135deg, var(--dark) 0%, var(--darker) 100%);
  color: white; padding: 32px 40px; margin: 0 -24px 32px;
  border-radius: 0 0 16px 16px; }
.report-header h1 { font-size: 28px; font-weight: 700; margin-bottom: 4px; }
.report-header .subtitle { color: #94a3b8; font-size: 14px; }
.report-header .brand { color: var(--accent); font-weight: 700; font-size: 13px;
  text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }
.report-header .meta-row { color: #94a3b8; font-size: 12px; margin-top: 4px; }

/* KPI cards */
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
  gap: 14px; margin-bottom: 28px; }
.card { background: var(--card); border-radius: 12px; padding: 18px 14px; text-align: center;
  border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
.card .value { font-size: 26px; font-weight: 700; color: var(--accent); }
.card .label { font-size: 10px; color: var(--muted); margin-top: 4px;
  text-transform: uppercase; letter-spacing: .5px; }
.card.green .value { color: var(--success); }
.card.red .value { color: var(--danger); }
.card.blue .value { color: var(--accent); }
.card.purple .value { color: #8b5cf6; }

/* Phase navigation */
.phase-nav { position: sticky; top: 0; z-index: 10; background: rgba(250,251,252,0.95);
  backdrop-filter: blur(8px); padding: 10px 0; margin-bottom: 20px;
  border-bottom: 1px solid var(--border);
  display: flex; gap: 6px; flex-wrap: wrap; align-items: center; }
.phase-nav a { display: inline-block; padding: 4px 14px; border-radius: 16px; font-size: 12px;
  color: var(--muted); text-decoration: none; background: var(--card);
  border: 1px solid var(--border); transition: all .15s; }
.phase-nav a:hover, .phase-nav a.active { color: var(--accent); border-color: var(--accent); }

/* Filter buttons */
.filter-bar { display: flex; gap: 6px; margin-bottom: 16px; flex-wrap: wrap; align-items: center; }
.filter-bar span { font-size: 12px; color: var(--muted); margin-right: 4px; }
.filter-btn { padding: 4px 12px; border-radius: 14px; font-size: 11px; font-weight: 600;
  cursor: pointer; border: 1px solid var(--border); background: var(--card);
  color: var(--muted); transition: all .15s; }
.filter-btn:hover { border-color: var(--accent); color: var(--accent); }
.filter-btn.active { background: rgba(59,130,246,0.1); border-color: var(--accent); color: var(--accent); }

/* Timing waterfall */
.waterfall { background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
.waterfall h2 { font-size: 18px; margin-bottom: 16px; padding-bottom: 8px;
  border-bottom: 2px solid var(--border); }
.waterfall table { width: 100%; border-collapse: collapse; }
.waterfall td { padding: 3px 8px; font-size: 12px; vertical-align: middle; }
.waterfall .step-name { color: var(--text); font-family: 'SF Mono', Consolas, monospace;
  font-size: 11px; white-space: nowrap; width: 30%; text-align: right; padding-right: 12px; }
.waterfall .bar-cell { width: 60%; }
.waterfall .ms-label { width: 10%; color: var(--muted); font-family: 'SF Mono', Consolas, monospace;
  font-size: 11px; white-space: nowrap; padding-left: 8px; }
.wf-bar { height: 16px; border-radius: 3px; min-width: 3px;
  background: linear-gradient(90deg, var(--accent), #60a5fa); }

/* Sections */
.section { background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.06); }
.section h2 { font-size: 18px; margin-bottom: 16px; padding-bottom: 8px;
  border-bottom: 2px solid var(--border); }

/* Phase group */
.phase-group { margin-bottom: 16px; }
.phase-group > details > summary { cursor: pointer; display: flex; align-items: center; gap: 10px;
  padding: 12px 16px; background: var(--card); border-radius: 10px;
  border: 1px solid var(--border); list-style: none; transition: all .15s;
  box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
.phase-group > details > summary::-webkit-details-marker { display: none; }
.phase-group > details > summary::before { content: '\\25B6'; font-size: 10px;
  color: var(--muted); transition: transform .15s; }
.phase-group > details[open] > summary::before { transform: rotate(90deg); }
.phase-group > details > summary:hover { border-color: var(--accent); }
.group-title { font-size: 15px; font-weight: 600; color: var(--text); }
.group-stats { font-size: 11px; color: var(--muted); margin-left: auto;
  font-family: 'SF Mono', Consolas, monospace; }
.group-stats .gs-pass { color: var(--success); }
.group-stats .gs-fail { color: var(--danger); }
.group-stats .gs-warn { color: var(--warn); }
.group-stats .gs-info { color: var(--accent); }
.phase-group > details > .group-body { padding: 8px 0 0 0; }

/* Step card */
.step-card { background: var(--card); border-radius: 10px; padding: 12px 16px; margin-bottom: 8px;
  border-left: 3px solid var(--border); border: 1px solid var(--border);
  transition: all .15s; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }
.step-card:hover { box-shadow: 0 2px 8px rgba(0,0,0,0.08); }
.step-card.sc-pass { border-left: 3px solid var(--success); }
.step-card.sc-fail { border-left: 3px solid var(--danger); background: #fef2f2; }
.step-card.sc-warn { border-left: 3px solid var(--warn); }
.step-card.sc-info { border-left: 3px solid var(--accent); opacity: 0.8; }
.step-card.sc-info:hover { opacity: 1; }
.step-header { display: flex; align-items: center; gap: 10px; }
.step-ts { font-family: 'SF Mono', Consolas, monospace; font-size: 11px;
  color: var(--muted); min-width: 60px; }
.step-dur { font-family: 'SF Mono', Consolas, monospace; font-size: 11px;
  color: var(--accent); min-width: 50px; text-align: right; }
.step-name { font-family: 'SF Mono', Consolas, monospace; font-size: 12px; color: var(--text); }
.step-summary { font-size: 12px; color: var(--muted); flex: 1; min-width: 0;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.step-card details > summary { font-size: 11px; color: var(--muted); cursor: pointer;
  padding: 6px 0 2px 0; user-select: none; }
.step-card details > summary:hover { color: var(--accent); }
.step-body { padding: 8px 0 4px 0; }

/* Tables */
table.data { width: 100%; border-collapse: collapse; margin-bottom: 12px; }
table.data th { background: var(--dark); color: white; padding: 10px 12px; text-align: left;
  font-size: 11px; text-transform: uppercase; letter-spacing: .5px; }
table.data td { padding: 8px 12px; border-bottom: 1px solid var(--border); font-size: 12px; }
table.data tr:hover { background: #f9fafb; }
table.data .mono { font-family: 'SF Mono', Consolas, monospace; font-size: 11px; }

/* Status badges */
.badge { display: inline-block; padding: 3px 10px; border-radius: 6px; font-size: 11px;
  font-weight: 600; min-width: 44px; text-align: center; }
.badge-pass { background: #ecfdf5; color: var(--success); }
.badge-fail { background: #fef2f2; color: var(--danger); }
.badge-warn { background: #fffbeb; color: var(--warn); }
.badge-info { background: #eff6ff; color: var(--accent); }

/* Response box */
.response-box { background: #f8f9fa; border: 1px solid var(--border); border-radius: 8px;
  padding: 14px; max-height: 300px; overflow-y: auto; font-size: 13px;
  white-space: pre-wrap; word-break: break-word; line-height: 1.6;
  color: var(--text); margin: 8px 0; }

/* Citation cards */
.citation-card { background: #f8f9fa; border: 1px solid var(--border); border-radius: 8px;
  padding: 12px; margin: 6px 0; }
.citation-card .title { color: var(--accent); font-size: 12px; font-weight: 600;
  margin-bottom: 4px; }
.citation-card .snippet { color: var(--muted); font-size: 11px; margin-bottom: 6px; }
.relevance-bar { height: 5px; border-radius: 3px; background: #e5e7eb; overflow: hidden; }
.relevance-fill { height: 100%; border-radius: 3px; }

/* Metadata KV */
.kv-table { display: grid; grid-template-columns: auto 1fr; gap: 4px 16px;
  font-size: 12px; margin: 8px 0; }
.kv-key { color: var(--muted); text-align: right; font-family: 'SF Mono', Consolas, monospace;
  font-size: 11px; }
.kv-val { color: var(--text); }

/* Entity pills */
.pill { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 10px;
  margin: 2px 3px 2px 0; background: rgba(59,130,246,0.1); color: var(--accent);
  border: 1px solid rgba(59,130,246,0.2); }
.pill.green { background: rgba(5,150,105,0.1); color: var(--success);
  border-color: rgba(5,150,105,0.2); }
.pill.blue { background: rgba(59,130,246,0.1); color: var(--accent);
  border-color: rgba(59,130,246,0.2); }
.pill.purple { background: rgba(139,92,246,0.1); color: #8b5cf6;
  border-color: rgba(139,92,246,0.2); }

/* Chunk info */
.chunk-badge { display: inline-block; padding: 4px 12px; border-radius: 8px; font-size: 12px;
  font-weight: 600; background: #f1f5f9; border: 1px solid var(--border); margin: 2px 4px 2px 0; }

/* JSON viewer */
.step-card details.json-viewer { margin: 4px 0; }
.step-card details.json-viewer summary { cursor: pointer; color: var(--muted);
  font-size: 11px; padding: 2px 0; }
.step-card details.json-viewer summary:hover { color: var(--accent); }
.step-card details.json-viewer pre { background: #f1f5f9; padding: 12px; border-radius: 8px;
  overflow-x: auto; font-size: 11px; color: var(--text); max-height: 350px;
  overflow-y: auto; margin-top: 4px; border: 1px solid var(--border); }
details { margin: 4px 0; }
details summary { cursor: pointer; color: var(--accent); font-size: 12px; font-weight: 600;
  padding: 3px 0; }
details summary:hover { color: #2563eb; }
details pre { background: #f1f5f9; padding: 12px; border-radius: 8px; overflow-x: auto;
  font-size: 11px; color: var(--text); max-height: 350px; overflow-y: auto;
  margin-top: 4px; border: 1px solid var(--border); }

/* Timing bars inline */
.timing-row { display: flex; align-items: center; gap: 8px; margin: 3px 0; font-size: 12px; }
.timing-label { color: var(--muted); width: 180px; text-align: right;
  font-family: 'SF Mono', Consolas, monospace; font-size: 11px; }
.timing-bar-bg { flex: 1; height: 12px; background: #e5e7eb; border-radius: 3px; overflow: hidden; }
.timing-bar-fill { height: 100%; border-radius: 3px; }
.timing-ms { color: var(--text); width: 70px; font-family: 'SF Mono', Consolas, monospace;
  font-size: 11px; }

/* Scroll */
.scroll-x { overflow-x: auto; }

/* Footer */
.report-footer { text-align: center; padding: 24px; margin-top: 32px;
  border-top: 1px solid var(--border); color: var(--muted); font-size: 12px; }
.report-footer .brand { color: var(--accent); font-weight: 700; }

/* Print */
@media print {
  body { background: white; }
  .phase-nav, .filter-bar { display: none; }
  .step-card, .section, .card, .waterfall { break-inside: avoid; box-shadow: none; }
  .report-header { background: var(--dark) !important; -webkit-print-color-adjust: exact;
    print-color-adjust: exact; }
}
"""

# Color assignments for timing bars based on magnitude
_TIMING_COLORS = [
    (5000, "#dc2626"),   # > 5s = red
    (2000, "#d97706"),   # > 2s = amber
    (500, "#3b82f6"),    # > 500ms = blue
    (0, "#059669"),      # <= 500ms = green
]


def _timing_color(ms: float) -> str:
    for threshold, color in _TIMING_COLORS:
        if ms >= threshold:
            return color
    return "#22c55e"


def _relevance_color(score: float) -> str:
    """Green for high relevance, red for low."""
    if score >= 0.7:
        return "#22c55e"
    if score >= 0.4:
        return "#f59e0b"
    return "#ef4444"


def _esc(text: Any) -> str:
    """HTML-escape any value."""
    return html.escape(str(text))


# ---------------------------------------------------------------------------
# HTMLReportBuilder
# ---------------------------------------------------------------------------

class HTMLReportBuilder:
    """Builds rich HTML reports from proof entry lists.

    Auto-detects data patterns in each proof entry and renders them
    using specialized renderers (response boxes, citation cards,
    timing bars, metadata tables, entity pills, chunk badges,
    and collapsible raw JSON).

    Args:
        title: Report title (e.g. "Chat API E2E").
        env: Environment name (local/docker/prod).
        base_url: Backend URL tested.
        uid: Unique run identifier.
    """

    def __init__(
        self,
        title: str,
        env: str,
        base_url: str = "",
        uid: str = "",
    ):
        self.title = title
        self.env = env
        self.base_url = base_url
        self.uid = uid

    def build(
        self,
        results: List[Dict[str, Any]],
        output_prefix: str = "report",
        duration_s: Optional[float] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build and save the HTML report.

        Args:
            results: List of proof entry dicts (step, status, summary, data, ts).
            output_prefix: Filename prefix (timestamp auto-appended).
            duration_s: Total test duration in seconds.
            extra_meta: Additional key-value metadata for the header.

        Returns:
            Path to the saved HTML file.
        """
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"{output_prefix}_{self.env}_{ts}.html"

        cost = RunCostSummary.from_results(results)
        passed = sum(1 for r in results if r.get("status") == "PASS")
        failed = sum(1 for r in results if r.get("status") == "FAIL")
        warns = sum(1 for r in results if r.get("status") == "WARN")
        infos = sum(1 for r in results if r.get("status") == "INFO")

        parts: List[str] = []
        parts.append(self._html_head())
        parts.append(self._header(passed, failed, warns, infos, extra_meta))
        parts.append(self._cost_cards(cost, duration_s, passed, failed, warns))
        if cost.per_step_timing:
            parts.append(self._timing_waterfall(cost.per_step_timing))
        groups = self._group_results(results)
        parts.append(self._phase_nav(groups))
        parts.append(self._filter_bar())
        parts.append(self._grouped_steps(groups))
        parts.append(self._filter_js())
        parts.append(self._footer())
        parts.append("</div></body></html>")

        html_content = "\n".join(parts)
        with open(path, "w") as f:
            f.write(html_content)
        return path

    # ------------------------------------------------------------------ #
    # HTML structure
    # ------------------------------------------------------------------ #

    def _html_head(self) -> str:
        return (
            '<!DOCTYPE html>\n<html lang="en"><head>'
            '<meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>{_esc(self.title)} — Leepi.ai — {_esc(self.env)}</title>'
            '<link rel="preconnect" href="https://fonts.googleapis.com">'
            '<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">'
            f'<style>{_CSS}</style></head><body><div class="container">'
        )

    def _header(
        self,
        passed: int,
        failed: int,
        warns: int,
        infos: int,
        extra_meta: Optional[Dict[str, Any]],
    ) -> str:
        meta_parts = [
            f"Env: {_esc(self.env)}",
            f"URL: {_esc(self.base_url)}" if self.base_url else "",
            f"UID: {_esc(self.uid)}" if self.uid else "",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        ]
        meta_line = " &middot; ".join(p for p in meta_parts if p)

        extra_line = ""
        if extra_meta:
            extra_parts = [f"{k}: {_esc(str(v))}" for k, v in extra_meta.items()]
            extra_line = f'<div class="meta-row">{" &middot; ".join(extra_parts)}</div>'

        verdict = "ALL PASSED" if failed == 0 else f"{failed} FAILED"
        verdict_color = "#22c55e" if failed == 0 else "#ef4444"

        return (
            f'<div class="report-header">'
            f'<div class="brand">LEEPI.AI</div>'
            f'<h1>{_esc(self.title)}</h1>'
            f'<div class="subtitle">{meta_line}</div>'
            f'{extra_line}'
            f'<div style="margin-top:12px;font-size:20px;font-weight:700;'
            f'color:{verdict_color}">{verdict}</div>'
            f'</div>'
        )

    def _cost_cards(
        self,
        cost: RunCostSummary,
        duration_s: Optional[float],
        passed: int,
        failed: int,
        warns: int,
    ) -> str:
        duration_val = f"{duration_s:.1f}s" if duration_s else (
            f"{cost.total_latency_ms / 1000:.1f}s" if cost.total_latency_ms else "—"
        )

        pass_cls = "green"
        fail_cls = "red" if failed > 0 else ""
        models_str = ", ".join(sorted(cost.models_used)) if cost.models_used else "—"
        if len(models_str) > 25:
            models_str = f"{len(cost.models_used)} models"

        cards = [
            ("", f"{passed}", "Passed"),
            (fail_cls, f"{failed}", "Failed"),
            ("", f"{warns}", "Warnings"),
            ("blue", duration_val, "Duration"),
            ("purple", f"{cost.api_call_count}", "API Calls"),
        ]
        if cost.total_tokens > 0:
            cards.append(("", f"{cost.total_tokens:,}", "Tokens"))
        if cost.chunks_retrieved_total > 0:
            cards.append(("", f"{cost.chunks_retrieved_total}", "Chunks Retrieved"))
        if cost.models_used:
            cards.append(("", models_str, "Models"))

        html_parts = ['<div class="cards">']
        for cls, value, label in cards:
            html_parts.append(
                f'<div class="card {cls}">'
                f'<div class="value">{_esc(value)}</div>'
                f'<div class="label">{_esc(label)}</div>'
                f'</div>'
            )
        html_parts.append('</div>')
        return "\n".join(html_parts)

    def _timing_waterfall(self, timings: List[Tuple[str, float]]) -> str:
        """Render horizontal timing waterfall — top 10 by default, expandable."""
        if not timings:
            return ""
        max_ms = max(t[1] for t in timings) or 1
        top_n = 10

        rows: List[str] = []
        for i, (step, ms) in enumerate(timings[:40]):
            pct = max(ms / max_ms * 100, 1)
            color = _timing_color(ms)
            hidden = ' style="display:none"' if i >= top_n else ""
            rows.append(
                f'<tr class="wf-row"{hidden}>'
                f'<td class="step-name">{_esc(step)}</td>'
                f'<td class="bar-cell"><div class="wf-bar" style="width:{pct:.0f}%;background:{color}"></div></td>'
                f'<td class="ms-label">{ms:,.0f}ms</td>'
                f'</tr>'
            )

        toggle = ""
        if len(timings) > top_n:
            toggle = (
                f'<div style="text-align:center;margin-top:6px">'
                f'<span class="filter-btn" onclick="'
                f"document.querySelectorAll('.wf-row').forEach(r=>r.style.display='');"
                f"this.style.display='none'"
                f'">Show all {len(timings)} steps</span></div>'
            )

        return (
            f'<div class="section waterfall"><h2>Timing Waterfall</h2>'
            f'<table>{"".join(rows)}</table>{toggle}</div>'
        )

    # ------------------------------------------------------------------ #
    # Phase grouping + card-style steps
    # ------------------------------------------------------------------ #

    @staticmethod
    def _group_results(
        results: List[Dict[str, Any]],
    ) -> List[Tuple[str, List[Dict[str, Any]]]]:
        """Group results by step prefix (e.g. Auth, Upload, Chat).

        Returns list of (group_name, [results]) tuples in original order.
        """
        from collections import OrderedDict
        groups: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
        for r in results:
            step = r.get("step", "Other")
            prefix = step.split(".")[0] if "." in step else step
            groups.setdefault(prefix, []).append(r)
        return list(groups.items())

    def _phase_nav(
        self, groups: List[Tuple[str, List[Dict[str, Any]]]]
    ) -> str:
        """Sticky navigation bar with jump links to each phase group."""
        links = []
        for name, _ in groups:
            gid = name.replace(" ", "-").lower()
            links.append(f'<a href="#group-{_esc(gid)}">{_esc(name)}</a>')
        return f'<nav class="phase-nav">{" ".join(links)}</nav>'

    @staticmethod
    def _filter_bar() -> str:
        """Status filter toggle buttons."""
        return (
            '<div class="filter-bar">'
            '<span>Filter:</span>'
            '<span class="filter-btn active" data-filter="all" onclick="filterSteps(\'all\')">All</span>'
            '<span class="filter-btn" data-filter="pass" onclick="filterSteps(\'pass\')">Pass</span>'
            '<span class="filter-btn" data-filter="fail" onclick="filterSteps(\'fail\')">Fail</span>'
            '<span class="filter-btn" data-filter="warn" onclick="filterSteps(\'warn\')">Warn</span>'
            '<span class="filter-btn" data-filter="info" onclick="filterSteps(\'info\')">Info</span>'
            '</div>'
        )

    @staticmethod
    def _filter_js() -> str:
        """Inline JS for status filter toggling."""
        return """<script>
function filterSteps(status) {
  document.querySelectorAll('.filter-btn').forEach(b => {
    b.classList.toggle('active', b.dataset.filter === status);
  });
  document.querySelectorAll('.step-card').forEach(card => {
    if (status === 'all') {
      card.style.display = '';
    } else {
      card.style.display = card.dataset.status === status ? '' : 'none';
    }
  });
  // Update group visibility — hide groups with 0 visible cards
  document.querySelectorAll('.phase-group').forEach(g => {
    const visible = g.querySelectorAll('.step-card:not([style*="display: none"])').length
      + g.querySelectorAll('.step-card:not([style*="display:none"])').length;
    // Both formats: "display: none" and "display:none"
    const cards = g.querySelectorAll('.step-card');
    let shown = 0;
    cards.forEach(c => { if (c.style.display !== 'none') shown++; });
    g.style.display = shown > 0 ? '' : 'none';
  });
}
</script>"""

    def _footer(self) -> str:
        """Branded Leepi.ai footer."""
        return (
            '<div class="report-footer">'
            f'<span class="brand">LEEPI.AI</span> &middot; '
            f'{_esc(self.title)} &middot; '
            f'{datetime.now().strftime("%Y-%m-%d %H:%M:%S")} &middot; '
            f'{_esc(self.env)}'
            '</div>'
        )

    def _grouped_steps(
        self, groups: List[Tuple[str, List[Dict[str, Any]]]]
    ) -> str:
        """Render results as phase-grouped collapsible card sections."""
        parts = ['<div class="section"><h2>Detailed Results</h2>']
        for name, group_results in groups:
            gid = name.replace(" ", "-").lower()
            # Count statuses in this group
            counts = {"PASS": 0, "FAIL": 0, "WARN": 0, "INFO": 0}
            for r in group_results:
                s = r.get("status", "INFO")
                counts[s] = counts.get(s, 0) + 1

            has_fail = counts["FAIL"] > 0 or counts["WARN"] > 0
            open_attr = " open" if has_fail else ""

            # Group stats badges
            stats_parts = []
            if counts["PASS"]:
                stats_parts.append(f'<span class="gs-pass">{counts["PASS"]} pass</span>')
            if counts["FAIL"]:
                stats_parts.append(f'<span class="gs-fail">{counts["FAIL"]} fail</span>')
            if counts["WARN"]:
                stats_parts.append(f'<span class="gs-warn">{counts["WARN"]} warn</span>')
            if counts["INFO"]:
                stats_parts.append(f'<span class="gs-info">{counts["INFO"]} info</span>')
            stats_html = " &middot; ".join(stats_parts)

            parts.append(
                f'<div class="phase-group" id="group-{_esc(gid)}">'
                f'<details{open_attr}>'
                f'<summary>'
                f'<span class="group-title">{_esc(name)}</span>'
                f'<span class="group-stats">{stats_html}</span>'
                f'</summary>'
                f'<div class="group-body">'
            )

            for r in group_results:
                parts.append(self._render_step_card(r))

            parts.append('</div></details></div>')

        parts.append('</div>')
        return "\n".join(parts)

    def _render_step_card(self, r: Dict[str, Any]) -> str:
        """Render a single step as a card with collapsible rich data."""
        status = r.get("status", "INFO")
        cls = {"PASS": "pass", "FAIL": "fail", "WARN": "warn"}.get(status, "info")
        status_lower = cls

        # Card with status-colored left border
        card_parts = [f'<div class="step-card sc-{cls}" data-status="{status_lower}">']

        # Header line — always visible
        ts = r.get("ts", "")
        ts_html = f'<span class="step-ts">{_esc(ts)}</span>' if ts else ""
        dur = r.get("duration_s")
        dur_html = f'<span class="step-dur">{dur:.1f}s</span>' if dur is not None else ""
        card_parts.append(
            f'<div class="step-header">'
            f'{ts_html}'
            f'<span class="badge badge-{cls}">{_esc(status)}</span>'
            f'<span class="step-name">{_esc(r.get("step", ""))}</span>'
            f'<span class="step-summary">{_esc(r.get("summary", ""))}</span>'
            f'{dur_html}'
            f'</div>'
        )

        # Rich data — collapsible, open for FAIL only
        data = r.get("data")
        if data is not None:
            rendered = self._render_data(data, r.get("step", ""), status=status)
            if rendered:
                open_attr = " open" if status == "FAIL" else ""
                card_parts.append(
                    f'<details{open_attr}>'
                    f'<summary>Show details</summary>'
                    f'<div class="step-body">{rendered}</div>'
                    f'</details>'
                )

        card_parts.append('</div>')
        return "\n".join(card_parts)

    def _render_data(self, data: Any, step: str = "", status: str = "INFO") -> str:
        """Auto-detect data patterns and render rich HTML sections.

        Raw JSON viewer always included (but collapsed inside card details).
        """
        if data is None:
            return ""
        if not isinstance(data, dict):
            return self._render_json_viewer(data)

        sections: List[str] = []

        # 1. Response content (full LLM answer)
        response = data.get("response_content") or data.get("response") or data.get("response_preview")
        if response and isinstance(response, str) and len(response) > 20:
            sections.append(self._render_response_box(response))

        # 2. Citations
        citations = data.get("citations_full") or data.get("citations")
        if isinstance(citations, list) and citations and isinstance(citations[0], dict):
            sections.append(self._render_citations(citations))

        # 3. Timing breakdown
        timing_keys = {k: v for k, v in data.items()
                       if (k.endswith("_ms") or k.endswith("_latency"))
                       and isinstance(v, (int, float)) and v > 0}
        if timing_keys:
            sections.append(self._render_timing_bars(timing_keys))

        # 4. Metadata
        meta = data.get("metadata_full") or data.get("metadata")
        if isinstance(meta, dict) and meta:
            sections.append(self._render_metadata_kv(meta))

        # 5. Entities / keywords
        entities = data.get("entities") or data.get("entity_list")
        if isinstance(entities, list) and entities:
            sections.append(self._render_entities(entities, "Entities"))
        keywords = data.get("keywords") or data.get("keyword_list")
        if isinstance(keywords, list) and keywords:
            sections.append(self._render_entities(keywords, "Keywords"))

        # 6. Chunks info
        chunks_keys = {k: v for k, v in data.items()
                       if "chunk" in k.lower() and isinstance(v, (int, float))}
        if chunks_keys:
            sections.append(self._render_chunks_info(chunks_keys))

        # 7. Error / status code display
        status_code = data.get("status_code")
        blocked = data.get("blocked")
        removed = data.get("removed")
        if status_code is not None and not sections:
            label_parts = [f"HTTP {status_code}"]
            if blocked:
                label_parts.append("BLOCKED")
            if removed:
                label_parts.append("REMOVED")
            color = "#22c55e" if blocked or removed else "#f97316"
            sections.append(
                f'<span class="chunk-badge" style="color:{color}">{" | ".join(label_parts)}</span>'
            )

        # 8. Nested dict display for endpoint-level data
        nested_endpoints = {k: v for k, v in data.items()
                           if isinstance(v, dict) and k.startswith("/")}
        if nested_endpoints:
            sections.append(self._render_endpoint_table(nested_endpoints))

        # Always include Raw JSON (collapsed inside card's "Show details")
        sections.append(self._render_json_viewer(data))

        return "\n".join(sections)

    # ------------------------------------------------------------------ #
    # Individual renderers
    # ------------------------------------------------------------------ #

    def _render_response_box(self, text: str) -> str:
        """Full LLM response in a scrollable dark box."""
        return f'<div class="response-box">{_esc(text)}</div>'

    def _render_citations(self, citations: List[Dict]) -> str:
        """Citation cards with relevance score bar."""
        parts = ['<div style="margin:8px 0">']
        for i, cit in enumerate(citations[:10]):
            title = cit.get("title") or cit.get("document_title") or cit.get("source") or f"Source {i + 1}"
            snippet = cit.get("text") or cit.get("snippet") or cit.get("content") or ""
            score = cit.get("relevance_score") or cit.get("score") or cit.get("relevance") or 0
            try:
                score = float(score)
            except (TypeError, ValueError):
                score = 0

            color = _relevance_color(score)
            pct = max(score * 100, 2)
            snippet_display = snippet[:300] + "..." if len(snippet) > 300 else snippet

            parts.append(
                f'<div class="citation-card">'
                f'<div class="title">[{i + 1}] {_esc(title)}</div>'
                f'<div class="snippet">{_esc(snippet_display)}</div>'
                f'<div style="display:flex;align-items:center;gap:8px">'
                f'<div class="relevance-bar" style="flex:1">'
                f'<div class="relevance-fill" style="width:{pct:.0f}%;background:{color}"></div>'
                f'</div>'
                f'<span style="font-size:11px;color:{color}">{score:.2f}</span>'
                f'</div></div>'
            )
        parts.append('</div>')
        return "\n".join(parts)

    def _render_timing_bars(self, timing_dict: Dict[str, float]) -> str:
        """Horizontal bars for timing values, color-coded by magnitude."""
        max_ms = max(timing_dict.values()) or 1
        rows: List[str] = []
        for key, ms in sorted(timing_dict.items(), key=lambda x: x[1], reverse=True):
            label = key.replace("_ms", "").replace("_", " ").title()
            pct = max(ms / max_ms * 100, 2)
            color = _timing_color(ms)
            rows.append(
                f'<div class="timing-row">'
                f'<span class="timing-label">{_esc(label)}</span>'
                f'<div class="timing-bar-bg">'
                f'<div class="timing-bar-fill" style="width:{pct:.0f}%;background:{color}"></div>'
                f'</div>'
                f'<span class="timing-ms">{ms:,.0f}ms</span>'
                f'</div>'
            )
        return f'<div style="margin:8px 0">{"".join(rows)}</div>'

    def _render_metadata_kv(self, meta: Dict[str, Any]) -> str:
        """Two-column key-value table for metadata dicts."""
        parts = ['<div class="kv-table">']
        for k, v in meta.items():
            if isinstance(v, (dict, list)):
                display = pretty(v) if len(str(v)) < 200 else f"{type(v).__name__}({len(v)} items)"
            else:
                display = str(v)
            parts.append(f'<span class="kv-key">{_esc(k)}</span><span class="kv-val">{_esc(display)}</span>')
        parts.append('</div>')
        return "\n".join(parts)

    def _render_entities(self, items: List, label: str = "Entities") -> str:
        """Colored pills for entity/keyword lists."""
        colors = ["", "green", "blue", "purple"]
        parts = [f'<div style="margin:6px 0"><span style="color:#888;font-size:11px">{_esc(label)}:</span> ']
        for i, item in enumerate(items[:50]):
            text = item if isinstance(item, str) else str(item.get("text", item.get("name", item)))
            cls = colors[i % len(colors)]
            parts.append(f'<span class="pill {cls}">{_esc(text)}</span>')
        if len(items) > 50:
            parts.append(f'<span style="color:#888;font-size:11px">+{len(items) - 50} more</span>')
        parts.append('</div>')
        return "".join(parts)

    def _render_chunks_info(self, chunks_dict: Dict[str, Any]) -> str:
        """Count badges for chunk-related metrics."""
        parts = ['<div style="margin:6px 0">']
        for k, v in chunks_dict.items():
            label = k.replace("_", " ").replace("chunk", "chunks").title()
            parts.append(f'<span class="chunk-badge">{_esc(label)}: {v}</span>')
        parts.append('</div>')
        return " ".join(parts)

    def _render_endpoint_table(self, endpoints: Dict[str, Dict]) -> str:
        """Table for endpoint-level status data (e.g. auth test results)."""
        parts = ['<table class="data" style="margin:8px 0"><tr><th>Endpoint</th><th>Status</th><th>Blocked</th></tr>']
        for endpoint, info in endpoints.items():
            sc = info.get("status_code", "—")
            blocked = info.get("blocked", False)
            badge_cls = "badge-pass" if blocked else "badge-fail"
            parts.append(
                f'<tr>'
                f'<td class="mono">{_esc(endpoint)}</td>'
                f'<td class="mono">{sc}</td>'
                f'<td><span class="badge {badge_cls}">{"Yes" if blocked else "No"}</span></td>'
                f'</tr>'
            )
        parts.append('</table>')
        return "\n".join(parts)

    def _render_json_viewer(self, data: Any) -> str:
        """Collapsible raw JSON in a <details> block."""
        try:
            json_str = json.dumps(data, indent=2, default=str)
        except Exception:
            json_str = str(data)
        # Truncate extremely large payloads
        if len(json_str) > 10000:
            json_str = json_str[:10000] + f"\n\n... (truncated, {len(json_str):,} chars total)"
        return (
            f'<details><summary>Raw JSON</summary>'
            f'<pre>{_esc(json_str)}</pre>'
            f'</details>'
        )
