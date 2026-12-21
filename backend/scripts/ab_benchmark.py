#!/usr/bin/env python3
"""
Leepi.ai — A/B RAG Benchmark (Parameter Sweep with Checkpointing)

Sweeps 9 named RAG configs across domains, scores with LLM judge (Groq 8b
default, GPT-4o optional) + automated fact-check, displays results inline
with competitor baselines. Auto-appends results to RAG_BENCHMARK.md.

Usage:
    python backend/scripts/ab_benchmark.py --env prod --domain research
    python backend/scripts/ab_benchmark.py --env prod --configs baseline,deep
    python backend/scripts/ab_benchmark.py --env prod --fresh  # ignore checkpoint
"""

import os
import sys
import json
import csv
import time
import random
import argparse
import logging
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import requests

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("ABBenchmark")

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from test_report_builder import load_env_file
from competitive_benchmark import (
    LeepiBenchmark, fact_check, DOMAINS, BASE_URLS, CREDS, PLATFORMS,
)

# ---------------------------------------------------------------------------
# Config Presets
# ---------------------------------------------------------------------------
AB_CONFIGS: dict[str, dict[str, Any]] = {
    "baseline": {
        "label": "Baseline", "description": "Default production config",
        "top_k": 10, "rerank": True, "enable_hyde": False,
        "enable_expansion": False, "strategy": "simple",
        "temperature": 0.7, "max_tokens": 1000,
    },
    "precision": {
        "label": "Precision", "description": "Narrow retrieval, low temp",
        "top_k": 5, "rerank": True, "enable_hyde": False,
        "enable_expansion": False, "strategy": "simple",
        "temperature": 0.3, "max_tokens": 1000,
    },
    "recall": {
        "label": "High Recall", "description": "Wide retrieval + HyDE + expansion",
        "top_k": 20, "rerank": True, "enable_hyde": True,
        "enable_expansion": True, "strategy": "simple",
        "temperature": 0.7, "max_tokens": 1000,
    },
    "deep": {
        "label": "Deep (Multi-Hop)", "description": "Multi-hop + HyDE",
        "top_k": 10, "rerank": True, "enable_hyde": True,
        "enable_expansion": False, "strategy": "multi_hop",
        "temperature": 0.5, "max_tokens": 1500,
    },
    "analytical": {
        "label": "Analytical (Sub-Q)", "description": "Sub-question + expansion",
        "top_k": 15, "rerank": True, "enable_hyde": False,
        "enable_expansion": True, "strategy": "sub_question",
        "temperature": 0.3, "max_tokens": 2000,
    },
    "aggressive": {
        "label": "Aggressive", "description": "All features, wide retrieval",
        "top_k": 20, "rerank": True, "enable_hyde": True,
        "enable_expansion": True, "strategy": "multi_hop",
        "temperature": 0.7, "max_tokens": 1500,
    },
    "minimal": {
        "label": "Minimal", "description": "No rerank, minimal retrieval",
        "top_k": 5, "rerank": False, "enable_hyde": False,
        "enable_expansion": False, "strategy": "simple",
        "temperature": 0.7, "max_tokens": 1000,
    },
    "8b_simple": {
        "label": "8B Simple", "description": "Fast tier (8b) + simple strategy",
        "top_k": 10, "rerank": True, "enable_hyde": False,
        "enable_expansion": False, "strategy": "simple",
        "temperature": 0.7, "max_tokens": 1000,
        "model": "llama-3.1-8b-instant",
    },
    "70b_simple": {
        "label": "70B Simple", "description": "Smart tier (70b) + simple strategy",
        "top_k": 10, "rerank": True, "enable_hyde": False,
        "enable_expansion": False, "strategy": "simple",
        "temperature": 0.7, "max_tokens": 1000,
        "model": "llama-3.3-70b-versatile",
    },
}

SEP = "=" * 72
THIN = "-" * 72


# ---------------------------------------------------------------------------
# Checkpointing (atomic write)
# ---------------------------------------------------------------------------
def save_checkpoint(path: Path, data: dict[str, Any]) -> None:
    """Atomic write: write to .tmp then rename."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2, default=str)
    tmp.rename(path)


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    """Load existing checkpoint or return None."""
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        log.warning(f"Checkpoint load failed, starting fresh: {e}")
        return None


# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------
def call_with_retry(fn: Callable[[], Any], max_retries: int = 4,
                    label: str = "API") -> Any:
    """Retry with exponential backoff + jitter on rate limit / timeout."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (requests.Timeout, requests.ConnectionError) as e:
            if attempt == max_retries:
                raise
            wait = min(2 ** (attempt + 1) + random.uniform(0, 1), 120)
            log.warning(f"  {label}: {type(e).__name__}, retry in {wait:.0f}s "
                        f"({attempt + 1}/{max_retries})")
            time.sleep(wait)
    return None  # unreachable


# ---------------------------------------------------------------------------
# Query with config
# ---------------------------------------------------------------------------
def query_with_config(leepi: LeepiBenchmark, query_text: str,
                      doc_ids: list[str], config: dict[str, Any],
                      uid: str = "") -> dict[str, Any]:
    """Send query to Leepi RAG API with config params injected."""
    payload: dict[str, Any] = {
        "query": f"{query_text} [ab:{uid}]" if uid else query_text,
        "top_k": config["top_k"],
        "rerank": config["rerank"],
        "enable_hyde": config.get("enable_hyde", False),
        "enable_expansion": config.get("enable_expansion", False),
        "strategy": config.get("strategy", "simple"),
        "temperature": config.get("temperature", 0.7),
        "max_tokens": config.get("max_tokens", 1000),
        "model": config.get("model", "llama-3.3-70b-versatile"),
    }
    if doc_ids:
        payload["document_ids"] = doc_ids

    def _do_query() -> dict[str, Any]:
        start = time.time()
        resp = leepi.session.post(
            f"{leepi.base_url}/api/v1/rag/query", json=payload, timeout=120,
        )
        latency_ms = int((time.time() - start) * 1000)
        if resp.status_code == 429:
            raise requests.ConnectionError(f"429 rate limited")
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}: {resp.text[:200]}",
                    "response": "", "latency_ms": latency_ms}
        data = resp.json()
        return {
            "response": data.get("response", ""),
            "model": data.get("model", "unknown"),
            "latency_ms": latency_ms,
            "server_ms": data.get("total_latency_ms", 0),
            "chunks_retrieved": data.get("chunks_retrieved", 0),
            "chunks_used": data.get("chunks_used", 0),
            "strategy_actual": data.get("strategy", "unknown"),
        }

    try:
        return call_with_retry(_do_query, label="Leepi")
    except (requests.Timeout, requests.ConnectionError) as e:
        return {"error": str(e), "response": "", "latency_ms": 0}


# ---------------------------------------------------------------------------
# LLM Judge — Groq 8b (default, free) or GPT-4o (fallback)
# ---------------------------------------------------------------------------
def judge_single_response(query: str, response: str,
                          required_facts: list[str],
                          domain_label: str = "document",
                          judge_model: str = "groq-8b") -> dict[str, Any]:
    """Absolute scoring of ONE response using Groq 8b (free) or GPT-4o."""
    facts_str = ", ".join(required_facts) if required_facts else "none specified"
    prompt = f"""You are an expert evaluator scoring a single AI response to a {domain_label} question.

QUESTION: {query}

EXPECTED FACTS: {facts_str}

RESPONSE TO EVALUATE:
{response[:3000]}

Score this response on these criteria (1-10 each, use the FULL range):
1. **Completeness** — Does it answer all parts of the question with specific details?
2. **Accuracy** — Are the specific numbers, names, and facts correct?
3. **Grounding** — Does it stick to document content (no hallucination)?
4. **Clarity** — Is the answer well-organized and easy to understand?
5. **Specificity** — Does it cite specific values, dates, amounts?

RULES:
- "I don't have access" → 1/10 on all criteria
- Wrong numbers → max 3/10 on Accuracy
- Total = sum of all 5 (max 50)

Output EXACTLY this JSON (no other text):
{{"completeness": X, "accuracy": X, "grounding": X, "clarity": X, "specificity": X, "total": X}}"""

    def _do_judge() -> dict[str, Any]:
        start = time.time()
        if judge_model == "gpt-4o":
            import openai
            client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
            resp = client.chat.completions.create(
                model="gpt-4o", temperature=0.1, max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )
        else:
            from groq import Groq
            client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
            resp = client.chat.completions.create(
                model="llama-3.1-8b-instant", temperature=0.1, max_tokens=500,
                messages=[{"role": "user", "content": prompt}],
            )
        latency_ms = int((time.time() - start) * 1000)
        text = resp.choices[0].message.content
        json_start = text.find("{")
        json_end = text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            result = json.loads(text[json_start:json_end])
            result["judge_latency_ms"] = latency_ms
            result["judge_model"] = judge_model
            return result
        return {"error": "No JSON in judge response"}

    try:
        return call_with_retry(_do_judge, label="Judge")
    except Exception as e:
        return {"error": f"Judge failed: {e}"}


# ---------------------------------------------------------------------------
# Load competitor baselines from saved competitive benchmark results
# ---------------------------------------------------------------------------
def load_competitor_baselines(results_dir: Path,
                              domains: list[str]) -> dict[str, dict[str, Any]]:
    """Parse latest competitive_benchmark_*.json per domain."""
    baselines: dict[str, dict[str, Any]] = {}
    for domain in domains:
        pattern = f"competitive_benchmark_{domain}_*_*.json"
        files = sorted(results_dir.glob(pattern), reverse=True)
        if not files:
            # Try combined results files
            files = sorted(results_dir.glob("competitive_benchmark_*_*.json"),
                           reverse=True)
        for f in files:
            try:
                with open(f) as fh:
                    data = json.load(fh)
                domain_results = [r for r in data.get("results", [])
                                  if r.get("domain") == domain]
                if not domain_results:
                    continue
                platform_scores: dict[str, dict[str, float]] = {}
                for p in PLATFORMS:
                    totals = [0.0, 0]
                    fact_m, fact_t = 0, 0
                    for r in domain_results:
                        j = r.get("judgment", {})
                        s = j.get("scores", {}).get(p, {})
                        if isinstance(s, dict):
                            totals[0] += s.get("total", 0)
                            totals[1] += 1
                        fc = r.get("fact_check", {}).get(p, {})
                        fact_m += fc.get("matched", 0)
                        fact_t += fc.get("total", 0)
                    if totals[1] > 0:
                        platform_scores[p] = {
                            "avg_judge": totals[0] / totals[1],
                            "total_judge": totals[0],
                            "queries": totals[1],
                            "fact_recall": fact_m / fact_t if fact_t > 0 else 0,
                        }
                if platform_scores:
                    baselines[domain] = platform_scores
                    break
            except (json.JSONDecodeError, KeyError):
                continue
    return baselines


# ---------------------------------------------------------------------------
# Aggregate results into leaderboard
# ---------------------------------------------------------------------------
def aggregate_results(all_results: list[dict[str, Any]],
                      config_names: list[str]) -> dict[str, Any]:
    """Compute leaderboard rankings, per-domain breakdown, best-per-domain."""
    leaderboard: dict[str, dict[str, Any]] = {c: {
        "total_judge": 0, "judge_count": 0, "fact_matched": 0,
        "fact_total": 0, "total_latency": 0, "total_chunks": 0,
        "wins": 0, "criteria": {k: 0.0 for k in
                                ["completeness", "accuracy", "grounding",
                                 "clarity", "specificity"]},
    } for c in config_names}

    per_domain: dict[str, dict[str, dict[str, Any]]] = {}

    # Group by query
    queries: dict[str, list[dict[str, Any]]] = {}
    for r in all_results:
        qid = r["query_id"]
        queries.setdefault(qid, []).append(r)

    for qid, results in queries.items():
        # Find winner for this query
        best_score = -1
        best_config = ""
        for r in results:
            j = r.get("judgment", {})
            total = j.get("total", 0) if isinstance(j, dict) else 0
            if total > best_score:
                best_score = total
                best_config = r["config"]
        if best_config:
            leaderboard[best_config]["wins"] += 1

    for r in all_results:
        c = r["config"]
        domain = r["domain"]
        lb = leaderboard[c]

        j = r.get("judgment", {})
        if isinstance(j, dict) and "total" in j:
            lb["total_judge"] += j["total"]
            lb["judge_count"] += 1
            for k in lb["criteria"]:
                lb["criteria"][k] += j.get(k, 0)

        fc = r.get("fact_check", {})
        lb["fact_matched"] += fc.get("matched", 0)
        lb["fact_total"] += fc.get("total", 0)
        lb["total_latency"] += r.get("latency_ms", 0)
        lb["total_chunks"] += r.get("chunks_used", 0) or r.get("chunks_retrieved", 0)

        # Per-domain
        pd = per_domain.setdefault(domain, {})
        pd_c = pd.setdefault(c, {"total_judge": 0, "count": 0,
                                  "fact_matched": 0, "fact_total": 0})
        if isinstance(j, dict) and "total" in j:
            pd_c["total_judge"] += j["total"]
            pd_c["count"] += 1
        pd_c["fact_matched"] += fc.get("matched", 0)
        pd_c["fact_total"] += fc.get("total", 0)

    # Compute averages
    ranked = []
    for c in config_names:
        lb = leaderboard[c]
        n = lb["judge_count"] or 1
        ranked.append({
            "config": c,
            "label": AB_CONFIGS[c]["label"],
            "description": AB_CONFIGS[c]["description"],
            "avg_judge": lb["total_judge"] / n,
            "total_judge": lb["total_judge"],
            "fact_recall": lb["fact_matched"] / lb["fact_total"] if lb["fact_total"] > 0 else 0,
            "avg_latency_ms": lb["total_latency"] / n,
            "avg_chunks": lb["total_chunks"] / n,
            "wins": lb["wins"],
            "criteria": {k: v / n for k, v in lb["criteria"].items()},
        })
    ranked.sort(key=lambda x: x["avg_judge"], reverse=True)

    # Best per domain
    best_per_domain: dict[str, str] = {}
    for domain, configs in per_domain.items():
        best = max(configs.items(),
                   key=lambda x: x[1]["total_judge"] / max(x[1]["count"], 1))
        best_per_domain[domain] = best[0]

    return {
        "leaderboard": ranked,
        "per_domain": per_domain,
        "best_per_domain": best_per_domain,
    }


# ---------------------------------------------------------------------------
# HTML Report
# ---------------------------------------------------------------------------
def _compute_stats(values: list[float]) -> dict[str, float]:
    """Compute mean, std, median, p95, p99 from a list of values."""
    if not values:
        return {"mean": 0, "std": 0, "median": 0, "p50": 0, "p95": 0, "p99": 0,
                "min": 0, "max": 0}
    n = len(values)
    mean = sum(values) / n
    std = (sum((v - mean) ** 2 for v in values) / n) ** 0.5
    s = sorted(values)
    return {
        "mean": mean, "std": std, "median": s[n // 2],
        "p50": s[n // 2], "p95": s[min(int(n * 0.95), n - 1)],
        "p99": s[min(int(n * 0.99), n - 1)],
        "min": s[0], "max": s[-1],
    }


# Groq pricing per 1M tokens (as of March 2026)
MODEL_COSTS = {
    "llama-3.1-8b-instant":   {"input": 0.00, "output": 0.00, "label": "Free"},
    "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79, "label": "$0.59/$0.79"},
}


def _svg_bar(pct: float, color: str = "#3b82f6", w: int = 120, h: int = 16) -> str:
    """Inline SVG horizontal bar for visual comparison."""
    fill_w = max(1, int(pct / 100 * w))
    return (f'<svg width="{w}" height="{h}" style="vertical-align:middle">'
            f'<rect width="{w}" height="{h}" rx="3" fill="#e5e7eb"/>'
            f'<rect width="{fill_w}" height="{h}" rx="3" fill="{color}"/>'
            f'</svg>')


def generate_ab_html_report(report: dict[str, Any], path: str) -> None:
    """Investor-grade benchmark report with executive summary, cost analysis,
    statistical rigor, and inline SVG visualizations."""
    import html as html_mod
    ts = report["metadata"]["timestamp"]
    domains = report["metadata"].get("domain_labels", [])
    judge_label = report["metadata"].get("judge", "Groq 8b (absolute)")
    agg = report["aggregated"]
    lb = agg["leaderboard"]
    baselines = report.get("competitor_baselines", {})
    n_queries = report["metadata"]["total_queries"]
    all_results = report.get("results", [])

    # ── Per-config statistics ──
    config_stats: dict[str, dict] = {}
    for row in lb:
        c = row["config"]
        c_results = [r for r in all_results if r["config"] == c]
        latencies = [r.get("latency_ms", 0) for r in c_results]
        judge_scores = [r.get("judgment", {}).get("total", 0)
                        for r in c_results if isinstance(r.get("judgment"), dict)
                        and "total" in r["judgment"]]
        config_stats[c] = {
            "latency": _compute_stats(latencies),
            "judge": _compute_stats(judge_scores),
            "n_queries": len(c_results),
            "model": AB_CONFIGS.get(c, {}).get("model", "llama-3.3-70b-versatile"),
        }

    # ── Win/Loss/Tie matrix (for 2-config head-to-head) ──
    h2h = {}
    if len(lb) == 2:
        c1, c2 = lb[0]["config"], lb[1]["config"]
        wins = {c1: 0, c2: 0, "tie": 0}
        results_by_q: dict[str, dict] = {}
        for r in all_results:
            qid = r["query_id"]
            results_by_q.setdefault(qid, {})[r["config"]] = r
        for qid, cmap in results_by_q.items():
            if c1 in cmap and c2 in cmap:
                s1 = cmap[c1].get("judgment", {}).get("total", 0)
                s2 = cmap[c2].get("judgment", {}).get("total", 0)
                if s1 > s2:
                    wins[c1] += 1
                elif s2 > s1:
                    wins[c2] += 1
                else:
                    wins["tie"] += 1
        total_h2h = wins[c1] + wins[c2] + wins["tie"]
        h2h = {"c1": c1, "c2": c2, "wins": wins, "total": total_h2h}

    # ── Cost projection ──
    cost_data = []
    for row in lb:
        c = row["config"]
        model = config_stats[c]["model"]
        pricing = MODEL_COSTS.get(model, {"input": 0.59, "output": 0.79, "label": "est."})
        # Estimate ~500 input + ~200 output tokens per query
        est_input_tokens = 500
        est_output_tokens = 200
        cost_per_query = (est_input_tokens * pricing["input"] / 1_000_000 +
                          est_output_tokens * pricing["output"] / 1_000_000)
        monthly_1k = cost_per_query * 1000
        monthly_10k = cost_per_query * 10000
        cost_data.append({
            "config": c, "model": model, "pricing_label": pricing["label"],
            "cost_per_query": cost_per_query, "monthly_1k": monthly_1k,
            "monthly_10k": monthly_10k,
        })

    # ── Heatmap helper ──
    def _heatmap(val: float, min_v: float, max_v: float,
                 invert: bool = False) -> str:
        if max_v == min_v:
            return "#f8f9fa"
        ratio = (val - min_v) / (max_v - min_v)
        if invert:
            ratio = 1 - ratio
        r = int(248 - ratio * 36)
        g = int(215 + ratio * 42)
        b = int(218 - ratio * 26)
        return f"rgb({r},{g},{b})"

    judge_vals = [x["avg_judge"] for x in lb]
    fact_vals = [x["fact_recall"] for x in lb]
    lat_vals = [x["avg_latency_ms"] for x in lb]

    # ================================================================
    # HTML
    # ================================================================
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Leepi.ai — RAG Benchmark Report — {ts}</title>
<style>
:root {{
  --bg: #fafbfc; --card: #ffffff; --border: #e5e7eb;
  --text: #111827; --muted: #6b7280; --accent: #3b82f6;
  --success: #059669; --danger: #dc2626; --warn: #d97706;
  --dark: #0f172a; --darker: #1e293b;
}}
* {{ box-sizing: border-box; margin: 0; padding: 0; }}
body {{
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  background: var(--bg); color: var(--text);
  max-width: 1280px; margin: 0 auto; padding: 0 24px 40px;
  line-height: 1.5; font-size: 14px;
}}
/* ── Header ── */
.report-header {{
  background: linear-gradient(135deg, var(--dark) 0%, var(--darker) 100%);
  color: white; padding: 32px 40px; margin: 0 -24px 32px;
  border-radius: 0 0 16px 16px;
}}
.report-header h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 4px; }}
.report-header .subtitle {{ color: #94a3b8; font-size: 14px; }}
.report-header .brand {{ color: var(--accent); font-weight: 700; font-size: 13px;
  text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 8px; }}
/* ── Executive Summary ── */
.exec-summary {{
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; margin-bottom: 24px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}}
.exec-summary h2 {{ font-size: 18px; margin-bottom: 12px; }}
.verdict {{
  font-size: 16px; font-weight: 600; padding: 12px 16px;
  border-radius: 8px; margin: 12px 0;
}}
.verdict-win {{ background: #ecfdf5; color: #065f46; border-left: 4px solid var(--success); }}
.verdict-close {{ background: #fffbeb; color: #92400e; border-left: 4px solid var(--warn); }}
/* ── KPI Grid ── */
.kpi-grid {{
  display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px; margin-bottom: 28px;
}}
.kpi-card {{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px 20px; text-align: center;
  box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}
.kpi-card .kpi-value {{ font-size: 28px; font-weight: 700; color: var(--accent); }}
.kpi-card .kpi-label {{ font-size: 12px; color: var(--muted); text-transform: uppercase;
  letter-spacing: 0.5px; margin-top: 4px; }}
.kpi-card .kpi-sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
/* ── Section ── */
.section {{
  background: var(--card); border: 1px solid var(--border); border-radius: 12px;
  padding: 24px 28px; margin-bottom: 24px;
  box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}}
.section h2 {{ font-size: 18px; margin-bottom: 16px; padding-bottom: 8px;
  border-bottom: 2px solid var(--border); }}
.section h3 {{ font-size: 15px; color: var(--muted); margin: 16px 0 8px; }}
/* ── Tables ── */
table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 13px; }}
th {{ background: var(--dark); color: white; padding: 10px 14px; text-align: center;
  font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; }}
td {{ padding: 10px 14px; text-align: center; border-bottom: 1px solid var(--border); }}
tr:hover {{ background: #f9fafb; }}
.config-cell {{ font-weight: 600; text-align: left !important; }}
.desc-cell {{ color: var(--muted); font-size: 12px; text-align: left !important; }}
.winner-row {{ background: #f0fdf4 !important; }}
.winner-row:hover {{ background: #dcfce7 !important; }}
.ref-row {{ font-style: italic; color: #9ca3af; background: #f9fafb !important; }}
.rank-badge {{ display: inline-flex; align-items: center; justify-content: center;
  width: 28px; height: 28px; border-radius: 50%; font-weight: 700; font-size: 14px; }}
.rank-1 {{ background: #fef3c7; color: #92400e; }}
.rank-2 {{ background: #e5e7eb; color: #374151; }}
.rank-3 {{ background: #fed7aa; color: #9a3412; }}
/* ── Model Cards (head-to-head) ── */
.h2h-grid {{ display: grid; grid-template-columns: 1fr 80px 1fr; gap: 0; margin: 16px 0; }}
.model-card {{
  background: var(--card); border: 2px solid var(--border); border-radius: 12px;
  padding: 20px; text-align: center;
}}
.model-card.winner {{ border-color: var(--success); background: #f0fdf4; }}
.model-card .model-name {{ font-size: 20px; font-weight: 700; }}
.model-card .model-detail {{ font-size: 12px; color: var(--muted); margin: 4px 0; }}
.model-card .model-score {{ font-size: 36px; font-weight: 800; margin: 12px 0 4px; }}
.model-card .model-score.green {{ color: var(--success); }}
.model-card .model-score.blue {{ color: var(--accent); }}
.vs-badge {{ display: flex; align-items: center; justify-content: center;
  font-size: 18px; font-weight: 800; color: var(--muted); }}
/* ── Win/Loss bar ── */
.wlt-bar {{ display: flex; height: 28px; border-radius: 6px; overflow: hidden;
  margin: 8px 0; font-size: 12px; font-weight: 600; color: white; }}
.wlt-bar .win {{ background: var(--success); }}
.wlt-bar .loss {{ background: var(--danger); }}
.wlt-bar .tie {{ background: #d1d5db; color: #374151; }}
.wlt-bar span {{ display: flex; align-items: center; justify-content: center;
  padding: 0 8px; min-width: 30px; }}
/* ── Cost ── */
.cost-free {{ color: var(--success); font-weight: 700; }}
.cost-paid {{ color: var(--muted); }}
.savings {{ font-size: 22px; font-weight: 700; color: var(--success); }}
/* ── Per-Query ── */
.query-box {{ background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 16px 20px; margin: 10px 0; }}
.query-text {{ font-weight: 600; color: var(--text); margin-bottom: 8px; }}
.query-domain {{ display: inline-block; background: var(--dark); color: white;
  padding: 2px 8px; border-radius: 4px; font-size: 11px; margin-right: 8px; }}
details {{ margin: 6px 0; }}
summary {{ cursor: pointer; font-weight: 600; color: var(--accent); font-size: 13px; }}
.response-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 10px; margin: 10px 0; }}
.resp-card {{ background: #f8f9fa; border-radius: 8px; padding: 12px; font-size: 12px;
  border-left: 3px solid var(--accent); }}
.resp-card h4 {{ margin: 0 0 6px; color: var(--dark); font-size: 13px; }}
.resp-card pre {{ white-space: pre-wrap; word-break: break-word; max-height: 200px;
  overflow-y: auto; font-size: 12px; line-height: 1.5; font-family: inherit; }}
.fact-hit {{ color: var(--success); }}
.fact-miss {{ color: var(--danger); }}
/* ── Footer ── */
.report-footer {{
  text-align: center; padding: 24px; color: var(--muted); font-size: 12px;
  border-top: 1px solid var(--border); margin-top: 32px;
}}
.methodology {{ background: #f1f5f9; border-radius: 8px; padding: 16px 20px;
  font-size: 12px; color: var(--muted); margin-top: 16px; }}
.methodology h4 {{ color: var(--text); margin-bottom: 6px; }}
@media print {{ body {{ max-width: 100%; }} .report-header {{ background: var(--dark); }} }}
</style></head><body>
"""

    # ── Header ──
    html += f"""
<div class="report-header">
  <div class="brand">Leepi.ai Benchmark Report</div>
  <h1>RAG Model Performance Analysis</h1>
  <div class="subtitle">{', '.join(domains)} &mdash; {n_queries} queries &mdash;
    Judge: {judge_label} &mdash; {ts}</div>
</div>
"""

    # ── Executive Summary ──
    winner = lb[0] if lb else None
    runner_up = lb[1] if len(lb) > 1 else None
    html += '<div class="exec-summary"><h2>Executive Summary</h2>'

    if winner and runner_up:
        delta_judge = winner["avg_judge"] - runner_up["avg_judge"]
        delta_pct = (delta_judge / runner_up["avg_judge"] * 100) if runner_up["avg_judge"] else 0
        delta_lat = runner_up["avg_latency_ms"] - winner["avg_latency_ms"]
        w_model = config_stats[winner["config"]]["model"]
        r_model = config_stats[runner_up["config"]]["model"]
        w_cost = MODEL_COSTS.get(w_model, {}).get("label", "?")
        r_cost = MODEL_COSTS.get(r_model, {}).get("label", "?")

        if abs(delta_pct) < 5:
            html += f"""<div class="verdict verdict-close">
              Models perform within 5% of each other (delta: {delta_pct:+.1f}%).
              <strong>{winner["label"]}</strong> leads by {delta_judge:.1f} points/query.</div>"""
        else:
            html += f"""<div class="verdict verdict-win">
              <strong>{winner["label"]}</strong> outperforms by {delta_pct:+.1f}%
              ({delta_judge:+.1f} pts/query).</div>"""

        html += '<ul style="margin:8px 0;color:var(--muted);font-size:13px;">'
        html += f'<li><strong>Quality</strong>: {winner["label"]} scores {winner["avg_judge"]:.1f}/50 vs {runner_up["label"]} {runner_up["avg_judge"]:.1f}/50</li>'
        html += f'<li><strong>Fact Recall</strong>: {winner["fact_recall"]:.0%} vs {runner_up["fact_recall"]:.0%}</li>'
        html += f'<li><strong>Latency</strong>: {winner["avg_latency_ms"]/1000:.1f}s vs {runner_up["avg_latency_ms"]/1000:.1f}s ({delta_lat/1000:+.1f}s)</li>'
        html += f'<li><strong>Cost</strong>: {winner["label"]} ({w_cost}) vs {runner_up["label"]} ({r_cost})</li>'
        html += '</ul>'
    html += '</div>'

    # ── KPI Cards ──
    html += '<div class="kpi-grid">'
    if winner:
        html += f"""<div class="kpi-card"><div class="kpi-value">{winner["avg_judge"]:.1f}</div>
          <div class="kpi-label">Best Avg Score</div>
          <div class="kpi-sub">{winner["label"]} (max 50)</div></div>"""
    html += f"""<div class="kpi-card"><div class="kpi-value">{n_queries}</div>
      <div class="kpi-label">Queries Tested</div>
      <div class="kpi-sub">{len(domains)} domain(s)</div></div>"""
    html += f"""<div class="kpi-card"><div class="kpi-value">{len(lb)}</div>
      <div class="kpi-label">Configs Compared</div>
      <div class="kpi-sub">Parameter sweep</div></div>"""
    if winner:
        ws = config_stats.get(winner["config"], {}).get("latency", {})
        html += f"""<div class="kpi-card"><div class="kpi-value">{ws.get('p50', 0)/1000:.1f}s</div>
          <div class="kpi-label">Median Latency</div>
          <div class="kpi-sub">{winner["label"]} (p50)</div></div>"""
    html += '</div>'

    # ── Head-to-Head Model Cards (2-config comparison) ──
    if h2h:
        c1, c2 = h2h["c1"], h2h["c2"]
        w = h2h["wins"]
        s1 = config_stats[c1]
        s2 = config_stats[c2]
        lb1 = next(x for x in lb if x["config"] == c1)
        lb2 = next(x for x in lb if x["config"] == c2)
        c1_is_winner = lb1["avg_judge"] >= lb2["avg_judge"]

        html += '<div class="section"><h2>Head-to-Head Comparison</h2>'
        html += '<div class="h2h-grid">'
        # Card 1
        cls1 = " winner" if c1_is_winner else ""
        html += f"""<div class="model-card{cls1}">
          <div class="model-name">{lb1["label"]}</div>
          <div class="model-detail">{s1["model"]}</div>
          <div class="model-detail">Cost: {MODEL_COSTS.get(s1["model"], {}).get("label", "?")}/1M tokens</div>
          <div class="model-score {'green' if c1_is_winner else 'blue'}">{lb1["avg_judge"]:.1f}</div>
          <div class="model-detail">avg score/query (max 50)</div>
          <div style="margin-top:12px;font-size:12px;color:var(--muted)">
            Fact Recall: <strong>{lb1["fact_recall"]:.0%}</strong><br>
            Latency p50: <strong>{s1["latency"]["p50"]/1000:.1f}s</strong> |
            p95: <strong>{s1["latency"]["p95"]/1000:.1f}s</strong><br>
            Wins: <strong>{w[c1]}</strong>/{h2h["total"]} queries
          </div></div>"""
        # VS
        html += '<div class="vs-badge">VS</div>'
        # Card 2
        cls2 = " winner" if not c1_is_winner else ""
        html += f"""<div class="model-card{cls2}">
          <div class="model-name">{lb2["label"]}</div>
          <div class="model-detail">{s2["model"]}</div>
          <div class="model-detail">Cost: {MODEL_COSTS.get(s2["model"], {}).get("label", "?")}/1M tokens</div>
          <div class="model-score {'green' if not c1_is_winner else 'blue'}">{lb2["avg_judge"]:.1f}</div>
          <div class="model-detail">avg score/query (max 50)</div>
          <div style="margin-top:12px;font-size:12px;color:var(--muted)">
            Fact Recall: <strong>{lb2["fact_recall"]:.0%}</strong><br>
            Latency p50: <strong>{s2["latency"]["p50"]/1000:.1f}s</strong> |
            p95: <strong>{s2["latency"]["p95"]/1000:.1f}s</strong><br>
            Wins: <strong>{w[c2]}</strong>/{h2h["total"]} queries
          </div></div>"""
        html += '</div>'  # h2h-grid

        # Win/Loss/Tie bar
        if h2h["total"] > 0:
            w1_pct = w[c1] / h2h["total"] * 100
            w2_pct = w[c2] / h2h["total"] * 100
            tie_pct = w["tie"] / h2h["total"] * 100
            html += '<h3>Win Distribution</h3>'
            html += '<div class="wlt-bar">'
            if w1_pct > 0:
                html += f'<span class="win" style="width:{w1_pct:.0f}%">{lb1["label"]} {w[c1]}</span>'
            if tie_pct > 0:
                html += f'<span class="tie" style="width:{tie_pct:.0f}%">Tie {w["tie"]}</span>'
            if w2_pct > 0:
                html += f'<span class="loss" style="width:{w2_pct:.0f}%">{lb2["label"]} {w[c2]}</span>'
            html += '</div>'
        html += '</div>'  # section

    # ── Cost Analysis ──
    if cost_data:
        html += '<div class="section"><h2>Cost Analysis</h2>'
        html += '<table><tr><th>Config</th><th>Model</th><th>Pricing (1M tokens)</th>'
        html += '<th>Est. Cost/Query</th><th>1K queries/mo</th><th>10K queries/mo</th></tr>'
        for cd in cost_data:
            is_free = cd["cost_per_query"] == 0
            cls = "cost-free" if is_free else "cost-paid"
            html += f'<tr><td class="config-cell">{cd["config"]}</td>'
            html += f'<td style="font-size:12px">{cd["model"]}</td>'
            html += f'<td class="{cls}">{cd["pricing_label"]}</td>'
            cpq = cd["cost_per_query"]
            m1k = cd["monthly_1k"]
            m10k = cd["monthly_10k"]
            html += f'<td class="{cls}">{"Free" if is_free else f"${cpq:.5f}"}</td>'
            html += f'<td class="{cls}">{"$0" if is_free else f"${m1k:.2f}"}</td>'
            html += f'<td class="{cls}">{"$0" if is_free else f"${m10k:.2f}"}</td>'
            html += '</tr>'
        html += '</table>'

        # Savings callout for 2-config comparison
        if len(cost_data) == 2:
            free_config = next((c for c in cost_data if c["cost_per_query"] == 0), None)
            paid_config = next((c for c in cost_data if c["cost_per_query"] > 0), None)
            if free_config and paid_config:
                html += f"""<div style="text-align:center;margin:16px 0;padding:16px;
                  background:#ecfdf5;border-radius:8px;">
                  <div style="font-size:13px;color:var(--muted)">Projected Monthly Savings (10K queries)</div>
                  <div class="savings">${paid_config["monthly_10k"]:.2f} → $0.00</div>
                  <div style="font-size:13px;color:var(--success)">100% LLM cost reduction with {free_config["config"]}</div>
                </div>"""
        html += '</div>'

    # ── Overall Leaderboard ──
    html += f'<div class="section"><h2>Overall Leaderboard ({n_queries} queries &times; {len(lb)} configs)</h2>'
    html += '<table><tr><th>#</th><th>Config</th><th>Description</th>'
    html += '<th>Judge Score</th><th>Score &plusmn; Std</th><th>Fact Recall</th>'
    html += '<th>Latency (p50)</th><th>Latency (p95)</th><th>Wins</th></tr>'

    for i, row in enumerate(lb):
        is_winner = i == 0
        cls = ' class="winner-row"' if is_winner else ''
        j_bg = _heatmap(row["avg_judge"], min(judge_vals), max(judge_vals))
        f_bg = _heatmap(row["fact_recall"], min(fact_vals), max(fact_vals))
        st = config_stats.get(row["config"], {})
        js = st.get("judge", {})
        ls = st.get("latency", {})
        l_bg = _heatmap(ls.get("p50", 0), min(lat_vals), max(lat_vals), invert=True)
        rank_cls = f"rank-{i+1}" if i < 3 else ""
        html += f'<tr{cls}>'
        html += f'<td><span class="rank-badge {rank_cls}">{i+1}</span></td>'
        html += f'<td class="config-cell">{row["config"]}</td>'
        html += f'<td class="desc-cell">{row["description"]}</td>'
        html += f'<td style="background:{j_bg}"><strong>{row["avg_judge"]:.1f}</strong>/50</td>'
        html += f'<td>{js.get("mean", 0):.1f} &plusmn; {js.get("std", 0):.1f}</td>'
        html += f'<td style="background:{f_bg}">{row["fact_recall"]:.0%}</td>'
        html += f'<td style="background:{l_bg}">{ls.get("p50", 0)/1000:.1f}s</td>'
        html += f'<td>{ls.get("p95", 0)/1000:.1f}s</td>'
        html += f'<td>{row["wins"]}</td></tr>'

    # Competitor baselines
    for domain, platforms in baselines.items():
        for p, scores in platforms.items():
            if p in ("Leepi",):
                continue
            html += f'<tr class="ref-row"><td>&mdash;</td>'
            html += f'<td class="config-cell"><em>{p}</em></td>'
            html += f'<td class="desc-cell"><em>Competitor ({domain})</em></td>'
            html += f'<td><em>{scores["avg_judge"]:.1f}</em></td>'
            html += '<td><em>&mdash;</em></td>'
            html += f'<td><em>{scores["fact_recall"]:.0%}</em></td>'
            html += '<td colspan="3"><em>&mdash;</em></td></tr>'
    html += '</table></div>'

    # ── Per-Domain Best ──
    best = agg.get("best_per_domain", {})
    if best:
        html += '<div class="section"><h2>Best Config Per Domain</h2>'
        html += '<div style="display:flex;gap:12px;flex-wrap:wrap">'
        for domain, config in best.items():
            label = DOMAINS.get(domain, {}).get("label", domain)
            html += f"""<div style="background:var(--dark);color:white;padding:8px 16px;
              border-radius:8px;font-size:13px;"><strong>{label}</strong>: {config}</div>"""
        html += '</div></div>'

    # ── Criteria Breakdown with SVG bars ──
    html += '<div class="section"><h2>Criteria Breakdown</h2>'
    html += '<table><tr><th>Config</th><th>Completeness</th><th>Accuracy</th>'
    html += '<th>Grounding</th><th>Clarity</th><th>Specificity</th></tr>'
    for row in lb:
        c = row["criteria"]
        html += f'<tr><td class="config-cell">{row["config"]}</td>'
        for k in ["completeness", "accuracy", "grounding", "clarity", "specificity"]:
            v = c.get(k, 0)
            bar = _svg_bar(v * 10, "#3b82f6" if v >= 7 else "#f59e0b" if v >= 5 else "#ef4444")
            html += f'<td>{v:.1f} {bar}</td>'
        html += '</tr>'
    html += '</table></div>'

    # ── Per-Query Details ──
    html += '<div class="section"><h2>Per-Query Details</h2>'
    results_by_query: dict[str, list[dict]] = {}
    for r in all_results:
        results_by_query.setdefault(r["query_id"], []).append(r)

    for qid, results in results_by_query.items():
        q_text = results[0].get("query", "")
        domain = results[0].get("domain", "")
        d_label = DOMAINS.get(domain, {}).get("label", domain)
        html += f'<div class="query-box">'
        html += f'<span class="query-domain">{d_label}</span>'
        html += f'<span class="query-text">{html_mod.escape(q_text[:150])}</span>'
        html += '<details><summary>Show responses &amp; scores</summary>'

        # Scores table
        html += '<table><tr><th>Config</th><th>Judge Score</th><th>Facts</th><th>Latency</th></tr>'
        for r in sorted(results, key=lambda x: x.get("judgment", {}).get("total", 0),
                        reverse=True):
            j = r.get("judgment", {})
            fc = r.get("fact_check", {})
            total = j.get("total", "&mdash;") if isinstance(j, dict) else "&mdash;"
            recall = f'{fc["matched"]}/{fc["total"]}' if fc.get("total") else "&mdash;"
            html += f'<tr><td class="config-cell">{r["config"]}</td>'
            html += f'<td>{total}</td><td>{recall}</td>'
            html += f'<td>{r.get("latency_ms", 0)/1000:.1f}s</td></tr>'
        html += '</table>'

        # Response cards
        html += '<div class="response-grid">'
        for r in results:
            resp = html_mod.escape(r.get("full_response", "")[:800])
            html += f'<div class="resp-card"><h4>{r["config"]}</h4>'
            html += f'<pre>{resp}</pre></div>'
        html += '</div></details></div>'

    html += '</div>'

    # ── Methodology ──
    html += """<div class="methodology">
      <h4>Methodology</h4>
      <p><strong>Evaluation</strong>: Each query sent to all configs with identical retrieval settings.
      LLM judge scores independently on 5 criteria (Completeness, Accuracy, Grounding, Clarity,
      Specificity) — 1-10 each, max 50/query. Fact-check is binary string matching against known
      document values (no LLM involved).</p>
      <p><strong>Statistical Notes</strong>: Scores shown as mean &plusmn; standard deviation.
      Latency percentiles (p50, p95) computed from per-query measurements.
      Win counts determined by highest judge score per query (ties counted separately).
      Cost projections based on published Groq API pricing.</p>
    </div>"""

    # ── Footer ──
    html += f"""<div class="report-footer">
      Generated by Leepi.ai Benchmark Suite &mdash; {ts}<br>
      Environment: {report["metadata"]["env"]} | Configs: {', '.join(report["metadata"]["configs"])}
    </div>"""

    html += '</body></html>'
    with open(path, "w") as f:
        f.write(html)


# ---------------------------------------------------------------------------
# Auto-update RAG_BENCHMARK.md
# ---------------------------------------------------------------------------
def update_benchmark_md(report: dict[str, Any], md_path: Path) -> None:
    """Auto-append A/B leaderboard results to RAG_BENCHMARK.md."""
    agg = report["aggregated"]
    lb = agg["leaderboard"]
    ts = report["metadata"]["timestamp"]
    env = report["metadata"]["env"]
    domains = report["metadata"].get("domain_labels", [])
    domains_str = ", ".join(domains)
    n_queries = report["metadata"]["total_queries"]
    best = agg.get("best_per_domain", {})

    # Build markdown block
    lines = [
        f"\n### A/B Sweep: {domains_str} — {ts} ({env})\n",
        f"| Rank | Config | Judge (avg/Q) | Fact Recall | Avg Latency | Wins |",
        f"|------|--------|---------------|-------------|-------------|------|",
    ]
    for i, row in enumerate(lb):
        marker = "**" if i == 0 else ""
        lines.append(
            f"| {i+1} | {marker}{row['config']}{marker} "
            f"| {marker}{row['avg_judge']:.1f}{marker} "
            f"| {row['fact_recall']:.0%} "
            f"| {row['avg_latency_ms']/1000:.1f}s "
            f"| {row['wins']} |"
        )

    if best:
        best_str = ", ".join(f"{DOMAINS.get(d,{}).get('label',d)}: `{c}`"
                             for d, c in best.items())
        lines.append(f"\n**Best per domain**: {best_str}")

    # Reference to full results
    json_name = report["metadata"].get("json_filename", "")
    if json_name:
        base = json_name.replace(".json", "")
        lines.append(f"\n> Results: [`{base}.json`](backend/scripts/benchmark_data/results/{base}.json) "
                      f"| [`{base}.html`](backend/scripts/benchmark_data/results/{base}.html) "
                      f"| [`{base}.csv`](backend/scripts/benchmark_data/results/{base}.csv)")

    lines.append("")
    block = "\n".join(lines)

    # Read existing MD
    if not md_path.exists():
        log.warning(f"RAG_BENCHMARK.md not found at {md_path}")
        return

    content = md_path.read_text()

    # Update "Last Updated" line
    today = datetime.now().strftime("%B %d, %Y")
    import re
    content = re.sub(
        r"\*\*Last Updated\*\*:.*",
        f"**Last Updated**: {today} (A/B sweep: {domains_str})",
        content, count=1,
    )

    # Find or create A/B results section
    marker = "## A/B Testing Results"
    if marker in content:
        # Append after the marker line
        idx = content.index(marker) + len(marker)
        # Find end of line
        nl = content.index("\n", idx)
        content = content[:nl + 1] + block + content[nl + 1:]
    else:
        # Append before "## Report Files" or at end
        report_marker = "## Report Files"
        if report_marker in content:
            idx = content.index(report_marker)
            content = content[:idx] + marker + "\n" + block + "\n---\n\n" + content[idx:]
        else:
            content += "\n" + marker + "\n" + block

    md_path.write_text(content)
    log.info(f"  Updated {md_path.name} with A/B results")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------
def save_csv(results: list[dict[str, Any]], path: Path) -> None:
    """Save per-sample scores as CSV."""
    fields = ["domain", "query_id", "query", "config", "judge_total",
              "completeness", "accuracy", "grounding", "clarity", "specificity",
              "fact_recall", "fact_matched", "fact_total", "latency_ms",
              "server_ms", "chunks_retrieved", "chunks_used", "strategy_actual"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            j = r.get("judgment", {})
            fc = r.get("fact_check", {})
            writer.writerow({
                "domain": r.get("domain", ""),
                "query_id": r.get("query_id", ""),
                "query": r.get("query", "")[:100],
                "config": r.get("config", ""),
                "judge_total": j.get("total", "") if isinstance(j, dict) else "",
                "completeness": j.get("completeness", "") if isinstance(j, dict) else "",
                "accuracy": j.get("accuracy", "") if isinstance(j, dict) else "",
                "grounding": j.get("grounding", "") if isinstance(j, dict) else "",
                "clarity": j.get("clarity", "") if isinstance(j, dict) else "",
                "specificity": j.get("specificity", "") if isinstance(j, dict) else "",
                "fact_recall": fc.get("recall", ""),
                "fact_matched": fc.get("matched", ""),
                "fact_total": fc.get("total", ""),
                "latency_ms": r.get("latency_ms", ""),
                "server_ms": r.get("server_ms", ""),
                "chunks_retrieved": r.get("chunks_retrieved", ""),
                "chunks_used": r.get("chunks_used", ""),
                "strategy_actual": r.get("strategy_actual", ""),
            })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run_ab_benchmark(args: argparse.Namespace) -> None:
    """Main orchestrator with checkpoint resume."""
    env = args.env
    base_url = BASE_URLS.get(env)
    if not base_url:
        log.error(f"Unknown env: {env}")
        sys.exit(1)

    load_env_file(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

    # Resolve domains + configs
    domain_keys = list(DOMAINS.keys()) if args.domain == "all" else [args.domain]
    config_names = (args.configs.split(",") if args.configs
                    else list(AB_CONFIGS.keys()))
    for c in config_names:
        if c not in AB_CONFIGS:
            log.error(f"Unknown config: {c}. Available: {list(AB_CONFIGS.keys())}")
            sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    uid = datetime.now().strftime("%H%M%S")
    docs_root = Path(__file__).parent / "benchmark_data"
    results_dir = docs_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Auth
    leepi = LeepiBenchmark(base_url)
    if not leepi.authenticate():
        log.error("Auth failed")
        sys.exit(1)

    # Clear semantic cache for fresh results
    if not getattr(args, "no_cache_clear", False):
        leepi.clear_semantic_cache()

    all_results: list[dict[str, Any]] = []
    all_domain_labels: list[str] = []

    for domain_key in domain_keys:
        domain = DOMAINS.get(domain_key)
        if not domain:
            log.warning(f"Unknown domain: {domain_key}")
            continue

        domain_label = domain["label"]
        all_domain_labels.append(domain_label)
        doc_names = domain["docs"]
        queries = domain["queries"]
        doc_dir = docs_root / domain["doc_subdir"]

        # Check docs exist
        missing = [d for d in doc_names
                   if not (doc_dir / d).exists()]
        if len(missing) == len(doc_names):
            log.error(f"ALL docs missing for {domain_label} — skipping")
            continue
        if missing:
            log.warning(f"Missing docs: {missing}")

        # Checkpoint
        ckpt_path = results_dir / f"ab_checkpoint_{domain_key}_{env}.json"
        ckpt = load_checkpoint(ckpt_path) if not args.fresh else None
        completed = ckpt.get("completed", {}) if ckpt else {}

        total_pairs = len(queries) * len(config_names)
        done = len(completed)
        if done > 0:
            log.info(f"  Resuming {domain_label}: {done}/{total_pairs} already done")

        # Upload (or reuse from checkpoint)
        if ckpt and ckpt.get("leepi_doc_ids"):
            leepi.doc_ids = ckpt["leepi_doc_ids"]
            log.info(f"  Reusing {len(leepi.doc_ids)} docs from checkpoint")
        elif args.skip_upload and args.leepi_doc_ids:
            ids = args.leepi_doc_ids.split(",")
            leepi.doc_ids = {doc_names[i]: ids[i]
                             for i in range(min(len(doc_names), len(ids)))}
        else:
            log.info(f"  Uploading {len(doc_names)} docs for {domain_label}...")
            leepi.upload_docs(str(doc_dir), doc_names)

        doc_id_list = list(leepi.doc_ids.values())

        print(f"\n{SEP}")
        print(f"  A/B BENCHMARK: {domain_label}")
        print(f"  {len(queries)} queries × {len(config_names)} configs = "
              f"{total_pairs} runs")
        print(f"{SEP}")

        for qi, q in enumerate(queries):
            for ci, config_name in enumerate(config_names):
                pair_key = f"{q['id']}__{config_name}"

                # Skip if already done
                if pair_key in completed:
                    r = completed[pair_key]
                    all_results.append(r)
                    continue

                pair_num = qi * len(config_names) + ci + 1 + done
                print(f"\n  [{pair_num}/{total_pairs}] {q['id']} / {config_name}",
                      end=" ", flush=True)

                config = AB_CONFIGS[config_name]

                # Scope to target doc or all
                target_ids = None
                if q.get("target_doc") and q["target_doc"] in leepi.doc_ids:
                    target_ids = [leepi.doc_ids[q["target_doc"]]]
                else:
                    target_ids = doc_id_list

                # Query
                result = query_with_config(leepi, q["query"], target_ids,
                                           config, uid=uid)
                if result.get("error"):
                    print(f"ERR: {result['error'][:60]}")
                else:
                    print(f"{result['latency_ms']}ms", end=" ", flush=True)

                # Fact check
                fc = fact_check(result.get("response", ""),
                                q.get("required_facts", []))

                # Judge
                judgment: dict[str, Any] = {}
                if not args.no_judge and result.get("response"):
                    time.sleep(getattr(args, "delay", 2.0))  # rate limit spacing
                    judgment = judge_single_response(
                        q["query"], result["response"],
                        q.get("required_facts", []),
                        domain_label=domain_label,
                        judge_model=getattr(args, "judge_model", "groq-8b"),
                    )
                    if judgment.get("error"):
                        print(f"[judge err: {judgment['error'][:40]}]")
                    else:
                        print(f"judge={judgment.get('total', '?')}/50 "
                              f"facts={fc['matched']}/{fc['total']}")

                entry: dict[str, Any] = {
                    "domain": domain_key,
                    "domain_label": domain_label,
                    "query_id": q["id"],
                    "query": q["query"],
                    "config": config_name,
                    "config_label": config["label"],
                    "full_response": result.get("response", ""),
                    "latency_ms": result.get("latency_ms", 0),
                    "server_ms": result.get("server_ms", 0),
                    "chunks_retrieved": result.get("chunks_retrieved", 0),
                    "chunks_used": result.get("chunks_used", 0),
                    "strategy_actual": result.get("strategy_actual", ""),
                    "fact_check": fc,
                    "judgment": judgment,
                    "error": result.get("error"),
                }

                all_results.append(entry)
                completed[pair_key] = entry

                # Save checkpoint after every pair
                save_checkpoint(ckpt_path, {
                    "domain": domain_key,
                    "env": env,
                    "leepi_doc_ids": dict(leepi.doc_ids),
                    "completed": completed,
                    "updated_at": datetime.now().isoformat(),
                })

                time.sleep(getattr(args, "delay", 2.0))  # rate limit spacing

                # Batch pausing to avoid sustained API load
                batch_size = getattr(args, "batch_size", 0)
                if batch_size > 0 and pair_num % batch_size == 0:
                    log.info(f"  Batch pause (30s) after {pair_num} queries...")
                    time.sleep(30)

        # Cleanup
        if not args.keep_docs and not args.skip_upload:
            leepi.cleanup(doc_id_list)

        # Delete checkpoint on successful domain completion
        if ckpt_path.exists():
            ckpt_path.unlink()
            log.info(f"  Checkpoint cleared for {domain_label}")

    # -- Aggregate --
    agg = aggregate_results(all_results, config_names)
    baselines = load_competitor_baselines(results_dir, domain_keys)

    # Print summary
    print(f"\n\n{SEP}")
    print(f"  A/B BENCHMARK RESULTS")
    print(f"{SEP}")
    print(f"\n  {'Config':<14} {'Judge':>8} {'Facts':>8} {'Latency':>10} {'Wins':>6}")
    print(f"  {THIN}")
    for row in agg["leaderboard"]:
        marker = " ← BEST" if row == agg["leaderboard"][0] else ""
        print(f"  {row['config']:<14} {row['avg_judge']:>7.1f} "
              f"{row['fact_recall']:>7.0%} {row['avg_latency_ms']/1000:>9.1f}s "
              f"{row['wins']:>5}{marker}")

    # -- Save --
    domains_label = "_".join(domain_keys)
    json_name = f"ab_benchmark_{domains_label}_{env}_{timestamp}.json"
    json_path = results_dir / json_name

    report = {
        "metadata": {
            "timestamp": timestamp,
            "env": env,
            "domains": domain_keys,
            "domain_labels": all_domain_labels,
            "total_queries": len(set(r["query_id"] for r in all_results)),
            "configs": config_names,
            "judge": f"{getattr(args, 'judge_model', 'groq-8b')} (absolute)",
            "json_filename": json_name,
            "results_dir": str(results_dir),
        },
        "results": all_results,
        "aggregated": agg,
        "competitor_baselines": baselines,
    }

    with open(json_path, "w") as f:
        json.dump(report, f, indent=2, default=str)
    log.info(f"  JSON: {json_path}")

    html_path = results_dir / f"ab_benchmark_{domains_label}_{env}_{timestamp}.html"
    generate_ab_html_report(report, str(html_path))
    log.info(f"  HTML: {html_path}")

    csv_path = results_dir / f"ab_benchmark_{domains_label}_{env}_{timestamp}.csv"
    save_csv(all_results, csv_path)
    log.info(f"  CSV: {csv_path}")

    # Auto-update RAG_BENCHMARK.md
    md_path = Path(__file__).parent.parent.parent / "RAG_BENCHMARK.md"
    update_benchmark_md(report, md_path)

    print(f"\n{SEP}\n  A/B BENCHMARK COMPLETE\n{SEP}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A/B RAG Benchmark (parameter sweep)")
    parser.add_argument("--env", default="prod", choices=["prod", "local", "docker"])
    parser.add_argument("--domain", default="all",
                        choices=["tax", "research", "medical", "legal", "all"])
    parser.add_argument("--configs", type=str, default=None,
                        help="Comma-separated config names (default: all 7)")
    parser.add_argument("--skip-upload", action="store_true")
    parser.add_argument("--leepi-doc-ids", type=str)
    parser.add_argument("--keep-docs", action="store_true")
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore checkpoint, start fresh")
    parser.add_argument("--no-cache-clear", action="store_true",
                        help="Skip semantic cache clearing before run")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="Delay between queries in seconds (default: 2)")
    parser.add_argument("--batch-size", type=int, default=0,
                        help="Pause 30s every N queries (0=no pausing)")
    parser.add_argument("--judge-model", default="groq-8b",
                        choices=["groq-8b", "gpt-4o"],
                        help="Judge model (default: groq-8b, free)")
    args = parser.parse_args()
    run_ab_benchmark(args)
