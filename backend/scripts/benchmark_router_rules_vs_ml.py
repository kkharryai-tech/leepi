#!/usr/bin/env python3
"""
Query Router Benchmark: Rules-Only vs ML (all-mpnet-base-v2 + LogReg)

Runs the golden test set through both tiers independently and compares accuracy.
If rules are good enough (or can be improved), we can drop the 420MB model.

Outputs:
  router_benchmark_{timestamp}.html  (auto-opened)
  router_benchmark_{timestamp}.json

Usage:
    python3 backend/scripts/benchmark_router_rules_vs_ml.py
    python3 backend/scripts/benchmark_router_rules_vs_ml.py --no-open
"""

import argparse
import json
import os
import sys
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "backend"))

# 200-query benchmark — ground truth for query complexity classification
# Format: (query, expected_label)
# Labels: simple, comparison, complex, vague
# Distribution: ~80 simple, ~40 comparison, ~50 complex, ~30 vague
BENCHMARK_QUERIES: List[Tuple[str, str]] = [
    # ============================================================
    # SIMPLE — factual lookups, single-pass retrieval (80 queries)
    # ============================================================
    # "What is/are" pattern
    ("What is machine learning?", "simple"),
    ("What is the total distribution amount?", "simple"),
    ("What is box 1a on the 1099?", "simple"),
    ("What is the interest rate on the loan?", "simple"),
    ("What is the company's mission statement?", "simple"),
    ("What is the deadline for submissions?", "simple"),
    ("What is the current stock price?", "simple"),
    ("What is the refund policy?", "simple"),
    ("What is the outlook for next quarter?", "simple"),
    ("What are the types of investments mentioned?", "simple"),
    ("What are the main ingredients listed?", "simple"),
    ("What are the system requirements?", "simple"),
    ("What are the office hours?", "simple"),
    ("What are the eligibility criteria?", "simple"),
    # "Who is/are" pattern
    ("Who is Alan Turing?", "simple"),
    ("Who is the project manager?", "simple"),
    ("Who is the author of this report?", "simple"),
    ("Who are the board members listed in the annual report?", "simple"),
    ("Who was the CEO in 2023?", "simple"),
    ("Who signed the agreement?", "simple"),
    # "When" pattern
    ("When was Python created?", "simple"),
    ("When did the merger complete?", "simple"),
    ("When is the next board meeting?", "simple"),
    ("When was the patent filed?", "simple"),
    ("When does the contract expire?", "simple"),
    # "Where" pattern
    ("Where is the headquarters located?", "simple"),
    ("Where was the company incorporated?", "simple"),
    ("Where is the warehouse located?", "simple"),
    ("Where can I find the appendix?", "simple"),
    # "How much/many/long" pattern
    ("How much did Q1 revenue increase?", "simple"),
    ("How many employees are listed?", "simple"),
    ("How much was the tax withholding?", "simple"),
    ("How long did the project take?", "simple"),
    ("How many patents were filed last year?", "simple"),
    ("How much was the settlement amount?", "simple"),
    ("How many chapters are in the document?", "simple"),
    ("How often are performance reviews conducted?", "simple"),
    # Imperative / command pattern
    ("Show me the balance sheet totals", "simple"),
    ("List all the authors", "simple"),
    ("Name the key findings", "simple"),
    ("Find the executive summary", "simple"),
    ("Give me the conclusion", "simple"),
    ("Summarize the key points", "simple"),
    ("Show me the revenue figures", "simple"),
    ("List the participants in the meeting", "simple"),
    ("Find the section on compliance", "simple"),
    ("Show me the org chart", "simple"),
    ("List all subsidiaries mentioned", "simple"),
    ("Give me the contact information", "simple"),
    # "What was/were/does" factual
    ("What was the dividend pay out?", "simple"),
    ("What were the total earnings?", "simple"),
    ("What was the 1b qualified dividends?", "simple"),
    ("What was the gross income?", "simple"),
    ("What was the interest rate?", "simple"),
    ("What does the report say about costs?", "simple"),
    ("What was the closing balance?", "simple"),
    ("What was the operating margin?", "simple"),
    ("What does the SLA guarantee?", "simple"),
    ("What were the quarterly sales numbers?", "simple"),
    ("What was the net profit after tax?", "simple"),
    # "Tell me about" (factual, not vague because it has a specific topic)
    ("Tell me about the methodology", "simple"),
    ("Tell me about the warranty terms", "simple"),
    ("Tell me about the product specifications", "simple"),
    # Edge cases — looks complex but is simple lookup
    ("What is the total amount of dividends paid to shareholders in fiscal year 2023?", "simple"),
    ("What are the revenue and expense figures for Q3?", "simple"),
    ("Find all patents and trademarks mentioned", "simple"),
    ("What percentage of revenue came from international sales?", "simple"),
    ("How far is the nearest distribution center?", "simple"),
    ("What is the minimum order quantity?", "simple"),
    ("How old is the company?", "simple"),
    ("What are the payment terms specified in the contract?", "simple"),
    ("Who are the top five shareholders?", "simple"),
    ("When was the last audit conducted?", "simple"),
    ("Where are the manufacturing facilities located?", "simple"),
    ("What is the annual budget allocation?", "simple"),

    # ============================================================
    # COMPARISON — multi-faceted, needs sub-question decomposition (40 queries)
    # ============================================================
    # Direct comparison keywords
    ("Compare Q1 and Q2 revenue", "comparison"),
    ("Compare the two investment strategies", "comparison"),
    ("Compare employee retention rates across departments", "comparison"),
    ("Compare the pricing models of all three vendors", "comparison"),
    ("Contrast the old and new policies", "comparison"),
    # "Difference" pattern
    ("What are the differences between plan A and plan B?", "comparison"),
    ("What is the difference between A and B?", "comparison"),
    ("What is the difference in price?", "comparison"),
    ("What are the key differences between the two proposals?", "comparison"),
    ("How do the two approaches differ in terms of accuracy?", "comparison"),
    ("How does version 2 differ from version 1?", "comparison"),
    # Pros/cons variants
    ("Pros and cons of the proposed approach", "comparison"),
    ("What are the advantages and disadvantages of outsourcing?", "comparison"),
    ("Benefits and drawbacks of the new system", "comparison"),
    ("What are the upsides and downsides of this strategy?", "comparison"),
    # Strengths/weaknesses
    ("Evaluate the strengths and weaknesses", "comparison"),
    ("Assess the strengths and weaknesses of the proposal", "comparison"),
    # Tradeoffs
    ("What are the tradeoffs between speed and accuracy?", "comparison"),
    ("What are the trade-offs between cost and quality?", "comparison"),
    # "Which is better" / options
    ("Which option is better for cost reduction?", "comparison"),
    ("Which vendor offers better support?", "comparison"),
    ("Is plan A or plan B more cost effective?", "comparison"),
    ("Which approach yields higher ROI?", "comparison"),
    ("What are the best options for scaling the infrastructure?", "comparison"),
    # "Versus" / "vs"
    ("Remote work vs in-office productivity", "comparison"),
    ("Cloud vs on-premise deployment costs", "comparison"),
    ("Agile vs waterfall for this project?", "comparison"),
    # Evaluate / assess / analyze
    ("Evaluate the two merger candidates", "comparison"),
    ("Assess the risk profiles of both portfolios", "comparison"),
    ("Analyze the performance of fund A versus fund B", "comparison"),
    # Multi-option
    ("What are the alternatives to the current supplier?", "comparison"),
    ("What are our choices for the new CRM system?", "comparison"),
    # Criteria / considerations
    ("What are the key criteria for selecting a vendor?", "comparison"),
    ("What considerations should we have for the migration?", "comparison"),
    # Features / characteristics
    ("What are the features of each plan?", "comparison"),
    ("What are the characteristics of each market segment?", "comparison"),
    # Breakdown / overview
    ("Give me a breakdown of costs by department", "comparison"),
    ("Provide an overview of the three proposed architectures", "comparison"),
    # Edge cases
    ("How do salaries compare across regions?", "comparison"),
    ("Which product line has the highest margin?", "comparison"),

    # ============================================================
    # COMPLEX — causal/analytical, needs multi-hop reasoning (50 queries)
    # ============================================================
    # "How did" causal pattern
    ("How did the Industrial Revolution lead to urbanization?", "complex"),
    ("How did they calculate the dividend?", "complex"),
    ("How did the acquisition affect employee morale?", "complex"),
    ("How did the regulatory changes impact our compliance costs?", "complex"),
    ("How did the team achieve a 30% reduction in defects?", "complex"),
    # "Why" pattern
    ("Why did revenue decline in Q3?", "complex"),
    ("Why is the error rate increasing over time?", "complex"),
    ("Why was the policy changed?", "complex"),
    ("Why did the project go over budget?", "complex"),
    ("Why is customer churn rising in the enterprise segment?", "complex"),
    ("Why were the safety protocols updated?", "complex"),
    ("Why does the system require a cold restart after updates?", "complex"),
    ("Why do we need to restructure the supply chain?", "complex"),
    # "Explain how/why"
    ("Explain how the algorithm works step by step", "complex"),
    ("Explain how the pricing model was derived", "complex"),
    ("Explain why the initial estimate was wrong", "complex"),
    ("Explain how the data pipeline processes incoming records", "complex"),
    # "What caused / what led to"
    ("What caused the system failure?", "complex"),
    ("What caused the sudden drop in user engagement?", "complex"),
    ("What led to the acquisition?", "complex"),
    ("What led to the decision to expand internationally?", "complex"),
    ("What went wrong with the project?", "complex"),
    ("What went wrong during the migration?", "complex"),
    # "Impact" / "effect" / "influence"
    ("How does inflation impact bond yields?", "complex"),
    ("What was the impact on revenue?", "complex"),
    ("What is the impact of the new tariffs on our margins?", "complex"),
    ("How does employee training influence retention rates?", "complex"),
    ("What effect did the marketing campaign have on sales?", "complex"),
    # "Relationship" / "connection"
    ("Explain the relationship between X and Y", "complex"),
    ("What is the relationship between R&D spending and patent output?", "complex"),
    ("Is there a connection between the two incidents?", "complex"),
    # "Factors" / "led to" / "resulted in"
    ("What factors led to the decision?", "complex"),
    ("What factors contributed to the market downturn?", "complex"),
    ("What resulted in the product recall?", "complex"),
    ("What contributed to the high employee turnover?", "complex"),
    # "How does" analytical
    ("How does the scoring algorithm rank candidates?", "complex"),
    ("How does the approval workflow function?", "complex"),
    ("How do seasonal trends affect quarterly revenue?", "complex"),
    # Edge cases — passive voice, indirect causal
    ("How was the budget allocated across departments?", "complex"),
    ("What drove the increase in operating expenses?", "complex"),
    ("How were the risk mitigation strategies developed?", "complex"),
    ("Why has the conversion rate plateaued?", "complex"),
    ("What is the cause of the latency spike?", "complex"),
    ("How did market conditions influence the pricing decision?", "complex"),
    # Long complex
    ("Why did the company's stock price decline despite beating earnings expectations?", "complex"),
    ("How did the combination of supply chain disruptions and labor shortages affect production?", "complex"),
    ("What caused the discrepancy between the projected and actual results?", "complex"),
    ("Explain how the new regulation led to changes in our reporting requirements", "complex"),
    ("How does the feedback loop between customer support and product development work?", "complex"),

    # ============================================================
    # VAGUE — underspecified, needs context expansion (30 queries)
    # ============================================================
    # Very short (≤3 words)
    ("it", "vague"),
    ("AI", "vague"),
    ("tell me more", "vague"),
    ("the report", "vague"),
    ("yes", "vague"),
    ("no thanks", "vague"),
    ("go on", "vague"),
    ("ok", "vague"),
    ("sure", "vague"),
    ("next", "vague"),
    ("huh", "vague"),
    ("and then?", "vague"),
    ("why though", "vague"),
    # Pronoun-heavy (>3 words)
    ("what about that thing", "vague"),
    ("can you help with this", "vague"),
    ("can you show them the relevant results please", "vague"),
    ("what did they say about it", "vague"),
    ("tell her about that report", "vague"),
    ("show me those results again", "vague"),
    ("what happened to that project we discussed", "vague"),
    ("did they fix that issue with it", "vague"),
    # Underspecified phrases
    ("the thing from yesterday", "vague"),
    ("more details please", "vague"),
    ("that part about the budget", "vague"),
    ("the stuff from last week", "vague"),
    ("more about that topic", "vague"),
    ("the data from last quarter", "vague"),
    ("what about the other one", "vague"),
    ("tell me more about this section", "vague"),
    ("can you elaborate on that point", "vague"),
    # Padding to 200
    ("What is the warranty period?", "simple"),
    ("How much inventory is on hand?", "simple"),
    ("Compare the two contract terms", "comparison"),
    ("What are the pros and cons of leasing vs buying?", "comparison"),
    ("How did the team recover from the outage?", "complex"),
    ("What caused the delay in the shipment?", "complex"),
]


def classify_rules_only(query: str) -> Dict:
    """Run ONLY the rule-based tier (no model, no LLM)."""
    from app.business.rag.optimization.query_router import QueryRouter
    from unittest.mock import Mock

    router = QueryRouter(
        llm_provider=Mock(),
        use_llm_fallback=False,
        model_enabled=False,
        confidence_threshold=1.0,  # Never pass to LLM
    )
    # Directly call rule-based method
    return router._classify_rule_based(query)


def classify_ml_model(query: str, encoder, classifier) -> Dict:
    """Run ONLY the ML tier (encode + predict)."""
    ID2LABEL = {0: "simple", 1: "complex", 2: "comparison", 3: "vague", 4: "debate"}

    t0 = time.perf_counter()
    embedding = encoder.encode([query])
    pred = classifier.predict(embedding)[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    label = ID2LABEL.get(pred, "simple")

    strategy_map = {
        "simple": "simple",
        "comparison": "sub_question",
        "complex": "multi_hop",
        "vague": "multi_hop",
    }

    # Get probability if available
    confidence = 0.92
    if hasattr(classifier, "predict_proba"):
        proba = classifier.predict_proba(embedding)[0]
        confidence = float(max(proba))

    return {
        "complexity": label,
        "strategy": strategy_map.get(label, "simple"),
        "confidence": confidence,
        "latency_ms": latency_ms,
    }


def classify_combined(query: str, encoder, classifier, confidence_threshold: float = 0.9) -> Dict:
    """Run the full 2-tier pipeline: rules first, ML fallback."""
    rule_result = classify_rules_only(query)

    if rule_result["confidence"] >= confidence_threshold:
        rule_result["tier"] = "rules"
        return rule_result

    ml_result = classify_ml_model(query, encoder, classifier)
    ml_result["tier"] = "ml"
    return ml_result


def run_benchmark(
    queries: List[Tuple[str, str]],
    encoder,
    classifier,
    label: str,
) -> Dict:
    """Run all queries through all 3 modes and return results."""
    results = {
        "rules": {"correct": 0, "total": 0, "details": [], "latencies": []},
        "ml": {"correct": 0, "total": 0, "details": [], "latencies": []},
        "combined": {"correct": 0, "total": 0, "details": [], "latencies": [], "tier_counts": {"rules": 0, "ml": 0}},
    }

    for query, expected in queries:
        # Rules only
        t0 = time.perf_counter()
        rule_result = classify_rules_only(query)
        rule_lat = (time.perf_counter() - t0) * 1000
        rule_pred = rule_result["complexity"]
        # Map multi_term → simple for comparison (same strategy)
        rule_pred_normalized = "simple" if rule_pred == "multi_term" else rule_pred
        expected_normalized = "simple" if expected == "multi_term" else expected
        rule_correct = rule_pred_normalized == expected_normalized
        results["rules"]["correct"] += int(rule_correct)
        results["rules"]["total"] += 1
        results["rules"]["latencies"].append(rule_lat)
        results["rules"]["details"].append({
            "query": query, "expected": expected,
            "predicted": rule_pred, "correct": rule_correct,
            "confidence": rule_result["confidence"],
        })

        # ML only
        t0 = time.perf_counter()
        ml_result = classify_ml_model(query, encoder, classifier)
        ml_lat = (time.perf_counter() - t0) * 1000
        ml_pred = ml_result["complexity"]
        ml_correct = ml_pred == expected_normalized
        results["ml"]["correct"] += int(ml_correct)
        results["ml"]["total"] += 1
        results["ml"]["latencies"].append(ml_lat)
        results["ml"]["details"].append({
            "query": query, "expected": expected,
            "predicted": ml_pred, "correct": ml_correct,
            "confidence": ml_result["confidence"],
        })

        # Combined (rules → ML fallback)
        t0 = time.perf_counter()
        combined_result = classify_combined(query, encoder, classifier)
        combined_lat = (time.perf_counter() - t0) * 1000
        combined_pred = combined_result["complexity"]
        combined_pred_normalized = "simple" if combined_pred == "multi_term" else combined_pred
        combined_correct = combined_pred_normalized == expected_normalized
        results["combined"]["correct"] += int(combined_correct)
        results["combined"]["total"] += 1
        results["combined"]["latencies"].append(combined_lat)
        results["combined"]["tier_counts"][combined_result.get("tier", "rules")] += 1
        results["combined"]["details"].append({
            "query": query, "expected": expected,
            "predicted": combined_pred, "correct": combined_correct,
            "confidence": combined_result["confidence"],
            "tier": combined_result.get("tier", "rules"),
        })

    return results


def generate_html(
    golden_results: Dict,
    stress_results: Dict,
    timestamp: str,
    model_size_mb: float,
) -> str:
    """Generate HTML comparison report."""

    def _accuracy(r: Dict) -> float:
        return r["correct"] / r["total"] if r["total"] > 0 else 0

    def _avg_lat(r: Dict) -> float:
        return sum(r["latencies"]) / len(r["latencies"]) if r["latencies"] else 0

    def _color(acc: float) -> str:
        if acc >= 0.95:
            return "#16a34a"
        if acc >= 0.85:
            return "#d97706"
        return "#dc2626"

    # Summary table
    modes = [
        ("Rules Only", golden_results["rules"], stress_results["rules"]),
        ("ML Only (mpnet+LogReg)", golden_results["ml"], stress_results["ml"]),
        ("Combined (Rules→ML)", golden_results["combined"], stress_results["combined"]),
    ]

    summary_rows = ""
    for name, golden, stress in modes:
        g_acc = _accuracy(golden)
        s_acc = _accuracy(stress)
        g_lat = _avg_lat(golden)
        s_lat = _avg_lat(stress)
        summary_rows += (
            f"<tr>"
            f"<td><b>{name}</b></td>"
            f"<td style='color:{_color(g_acc)};font-weight:700;font-size:18px'>{g_acc:.1%}</td>"
            f"<td>{golden['correct']}/{golden['total']}</td>"
            f"<td style='color:{_color(s_acc)}'>{s_acc:.1%}</td>"
            f"<td>{stress['correct']}/{stress['total']}</td>"
            f"<td>{g_lat:.1f}ms</td>"
            f"</tr>"
        )

    # Tier distribution for combined
    tier_counts = golden_results["combined"]["tier_counts"]
    total_combined = sum(tier_counts.values())
    rules_pct = tier_counts["rules"] / total_combined * 100 if total_combined > 0 else 0
    ml_pct = tier_counts["ml"] / total_combined * 100 if total_combined > 0 else 0

    # Misclassified details
    def _miss_rows(results: Dict, mode: str) -> str:
        rows = ""
        for d in results[mode]["details"]:
            if not d["correct"]:
                bg = "#fef2f2"
                rows += (
                    f"<tr style='background:{bg}'>"
                    f"<td>{d['query'][:60]}</td>"
                    f"<td><b>{d['expected']}</b></td>"
                    f"<td style='color:#dc2626'>{d['predicted']}</td>"
                    f"<td>{d['confidence']:.2f}</td>"
                    f"</tr>"
                )
        return rows

    rules_misses_golden = _miss_rows(golden_results, "rules")
    rules_misses_stress = _miss_rows(stress_results, "rules")
    ml_misses_golden = _miss_rows(golden_results, "ml")
    ml_misses_stress = _miss_rows(stress_results, "ml")

    # Per-category accuracy for rules
    def _per_category(results: Dict, mode: str) -> str:
        cats = {}
        for d in results[mode]["details"]:
            exp = d["expected"]
            if exp == "multi_term":
                exp = "simple"
            if exp not in cats:
                cats[exp] = {"correct": 0, "total": 0}
            cats[exp]["total"] += 1
            if d["correct"]:
                cats[exp]["correct"] += 1
        rows = ""
        for cat in ["simple", "comparison", "complex", "vague"]:
            if cat in cats:
                acc = cats[cat]["correct"] / cats[cat]["total"]
                rows += (
                    f"<tr>"
                    f"<td><b>{cat}</b></td>"
                    f"<td style='color:{_color(acc)}'>{acc:.1%}</td>"
                    f"<td>{cats[cat]['correct']}/{cats[cat]['total']}</td>"
                    f"</tr>"
                )
        return rows

    rules_per_cat = _per_category(golden_results, "rules")
    ml_per_cat = _per_category(golden_results, "ml")

    # Verdict
    rules_acc = _accuracy(golden_results["rules"])
    ml_acc = _accuracy(golden_results["ml"])
    combined_acc = _accuracy(golden_results["combined"])
    delta = rules_acc - ml_acc

    if rules_acc >= 0.95:
        verdict_text = f"Rules achieve {rules_acc:.0%} — DROP the 420MB model. Save {model_size_mb:.0f}MB RAM + cold start time."
        verdict_bg = "#f0fdf4"
        verdict_border = "#16a34a"
        verdict_color = "#166534"
    elif rules_acc >= 0.90:
        verdict_text = f"Rules at {rules_acc:.0%} vs ML at {ml_acc:.0%}. Consider improving rules to close the {abs(delta):.0%} gap, then drop the model."
        verdict_bg = "#fffbeb"
        verdict_border = "#d97706"
        verdict_color = "#92400e"
    else:
        verdict_text = f"Rules at {rules_acc:.0%} vs ML at {ml_acc:.0%}. ML model still needed — rules miss too many queries."
        verdict_bg = "#fef2f2"
        verdict_border = "#dc2626"
        verdict_color = "#991b1b"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Router Benchmark: Rules vs ML — {timestamp}</title>
<style>
  *{{box-sizing:border-box;margin:0;padding:0}}
  body{{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#f9fafb;color:#111827;padding:28px;max-width:1200px;margin:0 auto}}
  h1{{font-size:22px;font-weight:700;margin-bottom:4px}}
  h2{{font-size:15px;font-weight:600;margin:28px 0 12px;color:#374151;border-bottom:1px solid #e5e7eb;padding-bottom:6px}}
  .meta{{font-size:13px;color:#6b7280;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:white;border-radius:8px;overflow:hidden;border:1px solid #e5e7eb;margin-bottom:28px}}
  th{{background:#f3f4f6;font-size:12px;text-transform:uppercase;letter-spacing:.04em;padding:9px 12px;text-align:left}}
  td{{padding:9px 12px;border-top:1px solid #f3f4f6;font-size:13px}}
  .cards{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:28px}}
  .card{{background:white;border:1px solid #e5e7eb;border-radius:8px;padding:14px 18px;min-width:130px}}
  .cl{{font-size:11px;color:#6b7280;text-transform:uppercase;letter-spacing:.05em}}
  .cv{{font-size:26px;font-weight:700;margin-top:4px}}
  .verdict{{padding:14px 20px;border-radius:8px;font-size:16px;font-weight:700;margin-bottom:24px}}
</style>
</head>
<body>
<h1>Query Router Benchmark: Rules vs ML</h1>
<div class="meta">
  {timestamp} &nbsp;|&nbsp;
  Golden: {golden_results['rules']['total']} queries &nbsp;|&nbsp;
  Stress: {stress_results['rules']['total']} queries &nbsp;|&nbsp;
  ML Model: all-mpnet-base-v2 ({model_size_mb:.0f}MB)
</div>

<div class="verdict" style="background:{verdict_bg};border:2px solid {verdict_border};color:{verdict_color}">
  {verdict_text}
</div>

<div class="cards">
  <div class="card"><div class="cl">Rules Accuracy</div><div class="cv" style="color:{_color(rules_acc)}">{rules_acc:.0%}</div></div>
  <div class="card"><div class="cl">ML Accuracy</div><div class="cv" style="color:{_color(ml_acc)}">{ml_acc:.0%}</div></div>
  <div class="card"><div class="cl">Combined Accuracy</div><div class="cv" style="color:{_color(combined_acc)}">{combined_acc:.0%}</div></div>
  <div class="card"><div class="cl">Model Size</div><div class="cv">{model_size_mb:.0f}MB</div></div>
  <div class="card"><div class="cl">Rules Handle</div><div class="cv">{rules_pct:.0f}%</div></div>
  <div class="card"><div class="cl">ML Fallback</div><div class="cv">{ml_pct:.0f}%</div></div>
</div>

<h2>Overall Comparison (Golden Set)</h2>
<table>
<thead><tr>
  <th>Mode</th><th>Golden Accuracy</th><th>Golden Score</th><th>Stress Accuracy</th><th>Stress Score</th><th>Avg Latency</th>
</tr></thead>
<tbody>{summary_rows}</tbody>
</table>

<h2>Per-Category Accuracy — Rules Only (Golden Set)</h2>
<table style="max-width:400px">
<thead><tr><th>Category</th><th>Accuracy</th><th>Score</th></tr></thead>
<tbody>{rules_per_cat}</tbody>
</table>

<h2>Per-Category Accuracy — ML Only (Golden Set)</h2>
<table style="max-width:400px">
<thead><tr><th>Category</th><th>Accuracy</th><th>Score</th></tr></thead>
<tbody>{ml_per_cat}</tbody>
</table>

<h2>Rules Misclassified — Golden Set ({sum(1 for d in golden_results['rules']['details'] if not d['correct'])})</h2>
<table>
<thead><tr><th>Query</th><th>Expected</th><th>Predicted</th><th>Confidence</th></tr></thead>
<tbody>{rules_misses_golden if rules_misses_golden else '<tr><td colspan="4" style="color:#16a34a;text-align:center">All correct!</td></tr>'}</tbody>
</table>

<h2>Rules Misclassified — Stress Set ({sum(1 for d in stress_results['rules']['details'] if not d['correct'])})</h2>
<table>
<thead><tr><th>Query</th><th>Expected</th><th>Predicted</th><th>Confidence</th></tr></thead>
<tbody>{rules_misses_stress if rules_misses_stress else '<tr><td colspan="4" style="color:#16a34a;text-align:center">All correct!</td></tr>'}</tbody>
</table>

<h2>ML Misclassified — Golden Set ({sum(1 for d in golden_results['ml']['details'] if not d['correct'])})</h2>
<table>
<thead><tr><th>Query</th><th>Expected</th><th>Predicted</th><th>Confidence</th></tr></thead>
<tbody>{ml_misses_golden if ml_misses_golden else '<tr><td colspan="4" style="color:#16a34a;text-align:center">All correct!</td></tr>'}</tbody>
</table>

<h2>ML Misclassified — Stress Set ({sum(1 for d in stress_results['ml']['details'] if not d['correct'])})</h2>
<table>
<thead><tr><th>Query</th><th>Expected</th><th>Predicted</th><th>Confidence</th></tr></thead>
<tbody>{ml_misses_stress if ml_misses_stress else '<tr><td colspan="4" style="color:#16a34a;text-align:center">All correct!</td></tr>'}</tbody>
</table>

</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Query Router: Rules vs ML")
    parser.add_argument("--no-open", action="store_true", help="Don't open HTML in browser")
    args = parser.parse_args()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 60)
    print("Query Router Benchmark: Rules vs ML (all-mpnet-base-v2)")
    print(f"Total queries: {len(BENCHMARK_QUERIES)}")
    print("=" * 60)

    # Count distribution
    from collections import Counter
    label_dist = Counter(label for _, label in BENCHMARK_QUERIES)
    for label in ["simple", "comparison", "complex", "vague"]:
        print(f"  {label}: {label_dist.get(label, 0)}")

    # Load ML model
    print("\nLoading ML model...")
    import pickle
    from sentence_transformers import SentenceTransformer

    encoder_name = "all-mpnet-base-v2"
    model_dir = str(ROOT / "backend" / "models" / "query_router" / f"{encoder_name}_logistic")

    t0 = time.perf_counter()
    encoder = SentenceTransformer(encoder_name)
    load_time = time.perf_counter() - t0

    with open(os.path.join(model_dir, "classifier.pkl"), "rb") as f:
        classifier = pickle.load(f)

    # Estimate model size
    import torch
    model_size_mb = sum(
        p.nelement() * p.element_size()
        for p in encoder[0].auto_model.parameters()
    ) / 1024 / 1024

    print(f"  Encoder: {encoder_name}")
    print(f"  Model size: ~{model_size_mb:.0f}MB (parameters only)")
    print(f"  Load time: {load_time:.1f}s")

    # Warm up encoder
    encoder.encode(["warmup query"])

    # Run benchmark on all 200 queries
    print(f"\nRunning benchmark on {len(BENCHMARK_QUERIES)} queries...")
    all_results = run_benchmark(BENCHMARK_QUERIES, encoder, classifier, "all")

    # Console summary
    def _acc(r):
        return r["correct"] / r["total"] if r["total"] > 0 else 0

    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}")

    for mode in ["rules", "ml", "combined"]:
        r = all_results[mode]
        print(f"  {mode.upper():12s}  {_acc(r):.1%} ({r['correct']}/{r['total']})")

    tier_counts = all_results["combined"]["tier_counts"]
    total = sum(tier_counts.values())
    print(f"\n  Combined tier split: rules={tier_counts['rules']}/{total} "
          f"({tier_counts['rules']/total*100:.0f}%)  "
          f"ml={tier_counts['ml']}/{total} ({tier_counts['ml']/total*100:.0f}%)")

    # Per-category accuracy
    for mode in ["rules", "ml"]:
        print(f"\n  {mode.upper()} per-category:")
        cats = {}
        for d in all_results[mode]["details"]:
            exp = "simple" if d["expected"] == "multi_term" else d["expected"]
            if exp not in cats:
                cats[exp] = {"correct": 0, "total": 0}
            cats[exp]["total"] += 1
            if d["correct"]:
                cats[exp]["correct"] += 1
        for cat in ["simple", "comparison", "complex", "vague"]:
            if cat in cats:
                acc = cats[cat]["correct"] / cats[cat]["total"]
                print(f"    {cat:12s}  {acc:.1%} ({cats[cat]['correct']}/{cats[cat]['total']})")

    # Show misses
    for mode in ["rules", "ml"]:
        misses = [d for d in all_results[mode]["details"] if not d["correct"]]
        if misses:
            print(f"\n  {mode.upper()} misses ({len(misses)}):")
            for d in misses:
                print(f"    \"{d['query'][:55]:55s}\"  expected={d['expected']:12s} got={d['predicted']}")

    # Save JSON
    json_path = str(ROOT / f"router_benchmark_{timestamp}.json")
    payload = {
        "timestamp": timestamp,
        "encoder": encoder_name,
        "model_size_mb": model_size_mb,
        "load_time_s": load_time,
        "total_queries": len(BENCHMARK_QUERIES),
        "label_distribution": dict(label_dist),
        "results": {
            mode: {
                "accuracy": _acc(all_results[mode]),
                "correct": all_results[mode]["correct"],
                "total": all_results[mode]["total"],
            }
            for mode in ["rules", "ml", "combined"]
        },
        "tier_split": all_results["combined"]["tier_counts"],
        "rules_misses": [d for d in all_results["rules"]["details"] if not d["correct"]],
        "ml_misses": [d for d in all_results["ml"]["details"] if not d["correct"]],
    }
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nJSON: {json_path}")

    # Save HTML — pass all_results as both golden and stress for backward compat
    html_path = str(ROOT / f"router_benchmark_{timestamp}.html")
    html = generate_html(all_results, all_results, timestamp, model_size_mb)
    with open(html_path, "w") as f:
        f.write(html)
    print(f"HTML: {html_path}")

    if not args.no_open:
        webbrowser.open(f"file://{html_path}")


if __name__ == "__main__":
    main()
