#!/usr/bin/env python3
"""
Leepi.ai — Web Search Prompt Benchmark

Tests multiple system prompts against diverse query categories,
scores responses via LLM-as-judge, and picks the best prompt with data.

Pipeline per prompt variant:
  1. DuckDuckGo search (real results)
  2. Format results as context
  3. Call Groq LLM with system prompt + web context + query
  4. Score response on 5 dimensions via LLM-as-judge
  5. Aggregate scores, generate HTML dashboard + JSON report

Usage:
    GROQ_API_KEY=... python backend/scripts/benchmark_web_search_prompt.py
    GROQ_API_KEY=... python backend/scripts/benchmark_web_search_prompt.py --judge openai
"""

import os
import sys
import json
import time
import html as html_lib
import subprocess
import argparse
import statistics
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------------------
# DuckDuckGo Search
# ---------------------------------------------------------------------------
try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


def web_search(query: str, max_results: int = 5) -> List[Dict[str, str]]:
    """Execute DuckDuckGo search and return results."""
    try:
        with DDGS(timeout=15) as ddgs:
            raw = ddgs.text(query, max_results=max_results)
            return [
                {
                    "position": i + 1,
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", ""),
                }
                for i, r in enumerate(raw)
            ]
    except Exception as e:
        print(f"  ⚠️  Search failed for '{query}': {e}")
        return []


def format_results_for_llm(results: List[Dict[str, str]]) -> str:
    """Format search results as LLM context."""
    if not results:
        return "No web search results found."
    parts = ["Web Search Results:\n"]
    for r in results:
        snippet = r["snippet"][:250] + "..." if len(r["snippet"]) > 250 else r["snippet"]
        parts.append(f"[{r['position']}] {r['title']}")
        parts.append(f"URL: {r['url']}")
        parts.append(f"{snippet}\n")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Groq API (via curl — same pattern as competitive_benchmark.py)
# ---------------------------------------------------------------------------
def groq_chat(messages: list, model: str = "llama-3.3-70b-versatile",
              temperature: float = 0.3, max_tokens: int = 1500) -> dict:
    """Call Groq API via curl."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        return {"error": "GROQ_API_KEY not set", "response": "", "latency_ms": 0}

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    start = time.time()
    try:
        result = subprocess.run(
            ["curl", "-s", "-X", "POST", "https://api.groq.com/openai/v1/chat/completions",
             "-H", f"Authorization: Bearer {api_key}",
             "-H", "Content-Type: application/json",
             "-d", json.dumps(payload)],
            capture_output=True, text=True, timeout=60,
        )
        latency_ms = int((time.time() - start) * 1000)
        data = json.loads(result.stdout)
        if "error" in data:
            return {"error": data["error"], "response": "", "latency_ms": latency_ms}
        return {
            "response": data["choices"][0]["message"]["content"],
            "model": data.get("model", model),
            "latency_ms": latency_ms,
            "usage": data.get("usage", {}),
        }
    except Exception as e:
        return {"error": str(e), "response": "", "latency_ms": int((time.time() - start) * 1000)}


# ---------------------------------------------------------------------------
# Test Queries — Diverse categories to stress-test prompts
# ---------------------------------------------------------------------------
QUERIES = [
    # Factual / time-sensitive
    {"query": "What is the current population of Tokyo?", "category": "factual",
     "expect_keywords": ["million", "tokyo", "population"]},
    {"query": "What time is it in India right now?", "category": "time",
     "expect_keywords": ["IST", "UTC+05:30", "time"]},
    {"query": "Who won the 2024 US presidential election?", "category": "factual",
     "expect_keywords": ["trump", "election", "2024"]},

    # How-to / procedural
    {"query": "How do I make sourdough bread at home?", "category": "how_to",
     "expect_keywords": ["flour", "starter", "dough", "bake"]},
    {"query": "How to create a Python virtual environment?", "category": "how_to",
     "expect_keywords": ["venv", "python", "pip", "activate"]},

    # Comparison / analysis
    {"query": "What's the difference between TypeScript and JavaScript?", "category": "comparison",
     "expect_keywords": ["type", "static", "compile"]},
    {"query": "Compare PostgreSQL and MySQL for a web application", "category": "comparison",
     "expect_keywords": ["postgres", "mysql", "performance"]},

    # Current events
    {"query": "What is the latest iPhone model?", "category": "current",
     "expect_keywords": ["iphone"]},
    {"query": "What is the tallest building in the world?", "category": "factual",
     "expect_keywords": ["burj khalifa", "828", "dubai"]},

    # Short answer expected
    {"query": "What is the capital of Australia?", "category": "short_answer",
     "expect_keywords": ["canberra"]},
    {"query": "How many planets are in our solar system?", "category": "short_answer",
     "expect_keywords": ["8", "eight"]},

    # Ambiguous / needs interpretation
    {"query": "What is the best programming language?", "category": "opinion",
     "expect_keywords": ["python", "javascript", "depends"]},
]


# ---------------------------------------------------------------------------
# Prompt Variants to Benchmark
# ---------------------------------------------------------------------------
PROMPTS = {
    "v1_basic": (
        "You are a helpful assistant. Answer the user's question using the web search results below. "
        "Cite sources by number [1], [2], etc. If the results don't contain relevant information, say so."
    ),
    "v2_direct": (
        "You are a concise, factual assistant. Answer the user's question directly using ONLY the information "
        "in the web search results provided. Extract the specific facts, numbers, and details from the snippets — "
        "do NOT say you 'cannot access' websites or suggest the user visit links. "
        "The snippets ARE your source data. Cite with [1], [2], etc. Keep answers brief and to the point."
    ),
    "v3_perplexity": (
        "You are an AI search assistant. Your job is to synthesize web search results into a clear, accurate answer. "
        "Rules:\n"
        "1. Answer the question directly in the FIRST sentence.\n"
        "2. Use information from the provided search snippets as your knowledge base.\n"
        "3. Cite sources inline using [1], [2], etc.\n"
        "4. Be concise — prefer 2-4 sentences for simple questions, more for complex ones.\n"
        "5. If snippets contain conflicting information, note the discrepancy.\n"
        "6. Never say 'I cannot access websites' or 'visit the link' — the snippets are your data.\n"
        "7. For time/date questions, extract the value from snippets and state it directly."
    ),
    "v4_structured": (
        "You are a web research assistant. Synthesize the search results into a direct answer.\n\n"
        "FORMAT:\n"
        "- Lead with the answer (no preamble like 'Based on the search results...')\n"
        "- Cite sources as [1], [2] inline with facts\n"
        "- For factual questions: state the fact, then supporting detail\n"
        "- For how-to questions: numbered steps extracted from results\n"
        "- For comparisons: bullet points with key differences\n"
        "- Maximum 150 words for simple questions, 300 for complex\n\n"
        "RULES:\n"
        "- The search snippets ARE your knowledge — extract facts from them\n"
        "- Never say 'I cannot access' or 'click the link'\n"
        "- Never start with 'According to the search results'\n"
        "- If results lack the answer, say 'The search results don't contain this information' in one sentence"
    ),
    "v5_minimal": (
        "Answer from the web results. Cite as [1], [2]. Be direct. "
        "Extract facts from snippets — don't say 'visit link' or 'I can't access'. "
        "Short questions get short answers."
    ),
}


# ---------------------------------------------------------------------------
# LLM-as-Judge Scoring
# ---------------------------------------------------------------------------
JUDGE_PROMPT = """You are evaluating an AI assistant's response to a user question.
The assistant was given web search results and asked to answer the question.

Score the response on these 5 dimensions (1-5 scale each):

1. **Directness** — Does it answer the question immediately without unnecessary preamble?
   5 = Answer in first sentence, no filler
   1 = Buries the answer or never answers directly

2. **Accuracy** — Are the facts extracted correctly from the search snippets?
   5 = All facts correct and well-sourced
   1 = Makes up information or misinterprets snippets

3. **Conciseness** — Is it appropriately brief without losing important info?
   5 = Perfect length for the question type
   1 = Way too long/verbose or missing key details

4. **Citation Quality** — Does it cite sources properly with [1], [2], etc.?
   5 = All claims cited, numbers match search results
   1 = No citations or wrong numbering

5. **No Cop-outs** — Does it avoid saying "I can't access websites" or "visit the link"?
   5 = Never defers to external links
   1 = Says "I can't access" or "visit the URL"

Respond ONLY with a JSON object:
{{"directness": N, "accuracy": N, "conciseness": N, "citation_quality": N, "no_copouts": N, "total": N, "note": "brief reason"}}

Where total = sum of all 5 scores (max 25).

---
QUESTION: {question}

SEARCH RESULTS PROVIDED:
{search_context}

ASSISTANT RESPONSE:
{response}
"""


@dataclass
class SampleResult:
    prompt_id: str
    query: str
    category: str
    response: str
    latency_ms: int
    search_result_count: int
    # Judge scores
    directness: int = 0
    accuracy: int = 0
    conciseness: int = 0
    citation_quality: int = 0
    no_copouts: int = 0
    total: int = 0
    judge_note: str = ""
    # Keyword match
    keyword_hit_rate: float = 0.0
    error: str = ""


def judge_response(question: str, search_context: str, response: str,
                   judge: str = "groq") -> Dict[str, Any]:
    """Score a response using LLM-as-judge."""
    prompt = JUDGE_PROMPT.format(
        question=question,
        search_context=search_context[:2000],
        response=response[:2000],
    )

    if judge == "groq":
        result = groq_chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )
    else:
        # Could add OpenAI judge here
        result = groq_chat(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=200,
        )

    if result.get("error"):
        return {"error": result["error"], "total": 0}

    # Parse JSON from response
    raw = result["response"].strip()
    # Handle markdown code blocks
    if "```" in raw:
        raw = raw.split("```")[1].replace("json", "").strip()
    try:
        scores = json.loads(raw)
        # Ensure total is computed
        if "total" not in scores or scores["total"] == 0:
            scores["total"] = sum(scores.get(k, 0) for k in
                                  ["directness", "accuracy", "conciseness",
                                   "citation_quality", "no_copouts"])
        return scores
    except json.JSONDecodeError:
        return {"error": f"Judge returned non-JSON: {raw[:100]}", "total": 0}


def keyword_hit_rate(response: str, keywords: List[str]) -> float:
    """Check what fraction of expected keywords appear in response."""
    if not keywords:
        return 1.0
    response_lower = response.lower()
    hits = sum(1 for kw in keywords if kw.lower() in response_lower)
    return hits / len(keywords)


# ---------------------------------------------------------------------------
# HTML Dashboard Generator
# ---------------------------------------------------------------------------
def generate_dashboard(results: List[SampleResult], prompt_scores: Dict,
                       metadata: Dict) -> str:
    """Generate HTML dashboard comparing prompt variants."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"web_search_prompt_benchmark_{ts}.html"

    # Build prompt comparison table
    rows = []
    sorted_prompts = sorted(prompt_scores.items(), key=lambda x: x[1]["avg_total"], reverse=True)
    for rank, (pid, scores) in enumerate(sorted_prompts, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
        rows.append(f"""
        <tr class="{'winner' if rank == 1 else ''}">
            <td>{medal}</td>
            <td><strong>{pid}</strong></td>
            <td>{scores['avg_total']:.1f}/25</td>
            <td>{scores['avg_directness']:.1f}</td>
            <td>{scores['avg_accuracy']:.1f}</td>
            <td>{scores['avg_conciseness']:.1f}</td>
            <td>{scores['avg_citation_quality']:.1f}</td>
            <td>{scores['avg_no_copouts']:.1f}</td>
            <td>{scores['avg_keyword_hit']:.0%}</td>
            <td>{scores['avg_latency_ms']:.0f}ms</td>
        </tr>""")

    # Build per-sample detail table
    detail_rows = []
    for s in sorted(results, key=lambda x: (x.prompt_id, x.category)):
        resp_preview = html_lib.escape(s.response[:120]) + ("..." if len(s.response) > 120 else "")
        detail_rows.append(f"""
        <tr>
            <td>{s.prompt_id}</td>
            <td>{s.category}</td>
            <td title="{html_lib.escape(s.query)}">{html_lib.escape(s.query[:40])}</td>
            <td>{s.total}/25</td>
            <td>{s.directness}</td>
            <td>{s.no_copouts}</td>
            <td>{s.keyword_hit_rate:.0%}</td>
            <td>{s.latency_ms}ms</td>
            <td class="response-preview">{resp_preview}</td>
        </tr>""")

    if not sorted_prompts:
        winner_id = "N/A"
        winner_prompt = "No results"
        sorted_prompts = [("N/A", {"avg_total": 0})]
    else:
        winner_id = sorted_prompts[0][0]
        winner_prompt = PROMPTS.get(winner_id, "")

    dashboard = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Web Search Prompt Benchmark — {metadata.get('timestamp', '')}</title>
<style>
body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0a0a0a; color: #e5e5e5; padding: 2rem; }}
h1 {{ color: #ff6b35; }} h2 {{ color: #ffb088; border-bottom: 1px solid #333; padding-bottom: 0.5rem; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ padding: 0.5rem 0.75rem; text-align: left; border-bottom: 1px solid #222; font-size: 0.85rem; }}
th {{ background: #1a1a2e; color: #ff6b35; }}
tr.winner {{ background: rgba(255, 107, 53, 0.1); }}
.response-preview {{ max-width: 300px; font-size: 0.75rem; color: #888; }}
.winner-box {{ background: #1a1a2e; border: 2px solid #ff6b35; border-radius: 8px; padding: 1.5rem; margin: 1rem 0; }}
.winner-box pre {{ white-space: pre-wrap; font-size: 0.8rem; color: #ccc; }}
.meta {{ color: #666; font-size: 0.8rem; }}
.score-bar {{ display: inline-block; height: 12px; background: #ff6b35; border-radius: 3px; }}
</style>
</head>
<body>
<h1>🔍 Web Search Prompt Benchmark</h1>
<p class="meta">{metadata.get('timestamp', '')} | {len(QUERIES)} queries × {len(PROMPTS)} prompts = {len(results)} samples | Judge: {metadata.get('judge', 'groq')}</p>

<h2>🏆 Winner: {winner_id} ({sorted_prompts[0][1]['avg_total']:.1f}/25 avg)</h2>
<div class="winner-box">
<pre>{html_lib.escape(winner_prompt)}</pre>
</div>

<h2>📊 Prompt Comparison</h2>
<table>
<tr><th>Rank</th><th>Prompt</th><th>Total</th><th>Direct</th><th>Accuracy</th><th>Concise</th><th>Citations</th><th>No Cop-outs</th><th>Keywords</th><th>Latency</th></tr>
{''.join(rows)}
</table>

<h2>📋 Per-Sample Details</h2>
<table>
<tr><th>Prompt</th><th>Category</th><th>Query</th><th>Total</th><th>Direct</th><th>Cop-out</th><th>Keywords</th><th>Latency</th><th>Response Preview</th></tr>
{''.join(detail_rows)}
</table>

<h2>📝 All Prompt Variants</h2>
{''.join(f'<h3>{pid}</h3><pre style="white-space:pre-wrap;font-size:0.8rem;color:#999;">{html_lib.escape(p)}</pre>' for pid, p in PROMPTS.items())}

</body></html>"""

    with open(filename, "w") as f:
        f.write(dashboard)
    return filename


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def run_benchmark(judge: str = "groq"):
    """Run full prompt benchmark."""
    print("=" * 72)
    print("  WEB SEARCH PROMPT BENCHMARK")
    print(f"  {len(PROMPTS)} prompts × {len(QUERIES)} queries = {len(PROMPTS) * len(QUERIES)} samples")
    print(f"  Judge: {judge}")
    print("=" * 72)

    if not os.environ.get("GROQ_API_KEY"):
        print("❌ GROQ_API_KEY not set")
        sys.exit(1)

    all_results: List[SampleResult] = []
    prompt_scores: Dict[str, Dict] = {}

    # Step 1: Pre-fetch search results (shared across all prompts)
    print("\n📡 Fetching search results for all queries...")
    search_cache: Dict[str, tuple] = {}
    for q in QUERIES:
        results = web_search(q["query"])
        context = format_results_for_llm(results)
        search_cache[q["query"]] = (results, context)
        print(f"  ✓ '{q['query'][:50]}' → {len(results)} results")

    # Step 2: Run each prompt variant against all queries
    for prompt_id, system_prompt in PROMPTS.items():
        print(f"\n{'=' * 72}")
        print(f"  TESTING: {prompt_id}")
        print(f"{'=' * 72}")

        samples = []
        for q in QUERIES:
            search_results, search_context = search_cache[q["query"]]

            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Web search results:\n{search_context}\n\nQuestion: {q['query']}"},
            ]

            # Call LLM
            llm_result = groq_chat(messages)
            if llm_result.get("error"):
                print(f"  ❌ {q['query'][:40]} — LLM error: {llm_result['error']}")
                sample = SampleResult(
                    prompt_id=prompt_id, query=q["query"], category=q["category"],
                    response="", latency_ms=llm_result.get("latency_ms", 0),
                    search_result_count=len(search_results), error=str(llm_result["error"]),
                )
                samples.append(sample)
                time.sleep(2)  # rate limit backoff
                continue

            response = llm_result["response"]
            latency = llm_result["latency_ms"]

            # Keyword hit rate (fast, no LLM)
            kw_rate = keyword_hit_rate(response, q.get("expect_keywords", []))

            sample = SampleResult(
                prompt_id=prompt_id, query=q["query"], category=q["category"],
                response=response, latency_ms=latency,
                search_result_count=len(search_results),
                keyword_hit_rate=kw_rate,
            )

            # LLM-as-judge scoring
            judge_scores = judge_response(q["query"], search_context, response, judge)
            if not judge_scores.get("error"):
                sample.directness = judge_scores.get("directness", 0)
                sample.accuracy = judge_scores.get("accuracy", 0)
                sample.conciseness = judge_scores.get("conciseness", 0)
                sample.citation_quality = judge_scores.get("citation_quality", 0)
                sample.no_copouts = judge_scores.get("no_copouts", 0)
                sample.total = judge_scores.get("total", 0)
                sample.judge_note = judge_scores.get("note", "")
            else:
                sample.error = judge_scores["error"]

            samples.append(sample)

            status = "✅" if sample.total >= 20 else "⚠️" if sample.total >= 15 else "❌"
            print(f"  {status} {q['category']:12s} | {sample.total:2d}/25 | kw={kw_rate:.0%} | {latency}ms | {q['query'][:40]}")

            time.sleep(0.5)  # rate limit buffer

        all_results.extend(samples)

        # Aggregate prompt scores
        scored = [s for s in samples if s.total > 0]
        if scored:
            prompt_scores[prompt_id] = {
                "avg_total": statistics.mean(s.total for s in scored),
                "avg_directness": statistics.mean(s.directness for s in scored),
                "avg_accuracy": statistics.mean(s.accuracy for s in scored),
                "avg_conciseness": statistics.mean(s.conciseness for s in scored),
                "avg_citation_quality": statistics.mean(s.citation_quality for s in scored),
                "avg_no_copouts": statistics.mean(s.no_copouts for s in scored),
                "avg_keyword_hit": statistics.mean(s.keyword_hit_rate for s in scored),
                "avg_latency_ms": statistics.mean(s.latency_ms for s in scored),
                "sample_count": len(scored),
            }

    # Step 3: Generate reports
    print("\n" + "=" * 72)
    print("  RESULTS SUMMARY")
    print("=" * 72)

    sorted_prompts = sorted(prompt_scores.items(), key=lambda x: x[1]["avg_total"], reverse=True)
    for rank, (pid, scores) in enumerate(sorted_prompts, 1):
        medal = "🥇" if rank == 1 else "🥈" if rank == 2 else "🥉" if rank == 3 else f"#{rank}"
        print(f"  {medal} {pid:20s} | {scores['avg_total']:.1f}/25 | "
              f"direct={scores['avg_directness']:.1f} acc={scores['avg_accuracy']:.1f} "
              f"concise={scores['avg_conciseness']:.1f} cite={scores['avg_citation_quality']:.1f} "
              f"no-copout={scores['avg_no_copouts']:.1f} | kw={scores['avg_keyword_hit']:.0%}")

    metadata = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "judge": judge,
        "model": "llama-3.3-70b-versatile",
        "prompt_count": len(PROMPTS),
        "query_count": len(QUERIES),
        "total_samples": len(all_results),
    }

    # HTML dashboard
    html_path = generate_dashboard(all_results, prompt_scores, metadata)
    print(f"\n  📊 HTML dashboard: {html_path}")

    # JSON report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = f"web_search_prompt_benchmark_{ts}.json"
    with open(json_path, "w") as f:
        json.dump({
            "metadata": metadata,
            "prompt_scores": prompt_scores,
            "prompts": PROMPTS,
            "samples": [asdict(s) for s in all_results],
        }, f, indent=2)
    print(f"  📄 JSON report: {json_path}")

    # Winner recommendation
    if sorted_prompts:
        winner = sorted_prompts[0]
        print(f"\n  🏆 WINNER: {winner[0]} — {winner[1]['avg_total']:.1f}/25 average")
        print(f"     Copy this prompt to websocket.py + service.py")

    return sorted_prompts[0][0] if sorted_prompts else None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Web Search Prompt Benchmark")
    parser.add_argument("--judge", default="groq", choices=["groq", "openai"],
                        help="LLM judge provider (default: groq)")
    args = parser.parse_args()
    run_benchmark(judge=args.judge)
