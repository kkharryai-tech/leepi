#!/usr/bin/env python3
"""
Prompt A/B Benchmark for Presentation Agent

Tests 3 outline × 3 slide prompt variants = 9 combinations against
the same cached transcript. Measures slide quality automatically.

Usage:
    # Requires OPENAI_API_KEY in environment
    python backend/scripts/benchmark_slide_prompts.py

    # Use a specific transcript file
    python backend/scripts/benchmark_slide_prompts.py --transcript /path/to/file.txt

Output: backend/scripts/prompt_benchmark_results/*.json + comparison table
"""

import asyncio
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

SLIDE_COUNT = 8
MODEL = "gpt-4o"
RESULTS_DIR = Path(__file__).parent / "prompt_benchmark_results"

VALID_SECTION_TYPES = {
    "header", "text", "key_value", "table", "metric",
    "list", "alert", "checklist", "timeline", "chart_bar", "chart_pie",
}

# ---------------------------------------------------------------------------
# Prompt Variants
# ---------------------------------------------------------------------------

# ── Outline Prompts ──

OUTLINE_V1 = (
    "You are a presentation architect. Given source content and user instructions, "
    "plan a structured slide deck. Return ONLY a JSON array.\n\n"
    "Available slide types:\n"
    "- header: Title slide (data: {content, subtitle})\n"
    "- list: Bullet points (data: {style: 'unordered', items: [...]})\n"
    "- metric: Big number + label (data: {value, label, unit, trend})\n"
    "- key_value: Comparison grid (data: {items: [{key, value}, ...]})\n"
    "- text: Narrative paragraph (data: {content: 'markdown text'})\n"
    "- table: Data table (data: {headers: [...], rows: [[...]]})\n"
    "- chart_bar: Bar chart (data: {labels: [...], datasets: [{label, data: [...]}]})\n"
    "- chart_pie: Pie chart (data: {labels: [...], datasets: [{data: [...]}]})\n"
    "- timeline: Events (data: {items: [{date, title, description}]})\n\n"
    "Rules:\n"
    "- Slide 1 MUST be type 'header' (title slide)\n"
    "- Slide 2 should be 'list' (agenda)\n"
    "- Last slide should be takeaways or conclusion\n"
    "- Use 'metric' for any statistics or numbers\n"
    "- Use 'chart_bar' or 'chart_pie' for data comparisons\n"
    "- Each slide focuses on ONE idea\n"
    "- Brief should be specific enough that another LLM can generate the slide content"
)

OUTLINE_V2 = (
    "You are a presentation architect. Given source content, plan a structured slide deck.\n\n"
    "IMPORTANT: Before generating slides, determine the NARRATIVE ARC of the presentation.\n"
    "Every presentation should follow a logical story structure:\n"
    "  1. Establish context or a hook\n"
    "  2. Build complexity — show what's new, what changed, what matters\n"
    "  3. Resolve — key takeaways, implications, what to do next\n"
    "Each slide should advance this arc, not just list topics.\n\n"
    "DETECT the content type (product review, keynote recap, tutorial, interview, etc.) "
    "and structure slides accordingly:\n"
    "  - Product review → Hook / Features / Comparison / Verdict\n"
    "  - Keynote recap → Big Announcements / Deep Dives / Impact / What's Next\n"
    "  - Tutorial → Problem / Solution Steps / Demo Results / Takeaways\n\n"
    "TITLE FRAMING: Titles should frame an insight, not just name a topic.\n"
    "  BAD: 'Battery Life' / 'Software Updates' / 'Pricing'\n"
    "  GOOD: 'Why Battery Life Is the Real Differentiator' / '5 iOS Changes That Matter Most'\n\n"
    "Available slide types:\n"
    "- header: Title slide (data: {content, subtitle})\n"
    "- list: Bullet points, 3-5 items max\n"
    "- metric: Single key number with context — ONLY when a specific number exists in source\n"
    "- key_value: Side-by-side comparison, 3-6 pairs\n"
    "- text: Short narrative, max 3 sentences\n"
    "- table: Data comparison with 2+ dimensions — ONLY when structured data exists\n"
    "- chart_bar: Bar chart — ONLY when 3+ comparable numeric values exist in source\n"
    "- chart_pie: Pie chart — ONLY when percentage/proportion data exists\n"
    "- timeline: Chronological events or process steps\n\n"
    "Rules:\n"
    "- Slide 1 = 'header' with an insight-framing title and descriptive subtitle\n"
    "- Last slide = takeaways as memorable standalone statements, not topic summaries\n"
    "- Each brief MUST include the specific facts, numbers, or quotes from the source\n"
    "- Do NOT assign chart/metric/table types unless you can cite the specific data\n"
    "- relevant_context_hint should be a key phrase that appears in the source text\n\n"
    "Return ONLY a JSON array."
)

OUTLINE_V3 = (
    "You are a presentation architect. Given source content, plan a structured slide deck.\n\n"
    "STEP 1 — EXTRACT SOURCE FACTS:\n"
    "Before planning any slides, mentally extract all factual claims from the source:\n"
    "- Specific numbers, prices, percentages, dates\n"
    "- Named entities (products, companies, people)\n"
    "- Comparisons made in the source\n"
    "- Direct quotes or strong opinions\n"
    "- Features, capabilities, limitations mentioned\n\n"
    "STEP 2 — CLASSIFY each fact cluster into a slide type:\n"
    "- Single big number → metric\n"
    "- 2 things compared side-by-side → key_value\n"
    "- 3+ items in a category → list\n"
    "- 3+ comparable numbers → chart_bar or table\n"
    "- Proportions/shares → chart_pie\n"
    "- Chronological sequence → timeline\n"
    "- Narrative explanation → text\n"
    "- If no specific data exists for a cluster, use 'list' or 'text' — NEVER fabricate data\n\n"
    "STEP 3 — ARRANGE into a narrative arc:\n"
    "- Hook/context → Details/evidence → Implications/takeaways\n"
    "- Title slide frames the story, not just the topic\n"
    "- Last slide distills 3-5 memorable insights\n\n"
    "Available slide types: header, list, metric, key_value, text, table, chart_bar, chart_pie, timeline\n\n"
    "Each brief MUST list the specific source facts this slide will use.\n"
    "relevant_context_hint = a verbatim phrase from the source to locate the data.\n\n"
    "Return ONLY a JSON array."
)

OUTLINE_PROMPTS = {
    "outline_v1": OUTLINE_V1,
    "outline_v2": OUTLINE_V2,
    "outline_v3": OUTLINE_V3,
}

# ── Per-Slide Prompts ──

SLIDE_V1 = (
    "You are generating slide {slide_num} of {total} "
    "for a Professional presentation aimed at General audience.\n\n"
    "Return ONLY a JSON object with keys: type, title, data.\n"
    "The 'data' object must match the schema for the slide type.\n\n"
    "Type schemas:\n"
    "- header: {{content: str, subtitle: str}}\n"
    "- text: {{content: str}}  (markdown supported)\n"
    "- list: {{style: 'ordered'|'unordered', items: [str, ...]}}\n"
    "- metric: {{value: str, label: str, unit: str, trend: str}}\n"
    "- key_value: {{items: [{{key: str, value: str}}, ...]}}\n"
    "- table: {{headers: [str, ...], rows: [[str, ...], ...]}}\n"
    "- chart_bar: {{labels: [str], datasets: [{{label: str, data: [num]}}]}}\n"
    "- chart_pie: {{labels: [str], datasets: [{{data: [num]}}]}}\n"
    "- timeline: {{items: [{{date: str, title: str, description: str}}]}}\n\n"
    "Rules:\n"
    "- Keep bullet points to 4-5 per slide\n"
    "- Metrics should use real data from the source content\n"
    "- Be concise — this is a slide, not a document\n"
    "- Return ONLY valid JSON, no other text"
)

SLIDE_V2 = (
    "You are generating slide {slide_num} of {total} "
    "for a Professional presentation.\n\n"
    "Return ONLY a JSON object with keys: type, title, data.\n\n"
    "CRITICAL RULES:\n"
    "- Write bullet points as ACTIVE, INSIGHT-LED statements.\n"
    "  GOOD: 'Battery lasts 5 days vs Whoop's 4 — 25% longer'\n"
    "  BAD: 'The device has good battery life'\n"
    "- For metric type: value MUST be a specific number from the source. "
    "If no number exists, switch to 'list' or 'text' type instead.\n"
    "- For chart_bar/chart_pie: ALL labels and data values MUST come from the source. "
    "If you can't find 3+ specific numbers to compare, use 'table' or 'key_value' instead.\n"
    "- For table: headers and rows must reflect actual source data, not invented categories.\n"
    "- NEVER show 'N/A', 'No data available', or fabricated numbers.\n"
    "- Maximum 3-5 bullet points per list slide.\n"
    "- Text slides: max 3 sentences. Lead with the key insight.\n\n"
    "Type schemas:\n"
    "- header: {{content: str, subtitle: str}}\n"
    "- text: {{content: str}}\n"
    "- list: {{style: 'unordered', items: [str, ...]}}\n"
    "- metric: {{value: str, label: str, unit: str, trend: str}}\n"
    "- key_value: {{items: [{{key: str, value: str}}, ...]}}\n"
    "- table: {{headers: [str, ...], rows: [[str, ...], ...]}}\n"
    "- chart_bar: {{labels: [str], datasets: [{{label: str, data: [num]}}]}}\n"
    "- chart_pie: {{labels: [str], datasets: [{{data: [num]}}]}}\n"
    "- timeline: {{items: [{{date: str, title: str, description: str}}]}}\n\n"
    "Return ONLY valid JSON."
)

SLIDE_V3 = (
    "You are generating slide {slide_num} of {total} "
    "for a Professional presentation.\n\n"
    "Return ONLY a JSON object with keys: type, title, data.\n\n"
    "CONTENT QUALITY RULES:\n"
    "1. INSIGHT-LED: Every bullet/sentence should lead with the insight or data point, "
    "not a generic description. 'Costs dropped 40% when teams adopted X' not 'X reduces costs.'\n"
    "2. DATA INTEGRITY: Only use metric/chart_bar/chart_pie/table when you have SPECIFIC "
    "numbers from the source. If the source says 'significantly improved' without a number, "
    "use 'text' or 'list' — never invent data.\n"
    "3. NARRATIVE CONTINUITY: This slide is part of a story. "
    "If this is an early slide, set up what's coming. If late, reference what was established.\n"
    "4. VERBOSITY: Target level 5/10. Slides should be scannable in 5 seconds. "
    "3-4 bullet points per list. 2-3 sentences max for text. One big number for metric.\n"
    "5. TITLE AS INSIGHT: The slide title itself should convey the key takeaway. "
    "'Battery Lasts 25% Longer Than Competitors' not 'Battery Comparison'.\n\n"
    "TYPE-SPECIFIC RULES:\n"
    "- list: Start each item with a verb or data point. 3-5 items.\n"
    "- metric: value = exact number from source. If none exists, switch to text.\n"
    "- key_value: 3-6 pairs. Each value should be specific, not vague.\n"
    "- chart_bar: 3-6 labeled bars with real numbers. No zeros or placeholders.\n"
    "- table: 2-4 columns, 3-6 rows. All cells populated from source data.\n"
    "- text: Max 3 sentences. First sentence = key insight. Rest = evidence.\n"
    "- header: Title frames the story. Subtitle adds context or scope.\n\n"
    "Type schemas:\n"
    "- header: {{content: str, subtitle: str}}\n"
    "- text: {{content: str}}\n"
    "- list: {{style: 'unordered', items: [str, ...]}}\n"
    "- metric: {{value: str, label: str, unit: str, trend: str}}\n"
    "- key_value: {{items: [{{key: str, value: str}}, ...]}}\n"
    "- table: {{headers: [str, ...], rows: [[str, ...], ...]}}\n"
    "- chart_bar: {{labels: [str], datasets: [{{label: str, data: [num]}}]}}\n"
    "- chart_pie: {{labels: [str], datasets: [{{data: [num]}}]}}\n"
    "- timeline: {{items: [{{date: str, title: str, description: str}}]}}\n\n"
    "Return ONLY valid JSON."
)

SLIDE_PROMPTS = {
    "slide_v1": SLIDE_V1,
    "slide_v2": SLIDE_V2,
    "slide_v3": SLIDE_V3,
}


# ---------------------------------------------------------------------------
# LLM Calls
# ---------------------------------------------------------------------------

async def generate_outline(client: AsyncOpenAI, system_prompt: str, transcript: str) -> list[dict]:
    """Generate slide outline from transcript."""
    user_prompt = (
        f"Create exactly {SLIDE_COUNT} slides.\n"
        f"Audience: General\nStyle: Professional\n\n"
        f"Source content:\n{transcript[:30000]}\n\n"
        "Return a JSON array of slide briefs:\n"
        '[{"slide_num": 1, "title": "...", "type": "header", "brief": "...", '
        '"relevant_context_hint": "..."}]\n'
        "Return ONLY the JSON array, no other text."
    )

    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=3000,
    )

    content = response.choices[0].message.content or "[]"
    return _parse_json_array(content)


async def generate_slide(
    client: AsyncOpenAI,
    system_template: str,
    brief: dict,
    outline: list[dict],
    transcript: str,
) -> dict:
    """Generate a single slide from its brief."""
    total = len(outline)
    slide_num = brief.get("slide_num", 1)

    system_prompt = system_template.format(slide_num=slide_num, total=total)

    outline_summary = "\n".join(
        f"  {b.get('slide_num', i+1)}. [{b.get('type', '?')}] {b.get('title', '?')}"
        for i, b in enumerate(outline)
    )

    # Find relevant context
    relevant_context = transcript[:15000]
    hint = brief.get("relevant_context_hint", "")
    if hint:
        hint_lower = hint.lower()
        for paragraph in transcript.split("\n\n"):
            if hint_lower in paragraph.lower():
                relevant_context = paragraph[:8000]
                break

    user_prompt = (
        f"Full outline (for context — generate slide {slide_num} only):\n"
        f"{outline_summary}\n\n"
        f"This slide:\n"
        f"  Title: {brief.get('title', '')}\n"
        f"  Type: {brief.get('type', 'text')}\n"
        f"  Brief: {brief.get('brief', '')}\n\n"
        f"Relevant source content:\n{relevant_context}\n\n"
        f'Return: {{"type": "{brief.get("type", "text")}", "title": "{brief.get("title", "")}", "data": {{...}}}}'
    )

    response = await client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=1500,
    )

    content = response.choices[0].message.content or "{}"
    section = _parse_json_object(content)
    section.setdefault("type", brief.get("type", "text"))
    section.setdefault("title", brief.get("title", ""))
    section.setdefault("data", {})
    return section


# ---------------------------------------------------------------------------
# JSON Parsing (same as presentation.py)
# ---------------------------------------------------------------------------

def _parse_json_array(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = text.rstrip("`").strip()
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r"\[.*\]", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return []


def _parse_json_object(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"```(?:json)?\s*", "", text)
        text = text.rstrip("`").strip()
    try:
        result = json.loads(text)
        if isinstance(result, dict):
            return result
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {}


# ---------------------------------------------------------------------------
# Quality Metrics
# ---------------------------------------------------------------------------

def score_result(sections: list[dict]) -> dict[str, Any]:
    """Compute quality metrics for a set of slides."""
    types_used = set()
    has_numbers = 0
    insight_titles = 0
    total_content_len = 0
    chart_valid = 0
    chart_total = 0
    empty_data = 0

    for s in sections:
        stype = s.get("type", "?")
        title = s.get("title", "")
        data = s.get("data", {})
        types_used.add(stype)

        # Content length
        content_str = json.dumps(data)
        total_content_len += len(content_str)

        # Has specific numbers?
        numbers = re.findall(r'\b\d+(?:\.\d+)?(?:%|x|X)?\b', content_str)
        if len(numbers) >= 1 and stype != "header":
            has_numbers += 1

        # Insight-led title? (contains a verb, comparison, or number)
        insight_words = ["why", "how", "vs", "versus", "better", "best", "worst",
                         "key", "critical", "real", "actually", "change", "impact",
                         "difference", "matter", "important"]
        title_lower = title.lower()
        if any(w in title_lower for w in insight_words) or re.search(r'\d', title):
            insight_titles += 1

        # Chart validity
        if stype in ("chart_bar", "chart_pie"):
            chart_total += 1
            datasets = data.get("datasets", [])
            labels = data.get("labels", [])
            if labels and datasets and any(d.get("data") for d in datasets):
                data_vals = datasets[0].get("data", [])
                if len(data_vals) >= 2 and all(isinstance(v, (int, float)) for v in data_vals):
                    if sum(data_vals) > 0:
                        chart_valid += 1

        # Empty data check
        if not data or data == {} or content_str in ('{}', '{"content": ""}'):
            empty_data += 1

    return {
        "slide_count": len(sections),
        "types_used": len(types_used),
        "types_list": sorted(types_used),
        "has_numbers": has_numbers,
        "insight_titles": insight_titles,
        "avg_content_len": total_content_len // max(len(sections), 1),
        "chart_valid": f"{chart_valid}/{chart_total}" if chart_total else "no charts",
        "empty_data": empty_data,
    }


# ---------------------------------------------------------------------------
# Main Benchmark
# ---------------------------------------------------------------------------

async def run_variant(
    client: AsyncOpenAI,
    outline_id: str,
    slide_id: str,
    transcript: str,
) -> dict:
    """Run one (outline, slide) variant and return scored result."""
    print(f"  Running {outline_id} + {slide_id}...", end="", flush=True)
    t0 = time.time()

    # Step 1: Outline (with retry)
    outline_prompt = OUTLINE_PROMPTS[outline_id]
    for attempt in range(3):
        try:
            briefs = await generate_outline(client, outline_prompt, transcript)
            break
        except Exception as e:
            if "429" in str(e):
                await asyncio.sleep(15 * (attempt + 1))
            else:
                raise

    # Step 2: Per-slide (sequential to avoid rate limits)
    slide_template = SLIDE_PROMPTS[slide_id]
    sections = []
    for brief in briefs[:SLIDE_COUNT]:
        for attempt in range(3):
            try:
                section = await generate_slide(client, slide_template, brief, briefs, transcript)
                sections.append(section)
                break
            except Exception as e:
                if "429" in str(e) or "rate_limit" in str(e).lower():
                    wait = 10 * (attempt + 1)
                    print(f"\n    Rate limited, waiting {wait}s...", end="", flush=True)
                    await asyncio.sleep(wait)
                else:
                    print(f"\n    Error: {e}", end="", flush=True)
                    sections.append({"type": "text", "title": brief.get("title", ""), "data": {"content": f"Error: {e}"}})
                    break

    elapsed = time.time() - t0
    sections = list(sections)

    # Score
    metrics = score_result(sections)
    metrics["elapsed_s"] = round(elapsed, 1)

    print(f" done ({elapsed:.1f}s, {len(sections)} slides)")

    return {
        "outline_id": outline_id,
        "slide_id": slide_id,
        "briefs": briefs,
        "sections": sections,
        "metrics": metrics,
    }


async def main():
    parser = argparse.ArgumentParser(description="Benchmark slide prompt variants")
    parser.add_argument("--transcript", default="/tmp/wwdc_transcript.txt",
                        help="Path to cached transcript file")
    parser.add_argument("--variants", default="all",
                        help="Comma-separated: 'all' or 'v1_v1,v2_v2,v3_v3'")
    args = parser.parse_args()

    # Load transcript
    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        print(f"ERROR: Transcript not found at {transcript_path}")
        print("Run: python -c \"from youtube_transcript_api import YouTubeTranscriptApi; "
              "api=YouTubeTranscriptApi(); s=api.fetch('_gCXmKjDecU'); "
              "open('/tmp/wwdc_transcript.txt','w').write(' '.join(x.text for x in s))\"")
        sys.exit(1)

    transcript = transcript_path.read_text()
    print(f"Transcript: {len(transcript)} chars from {transcript_path}")

    # OpenAI client
    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        print("ERROR: OPENAI_API_KEY not set")
        sys.exit(1)
    client = AsyncOpenAI(api_key=api_key)

    # Build variant list
    if args.variants == "all":
        variants = [
            (oid, sid)
            for oid in OUTLINE_PROMPTS
            for sid in SLIDE_PROMPTS
        ]
    else:
        variants = []
        for v in args.variants.split(","):
            parts = v.strip().split("_", 1)
            if len(parts) == 2:
                variants.append((f"outline_{parts[0]}", f"slide_{parts[1]}"))

    print(f"\nRunning {len(variants)} variants × {SLIDE_COUNT} slides each\n")

    # Run all variants
    results = []
    for outline_id, slide_id in variants:
        result = await run_variant(client, outline_id, slide_id, transcript)
        results.append(result)

    # Save results
    RESULTS_DIR.mkdir(exist_ok=True)
    for r in results:
        outfile = RESULTS_DIR / f"{r['outline_id']}_{r['slide_id']}.json"
        with open(outfile, "w") as f:
            json.dump(r, f, indent=2, default=str)

    # Print comparison table
    print(f"\n{'='*90}")
    print(f"{'Variant':<25} {'Slides':>6} {'Types':>6} {'Numbers':>8} {'Insight':>8} "
          f"{'AvgLen':>7} {'Charts':>10} {'Empty':>6} {'Time':>6}")
    print(f"{'='*90}")

    for r in results:
        m = r["metrics"]
        label = f"{r['outline_id'].replace('outline_', 'O')}+{r['slide_id'].replace('slide_', 'S')}"
        print(f"{label:<25} {m['slide_count']:>6} {m['types_used']:>5}/9 "
              f"{m['has_numbers']:>7}/8 {m['insight_titles']:>7}/8 "
              f"{m['avg_content_len']:>7} {m['chart_valid']:>10} "
              f"{m['empty_data']:>6} {m['elapsed_s']:>5}s")

    print(f"{'='*90}")

    # Print slide titles for each variant
    print(f"\n{'='*90}")
    print("SLIDE TITLES BY VARIANT")
    print(f"{'='*90}")
    for r in results:
        label = f"{r['outline_id'].replace('outline_', 'O')}+{r['slide_id'].replace('slide_', 'S')}"
        print(f"\n  {label}:")
        for i, s in enumerate(r["sections"], 1):
            stype = s.get("type", "?")
            title = s.get("title", "?")
            print(f"    {i}. [{stype:<10}] {title}")

    print(f"\nResults saved to {RESULTS_DIR}/")


if __name__ == "__main__":
    asyncio.run(main())
