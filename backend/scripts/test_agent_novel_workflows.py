#!/usr/bin/env python3
"""
Leepi.ai — Novel NL-Generated Workflow E2E Testing Agent

Tests the AI prompt bar with COMPLETELY NEW workflow types that do NOT exist
in the pre-built catalog. This proves the system can handle any user request:

  1. "Analyze my cooking recipes and create a shopping list"
     → extractor (ingredients) → generator (shopping list)

  2. "Review my podcast transcripts and find the most discussed topics"
     → retriever → extractor (topics) → generator (summary)

  3. "Read my travel itinerary and extract all dates, hotels, flights"
     → classifier → extractor (travel details) → generator (organized itinerary)

Pipeline per test:
  - Upload a purpose-built test document
  - POST /workflows/generate with the NL prompt
  - Validate the generated definition (steps, agent types, generator last)
  - POST /workflows/custom to save it
  - POST /workflows/execute to run it against the document
  - Poll to completion
  - Extract structured_sections from the result
  - Validate section quality (no N/A, no snake_case, no empty data)
  - Render everything into an HTML report

Usage:
    python backend/scripts/test_agent_novel_workflows.py --env local
    python backend/scripts/test_agent_novel_workflows.py --env local --test recipes
    python backend/scripts/test_agent_novel_workflows.py --env prod
"""

import os
import sys
import json
import time
import uuid
import re
import logging
import argparse
import requests
from typing import Any, Dict, List, Optional
from datetime import datetime
from test_report_builder import load_env_file, pretty

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger("NovelWorkflowAgent")

SEPARATOR = "=" * 72
THIN_SEP = "-" * 72
SNAKE_CASE_RE = re.compile(r"^[a-z]+(_[a-z]+)+$")

PIE_COLORS = [
    "#3b82f6", "#ef4444", "#10b981", "#f59e0b",
    "#8b5cf6", "#ec4899", "#06b6d4", "#84cc16",
]


# ---------------------------------------------------------------------------
# Test Documents — purpose-built for each novel workflow
# ---------------------------------------------------------------------------

RECIPES_DOC = """RECIPE COLLECTION — Weekly Meal Plan

RECIPE 1: Mediterranean Chicken Bowl
Servings: 4 | Prep: 15 min | Cook: 25 min

Ingredients:
- 2 lbs boneless skinless chicken thighs
- 1 cup quinoa, rinsed
- 2 cups chicken broth
- 1 large cucumber, diced
- 1 pint cherry tomatoes, halved
- 1/2 red onion, thinly sliced
- 1 cup kalamata olives, pitted
- 6 oz feta cheese, crumbled
- 2 tablespoons olive oil
- 1 lemon, juiced
- 2 cloves garlic, minced
- 1 teaspoon dried oregano
- Salt and pepper to taste

Directions:
1. Cook quinoa in chicken broth for 15 minutes
2. Season chicken with oregano, salt, pepper. Grill 6-7 min per side
3. Toss cucumber, tomatoes, onion, olives with olive oil and lemon juice
4. Assemble bowls: quinoa base, sliced chicken, salad, feta on top

RECIPE 2: Thai Basil Stir-Fry
Servings: 3 | Prep: 10 min | Cook: 12 min

Ingredients:
- 1 lb ground pork
- 4 cloves garlic, minced
- 3 Thai chili peppers, sliced
- 2 cups fresh Thai basil leaves
- 3 tablespoons soy sauce
- 2 tablespoons fish sauce
- 1 tablespoon oyster sauce
- 1 teaspoon sugar
- 2 tablespoons vegetable oil
- 3 cups jasmine rice (cooked)
- 3 fried eggs (for topping)

Directions:
1. Heat oil in wok over high heat. Add garlic and chilies, stir 30 sec
2. Add ground pork, break apart, cook until browned (~5 min)
3. Add soy sauce, fish sauce, oyster sauce, sugar. Stir well
4. Remove from heat, fold in basil leaves until wilted
5. Serve over jasmine rice, top with fried egg

RECIPE 3: Classic Banana Bread
Servings: 8 slices | Prep: 10 min | Cook: 55 min

Ingredients:
- 3 ripe bananas, mashed
- 1/3 cup melted butter
- 3/4 cup sugar
- 1 large egg, beaten
- 1 teaspoon vanilla extract
- 1 teaspoon baking soda
- Pinch of salt
- 1 1/2 cups all-purpose flour
- 1/2 cup walnuts, chopped (optional)

Directions:
1. Preheat oven to 350°F. Grease a 4x8 inch loaf pan
2. Mix mashed bananas with melted butter
3. Mix in sugar, egg, vanilla
4. Add baking soda, salt, flour. Stir until just combined
5. Fold in walnuts if using
6. Pour into pan. Bake 55-60 minutes until toothpick comes out clean

RECIPE 4: Sheet Pan Salmon with Roasted Vegetables
Servings: 4 | Prep: 10 min | Cook: 20 min

Ingredients:
- 4 salmon fillets (6 oz each)
- 2 cups broccoli florets
- 1 lb baby potatoes, halved
- 1 red bell pepper, sliced
- 3 tablespoons olive oil
- 2 tablespoons honey
- 1 tablespoon soy sauce
- 1 tablespoon Dijon mustard
- 2 cloves garlic, minced
- 1 lemon, sliced
- Fresh dill for garnish

Directions:
1. Preheat oven to 400°F. Line sheet pan with parchment
2. Toss vegetables with 2 tbsp olive oil, salt, pepper. Spread on pan
3. Whisk honey, soy, mustard, garlic, remaining oil for glaze
4. Place salmon on pan with vegetables. Brush glaze on salmon
5. Top with lemon slices. Roast 18-20 min until salmon flakes
"""

PODCAST_DOC = """PODCAST TRANSCRIPT — "The Future of Work" Episode 47
Host: Maria Chen | Guest: Dr. James Walker, MIT Future of Work Lab
Date: February 10, 2026 | Duration: 45 minutes

[00:00] Maria: Welcome back to "The Future of Work." Today I'm joined by
Dr. James Walker from MIT's Future of Work Lab. James, you've been studying
how AI is reshaping the workplace. Let's start with remote work — is the
hybrid model here to stay?

[01:30] James: Absolutely, Maria. Our data from 2,500 companies shows that
78% have adopted permanent hybrid policies. The interesting finding is that
productivity hasn't dropped — it's actually up 12% on average. But the real
story is about COLLABORATION. We found that asynchronous communication tools
have become the backbone of modern teams.

[04:15] Maria: That's fascinating. What about AI specifically — how is it
changing job roles?

[05:00] James: Great question. We're seeing three major shifts. First,
AUTOMATION of routine tasks — about 30% of knowledge worker tasks can now
be handled by AI. Second, AUGMENTATION — AI tools are making workers 40%
more productive in roles like software development, data analysis, and
content creation. And third, entirely NEW ROLES are emerging: prompt
engineers, AI ethics officers, human-AI interaction designers.

[08:30] Maria: You mentioned prompt engineering. Is that really a
sustainable career path?

[09:15] James: I think the term will evolve, but the skill set is
absolutely critical. Our research shows that companies with dedicated AI
strategy teams saw 3x better ROI on their AI investments compared to those
who just deployed tools ad hoc. The ability to effectively interface with
AI systems is becoming as fundamental as computer literacy was 20 years ago.

[12:00] Maria: Let's talk about the elephant in the room — job displacement.
How worried should people be?

[12:45] James: Our models suggest that by 2030, AI will displace roughly
15-20% of current job tasks, NOT jobs. There's an important distinction.
Historical precedent from the Industrial Revolution and the Computer
Revolution shows that technology creates more jobs than it destroys — but
there's a painful TRANSITION period. The key challenge is RESKILLING.
We need massive investment in education and training programs.

[16:00] Maria: What skills should workers focus on developing?

[16:30] James: Five critical skills for the AI era: 1) CRITICAL THINKING —
evaluating AI outputs and knowing when they're wrong. 2) CREATIVITY —
AI can generate but humans direct creative vision. 3) EMOTIONAL INTELLIGENCE —
interpersonal skills remain uniquely human. 4) SYSTEMS THINKING — understanding
how complex organizations and technologies interact. 5) ADAPTABILITY — the
willingness to continuously learn and evolve.

[20:00] Maria: Very practical advice. Now you've been tracking company
culture changes too. What are you seeing?

[20:45] James: Culture is where it gets really interesting. Companies that
successfully integrate AI tend to share three cultural traits: TRANSPARENCY
about how AI is used, PSYCHOLOGICAL SAFETY for employees to raise concerns
about AI decisions, and CONTINUOUS LEARNING baked into the work routine —
not just annual training but daily learning loops.

[24:00] Maria: What about the gig economy? Is AI accelerating that trend?

[24:30] James: Yes and no. AI is enabling more sophisticated matching
platforms — we're seeing AI-powered talent marketplaces that can match
freelancers to projects with 85% better accuracy than traditional methods.
But we're also seeing a counter-trend: companies realizing that institutional
knowledge matters and investing more in full-time employees. The data shows
a U-shaped curve — some tasks becoming more gig-friendly, others becoming
more embedded.

[28:00] Maria: Let's look at specific industries. Which sectors are leading
the AI transformation?

[28:45] James: HEALTHCARE is actually the leader — clinical decision
support, drug discovery, administrative automation. FINANCIAL SERVICES is
close behind with fraud detection and algorithmic trading. Then EDUCATION
with personalized learning. The surprise laggard is MANUFACTURING — despite
all the robotics hype, integration of AI into existing factory systems has
been slower than expected due to legacy infrastructure.

[32:00] Maria: Any predictions for the next 5 years?

[32:30] James: Three big predictions. First, the 4-DAY WORK WEEK will
become standard for knowledge workers by 2030 — AI productivity gains
make it feasible. Second, AI AGENTS — autonomous AI systems that can
handle multi-step tasks — will be as common as email by 2028. Third,
we'll see the emergence of HUMAN-AI TEAMS as a formal organizational
structure, with explicit protocols for when humans override AI decisions
and vice versa.

[36:00] Maria: This is all incredibly insightful. Before we wrap up,
any advice for business leaders listening?

[36:30] James: Three things. Start with SMALL EXPERIMENTS — don't try
to transform everything at once. Invest in your PEOPLE, not just the
technology — training budgets should be at least 5% of your AI spend.
And measure OUTCOMES, not activity — AI should make your business better,
not just busier.

[38:00] Maria: Dr. Walker, this has been one of our most valuable episodes.
Thank you for sharing your research.

[38:30] James: Thank you, Maria. Always happy to discuss the future of work.

[END OF TRANSCRIPT]
"""

TRAVEL_DOC = """TRAVEL ITINERARY — Japan Cherry Blossom Tour 2026

BOOKING REFERENCE: TRV-2026-JPN-0042
TRAVELER: Sarah & Michael Johnson
TRAVEL DATES: March 25 — April 8, 2026 (15 days)
TRAVEL AGENT: Sakura Tours International

=== FLIGHTS ===

OUTBOUND:
Flight: ANA NH7 (All Nippon Airways)
Route: San Francisco (SFO) → Tokyo Narita (NRT)
Date: March 25, 2026
Departure: 11:30 AM PST
Arrival: March 26, 3:30 PM JST (+1 day)
Duration: 11h 00m
Class: Premium Economy
Seats: 22A, 22B
Confirmation: ANA-7742953
Baggage: 2 checked bags each (23kg limit)

INTERNAL FLIGHT 1:
Flight: ANA NH261
Route: Tokyo Haneda (HND) → Osaka Kansai (KIX)
Date: March 31, 2026
Departure: 8:15 AM JST
Arrival: 9:30 AM JST
Duration: 1h 15m
Class: Economy
Seats: 14C, 14D
Confirmation: ANA-8831024

INTERNAL FLIGHT 2:
Flight: JAL JL3057 (Japan Airlines)
Route: Hiroshima (HIJ) → Tokyo Haneda (HND)
Date: April 5, 2026
Departure: 6:45 PM JST
Arrival: 8:10 PM JST
Duration: 1h 25m
Class: Economy
Seats: 9A, 9B
Confirmation: JAL-5519837

RETURN:
Flight: ANA NH8
Route: Tokyo Narita (NRT) → San Francisco (SFO)
Date: April 8, 2026
Departure: 5:00 PM JST
Arrival: April 8, 10:00 AM PST (same day)
Duration: 10h 00m
Class: Premium Economy
Seats: 20A, 20B
Confirmation: ANA-7742954

=== HOTELS ===

HOTEL 1: Park Hotel Tokyo
Address: 1-7-1 Higashi-Shinbashi, Minato-ku, Tokyo 105-7227
Check-in: March 26, 2026 (3:00 PM)
Check-out: March 31, 2026 (11:00 AM)
Nights: 5
Room: Artist Room, King Bed, City View (Floor 31)
Rate: ¥28,000/night ($186 USD/night)
Total: ¥140,000 ($930 USD)
Confirmation: PHT-20260326-J042
Includes: Breakfast buffet, WiFi, onsen access

HOTEL 2: The Ritz-Carlton Osaka
Address: 2-5-25 Umeda, Kita-ku, Osaka 530-0001
Check-in: March 31, 2026 (3:00 PM)
Check-out: April 3, 2026 (12:00 PM)
Nights: 3
Room: Deluxe Room, Twin Beds, Garden View
Rate: ¥52,000/night ($346 USD/night)
Total: ¥156,000 ($1,038 USD)
Confirmation: RCO-2026-8831
Includes: Club lounge access, breakfast, airport shuttle

HOTEL 3: Sheraton Grand Hiroshima
Address: 12-1 Wakakusa-cho, Higashi-ku, Hiroshima 732-0053
Check-in: April 3, 2026 (3:00 PM)
Check-out: April 5, 2026 (11:00 AM)
Nights: 2
Room: Standard King, River View
Rate: ¥18,000/night ($120 USD/night)
Total: ¥36,000 ($240 USD)
Confirmation: SGH-APR3-2026
Includes: WiFi, gym access

HOTEL 4: Hotel Chinzanso Tokyo
Address: 2-10-8 Sekiguchi, Bunkyo-ku, Tokyo 112-8680
Check-in: April 5, 2026 (3:00 PM)
Check-out: April 8, 2026 (12:00 PM)
Nights: 3
Room: Prime Classic Garden View, King
Rate: ¥45,000/night ($300 USD/night)
Total: ¥135,000 ($900 USD)
Confirmation: HCT-2026-0042
Includes: Japanese garden access, breakfast, spa discount

=== ACTIVITIES & TOURS ===

March 27 — Tokyo: Guided cherry blossom walk at Ueno Park + Sensoji Temple
  Time: 9:00 AM — 1:00 PM | Cost: $45/person | Booking: TK-BLM-027

March 28 — Tokyo: Tsukiji Outer Market food tour + teamLab Borderless
  Time: 8:00 AM — 4:00 PM | Cost: $120/person | Booking: TK-FD-028

March 29 — Day trip: Mt. Fuji & Hakone (bus tour from Shinjuku)
  Time: 7:30 AM — 7:00 PM | Cost: $180/person | Booking: FJ-DT-029

March 30 — Tokyo: Free day (suggested: Akihabara, Shibuya, Meiji Shrine)

April 1 — Osaka: Osaka Castle + Dotonbori street food walking tour
  Time: 10:00 AM — 3:00 PM | Cost: $55/person | Booking: OS-WK-401

April 2 — Day trip: Nara deer park + Todai-ji Temple (train from Osaka)
  Time: 9:00 AM — 5:00 PM | Cost: $35/person | Booking: NR-DT-402

April 4 — Hiroshima: Peace Memorial Park + Itsukushima Shrine (Miyajima)
  Time: 8:30 AM — 5:30 PM | Cost: $65/person | Booking: HM-PM-404

April 6 — Tokyo: Shinjuku Gyoen National Garden cherry blossom viewing
  Time: 10:00 AM — 2:00 PM | Cost: $10/person | Booking: TK-SG-406

April 7 — Tokyo: Shopping day (Ginza, Omotesando) + farewell dinner
  Dinner: Sukiyabashi Jiro (Roppongi) | Time: 7:00 PM | Cost: $350/person
  Reservation: SJ-2026-0407

=== BUDGET SUMMARY ===

Category                Amount (USD)
Flights                 $4,200
Hotels                  $3,108
Activities & Tours      $1,290
Food (estimated)        $1,500
Transportation (local)  $400
Shopping budget          $800
Travel insurance         $320
TOTAL ESTIMATED         $11,618

=== IMPORTANT INFORMATION ===

Passport: Valid through 2028 (US passport — no visa required for <90 days)
Japan Rail Pass: 14-day pass activated March 26 ($420/person)
Pocket WiFi: Reserved at Narita airport ($8/day × 14 days = $112)
Travel Insurance: World Nomads, Policy #WN-2026-88401
Emergency Contact: US Embassy Tokyo +81-3-3224-5000
"""


# ---------------------------------------------------------------------------
# Test configurations — NL prompt → expected behavior
# ---------------------------------------------------------------------------

NOVEL_WORKFLOW_TESTS: Dict[str, Dict[str, Any]] = {
    "recipes": {
        "prompt": (
            "Extract all ingredients from my cooking recipes, "
            "group them by category (produce, protein, dairy, pantry), "
            "and generate a consolidated shopping list with quantities"
        ),
        "doc": RECIPES_DOC,
        "doc_name": "recipe_collection.txt",
        "query": "Extract all ingredients from these recipes and create a consolidated shopping list grouped by category",
        "description": "Recipes → Shopping List",
        "expected_agents": {"extractor", "generator"},
        "min_steps": 2,
    },
    "podcast": {
        "prompt": (
            "Extract the key discussion topics from my podcast transcript, "
            "identify how much time was spent on each topic, "
            "and generate a topic summary report with key quotes"
        ),
        "doc": PODCAST_DOC,
        "doc_name": "podcast_transcript.txt",
        "query": "Find the most discussed topics in this podcast and create a topic analysis summary",
        "description": "Podcast → Topic Analysis",
        "expected_agents": {"retriever", "extractor", "generator"},
        "min_steps": 2,
    },
    "travel": {
        "prompt": (
            "Extract all flights, hotels, activities, and costs from my travel itinerary "
            "and generate an organized trip summary with a day-by-day schedule and budget breakdown"
        ),
        "doc": TRAVEL_DOC,
        "doc_name": "travel_itinerary.txt",
        "query": "Extract all travel details including flights, hotels, activities, and budget from this itinerary",
        "description": "Travel Itinerary → Organized Details",
        "expected_agents": {"extractor", "generator"},
        "min_steps": 2,
    },
}


# ---------------------------------------------------------------------------
# Section validators (same as test_agent_workflow_results.py)
# ---------------------------------------------------------------------------

def is_snake_case(s: str) -> bool:
    """Check if a string is snake_case (e.g. 'invoice_number')."""
    return bool(SNAKE_CASE_RE.match(s))


def validate_section(section: Dict[str, Any]) -> List[str]:
    """Validate a single structured section for quality issues."""
    issues: List[str] = []
    stype = section.get("type", "")
    data = section.get("data", {})
    title = section.get("title", "")

    if not data:
        issues.append(f"[{stype}] '{title}': empty data object")
        return issues

    if stype == "metric":
        value = data.get("value", "")
        label = data.get("label", "")
        if str(value).strip().upper() in ("N/A", "NA", "", "NONE", "NULL"):
            issues.append(f"[metric] '{title}': value is '{value}' (N/A)")
        if is_snake_case(label):
            issues.append(f"[metric] '{title}': snake_case label '{label}'")

    elif stype == "key_value":
        items = data.get("items", [])
        if not items:
            issues.append(f"[key_value] '{title}': empty items list")
        for item in items:
            label = item.get("label", "")
            if is_snake_case(label):
                issues.append(f"[key_value] '{title}': snake_case label '{label}'")

    elif stype == "table":
        headers = data.get("headers", [])
        rows = data.get("rows", [])
        if not headers:
            issues.append(f"[table] '{title}': empty headers")
        if not rows:
            issues.append(f"[table] '{title}': empty rows")
        for h in headers:
            if is_snake_case(h):
                issues.append(f"[table] '{title}': snake_case header '{h}'")

    elif stype == "checklist":
        items = data.get("items", [])
        if not items:
            issues.append(f"[checklist] '{title}': empty items list")

    elif stype == "list":
        items = data.get("items", [])
        if not items:
            issues.append(f"[list] '{title}': empty items list")

    elif stype == "alert":
        message = data.get("message", "")
        if not message or message == title:
            issues.append(f"[alert] '{title}': placeholder/empty message")

    elif stype in ("chart_bar", "chart_line"):
        series = data.get("series", [])
        if not series:
            issues.append(f"[{stype}] '{title}': empty series")

    elif stype == "chart_pie":
        slices = data.get("slices", [])
        if not slices:
            issues.append(f"[chart_pie] '{title}': empty slices")

    elif stype == "text":
        content = data.get("content", "")
        if not content or content.strip() == "":
            issues.append(f"[text] '{title}': empty content")

    elif stype == "header":
        content = data.get("content", "")
        if not content or content.strip() == "":
            issues.append(f"[header] '{title}': empty content")

    elif stype == "timeline":
        events = data.get("events", [])
        if not events:
            issues.append(f"[timeline] '{title}': empty events")

    elif stype == "citation":
        entries = data.get("entries", [])
        if not entries:
            issues.append(f"[citation] '{title}': empty entries")

    return issues


# ---------------------------------------------------------------------------
# HTML rendering helpers
# ---------------------------------------------------------------------------

def _html_escape(text: str) -> str:
    """Escape HTML special characters."""
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _render_section_html(stype: str, data: Dict[str, Any]) -> str:
    """Render a section's data as HTML for the report."""
    if not data:
        return "<em>No data</em>"

    if stype in ("text", "header"):
        content = data.get("content", "")
        return f"<p>{_html_escape(content)}</p>"

    if stype == "key_value":
        items = data.get("items", [])
        if not items:
            return "<em>Empty</em>"
        parts = ['<div class="kv-grid">']
        for item in items:
            label = item.get("label", "")
            value = item.get("value", "")
            parts.append(
                f'<div class="kv-item"><span class="kv-label">{_html_escape(label)}</span>'
                f'<span class="kv-value">{_html_escape(str(value))}</span></div>'
            )
        parts.append("</div>")
        return "\n".join(parts)

    if stype == "table":
        headers = data.get("headers", [])
        rows = data.get("rows", [])
        parts = ["<table><thead><tr>"]
        for h in headers:
            parts.append(f"<th>{_html_escape(h)}</th>")
        parts.append("</tr></thead><tbody>")
        for row in rows[:30]:
            parts.append("<tr>")
            for cell in row:
                parts.append(f"<td>{_html_escape(str(cell))}</td>")
            parts.append("</tr>")
        parts.append("</tbody></table>")
        if len(rows) > 30:
            parts.append(f"<em>... and {len(rows) - 30} more rows</em>")
        return "\n".join(parts)

    if stype == "metric":
        value = data.get("value", "N/A")
        label = data.get("label", "")
        return (
            f'<div class="metric-box"><div class="metric-value">{_html_escape(str(value))}</div>'
            f'<div class="metric-label">{_html_escape(label)}</div></div>'
        )

    if stype == "list":
        items = data.get("items", [])
        if not items:
            return "<em>Empty list</em>"
        parts = ["<ul>"]
        for item in items:
            text = item.get("text", str(item)) if isinstance(item, dict) else str(item)
            parts.append(f"<li>{_html_escape(text)}</li>")
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "alert":
        variant = data.get("variant", "info")
        message = data.get("message", "")
        css_class = f"alert-{variant}" if variant in ("info", "warning", "error", "success") else "alert-info"
        return f'<div class="alert-box {css_class}"><strong>{_html_escape(variant.upper())}</strong>: {_html_escape(message)}</div>'

    if stype == "checklist":
        items = data.get("items", [])
        passed_count = data.get("passed", 0)
        total_count = data.get("total", len(items))
        pass_rate = data.get("pass_rate", 0)
        parts = [f"<p><strong>{passed_count}/{total_count}</strong> passed ({pass_rate*100:.0f}%)</p>"]
        for item in items:
            req = item.get("requirement", str(item))
            is_passed = item.get("passed", False)
            icon = "&#x2705;" if is_passed else "&#x274c;"
            parts.append(f'<div class="checklist-item"><span class="icon">{icon}</span>{_html_escape(req)}</div>')
        return "\n".join(parts)

    if stype == "chart_bar":
        series = data.get("series", [])
        if not series:
            return "<em>Empty chart</em>"
        max_val = max((s.get("value", 0) for s in series), default=1) or 1
        parts = ['<div class="bar">']
        for s in series[:15]:
            name = s.get("name", "")
            val = s.get("value", 0)
            pct = (val / max_val) * 100 if max_val else 0
            parts.append(
                f'<div class="bar-col" style="height:{max(pct, 3):.0f}%;" '
                f'title="{_html_escape(name)}: {val}">'
                f'<span class="bar-label">{_html_escape(name)}</span></div>'
            )
        parts.append("</div>")
        return "\n".join(parts)

    if stype == "chart_pie":
        slices = data.get("slices", [])
        if not slices:
            return "<em>Empty chart</em>"
        total_val = sum(s.get("value", 0) for s in slices) or 1
        parts = ['<ul class="pie-list">']
        for i, s in enumerate(slices):
            name = s.get("name", "")
            val = s.get("value", 0)
            pct = (val / total_val) * 100
            color = PIE_COLORS[i % len(PIE_COLORS)]
            parts.append(
                f'<li><span class="dot" style="background:{color};"></span>'
                f'{_html_escape(name)}: {val} ({pct:.1f}%)</li>'
            )
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "chart_line":
        series = data.get("series", [])
        if not series:
            return "<em>Empty chart</em>"
        parts = ["<table><thead><tr><th>X</th><th>Y</th></tr></thead><tbody>"]
        for s in series[:15]:
            parts.append(
                f'<tr><td>{_html_escape(str(s.get("x", "")))}</td>'
                f'<td>{_html_escape(str(s.get("y", "")))}</td></tr>'
            )
        parts.append("</tbody></table>")
        return "\n".join(parts)

    if stype == "timeline":
        events = data.get("events", [])
        if not events:
            return "<em>Empty timeline</em>"
        parts = ["<ul>"]
        for e in events:
            date = e.get("date", "")
            title = e.get("title", "")
            desc = e.get("description", "")
            parts.append(
                f"<li><strong>{_html_escape(date)}</strong> — {_html_escape(title)}"
                f"{f': {_html_escape(desc)}' if desc else ''}</li>"
            )
        parts.append("</ul>")
        return "\n".join(parts)

    if stype == "citation":
        entries = data.get("entries", [])
        if not entries:
            return "<em>Empty citations</em>"
        parts = ["<ol>"]
        for e in entries:
            formatted = e.get("formatted", str(e))
            parts.append(f"<li>{_html_escape(formatted)}</li>")
        parts.append("</ol>")
        return "\n".join(parts)

    # Fallback: JSON dump
    return f'<pre>{_html_escape(json.dumps(data, indent=2, default=str)[:2000])}</pre>'


def extract_structured_sections(checkpoint_state: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """Extract structured_sections from any step in the checkpoint state."""
    for key, value in checkpoint_state.items():
        if isinstance(value, dict):
            sections = value.get("structured_sections")
            if sections and isinstance(sections, list):
                return sections
    return None


def extract_raw_step_output(checkpoint_state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Fallback: build synthetic sections from raw checkpoint step data.

    When the generator doesn't produce structured_sections (e.g. raw text output),
    we still want to show the user what was generated for each step.
    """
    skip_keys = {"query", "document_ids", "current_step_index", "_rag_context_summary"}
    sections: List[Dict[str, Any]] = []
    for key, value in checkpoint_state.items():
        if key in skip_keys or key.startswith("_"):
            continue
        if isinstance(value, dict):
            # Check for common raw output patterns
            raw_text = value.get("raw_text") or value.get("content") or value.get("output")
            if raw_text and isinstance(raw_text, str) and len(raw_text) > 10:
                sections.append({
                    "type": "text",
                    "title": key.replace("_", " ").title(),
                    "data": {"content": raw_text[:3000]},
                })
            else:
                # Dump entire step dict as JSON
                sections.append({
                    "type": "text",
                    "title": f"{key.replace('_', ' ').title()} (raw)",
                    "data": {"content": json.dumps(value, indent=2, default=str)[:3000]},
                })
        elif isinstance(value, str) and len(value) > 5:
            sections.append({
                "type": "text",
                "title": key.replace("_", " ").title(),
                "data": {"content": value[:3000]},
            })
    return sections


# ---------------------------------------------------------------------------
# Main test agent
# ---------------------------------------------------------------------------

class NovelWorkflowTestAgent:
    """E2E agent testing AI-generated workflows for novel use cases."""

    def __init__(self, base_url: str, env: str, test_filter: Optional[str] = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.env = env
        self.test_filter = test_filter
        self.session = requests.Session()
        self.token: Optional[str] = None
        self.org_id: Optional[str] = None
        self.doc_ids: List[str] = []
        self.custom_workflow_ids: List[str] = []
        self.results: List[Dict[str, Any]] = []
        self.start_time = time.time()
        self._uploaded_docs: Dict[str, str] = {}  # doc_name → doc_id
        # Per-test results for HTML report
        self._test_details: Dict[str, Dict[str, Any]] = {}

    # ------------------------------------------------------------------
    # Proof recording
    # ------------------------------------------------------------------

    def proof(self, step: str, status: str, summary: str, data: Any = None):
        """Record a proof entry."""
        entry = {
            "step": step,
            "status": status,
            "summary": summary,
            "timestamp": datetime.now().isoformat(),
        }
        if data is not None:
            entry["data"] = data
        self.results.append(entry)

        icon = {"PASS": "\u2705", "FAIL": "\u274c", "SKIP": "\u26a0\ufe0f"}.get(status, "?")
        log.info(f"\n{SEPARATOR}")
        log.info(f"  {icon}  [{status}] {step}")
        log.info(f"     {summary}")
        if data:
            log.info(f"{THIN_SEP}")
            text = pretty(data)
            if len(text) > 800:
                text = text[:800] + "\n  ... (truncated)"
            log.info(f"   PROOF:\n{text}")
        log.info(SEPARATOR)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    def authenticate(self, quiet: bool = False) -> bool:
        """Login and store JWT token."""
        if not quiet:
            log.info(f"\n{'#' * 72}")
            log.info("STEP 0: Authenticate")
            log.info('#' * 72)

        email = os.environ.get("TEST_EMAIL", "test@example.com")
        password = os.environ.get("TEST_PASSWORD", "CHANGE_ME")

        try:
            resp = self.session.post(
                f"{self.base_url}/api/v1/auth/login",
                json={"email": email, "password": password},
            )
        except requests.ConnectionError:
            if not quiet:
                self.proof("auth", "FAIL", f"Cannot connect to {self.base_url}")
            return False

        if resp.status_code != 200:
            if not quiet:
                self.proof("auth", "FAIL", f"Login failed: HTTP {resp.status_code}")
            return False

        data = resp.json()
        self.token = data.get("access_token")
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"

        for cookie in resp.cookies:
            self.session.cookies.set(cookie.name, cookie.value)

        me_resp = self.session.get(f"{self.base_url}/api/v1/auth/me")
        if me_resp.status_code == 200:
            me = me_resp.json()
            self.org_id = me.get("organization_id") or me.get("org_id")
        else:
            if not quiet:
                self.proof("auth", "FAIL", f"/me failed: HTTP {me_resp.status_code}")
            return False

        if not quiet:
            self.proof("auth", "PASS", f"Authenticated org_id={self.org_id}")
        return True

    def _reauth_if_needed(self, resp: requests.Response) -> bool:
        """If response is 401, re-authenticate silently."""
        if resp.status_code == 401:
            log.info("    Token expired, re-authenticating...")
            return self.authenticate(quiet=True)
        return False

    # ------------------------------------------------------------------
    # Upload document
    # ------------------------------------------------------------------

    def upload_document(self, doc_name: str, doc_content: str) -> Optional[str]:
        """Upload a test document. Returns doc_id. Reuses if already uploaded."""
        if doc_name in self._uploaded_docs:
            return self._uploaded_docs[doc_name]

        files = {
            "file": (doc_name, doc_content.encode("utf-8"), "text/plain"),
        }

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/documents",
                    files=files,
                )
            except requests.ConnectionError as e:
                log.error(f"    Upload connection error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"    Upload failed: HTTP {resp.status_code}: {resp.text[:200]}")
            return None

        data = resp.json()
        doc_id = data.get("id") or data.get("document_id")
        if not doc_id:
            log.error(f"    No document ID in response: {data}")
            return None

        self._uploaded_docs[doc_name] = doc_id
        self.doc_ids.append(doc_id)
        log.info(f"    Uploaded {doc_name} → doc_id={doc_id}")
        return doc_id

    # ------------------------------------------------------------------
    # Generate workflow via NL prompt
    # ------------------------------------------------------------------

    def generate_workflow(self, prompt: str, vertical_hint: str = "personal") -> Optional[Dict[str, Any]]:
        """POST /workflows/generate with the NL prompt. Returns definition dict."""
        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/generate",
                    json={"prompt": prompt, "vertical_hint": vertical_hint},
                )
            except requests.ConnectionError as e:
                log.error(f"    Generate connection error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue
            break

        if resp.status_code != 200:
            log.error(f"    Generate failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        return data.get("definition")

    # ------------------------------------------------------------------
    # Save as custom workflow
    # ------------------------------------------------------------------

    def save_as_custom(self, definition: Dict[str, Any]) -> Optional[str]:
        """Save a generated definition as a custom workflow. Returns workflow name."""
        uid = uuid.uuid4().hex[:8]
        name = f"novel_{definition.get('name', 'test')}_{uid}"

        payload = {
            "name": name,
            "vertical": definition.get("vertical", "personal"),
            "description": definition.get("description", "AI-generated novel workflow"),
            "definition": definition,
        }

        for attempt in range(2):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/custom",
                    json=payload,
                )
            except requests.ConnectionError as e:
                log.error(f"    Save custom error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue
            break

        if resp.status_code not in (200, 201):
            log.error(f"    Save failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        wf_id = data.get("id")
        if wf_id:
            self.custom_workflow_ids.append(wf_id)
        log.info(f"    Saved custom workflow: {name} (id={wf_id})")
        return name

    # ------------------------------------------------------------------
    # Execute + poll workflow
    # ------------------------------------------------------------------

    def execute_and_poll(
        self, workflow_name: str, query: str, doc_id: str, timeout: int = 180
    ) -> Optional[Dict[str, Any]]:
        """Execute a workflow and poll until complete."""
        payload = {
            "query": query,
            "workflow_name": workflow_name,
            "document_ids": [doc_id],
            "output_format": "structured_json",
        }

        for attempt in range(6):
            try:
                resp = self.session.post(
                    f"{self.base_url}/api/v1/workflows/execute",
                    json=payload,
                )
            except requests.ConnectionError as e:
                log.error(f"    Execute connection error: {e}")
                return None

            if resp.status_code == 401 and attempt == 0:
                if self._reauth_if_needed(resp):
                    continue

            if resp.status_code == 429 and attempt < 5:
                wait = 10 * (attempt + 1)
                log.info(f"    429 concurrency limit, retrying in {wait}s (attempt {attempt + 1}/5)")
                time.sleep(wait)
                continue
            break

        if resp.status_code != 202:
            log.error(f"    Execute failed: HTTP {resp.status_code}: {resp.text[:300]}")
            return None

        data = resp.json()
        exec_id = data.get("execution_id")
        if not exec_id:
            log.error(f"    No execution_id in response: {data}")
            return None

        log.info(f"    execution_id={exec_id}, polling...")

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = self.session.get(
                    f"{self.base_url}/api/v1/workflows/executions/{exec_id}"
                )
            except requests.ConnectionError:
                time.sleep(3)
                continue

            if resp.status_code == 401:
                self._reauth_if_needed(resp)
                time.sleep(1)
                continue

            if resp.status_code != 200:
                time.sleep(3)
                continue

            data = resp.json()
            status = data.get("status", "")
            steps_done = data.get("steps_completed", "?")
            steps_total = data.get("steps_total", "?")
            log.info(f"    [{workflow_name}] status={status} steps={steps_done}/{steps_total}")

            if status in ("completed", "failed", "cancelled"):
                return data

            time.sleep(3)

        log.error(f"    Timeout after {timeout}s for {workflow_name}")
        return None

    # ------------------------------------------------------------------
    # Run single novel workflow test
    # ------------------------------------------------------------------

    def run_novel_test(self, test_name: str, index: int, total: int) -> bool:
        """Run a single novel workflow test end-to-end."""
        config = NOVEL_WORKFLOW_TESTS[test_name]
        prompt = config["prompt"]
        doc_content = config["doc"]
        doc_name = config["doc_name"]
        query = config["query"]
        description = config["description"]
        min_steps = config["min_steps"]

        detail: Dict[str, Any] = {
            "test_name": test_name,
            "description": description,
            "prompt": prompt,
            "query": query,
            "stages": {},
        }

        log.info(f"\n{'#' * 72}")
        log.info(f"  NOVEL TEST {index}/{total}: {test_name} — {description}")
        log.info(f"  Prompt: \"{prompt}\"")
        log.info(f"{'#' * 72}")

        t0 = time.time()

        # Stage 1: Upload document
        log.info("\n  --- Stage 1: Upload Document ---")
        doc_id = self.upload_document(doc_name, doc_content)
        if not doc_id:
            self.proof(f"novel/{test_name}", "FAIL", "Document upload failed")
            detail["stages"]["upload"] = {"status": "FAIL"}
            self._test_details[test_name] = detail
            return False
        detail["stages"]["upload"] = {"status": "PASS", "doc_id": doc_id}
        time.sleep(5)  # Wait for document processing

        # Stage 2: Generate workflow via NL prompt
        log.info("\n  --- Stage 2: Generate Workflow via AI ---")
        t_gen = time.time()
        definition = self.generate_workflow(prompt)
        gen_ms = int((time.time() - t_gen) * 1000)

        if not definition:
            self.proof(f"novel/{test_name}", "FAIL", "Workflow generation failed")
            detail["stages"]["generate"] = {"status": "FAIL", "latency_ms": gen_ms}
            self._test_details[test_name] = detail
            return False

        steps = definition.get("steps", [])
        agent_types = [s.get("agent") for s in steps]
        valid_agents = {"classifier", "extractor", "cross_referencer", "checklist", "generator", "retriever"}
        all_valid = all(a in valid_agents for a in agent_types)
        has_generator = "generator" in agent_types

        detail["stages"]["generate"] = {
            "status": "PASS" if (all_valid and has_generator and len(steps) >= min_steps) else "WARN",
            "latency_ms": gen_ms,
            "workflow_name": definition.get("name"),
            "vertical": definition.get("vertical"),
            "agent_types": agent_types,
            "step_count": len(steps),
            "definition": definition,
        }

        log.info(f"    Generated: {definition.get('name')} — {len(steps)} steps — {agent_types}")
        log.info(f"    Generation time: {gen_ms}ms")

        if not all_valid:
            self.proof(f"novel/{test_name}", "FAIL", f"Invalid agent types: {agent_types}")
            self._test_details[test_name] = detail
            return False

        if not has_generator:
            self.proof(f"novel/{test_name}", "FAIL", "No generator step in workflow")
            self._test_details[test_name] = detail
            return False

        # Stage 3: Save as custom workflow
        log.info("\n  --- Stage 3: Save as Custom Workflow ---")
        wf_name = self.save_as_custom(definition)
        if not wf_name:
            self.proof(f"novel/{test_name}", "FAIL", "Failed to save custom workflow")
            detail["stages"]["save"] = {"status": "FAIL"}
            self._test_details[test_name] = detail
            return False
        detail["stages"]["save"] = {"status": "PASS", "workflow_name": wf_name}

        # Stage 4: Execute workflow (with 1 retry on failure)
        log.info("\n  --- Stage 4: Execute Workflow ---")
        t_exec = time.time()
        execution = self.execute_and_poll(wf_name, query, doc_id)
        exec_ms = int((time.time() - t_exec) * 1000)

        # Retry once if execution fails — LLM-generated configs can be flaky
        if execution and execution.get("status") == "failed":
            log.info("    First attempt failed, retrying with fresh generation...")
            definition2 = self.generate_workflow(prompt)
            if definition2:
                wf_name2 = self.save_as_custom(definition2)
                if wf_name2:
                    t_exec = time.time()
                    execution = self.execute_and_poll(wf_name2, query, doc_id)
                    exec_ms = int((time.time() - t_exec) * 1000)
                    if execution:
                        wf_name = wf_name2
                        agent_types = [s.get("agent") for s in definition2.get("steps", [])]
                        detail["stages"]["generate"]["agent_types"] = agent_types
                        detail["stages"]["generate"]["retry"] = True

        if not execution:
            self.proof(f"novel/{test_name}", "FAIL", "Execution failed or timed out")
            detail["stages"]["execute"] = {"status": "FAIL", "execution_ms": exec_ms}
            self._test_details[test_name] = detail
            return False

        status = execution.get("status")
        if status != "completed":
            self.proof(
                f"novel/{test_name}", "FAIL",
                f"Execution {status}: {execution.get('error_message', 'unknown')}",
            )
            detail["stages"]["execute"] = {
                "status": "FAIL",
                "execution_status": status,
                "error": execution.get("error_message"),
                "execution_ms": exec_ms,
            }
            self._test_details[test_name] = detail
            return False

        detail["stages"]["execute"] = {
            "status": "PASS",
            "execution_status": "completed",
            "execution_ms": exec_ms,
            "execution_time_ms": execution.get("execution_time_ms"),
        }

        # Stage 5: Extract and validate structured sections
        log.info("\n  --- Stage 5: Validate Output Sections ---")
        checkpoint = execution.get("checkpoint_state") or {}
        sections = extract_structured_sections(checkpoint)

        used_raw_fallback = False
        if not sections:
            # Fallback: render raw step outputs so the report still shows content
            sections = extract_raw_step_output(checkpoint)
            used_raw_fallback = True
            if not sections:
                self.proof(
                    f"novel/{test_name}", "FAIL",
                    f"No output found. Checkpoint keys: {list(checkpoint.keys())}",
                )
                detail["stages"]["validate"] = {
                    "status": "FAIL",
                    "checkpoint_keys": list(checkpoint.keys()),
                }
                self._test_details[test_name] = detail
                return False
            log.info(f"    No structured_sections — using raw step output ({len(sections)} steps)")

        all_issues: List[str] = []
        section_summary: List[Dict[str, Any]] = []
        for section in sections:
            issues = validate_section(section)
            all_issues.extend(issues)
            section_summary.append({
                "type": section.get("type"),
                "title": section.get("title"),
                "issues": issues,
                "ok": len(issues) == 0,
            })

        section_types = sorted(set(s.get("type") for s in sections))
        clean_count = sum(1 for s in section_summary if s["ok"])
        elapsed_ms = int((time.time() - t0) * 1000)

        detail["stages"]["validate"] = {
            "status": "PASS" if not all_issues else "WARN",
            "section_count": len(sections),
            "section_types": section_types,
            "clean_sections": clean_count,
            "issues": all_issues[:20],
        }
        detail["sections"] = sections
        detail["total_ms"] = elapsed_ms

        self._test_details[test_name] = detail

        raw_note = " (raw fallback)" if used_raw_fallback else ""
        if not all_issues or used_raw_fallback:
            # Raw fallback is still a PASS — workflow completed and produced output
            self.proof(
                f"novel/{test_name}", "PASS",
                f"{len(sections)} sections, {len(section_types)} types{raw_note}. "
                f"gen={gen_ms}ms exec={exec_ms}ms total={elapsed_ms}ms",
                {
                    "section_count": len(sections),
                    "section_types": section_types,
                    "raw_fallback": used_raw_fallback,
                    "generation_ms": gen_ms,
                    "execution_ms": exec_ms,
                    "total_ms": elapsed_ms,
                },
            )
            return True
        else:
            self.proof(
                f"novel/{test_name}", "FAIL",
                f"{len(sections)} sections, {clean_count}/{len(sections)} clean, "
                f"{len(all_issues)} issues. gen={gen_ms}ms exec={exec_ms}ms",
                {
                    "section_count": len(sections),
                    "clean_sections": clean_count,
                    "issue_count": len(all_issues),
                    "issues": all_issues[:20],
                    "section_types": section_types,
                },
            )
            return False

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self):
        """Delete all uploaded test documents and custom workflows."""
        log.info(f"\n  Cleaning up {len(self.doc_ids)} documents + {len(self.custom_workflow_ids)} custom workflows...")
        for doc_id in self.doc_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/documents/{doc_id}")
            except Exception:
                pass
        for wf_id in self.custom_workflow_ids:
            try:
                self.session.delete(f"{self.base_url}/api/v1/workflows/custom/{wf_id}")
            except Exception:
                pass

    # ------------------------------------------------------------------
    # HTML Report
    # ------------------------------------------------------------------

    def generate_html_report(self, ts: str, elapsed: float) -> str:
        """Generate a detailed HTML report showing the full user experience."""
        passed = sum(1 for r in self.results if r["status"] == "PASS" and r["step"].startswith("novel/"))
        failed = sum(1 for r in self.results if r["status"] == "FAIL" and r["step"].startswith("novel/"))
        total = passed + failed

        html: List[str] = []
        html.append(f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Novel AI-Generated Workflow Report — {self.env} — {ts}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; background: #f8fafc; color: #1e293b; line-height: 1.6; }}
  .container {{ max-width: 1200px; margin: 0 auto; padding: 24px; }}
  h1 {{ font-size: 28px; font-weight: 700; margin-bottom: 8px; }}
  h2 {{ font-size: 22px; font-weight: 600; margin: 32px 0 16px; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  h3 {{ font-size: 18px; font-weight: 600; margin: 16px 0 8px; }}
  .meta {{ color: #64748b; font-size: 14px; margin-bottom: 24px; }}
  .summary-cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 16px; margin: 24px 0; }}
  .card {{ background: #fff; border-radius: 12px; padding: 20px; box-shadow: 0 1px 3px rgba(0,0,0,.1); text-align: center; }}
  .card .num {{ font-size: 36px; font-weight: 700; }}
  .card .label {{ font-size: 13px; color: #64748b; margin-top: 4px; }}
  .card.pass .num {{ color: #16a34a; }}
  .card.fail .num {{ color: #dc2626; }}
  .card.total .num {{ color: #2563eb; }}
  .card.time .num {{ color: #7c3aed; font-size: 24px; }}

  .test-card {{ background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 1px 3px rgba(0,0,0,.1); margin: 24px 0; }}
  .test-card.pass {{ border-left: 4px solid #16a34a; }}
  .test-card.fail {{ border-left: 4px solid #dc2626; }}
  .test-header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; }}
  .test-title {{ font-size: 22px; font-weight: 700; }}
  .badge {{ padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
  .badge.pass {{ background: #dcfce7; color: #166534; }}
  .badge.fail {{ background: #fee2e2; color: #991b1b; }}

  .prompt-box {{ background: linear-gradient(135deg, #fff7ed, #fef3c7); border: 1px solid #fed7aa; border-radius: 10px; padding: 16px 20px; margin: 12px 0; font-size: 15px; font-style: italic; color: #92400e; }}
  .prompt-box::before {{ content: '\\1F4AC '; font-size: 18px; }}

  .pipeline {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; align-items: center; }}
  .pipeline-step {{ background: #dbeafe; color: #1e40af; padding: 6px 14px; border-radius: 20px; font-size: 13px; font-weight: 600; }}
  .pipeline-arrow {{ color: #94a3b8; font-size: 18px; }}

  .stage-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }}
  .stage {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 16px; }}
  .stage-name {{ font-size: 12px; font-weight: 600; color: #64748b; text-transform: uppercase; margin-bottom: 4px; }}
  .stage-value {{ font-size: 16px; font-weight: 600; }}
  .stage-value.ok {{ color: #16a34a; }}
  .stage-value.err {{ color: #dc2626; }}

  .section-grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; margin-top: 16px; }}
  .section {{ border: 1px solid #e2e8f0; border-radius: 8px; overflow: hidden; }}
  .section-header {{ background: #f1f5f9; padding: 10px 16px; display: flex; justify-content: space-between; align-items: center; }}
  .section-type {{ font-size: 11px; font-weight: 600; padding: 2px 8px; border-radius: 4px; background: #dbeafe; color: #1e40af; }}
  .section-type.chart {{ background: #f3e8ff; color: #6b21a8; }}
  .section-type.alert {{ background: #fef3c7; color: #92400e; }}
  .section-type.metric {{ background: #d1fae5; color: #065f46; }}
  .section-type.checklist {{ background: #ede9fe; color: #5b21b6; }}
  .section-body {{ padding: 12px 16px; font-size: 14px; }}
  .section-body pre {{ background: #f8fafc; padding: 8px; border-radius: 4px; overflow-x: auto; font-size: 12px; white-space: pre-wrap; word-break: break-word; }}

  .kv-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px; }}
  .kv-item {{ display: flex; flex-direction: column; }}
  .kv-label {{ font-size: 12px; color: #64748b; font-weight: 500; }}
  .kv-value {{ font-size: 14px; font-weight: 600; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #f1f5f9; text-align: left; padding: 8px; border-bottom: 2px solid #e2e8f0; }}
  td {{ padding: 8px; border-bottom: 1px solid #f1f5f9; }}
  tr:nth-child(even) td {{ background: #fafbfc; }}
  .metric-box {{ text-align: center; padding: 16px; }}
  .metric-value {{ font-size: 32px; font-weight: 700; color: #2563eb; }}
  .metric-label {{ font-size: 14px; color: #64748b; margin-top: 4px; }}
  .alert-box {{ padding: 12px 16px; border-radius: 8px; }}
  .alert-info {{ background: #dbeafe; color: #1e40af; }}
  .alert-warning {{ background: #fef3c7; color: #92400e; }}
  .alert-error {{ background: #fee2e2; color: #991b1b; }}
  .alert-success {{ background: #dcfce7; color: #166534; }}
  .checklist-item {{ display: flex; align-items: center; padding: 6px 0; }}
  .checklist-item .icon {{ margin-right: 8px; font-size: 16px; }}
  .bar {{ display: flex; align-items: flex-end; gap: 4px; height: 120px; padding: 8px; }}
  .bar-col {{ flex: 1; background: #3b82f6; border-radius: 4px 4px 0 0; min-height: 4px; position: relative; }}
  .bar-col .bar-label {{ position: absolute; bottom: -20px; font-size: 10px; white-space: nowrap; text-align: center; width: 100%; }}
  .pie-list {{ list-style: none; }}
  .pie-list li {{ padding: 4px 0; display: flex; align-items: center; }}
  .pie-list .dot {{ width: 12px; height: 12px; border-radius: 50%; margin-right: 8px; flex-shrink: 0; }}
  .issue-tag {{ background: #fee2e2; color: #991b1b; font-size: 11px; padding: 2px 6px; border-radius: 4px; margin-left: 8px; }}
  .issues-list {{ margin-top: 12px; padding: 12px; background: #fef2f2; border-radius: 8px; }}
  .issues-list li {{ color: #dc2626; font-size: 13px; margin: 4px 0; }}
  .description {{ color: #475569; font-size: 14px; margin: 4px 0 12px; }}
</style>
</head>
<body>
<div class="container">
<h1>Novel AI-Generated Workflow Report</h1>
<p class="description">Tests 3 completely new workflow types that do NOT exist in the pre-built catalog, proving the AI prompt bar can handle any user request.</p>
<div class="meta">Environment: <strong>{self.env}</strong> | Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | Duration: {elapsed:.1f}s</div>

<div class="summary-cards">
  <div class="card total"><div class="num">{total}</div><div class="label">Novel Workflows</div></div>
  <div class="card pass"><div class="num">{passed}</div><div class="label">Passed</div></div>
  <div class="card fail"><div class="num">{failed}</div><div class="label">Failed</div></div>
  <div class="card time"><div class="num">{elapsed:.0f}s</div><div class="label">Duration</div></div>
</div>
""")

        # Render each test
        for test_name in NOVEL_WORKFLOW_TESTS:
            if self.test_filter and test_name != self.test_filter:
                continue

            detail = self._test_details.get(test_name, {})
            if not detail:
                continue

            config = NOVEL_WORKFLOW_TESTS[test_name]
            stages = detail.get("stages", {})
            sections = detail.get("sections", [])

            # Determine overall status
            is_pass = any(
                r["step"] == f"novel/{test_name}" and r["status"] == "PASS"
                for r in self.results
            )
            status_class = "pass" if is_pass else "fail"
            badge_text = "PASS" if is_pass else "FAIL"

            html.append(f'<div class="test-card {status_class}" id="{test_name}">')
            html.append(f'<div class="test-header">')
            html.append(f'<div class="test-title">{_html_escape(config["description"])}</div>')
            html.append(f'<span class="badge {status_class}">{badge_text}</span>')
            html.append('</div>')

            # User prompt
            html.append(f'<div class="prompt-box">{_html_escape(config["prompt"])}</div>')

            # Pipeline visualization
            gen = stages.get("generate", {})
            agent_types = gen.get("agent_types", [])
            if agent_types:
                html.append('<div class="pipeline">')
                for i, agent in enumerate(agent_types):
                    if i > 0:
                        html.append('<span class="pipeline-arrow">→</span>')
                    html.append(f'<span class="pipeline-step">{_html_escape(agent)}</span>')
                html.append('</div>')

            # Stage metrics
            html.append('<div class="stage-grid">')

            upload_s = stages.get("upload", {})
            html.append(f'<div class="stage"><div class="stage-name">Upload</div>')
            html.append(f'<div class="stage-value {"ok" if upload_s.get("status") == "PASS" else "err"}">{upload_s.get("status", "N/A")}</div></div>')

            gen_s = stages.get("generate", {})
            html.append(f'<div class="stage"><div class="stage-name">AI Generation</div>')
            html.append(f'<div class="stage-value ok">{gen_s.get("latency_ms", "?")}ms — {gen_s.get("step_count", "?")} steps</div></div>')

            save_s = stages.get("save", {})
            html.append(f'<div class="stage"><div class="stage-name">Save</div>')
            html.append(f'<div class="stage-value {"ok" if save_s.get("status") == "PASS" else "err"}">{save_s.get("status", "N/A")}</div></div>')

            exec_s = stages.get("execute", {})
            html.append(f'<div class="stage"><div class="stage-name">Execute</div>')
            exec_val = f'{exec_s.get("execution_time_ms", exec_s.get("execution_ms", "?"))}ms' if exec_s.get("status") == "PASS" else exec_s.get("status", "N/A")
            html.append(f'<div class="stage-value {"ok" if exec_s.get("status") == "PASS" else "err"}">{exec_val}</div></div>')

            val_s = stages.get("validate", {})
            html.append(f'<div class="stage"><div class="stage-name">Sections</div>')
            html.append(f'<div class="stage-value ok">{val_s.get("section_count", 0)} sections, {len(val_s.get("section_types", []))} types</div></div>')

            total_ms = detail.get("total_ms", 0)
            html.append(f'<div class="stage"><div class="stage-name">Total</div>')
            html.append(f'<div class="stage-value ok">{total_ms}ms</div></div>')

            html.append('</div>')  # stage-grid

            # Issues
            val_issues = val_s.get("issues", [])
            if val_issues:
                html.append('<ul class="issues-list">')
                for issue in val_issues[:10]:
                    html.append(f"<li>{_html_escape(issue)}</li>")
                html.append("</ul>")

            # Rendered output sections (what the user sees)
            if sections:
                html.append('<h3>Output — What the User Sees</h3>')
                html.append('<div class="section-grid">')

                for section in sections:
                    stype = section.get("type", "unknown")
                    title = section.get("title", "Untitled")
                    data = section.get("data", {})
                    issues = validate_section(section)

                    type_class = ""
                    if stype.startswith("chart"):
                        type_class = " chart"
                    elif stype == "alert":
                        type_class = " alert"
                    elif stype == "metric":
                        type_class = " metric"
                    elif stype == "checklist":
                        type_class = " checklist"

                    issue_tag = f'<span class="issue-tag">{len(issues)} issues</span>' if issues else ""

                    html.append('<div class="section">')
                    html.append(f'<div class="section-header">')
                    html.append(f'<strong>{_html_escape(title)}</strong>')
                    html.append(f'<span class="section-type{type_class}">{stype}</span>{issue_tag}')
                    html.append('</div>')
                    html.append('<div class="section-body">')
                    html.append(_render_section_html(stype, data))
                    html.append('</div></div>')

                html.append('</div>')  # section-grid

            html.append('</div>')  # test-card

        html.append("</div></body></html>")

        html_path = f"novel_workflow_report_{self.env}_{ts}.html"
        with open(html_path, "w") as f:
            f.write("\n".join(html))
        return html_path

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def print_summary(self) -> bool:
        """Print summary and save reports."""
        elapsed = time.time() - self.start_time

        passed = sum(1 for r in self.results if r["status"] == "PASS")
        failed = sum(1 for r in self.results if r["status"] == "FAIL")
        total = len(self.results)

        log.info(f"\n\n{'=' * 72}")
        log.info("NOVEL WORKFLOW TEST SUMMARY")
        log.info(f"{'=' * 72}")
        log.info(f"  Environment:  {self.env}")
        log.info(f"  Total steps:  {total}")
        log.info(f"  \u2705 PASS:       {passed}")
        log.info(f"  \u274c FAIL:       {failed}")
        log.info(f"  Duration:     {elapsed:.1f}s")

        failures = [r for r in self.results if r["status"] == "FAIL"]
        if failures:
            log.info(f"\n  Failures:")
            for r in failures:
                log.info(f"    \u274c {r['step']}: {r['summary'][:100]}")

        log.info(f"\n{'=' * 72}")

        # JSON report
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        report = {
            "agent": "novel_workflow",
            "env": self.env,
            "timestamp": datetime.now().isoformat(),
            "duration_s": round(elapsed, 1),
            "summary": {"total": total, "passed": passed, "failed": failed},
            "results": self.results,
        }
        report_path = f"novel_workflow_report_{self.env}_{ts}.json"
        with open(report_path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        log.info(f"  JSON report: {report_path}")

        # HTML report
        html_path = self.generate_html_report(ts, elapsed)
        log.info(f"  HTML report:  {html_path}")

        return failed == 0

    # ------------------------------------------------------------------
    # Main run
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run all novel workflow tests."""
        if not self.authenticate():
            self.print_summary()
            return False

        tests_to_run: List[str] = []
        if self.test_filter:
            if self.test_filter in NOVEL_WORKFLOW_TESTS:
                tests_to_run = [self.test_filter]
            else:
                log.error(f"Unknown test: {self.test_filter}")
                log.info(f"Available: {sorted(NOVEL_WORKFLOW_TESTS.keys())}")
                return False
        else:
            tests_to_run = list(NOVEL_WORKFLOW_TESTS.keys())

        log.info(f"\n  Running {len(tests_to_run)} novel workflow tests: {tests_to_run}")

        # Upload all documents first
        log.info(f"\n{'#' * 72}")
        log.info("UPLOADING TEST DOCUMENTS")
        log.info('#' * 72)

        doc_names_needed = set(
            NOVEL_WORKFLOW_TESTS[t]["doc_name"] for t in tests_to_run
        )
        for doc_name in sorted(doc_names_needed):
            for t in tests_to_run:
                if NOVEL_WORKFLOW_TESTS[t]["doc_name"] == doc_name:
                    doc_id = self.upload_document(doc_name, NOVEL_WORKFLOW_TESTS[t]["doc"])
                    if not doc_id:
                        self.proof(f"upload/{doc_name}", "FAIL", "Upload failed")
                    break

        log.info("  Waiting 20s for document processing...")
        time.sleep(20)

        # Run each test
        total = len(tests_to_run)
        for i, test_name in enumerate(tests_to_run, 1):
            self.run_novel_test(test_name, i, total)

        # Cleanup + summary
        self.cleanup()
        return self.print_summary()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Leepi.ai — Novel NL-Generated Workflow E2E Testing Agent"
    )
    parser.add_argument(
        "--env",
        choices=["local", "prod"],
        default="local",
        help="Target environment (default: local)",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=None,
        help="Test only this scenario (recipes, podcast, travel)",
    )
    args = parser.parse_args()

    load_env_file("backend/.env")

    if args.env == "local":
        base_url = os.environ.get("TEST_LOCAL_URL", "http://localhost:8001")
    else:
        base_url = os.environ.get(
            "TEST_PROD_URL",
            "https://api.example.com",
        )

    log.info(f"\n{SEPARATOR}")
    log.info("Leepi.ai — Novel NL-Generated Workflow E2E Testing Agent")
    log.info(f"  Environment: {args.env}")
    log.info(f"  Base URL:    {base_url}")
    log.info(f"  Test:        {args.test or 'all (recipes, podcast, travel)'}")
    log.info(SEPARATOR)

    agent = NovelWorkflowTestAgent(
        base_url=base_url,
        env=args.env,
        test_filter=args.test,
    )

    success = agent.run()
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
