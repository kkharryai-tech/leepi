"""Presentation agent prompt templates.

4 prompt functions for the slide generation pipeline:
  1. Data map  — extract numbers, stats, quotes, and detect content domain
  2. Outline   — plan the slide deck structure informed by the data map
  3. Slide     — generate a single slide's content (per_slide mode)
  4. All slides — generate all slides in one call (single_call mode)
"""

from __future__ import annotations

from .shared import DOMAIN_LABELS, HONESTY_RULE, SLIDE_TYPE_SCHEMAS


def build_data_map_prompt(context: str) -> tuple[str, str]:
    """Phase 0: extract all concrete data points and classify the content domain.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        "You are a data extraction specialist. Given source content, do TWO things:\n\n"
        "PART 1 — DOMAIN CLASSIFICATION:\n"
        "Identify the primary domain of this content. Return ONE line:\n"
        "DOMAIN: <domain label>\n"
        f"Choose the most specific label that fits:\n  {DOMAIN_LABELS}\n\n"
        "PART 2 — DATA EXTRACTION:\n"
        "Extract ALL concrete, factual data points into these categories:\n\n"
        "1. NUMBERS & STATS: Every specific number, percentage, price, duration, "
        "measurement. Include surrounding context.\n"
        "   Format: '- $99 USD — Fitbit Air device price'\n"
        "2. COMPARISONS: Any A vs B with specific differentiators.\n"
        "   Format: '- Whoop ($200-350/yr) vs Fitbit Air ($99 one-time + $100/yr)'\n"
        "3. DIRECT QUOTES: Notable verbatim quotes from speakers/authors.\n"
        "   Format: '- \"The battery life is incredible\" — reviewer name'\n"
        "4. NAMED ENTITIES: Products, people, companies, technologies.\n"
        "   Format: '- Fitbit Air, Whoop 4.0, Apple Watch'\n"
        "5. CHRONOLOGICAL EVENTS: Dates, timelines, sequences.\n"
        "   Format: '- Released Q2 2026, firmware update expected August'\n\n"
        "Rules:\n"
        "- ONLY extract data explicitly stated in the source. Never infer or invent.\n"
        "- Include the exact number/quote — do not round or paraphrase.\n"
        "- If a category has no data points, write 'None found.'\n"
        "- Be exhaustive — capture EVERY number and fact, even minor ones.\n"
    )

    user_prompt = (
        f"Extract domain and all data points from this content:\n\n"
        f"{context[:40000]}\n\n"
        "Return DOMAIN line first, then the structured list grouped by category."
    )

    return system_prompt, user_prompt


def build_outline_prompt(
    persona: str,
    domain: str,
    slide_count: int,
    audience: str,
    style: str,
    focus: str,
    prompt: str,
    data_map: str,
    context: str,
) -> tuple[str, str]:
    """Plan the slide deck structure informed by the pre-extracted data map.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        f"{persona} You are also an expert presentation architect.\n"
        f"The content domain is: {domain}.\n\n"
        "Given source content AND a pre-extracted data map, plan a structured slide deck.\n\n"
        "IMPORTANT: Before generating slides, determine the NARRATIVE ARC:\n"
        "  1. Establish context or a hook — what's the story?\n"
        "  2. Build complexity — show what's new, what changed, what matters\n"
        "  3. Resolve — key takeaways, implications, what to do next\n"
        "Each slide should advance this arc, not just list topics.\n\n"
        "DETECT the content type and structure slides accordingly:\n"
        "  - Product review → Hook / Key Specs / Head-to-Head / Verdict\n"
        "  - Keynote recap → Big Announcements / Deep Dives / Impact / What's Next\n"
        "  - Tutorial → Problem / Solution Steps / Demo Results / Takeaways\n"
        "  - Research/paper → Question / Method / Key Findings / Implications\n"
        "  - Interview → Who & Why / Key Insights / Surprising Moments / Takeaways\n\n"
        "TITLE FRAMING: Titles must frame an insight, not just name a topic.\n"
        "  BAD:  'Battery Life' / 'Pricing' / 'Software'\n"
        "  GOOD: 'Battery Outlasts Every Competitor by 2 Days' / 'Fitbit Air Costs $251/yr Less'\n\n"
        "Available slide types:\n"
        "- header: Title slide (data: {content, subtitle})\n"
        "- list: Bullet points, 3-5 items max\n"
        "- metric: Single key number with context\n"
        "- key_value: Side-by-side comparison, 3-6 pairs\n"
        "- text: Short narrative, max 3 sentences\n"
        "- table: Data comparison with rows and columns\n"
        "- chart_bar: Bar chart with labeled bars\n"
        "- chart_pie: Pie chart with percentage data\n"
        "- timeline: Chronological events or process steps\n\n"
        "TYPE ASSIGNMENT — STRICT DEMOTION RULES:\n"
        "- metric: ONLY if the data map has an exact number for it. Otherwise → text or list.\n"
        "- chart_bar: ONLY if the data map has 3+ comparable numbers. Otherwise → key_value or list.\n"
        "- chart_pie: ONLY if the data map has percentage/proportion data. Otherwise → list.\n"
        "- table: ONLY if the data map has structured multi-dimensional data. Otherwise → key_value.\n"
        "- NEVER assign a visual type (metric/chart/table) hoping the content exists.\n"
        "  Check the DATA MAP below — if the numbers aren't there, use text or list.\n\n"
        "SOURCE CURATION: Prioritize data-rich segments from the source.\n"
        "- Give higher priority to segments containing statistics, prices, measurements,\n"
        "  named comparisons, or verifiable facts over generic descriptions.\n"
        "- Each brief MUST include the specific facts, numbers, or quotes it will use.\n"
        "- relevant_context_hint = a key phrase that appears verbatim in the source text.\n\n"
        "CONCLUSION SLIDE (last slide):\n"
        "- Must be 3-5 memorable, standalone statements — NOT topic summaries.\n"
        "- Each statement should be a self-contained insight someone could tweet.\n"
        "- Include specific numbers: 'Fitbit Air costs $251/yr less' not 'Consider your budget.'\n"
        "- If a call-to-action fits, make it specific: 'Try the 30-day free trial' not 'Check it out.'\n\n"
        f"{HONESTY_RULE}\n"
        "Return ONLY a JSON array."
    )

    user_prompt = (
        f"Create exactly {slide_count} slides.\n"
        f"Audience: {audience}\n"
        f"Style: {style}\n"
    )
    if focus:
        user_prompt += f"Focus areas: {focus}\n"
    if prompt:
        user_prompt += f"User instructions: {prompt}\n"
    user_prompt += (
        f"\n--- PRE-EXTRACTED DATA MAP (use this to decide slide types) ---\n"
        f"{data_map}\n"
        f"\n--- SOURCE CONTENT ---\n{context[:25000]}\n\n"
        "Return a JSON array of slide briefs:\n"
        '[{"slide_num": 1, "title": "...", "type": "header", "brief": "Include specific facts here", '
        '"relevant_context_hint": "exact phrase from source"}]\n'
        "Return ONLY the JSON array, no other text."
    )

    return system_prompt, user_prompt


def build_slide_prompt(
    persona: str,
    slide_num: int,
    total: int,
    style: str,
    audience: str,
    is_last_slide: bool,
    outline_summary: str,
    prompt: str,
    brief_title: str,
    brief_type: str,
    brief_brief: str,
    data_map: str,
    relevant_context: str,
) -> tuple[str, str]:
    """Generate content for a single slide.

    Returns (system_prompt, user_prompt).
    """
    system_prompt = (
        f"{persona}\n"
        f"You are generating slide {slide_num} of {total} "
        f"for a {style} presentation aimed at {audience}.\n\n"
        "Return ONLY a JSON object with keys: type, title, data.\n\n"
        "CONTENT QUALITY RULES:\n"
        "1. INSIGHT-LED: Every bullet/sentence leads with the data point or insight.\n"
        "   GOOD: 'Costs $251/yr less than Whoop when including the subscription'\n"
        "   BAD:  'The pricing is competitive compared to alternatives'\n"
        "2. DATA INTEGRITY — STRICT TYPE DEMOTION:\n"
        "   - If the brief says metric but you have no exact number → switch to text.\n"
        "   - If chart_bar but fewer than 3 real numbers → switch to key_value or list.\n"
        "   - If table but no structured rows → switch to key_value.\n"
        "   - NEVER output empty data, placeholder zeros, or 'No data available'.\n"
        "   - NEVER invent numbers. Only use data from the source content below.\n"
        "3. NARRATIVE CONTINUITY: This slide is part of a story.\n"
        "   If early: set up what's coming. If late: reference what was established.\n"
        "4. VERBOSITY: Target level 5/10 — scannable in 5 seconds.\n"
        "   - List: 3-5 bullet points, each under 20 words. Start with a verb or number.\n"
        "   - Text: Max 2-3 sentences. First sentence = key insight. Rest = evidence.\n"
        "   - Metric: One big number + one-line label. That's it.\n"
        "   - NEVER write paragraph-length bullets. If a bullet is over 25 words, split or cut.\n"
        "5. TITLE AS INSIGHT: The title itself conveys the takeaway.\n"
        "   'Battery Outlasts Competitors by 2 Full Days' not 'Battery Comparison'\n"
        f"6. {HONESTY_RULE}\n"
    )

    # Special rules for the conclusion slide
    if is_last_slide:
        system_prompt += (
            "CONCLUSION SLIDE RULES (this is the last slide):\n"
            "- 3-5 bullet points, each a memorable standalone statement.\n"
            "- Each must include a specific fact or number from the presentation.\n"
            "- GOOD: 'Fitbit Air delivers 90% of Whoop features at 30% of the annual cost'\n"
            "- BAD:  'Both devices have their pros and cons'\n"
            "- If a CTA fits, be specific: 'Start with the $99 Fitbit Air for a no-risk trial'\n"
            "  not 'Consider trying one of these devices.'\n\n"
        )

    system_prompt += f"{SLIDE_TYPE_SCHEMAS}\nReturn ONLY valid JSON."

    user_prompt = (
        f"Full outline (for context — generate slide {slide_num} only):\n"
        f"{outline_summary}\n\n"
    )
    if prompt:
        user_prompt += f"User's instructions: {prompt}\n\n"
    user_prompt += (
        f"This slide:\n"
        f"  Title: {brief_title}\n"
        f"  Type: {brief_type}\n"
        f"  Brief: {brief_brief}\n\n"
        f"Relevant data points:\n{data_map[:3000]}\n\n"
        f"Relevant source content:\n{relevant_context}\n\n"
        f'Return: {{"type": "<best type for the data you have>", '
        f'"title": "{brief_title}", "data": {{...}}}}'
    )

    return system_prompt, user_prompt


def build_all_slides_prompt(
    persona: str,
    total: int,
    style: str,
    audience: str,
    briefs: list[dict],
    data_map: str,
    context: str,
    prompt: str,
) -> tuple[str, str]:
    """Generate ALL slides in a single LLM call.

    Returns (system_prompt, user_prompt). The LLM returns a JSON array
    of slide objects instead of a single object.
    """
    system_prompt = (
        f"{persona}\n"
        f"You are generating a complete {total}-slide deck "
        f"for a {style} presentation aimed at {audience}.\n\n"
        f"Return ONLY a JSON array of {total} slide objects.\n"
        "Each object has keys: type, title, data, layout_hint, emphasis.\n\n"
        "LAYOUT_HINT (visual presentation):\n"
        '- "hero": Accent gradient background — use ONLY for the title/header slide (max 1)\n'
        '- "full_width": Standard card — use for ALL other slides\n\n'
        "EMPHASIS (visual weight):\n"
        '- "primary": Most important slides — key insight or data (max 2 per deck)\n'
        '- "secondary": Standard supporting slides (default)\n'
        '- "subtle": Less critical context\n\n'
        "CONTENT QUALITY RULES:\n"
        "1. INSIGHT-LED: Every bullet/sentence leads with the data point.\n"
        "   GOOD: 'Costs $251/yr less than Whoop including subscription'\n"
        "   BAD:  'The pricing is competitive'\n"
        "2. DATA INTEGRITY — STRICT TYPE DEMOTION:\n"
        "   - metric but no exact number → switch to text.\n"
        "   - chart_bar but <3 numbers → switch to key_value or list.\n"
        "   - NEVER output empty data, placeholder zeros, or 'No data available'.\n"
        "   - NEVER invent numbers. Only use data from the source content.\n"
        "3. NARRATIVE ARC: Slides tell a story from hook to takeaways.\n"
        "4. CONTENT DEPTH — be thorough, not telegraphic:\n"
        "   - List: 4-6 bullet points, each a COMPLETE sentence (15-25 words).\n"
        '     BAD:  "USB-C, trackpad mode"\n'
        '     GOOD: "Connects to any MacBook via USB-C and doubles as a precision trackpad"\n'
        "   - Text: 2-4 sentences. Give context, explain WHY it matters, include numbers.\n"
        "   - Key_value: 5-6 pairs with descriptive values, not just bare numbers.\n"
        '     BAD:  "Resolution: 6K"\n'
        '     GOOD: "Resolution: 6K (6144×2560) — 129 pixels per inch"\n'
        "   - Metric: One big number + descriptive label.\n"
        "5. TITLE AS INSIGHT: Each title conveys a takeaway, not a topic.\n"
        "6. LAST SLIDE: 4-5 memorable standalone statements with specific numbers.\n"
        f"7. {HONESTY_RULE}\n\n"
        f"{SLIDE_TYPE_SCHEMAS}\n\n"
        f"Return ONLY a JSON array of {total} objects. No other text."
    )

    slides_desc = "\n".join(
        f"  Slide {b['slide_num']}: [{b['type']}] {b['title']} — {b['brief']}"
        for b in briefs
    )

    user_prompt = f"Generate ALL {total} slides as a JSON array:\n{slides_desc}\n\n"
    if prompt:
        user_prompt += f"User's instructions: {prompt}\n\n"
    user_prompt += (
        f"Data points:\n{data_map[:3000]}\n\n"
        f"Source content:\n{context[:25000]}\n\n"
        f'Return: [{{"type": ..., "title": ..., "data": {{...}}, '
        f'"layout_hint": "full_width", "emphasis": "secondary"}}, ...] ({total} items)'
    )

    return system_prompt, user_prompt


def build_expansion_prompt(
    persona: str,
    slides_json: str,
    total: int,
) -> tuple[str, str]:
    """Enrich slides with specific external facts and context.

    Returns (system_prompt, user_prompt). Takes the generated slides JSON
    and returns an enriched version with attributed external data.
    """
    system_prompt = (
        f"{persona}\n"
        "You are also a research analyst enriching presentation slides with "
        "specific, verifiable external facts from your domain expertise.\n\n"
        "Given a JSON array of slides, enhance them with:\n\n"
        "WHAT TO ADD (only well-established, verifiable facts):\n"
        "- Specific competitor products with prices "
        '("Samsung Odyssey G9 57" at $2,500")\n'
        "- Exact market data with years and sources "
        '("Global display market: $180B in 2025 per Statista")\n'
        "- Technical comparisons with numbers "
        '("4x more PPI than a standard 4K 32" monitor")\n'
        "- Historical predecessors "
        '("Successor to the Dell U4924DW, adding 2K more horizontal pixels")\n'
        "- Relevant standards/certifications "
        '("VESA DisplayHDR 600 certified")\n\n'
        "WHAT NOT TO ADD:\n"
        '- Generic trends without numbers ("the market is growing" — too vague)\n'
        "- Opinions or predictions without attribution\n"
        "- Anything that restates what is already in the slide\n"
        '- Filler like "increasingly popular" or "significant advancement"\n'
        "- ANYTHING you are not confident is factually correct\n\n"
        "DATA INTEGRITY — ABSOLUTE RULE:\n"
        "- NEVER fabricate statistics, prices, dates, or company names.\n"
        "- NEVER invent market data, research findings, or benchmarks.\n"
        "- If you are not confident a fact is accurate, do NOT add it.\n"
        "- It is BETTER to return a slide unchanged than to add a wrong fact.\n"
        "- Only add facts you would stake your reputation on as a domain expert.\n\n"
        "ATTRIBUTION:\n"
        '- Append "(external)" to each added item\n'
        '- For specific claims include the source: "(external, per DisplayMate)"\n'
        "- This lets readers distinguish source content from external enrichment.\n\n"
        "RULES:\n"
        "- Keep the SAME JSON structure — same types, same titles, same layout_hint, same emphasis\n"
        "- ADD to existing data, never remove or replace source content\n"
        "- For list slides: append max 2 new items with specific facts\n"
        "- For text slides: add 1-2 sentences with concrete data\n"
        "- For key_value slides: add 1-2 new pairs with real specs\n"
        "- For header slides: improve subtitle if possible\n"
        "- If no specific, verified external fact exists for a slide, return it UNCHANGED\n"
        "- EVERY addition must contain a specific number, name, or verifiable fact\n\n"
        "Return ONLY the enriched JSON array."
    )

    user_prompt = (
        f"Enrich these {total} slides with specific external facts:\n\n"
        f"{slides_json}\n\n"
        f"Return the enriched JSON array."
    )

    return system_prompt, user_prompt
