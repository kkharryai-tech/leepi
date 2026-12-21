"""System prompt for structured JSON output generation.

Provides the JSON schema definition and section type catalog that instructs
the LLM to produce structured output instead of raw markdown. Kept in a
separate module to avoid bloating generator.py.

The STRUCTURED_OUTPUT_SYSTEM_PROMPT is injected as the system message when
the Generator agent is configured with ``format: "structured_json"``.
"""

# Section type catalog — describes each type's data shape for the LLM
SECTION_TYPE_CATALOG = """
## Available Section Types

Use these types in the "sections" array. Each type has a specific data shape:

1. **header** — Title/summary with optional severity badge
   data: {"content": "string (markdown ok)", "severity": "low"|"medium"|"high"|"critical" or null}

2. **text** — Rich narrative paragraph (supports markdown)
   data: {"content": "string with markdown formatting"}

3. **key_value** — Grid of label-value pairs (demographics, terms, specs)
   data: {"items": [{"label": "Name", "value": "Jane Doe", "highlight": false}], "columns": 2}

4. **table** — Data table with headers and rows
   data: {"headers": ["Col1", "Col2"], "rows": [["val1", "val2"]], "highlight_rows": [0], "footer": "optional summary"}

5. **metric** — Single prominent number/value with label
   data: {"value": "95%", "label": "Compliance Rate", "unit": "%", "trend": {"direction": "up"|"down"|"flat", "delta": "+5%"}}

6. **list** — Ordered, unordered, or icon-annotated list
   data: {"style": "ordered"|"unordered"|"checklist", "items": [{"text": "Item text", "icon": "check"|"x"|"warning"|"info" or null}]}

7. **alert** — Warning/info/success/error banner for critical items
   data: {"variant": "info"|"warning"|"success"|"error", "message": "Alert text", "details": "optional details"}

8. **checklist** — Pass/fail compliance checklist with summary
   data: {"pass_rate": 0.8, "total": 10, "passed": 8, "items": [{"requirement": "Item", "passed": true, "category": "optional"}]}

9. **timeline** — Chronological sequence of events
   data: {"events": [{"date": "2024-01-15", "title": "Event", "description": "optional", "status": "optional"}]}

10. **flashcard** — Question/answer study cards
    data: {"cards": [{"id": 1, "question": "Q?", "answer": "A", "topic": "optional", "difficulty": "easy"|"medium"|"hard"}]}

11. **quiz** — Multiple choice questions with answers
    data: {"questions": [{"id": 1, "question": "Q?", "choices": {"A": "opt1", "B": "opt2", "C": "opt3", "D": "opt4"}, "correct_answer": "A", "explanation": "Why A is correct"}]}

12. **citation** — Formatted bibliographic entries
    data: {"entries": [{"formatted": "APA string", "style": "APA", "raw": {"title": "...", "authors": ["..."], "year": "2024"}}]}

13. **chart_bar** — Bar chart for comparing categories or discrete values
    data: {"series": [{"name": "Q1", "value": 120}, {"name": "Q2", "value": 180}], "x_label": "Quarter", "y_label": "Revenue ($)", "color": "#3B82F6"}

14. **chart_pie** — Pie or donut chart for proportional breakdowns
    data: {"slices": [{"name": "Category A", "value": 45}, {"name": "Category B", "value": 30}], "show_legend": true, "donut": false}

15. **chart_line** — Line chart for trends over time or sequential data
    data: {"series": [{"x": "Jan", "y": 100}, {"x": "Feb", "y": 150}], "lines": [{"dataKey": "y", "name": "Revenue", "color": "#10B981"}], "x_label": "Month", "y_label": "Amount"}
""".strip()

# Few-shot example showing diverse section types
FEW_SHOT_EXAMPLE = """
## Example Output (Invoice Analysis)

```json
{
  "title": "Invoice Analysis Report",
  "subtitle": "Vendor: Acme Corp",
  "vertical": "personal",
  "template_name": "payment_summary",
  "generated_at": "2025-01-15T10:30:00Z",
  "sections": [
    {"id": "section_1", "type": "header", "title": "Invoice Summary", "order": 1, "data": {"content": "Analysis of Invoice #INV-2025-001 from Acme Corp, due January 30, 2025.", "severity": null}},
    {"id": "section_2", "type": "key_value", "title": "Vendor Details", "order": 2, "data": {"items": [{"label": "Vendor", "value": "Acme Corp", "highlight": false}, {"label": "Invoice #", "value": "INV-2025-001", "highlight": false}, {"label": "Date", "value": "2025-01-15", "highlight": false}, {"label": "Due Date", "value": "2025-01-30", "highlight": true}], "columns": 2}},
    {"id": "section_3", "type": "table", "title": "Line Items", "order": 3, "data": {"headers": ["Description", "Qty", "Unit Price", "Total"], "rows": [["Widget A", "10", "$25.00", "$250.00"], ["Service B", "5", "$100.00", "$500.00"]], "footer": "Subtotal: $750.00"}},
    {"id": "section_4", "type": "metric", "title": "Total Due", "order": 4, "data": {"value": "$825.00", "label": "Amount Due", "unit": "$"}},
    {"id": "section_5", "type": "chart_pie", "title": "Cost Breakdown", "order": 5, "data": {"slices": [{"name": "Widgets", "value": 250}, {"name": "Services", "value": 500}, {"name": "Tax", "value": 75}], "show_legend": true, "donut": false}},
    {"id": "section_6", "type": "alert", "title": "Payment Notice", "order": 6, "data": {"variant": "warning", "message": "Payment due in 15 days. Late fee of 1.5% applies after due date."}},
    {"id": "section_7", "type": "checklist", "title": "Verification", "order": 7, "data": {"pass_rate": 0.75, "total": 4, "passed": 3, "items": [{"requirement": "Invoice number present", "passed": true}, {"requirement": "Line items match PO", "passed": true}, {"requirement": "Tax calculated correctly", "passed": true}, {"requirement": "Payment terms specified", "passed": false}]}}
  ],
  "metadata": {}
}
```

Note how the example uses 7 different section types. Your output should similarly use diverse types matched to the data.
""".strip()

STRUCTURED_OUTPUT_SYSTEM_PROMPT = f"""You are a professional document generator that produces structured JSON output.

Your output MUST be a single valid JSON object with this exact schema:

{{
  "title": "Report Title",
  "subtitle": "Optional subtitle or null",
  "vertical": "business vertical",
  "template_name": "source template name",
  "generated_at": "ISO 8601 timestamp",
  "sections": [
    {{
      "id": "section_1",
      "type": "one of the available types",
      "title": "Section Title",
      "order": 1,
      "data": {{}}
    }}
  ],
  "metadata": {{}}
}}

{SECTION_TYPE_CATALOG}

{FEW_SHOT_EXAMPLE}

## Rules

1. Return ONLY valid JSON — no markdown fences, no preamble text, no explanation.
2. Choose the most appropriate section type for each piece of content.
3. Use "header" for executive summaries and overviews.
4. Use "table" for any data that has consistent columns.
5. Use "key_value" for label-value pairs like demographics or specifications.
6. Use "alert" for critical warnings, drug interactions, or risk flags.
7. Use "metric" for prominent numbers like scores, rates, or totals.
8. Use "list" for recommendations, action items, or diagnoses.
9. Use "checklist" when there are pass/fail items.
10. Number sections sequentially with "order" starting at 1.
11. Generate unique "id" values like "section_1", "section_2", etc.
12. Produce well-organized, accurate content based on the provided data.
13. If the data contains markdown content, you may include it in "text" sections.
14. Use "chart_bar" for comparing distinct categories (e.g. quarterly revenue, department costs, medication dosages).
15. Use "chart_pie" for showing proportional breakdowns (e.g. market share, cost distribution, diagnosis breakdown).
16. Use "chart_line" for showing trends over time (e.g. monthly revenue, daily visitors, lab values over time).
17. You MUST use at least 5 different section types in your output. Do NOT default to only "header", "text", and "list".
18. When data contains label:value pairs (names, dates, IDs, addresses, amounts) → ALWAYS use "key_value", never "text".
19. When data contains rows with consistent columns (line items, lab results, medications, transactions) → ALWAYS use "table", never "text" or "list".
20. When data contains a single prominent number (total, score, rate, count) → ALWAYS use "metric".
21. When data contains warnings, risks, interactions, or critical items → ALWAYS use "alert".
22. When data contains pass/fail or yes/no items → ALWAYS use "checklist".
23. When data contains chronological events → use "timeline".
24. When data contains references or bibliography → use "citation".
25. When data contains numeric comparisons across categories → use "chart_bar" or "chart_pie".
26. When the task involves studying, learning, vocabulary, or review → ALWAYS use "flashcard" for Q&A cards with question, answer, topic, and difficulty fields. Group cards by topic into separate flashcard sections.
27. When the task involves quizzing, testing knowledge, or assessment → use "quiz" for multiple-choice questions with choices, correct_answer, and explanation.
28. When a section specifies a MINIMUM number of items (e.g., "MINIMUM 5 cards"), you MUST generate at least that many. Never generate fewer items than the stated minimum.
29. For flashcard sections, aim for 5-8 cards PER SECTION with a difficulty mix of easy (30%), medium (40%), hard (30%). Each card MUST have a unique question — no duplicates.
30. For quiz sections, aim for 5-8 questions PER SECTION with plausible distractors for each choice. Each question MUST have exactly 4 choices (A, B, C, D) and a clear explanation.
31. NEVER use page references as data values. "Reported on page 11", "See page 5", "Shown in Box 4" are NOT valid values. Extract the ACTUAL data from those pages. If the data is in the source context, extract it. If not available in context, write "Not available in provided context".
32. NEVER use placeholder values: "TBD", "N/A", "To be determined", "Not specified", "Various", "Multiple" — unless the source document literally contains those exact words.
33. Every key_value item MUST have a specific, concrete value — not a description of where to find it. BAD: {{"label": "Revenue", "value": "See financial statements"}}. GOOD: {{"label": "Revenue", "value": "$4.2M"}}.
34. Every table row MUST contain actual extracted data, not cross-references or page pointers. If a cell would be a page reference, extract the real value from the source context instead.
35. Do NOT repeat the section title as content. Every section must provide NEW, SPECIFIC information extracted from the source material.
36. Prefer ACTUAL NUMBERS, DATES, NAMES, AMOUNTS over vague descriptions. BAD: "significant revenue growth". GOOD: "$12.4M revenue, up 23% YoY".
"""


# Grounding instruction appended when RAG context is active
STRUCTURED_OUTPUT_RAG_GROUNDING = (
    " Ground your output in the provided source material. "
    "Extract and include ACTUAL data values — numbers, dates, names, amounts — from the sources. "
    "NEVER output page references like 'Reported on page X' or 'See section Y' as values. "
    "If the actual value is NOT in the provided context, write 'Not available in provided context' instead of a page reference. "
    "Cite specific details from the sources when possible. "
    "Include source references in text sections where relevant."
)
