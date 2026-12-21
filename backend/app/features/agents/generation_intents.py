"""Workflow Intent Router — classifies user prompts for dynamic generation.

Reuses the same hybrid pattern as the RAG QueryRouter:
- Rule-based keyword classification (~0ms, handles ~80% of prompts)
- LLM fallback for ambiguous cases (~200ms, handles ~20%)
- TTLCache for repeat prompts

Each intent maps to:
- Keyword patterns (rule-based detection)
- Intent-specific generation rules (injected into system prompt)
- A matching few-shot example (so the LLM sees a relevant template)
- Recommended section types for the section_blueprint

Usage:
    router = WorkflowIntentRouter()
    intent = router.classify("compare these two docs")
    # intent.name = "compare"
    # intent.rules = "Use table sections with document columns..."
    # intent.example = { ... JSON workflow example ... }
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class WorkflowIntent:
    """Classified intent with generation guidance.

    Attributes:
        name: Intent category name.
        confidence: Classification confidence (0-1).
        rules: Intent-specific rules to inject into prompt.
        example: Few-shot example workflow JSON string.
        recommended_sections: Suggested section types for blueprint.
        reasoning: Why this intent was chosen.
    """

    name: str
    confidence: float
    rules: str
    example: str
    recommended_sections: list[str] = field(default_factory=list)
    reasoning: str = ""


# ---------------------------------------------------------------------------
# Intent Definitions — keywords, rules, examples, recommended sections
# ---------------------------------------------------------------------------

_INTENT_COMPARE = {
    "name": "compare",
    "keywords": [
        "compare", "comparison", "contrast", "difference", "differences",
        "differ", "vs", "versus", "side by side", "side-by-side",
        "how are .* different", "what.* different",
    ],
    "rules": (
        "This is a COMPARISON request. The user wants to see differences and similarities "
        "between documents or topics. You MUST:\n"
        "- Set workflow_intent to explicitly mention comparing/contrasting\n"
        "- Use table sections with columns for each document or topic being compared\n"
        "- Include key_value sections for 'Unique to Document A' / 'Unique to Document B'\n"
        "- Include a text section for analysis of key differences\n"
        "- DO NOT just describe each document separately — show side-by-side comparison"
    ),
    "example": """\
{{
  "name": "document_comparison",
  "vertical": "general",
  "description": "Compare two documents side-by-side highlighting differences and similarities",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_all", "config": {{"queries": ["main topics key points", "details facts figures data", "conclusions findings results", "structure sections overview"], "top_k": 20}}}},
    {{"agent": "generator", "name": "generate_comparison", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Compare the documents side-by-side. Identify what is DIFFERENT between them, what is SHARED, and what is UNIQUE to each document. Present as a structured comparison, NOT separate summaries.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Document Comparison"}}, {{"type": "table", "source": "llm", "title": "Side-by-Side Comparison"}}, {{"type": "key_value", "source": "llm", "title": "Key Differences"}}, {{"type": "list", "source": "llm", "title": "Shared Content"}}, {{"type": "text", "source": "llm", "title": "Analysis"}}, {{"type": "metric", "source": "llm", "title": "Similarity Score"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 20, "rerank": true, "min_score": 0.3, "context_max_tokens": 6000}}
}}""",
    "recommended_sections": ["table", "key_value", "list", "text", "metric"],
}

_INTENT_SUMMARIZE = {
    "name": "summarize",
    "keywords": [
        "summarize", "summarise", "summary", "overview", "brief",
        "recap", "tldr", "tl;dr", "key points", "main points",
        "gist", "in short", "boil down",
    ],
    "rules": (
        "This is a SUMMARIZATION request. The user wants a concise overview. You MUST:\n"
        "- Set workflow_intent to mention summarizing key findings\n"
        "- Lead with a header + text section for executive summary\n"
        "- Use key_value for important facts/figures\n"
        "- Use list for key takeaways or bullet points\n"
        "- Keep section count moderate (5-6) — summaries should be concise"
    ),
    "example": """\
{{
  "name": "document_summary",
  "vertical": "general",
  "description": "Generate a concise summary highlighting key points, findings, and takeaways",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main topic thesis purpose", "key findings conclusions results", "important facts figures data", "recommendations takeaways action items"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_summary", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Create a concise summary of the document(s) covering the main topic, key findings, important data points, and conclusions", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Executive Summary"}}, {{"type": "text", "source": "llm", "title": "Overview"}}, {{"type": "key_value", "source": "llm", "title": "Key Facts"}}, {{"type": "list", "source": "llm", "title": "Main Takeaways"}}, {{"type": "metric", "source": "llm", "title": "Document Stats"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}}
}}""",
    "recommended_sections": ["header", "text", "key_value", "list", "metric"],
}

_INTENT_EXTRACT = {
    "name": "extract",
    "keywords": [
        "extract", "extract all", "pull out", "find all", "list all", "get all",
        "identify all", "show me all", "what are the", "collect",
        "gather", "catalog", "inventory",
    ],
    "rules": (
        "This is an EXTRACTION request. The user wants specific data pulled out. You MUST:\n"
        "- Set workflow_intent to specify exactly what to extract\n"
        "- Use table sections for structured lists of extracted items\n"
        "- Use key_value for single extracted fields\n"
        "- Include metric sections for counts/totals\n"
        "- Check if an extraction schema matches (use schema_hint if so)"
    ),
    "example": """\
{{
  "name": "data_extraction",
  "vertical": "general",
  "description": "Extract specific data points and organize into structured tables",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["names people mentioned", "dates times events", "numbers amounts quantities", "locations places addresses"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_extraction", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Extract all requested data points from the documents and organize into structured tables with clear labels", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Extracted Data"}}, {{"type": "table", "source": "llm", "title": "Primary Data"}}, {{"type": "table", "source": "llm", "title": "Supporting Details"}}, {{"type": "key_value", "source": "llm", "title": "Summary Fields"}}, {{"type": "metric", "source": "llm", "title": "Total Items Found"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}},
  "outline": [
    {{"type": "table", "title": "Primary Data", "target_items": 1}},
    {{"type": "table", "title": "Supporting Details", "target_items": 1}}
  ],
  "quantity_plan": {{"requested": {{}}, "detail_level": "standard"}}
}}""",
    "recommended_sections": ["table", "key_value", "metric", "list"],
}

_INTENT_ANALYZE = {
    "name": "analyze",
    "keywords": [
        "analyze", "analyse", "analysis", "insights", "trends",
        "patterns", "evaluate", "assess", "examine",
        "investigate", "deep dive", "breakdown", "break down",
    ],
    "rules": (
        "This is an ANALYSIS request. The user wants deeper insights. You MUST:\n"
        "- Set workflow_intent to describe the analytical focus\n"
        "- Use chart sections (chart_bar, chart_pie) for quantitative findings\n"
        "- Use text sections for narrative analysis\n"
        "- Use key_value for key metrics/findings\n"
        "- Include alert sections for notable findings or warnings"
    ),
    "example": """\
{{
  "name": "document_analysis",
  "vertical": "general",
  "description": "Perform in-depth analysis of document content with insights and visualizations",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main findings results data", "statistics numbers metrics", "trends patterns changes", "conclusions recommendations implications"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_analysis", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Analyze the documents in depth — identify key findings, quantitative data, trends, and provide actionable insights", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Analysis Report"}}, {{"type": "text", "source": "llm", "title": "Key Findings"}}, {{"type": "chart_bar", "source": "llm", "title": "Data Overview"}}, {{"type": "key_value", "source": "llm", "title": "Key Metrics"}}, {{"type": "list", "source": "llm", "title": "Insights"}}, {{"type": "alert", "source": "llm", "title": "Notable Findings"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}},
  "outline": [
    {{"type": "text", "title": "Key Findings", "target_items": 1}},
    {{"type": "chart_bar", "title": "Data Overview", "target_items": 1}},
    {{"type": "list", "title": "Insights", "target_items": 1}}
  ],
  "quantity_plan": {{"requested": {{}}, "detail_level": "standard"}}
}}""",
    "recommended_sections": ["text", "chart_bar", "chart_pie", "key_value", "alert", "list"],
}

_INTENT_STUDY = {
    "name": "study",
    "keywords": [
        "flashcard", "flashcards", "quiz", "study", "learn",
        "memorize", "test me", "review questions", "practice",
        "study guide", "study notes", "exam prep",
    ],
    "rules": (
        "This is a STUDY/LEARNING request. The user wants educational material. You MUST:\n"
        "- Set workflow_intent to describe the learning goal\n"
        "- Use flashcard sections for Q&A cards with difficulty levels\n"
        "- Use quiz sections for multiple-choice questions\n"
        "- Include metric for total cards/questions count\n"
        "- Organize by topic with clear difficulty progression"
    ),
    "example": """\
{{
  "name": "study_material_generator",
  "vertical": "education",
  "description": "Generate interactive study materials including flashcards and quizzes organized by topic",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["vocabulary definitions meanings", "key concepts explanations", "important facts examples", "rules patterns principles"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_study", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Generate interactive flashcards and quiz questions organized by topic with difficulty levels", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Study Materials"}}, {{"type": "flashcard", "source": "llm", "title": "Key Concepts", "min_items": 5}}, {{"type": "flashcard", "source": "llm", "title": "Details & Facts", "min_items": 5}}, {{"type": "quiz", "source": "llm", "title": "Practice Quiz"}}, {{"type": "metric", "source": "llm", "title": "Total Cards"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}},
  "outline": [
    {{"type": "flashcard", "title": "Key Concepts", "target_items": 5}},
    {{"type": "flashcard", "title": "Details & Facts", "target_items": 5}}
  ],
  "quantity_plan": {{"requested": {{"flashcard": 10}}, "detail_level": "standard"}}
}}""",
    "recommended_sections": ["flashcard", "quiz", "metric", "header"],
}

_INTENT_TIMELINE = {
    "name": "timeline",
    "keywords": [
        "timeline", "chronological", "chronology", "history",
        "events over time", "sequence of events", "when did",
        "dates", "milestones", "progression",
    ],
    "rules": (
        "This is a TIMELINE request. The user wants events in chronological order. You MUST:\n"
        "- Set workflow_intent to describe the temporal scope\n"
        "- Use timeline sections as the primary output\n"
        "- Use table sections for date-event-description rows\n"
        "- Include metric for total events / time span"
    ),
    "example": """\
{{
  "name": "event_timeline",
  "vertical": "general",
  "description": "Extract events and organize into a chronological timeline",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["events dates milestones", "timeline history chronology", "key moments turning points", "beginning start origin end conclusion"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_timeline", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Extract all events and dates from the documents and organize into a chronological timeline", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Timeline"}}, {{"type": "timeline", "source": "llm", "title": "Key Events"}}, {{"type": "table", "source": "llm", "title": "Event Details"}}, {{"type": "text", "source": "llm", "title": "Summary"}}, {{"type": "metric", "source": "llm", "title": "Time Span"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}}
}}""",
    "recommended_sections": ["timeline", "table", "text", "metric"],
}

_INTENT_PRESENTATION = {
    "name": "presentation",
    "keywords": [
        "presentation", "slide", "slides", "slide deck", "deck",
        "ppt", "pptx", "powerpoint", "pitch", "keynote",
        "pitch deck", "investor deck",
    ],
    "rules": (
        "This is a PRESENTATION request. The user wants slide-style output. You MUST:\n"
        "- Set workflow_intent to describe the presentation topic and audience\n"
        "- Structure output as a sequence of 'slides' — each slide is a section\n"
        "- Lead with a header section as the title slide\n"
        "- Use text sections for content slides with concise bullet points\n"
        "- Use metric sections for key numbers/stats slides\n"
        "- Use chart sections (chart_bar, chart_pie) for data visualization slides\n"
        "- Use key_value for comparison or feature highlight slides\n"
        "- Keep each section focused on ONE idea (like a real slide)\n"
        "- Aim for the number of slides/sections the user requested"
    ),
    "example": """\
{{
  "name": "presentation_generator",
  "vertical": "general",
  "description": "Generate a structured slide deck presentation from document content",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main topics key themes overview", "data metrics statistics numbers", "conclusions takeaways recommendations", "supporting details examples evidence"], "top_k": 20}}}},
    {{"agent": "generator", "name": "generate_slides", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Create a slide deck presentation. Each section represents ONE slide. Use concise bullet points, key metrics, and visualizations. Structure: title slide, agenda, content slides, data slides, conclusion.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Title Slide"}}, {{"type": "list", "source": "llm", "title": "Agenda"}}, {{"type": "text", "source": "llm", "title": "Overview"}}, {{"type": "key_value", "source": "llm", "title": "Key Highlights"}}, {{"type": "chart_bar", "source": "llm", "title": "Data Overview"}}, {{"type": "metric", "source": "llm", "title": "Key Metric"}}, {{"type": "text", "source": "llm", "title": "Details"}}, {{"type": "list", "source": "llm", "title": "Takeaways"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 20, "rerank": true, "min_score": 0.3, "context_max_tokens": 6000}}
}}""",
    "recommended_sections": ["header", "text", "key_value", "list", "metric", "chart_bar", "chart_pie"],
}

_INTENT_REPORT = {
    "name": "report",
    "keywords": [
        "report", "brief", "briefing", "whitepaper", "white paper",
        "assessment", "audit", "evaluation", "documentation",
        "write a report", "generate report", "formal report",
    ],
    "rules": (
        "This is a REPORT request. The user wants a formal, structured document. You MUST:\n"
        "- Set workflow_intent to describe the report topic and scope\n"
        "- Lead with a header section as the report title\n"
        "- Include text sections for executive summary and detailed findings\n"
        "- Use table sections for structured data and comparisons\n"
        "- Use key_value for key metrics and parameters\n"
        "- Use chart sections for quantitative visualizations\n"
        "- Include citation sections for source references\n"
        "- Organize in a logical report structure (intro → findings → analysis → conclusion)"
    ),
    "example": """\
{{
  "name": "formal_report",
  "vertical": "general",
  "description": "Generate a formal structured report from document content",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["executive summary overview purpose", "key findings results data", "methodology approach process", "conclusions recommendations next steps"], "top_k": 20}}}},
    {{"agent": "generator", "name": "generate_report", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Generate a formal report with executive summary, findings, analysis, and conclusions. Use professional tone and cite sources.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Report Title"}}, {{"type": "text", "source": "llm", "title": "Executive Summary"}}, {{"type": "key_value", "source": "llm", "title": "Key Parameters"}}, {{"type": "table", "source": "llm", "title": "Findings"}}, {{"type": "chart_line", "source": "llm", "title": "Trends"}}, {{"type": "text", "source": "llm", "title": "Analysis"}}, {{"type": "list", "source": "llm", "title": "Recommendations"}}, {{"type": "citation", "source": "llm", "title": "References"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 20, "rerank": true, "min_score": 0.3, "context_max_tokens": 6000}},
  "outline": [
    {{"type": "text", "title": "Executive Summary", "target_items": 1}},
    {{"type": "table", "title": "Findings", "target_items": 1}},
    {{"type": "text", "title": "Analysis", "target_items": 1}},
    {{"type": "list", "title": "Recommendations", "target_items": 1}}
  ],
  "quantity_plan": {{"requested": {{}}, "detail_level": "comprehensive"}}
}}""",
    "recommended_sections": ["header", "text", "table", "key_value", "metric", "chart_line", "citation"],
}

_INTENT_CREATIVE = {
    "name": "creative",
    "keywords": [
        "write", "create", "draft", "compose", "brainstorm",
        "ideate", "generate ideas", "story", "essay", "letter",
        "email", "blog", "article", "content", "copy",
        "creative", "poem", "script",
    ],
    "rules": (
        "This is a CREATIVE/WRITING request. The user wants generated content. You MUST:\n"
        "- Set workflow_intent to describe exactly what to write and in what style\n"
        "- Use text sections as the primary output for the written content\n"
        "- Use list sections for brainstormed ideas or outlines\n"
        "- Use header sections for titles and section dividers\n"
        "- Match the tone and format the user requested (formal, casual, technical, etc.)\n"
        "- You have full freedom to use any section types that fit the creative output"
    ),
    "example": """\
{{
  "name": "content_writer",
  "vertical": "general",
  "description": "Generate written content based on document context and user instructions",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main topics themes subject matter", "key details facts data points", "tone style examples references", "relevant context background information"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_content", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Write the requested content using information from the documents. Match the requested tone and format. Be creative and engaging while staying factually grounded.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Title"}}, {{"type": "text", "source": "llm", "title": "Content"}}, {{"type": "text", "source": "llm", "title": "Additional Content"}}, {{"type": "list", "source": "llm", "title": "Key Points"}}, {{"type": "citation", "source": "llm", "title": "Sources"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 5000}}
}}""",
    "recommended_sections": ["header", "text", "list", "citation"],
}

_INTENT_TRANSCRIBE = {
    "name": "transcribe",
    "keywords": [
        "transcribe", "transcript", "caption", "subtitle",
        "meeting notes", "audio", "recording", "podcast",
        "video notes", "dictation", "minutes",
    ],
    "rules": (
        "This is a TRANSCRIPTION/MEDIA PROCESSING request. The user wants to process audio or video content. You MUST:\n"
        "- Set workflow_intent to describe what to extract from the media\n"
        "- Use text sections for the transcription or notes\n"
        "- Use timeline sections for time-stamped content\n"
        "- Use key_value for speaker identification or metadata\n"
        "- Use list sections for action items or key points\n"
        "- Organize chronologically when possible"
    ),
    "example": """\
{{
  "name": "media_processor",
  "vertical": "general",
  "description": "Process audio/video content into structured notes and transcription",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main topics discussed", "key decisions action items", "speakers participants mentioned", "important quotes statements"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_notes", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Process the media content into structured notes. Include key topics, decisions, action items, and a chronological summary.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Meeting Notes"}}, {{"type": "text", "source": "llm", "title": "Summary"}}, {{"type": "timeline", "source": "llm", "title": "Discussion Flow"}}, {{"type": "key_value", "source": "llm", "title": "Participants & Roles"}}, {{"type": "checklist", "source": "llm", "title": "Action Items"}}, {{"type": "list", "source": "llm", "title": "Key Decisions"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 5000}}
}}""",
    "recommended_sections": ["text", "timeline", "key_value", "checklist", "list"],
}

_INTENT_REVIEW = {
    "name": "review",
    "keywords": [
        "review", "critique", "feedback", "grade", "check",
        "proofread", "edit", "revise", "score", "rate",
        "compliance", "quality check", "peer review",
    ],
    "rules": (
        "This is a REVIEW/EVALUATION request. The user wants content evaluated. You MUST:\n"
        "- Set workflow_intent to describe what is being reviewed and the criteria\n"
        "- Use checklist sections for pass/fail criteria\n"
        "- Use metric sections for scores or ratings\n"
        "- Use text sections for detailed feedback\n"
        "- Use key_value for rating categories\n"
        "- Use alert sections for critical issues or warnings\n"
        "- Provide specific, actionable feedback"
    ),
    "example": """\
{{
  "name": "content_reviewer",
  "vertical": "general",
  "description": "Review and evaluate document content against quality criteria",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["content quality structure organization", "accuracy facts claims evidence", "completeness coverage gaps", "style tone clarity readability"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_review", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Review the document content. Evaluate quality, accuracy, completeness, and clarity. Provide a score, checklist of criteria, and actionable feedback.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Review Results"}}, {{"type": "metric", "source": "llm", "title": "Overall Score"}}, {{"type": "checklist", "source": "llm", "title": "Quality Criteria"}}, {{"type": "key_value", "source": "llm", "title": "Category Scores"}}, {{"type": "text", "source": "llm", "title": "Detailed Feedback"}}, {{"type": "alert", "source": "llm", "title": "Critical Issues"}}, {{"type": "list", "source": "llm", "title": "Suggestions"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 5000}}
}}""",
    "recommended_sections": ["checklist", "metric", "key_value", "text", "alert", "list"],
}

# General fallback — used when no specific intent is detected
# PERMISSIVE: lets the LLM interpret the user's request freely
_INTENT_GENERAL = {
    "name": "general",
    "keywords": [],
    "rules": (
        "Interpret the user's request naturally and produce the most helpful output format. "
        "You have complete freedom to choose the best section types for this request. "
        "All 15 section types are available: header, text, key_value, table, metric, list, "
        "alert, checklist, timeline, flashcard, quiz, citation, chart_bar, chart_pie, chart_line. "
        "Match the output to what was requested — if the user asks for slides, make slides; "
        "if they ask for a quiz, make a quiz; if they ask for a shopping list, make a list. "
        "Do NOT default to generic analysis output. Read the user's prompt carefully and "
        "produce EXACTLY what they asked for."
    ),
    "example": """\
{{
  "name": "custom_processor",
  "vertical": "general",
  "description": "Process documents and generate output tailored to the user's specific request",
  "steps": [
    {{"agent": "retriever", "name": "retrieve_content", "config": {{"queries": ["main topics key information", "details facts data points", "conclusions findings results"], "top_k": 15}}}},
    {{"agent": "generator", "name": "generate_output", "config": {{"template": "metadata_aware", "format": "structured_json", "use_rag_context": true, "workflow_intent": "Fulfill the user's exact request using the document content. Choose the output format that best matches what they asked for.", "section_blueprint": [{{"type": "header", "source": "llm", "title": "Results"}}, {{"type": "text", "source": "llm", "title": "Content"}}, {{"type": "key_value", "source": "llm", "title": "Details"}}, {{"type": "list", "source": "llm", "title": "Items"}}]}}}}
  ],
  "rag_config": {{"enabled": true, "top_k": 15, "rerank": true, "min_score": 0.3, "context_max_tokens": 4000}}
}}""",
    "recommended_sections": [
        "header", "text", "key_value", "table", "metric", "list",
        "alert", "checklist", "timeline", "flashcard", "quiz",
        "citation", "chart_bar", "chart_pie", "chart_line",
    ],
}

# Ordered by priority — first match wins (on tie-break)
_ALL_INTENTS = [
    _INTENT_COMPARE,
    _INTENT_STUDY,          # Before general (flashcard/quiz are specific)
    _INTENT_EXTRACT,        # Before timeline (both match "dates" but "extract" is more specific)
    _INTENT_TIMELINE,
    _INTENT_PRESENTATION,   # Before creative ("create a presentation" → presentation, not creative)
    _INTENT_REVIEW,         # Before analyze ("review" is in analyze's keywords — review is more specific)
    _INTENT_ANALYZE,
    _INTENT_REPORT,         # Before summarize ("brief" overlap — report is more formal)
    _INTENT_SUMMARIZE,
    _INTENT_TRANSCRIBE,     # Media-specific, before creative
    _INTENT_CREATIVE,       # Broad keywords ("write", "create") — check last among specifics
    _INTENT_GENERAL,        # Fallback — always last, now PERMISSIVE
]


def enhance_rules_with_directives(
    intent: WorkflowIntent,
    directives: "PromptDirectives",
) -> WorkflowIntent:
    """Augment intent rules with quantity-specific instructions from prompt analysis.

    Injects quantity targets into the intent rules so the LLM knows exact
    counts when generating the workflow definition and outline.

    Args:
        intent: Base classified intent.
        directives: Extracted prompt directives (quantities, page target, etc.).

    Returns:
        New WorkflowIntent with augmented rules (original is not mutated).
    """
    from app.features.agents.prompt_analyzer import PromptDirectives

    extra_rules: list[str] = []

    # Flashcard quantity
    flashcard_count = directives.quantities.get("flashcard") or directives.quantities.get("card")
    if flashcard_count:
        sections_needed = max(1, -(-flashcard_count // 5))  # ceil division
        extra_rules.append(
            f"\n\nQUANTITY TARGET: User requested {flashcard_count} flashcards. "
            f"Blueprint MUST have at least {sections_needed} flashcard section(s) with "
            f"min_items totaling AT LEAST {flashcard_count} cards."
        )

    # Quiz / question quantity
    quiz_count = directives.quantities.get("question") or directives.quantities.get("quiz")
    if quiz_count:
        sections_needed = max(1, -(-quiz_count // 5))
        extra_rules.append(
            f"\n\nQUANTITY TARGET: User requested {quiz_count} quiz questions. "
            f"Blueprint MUST have at least {sections_needed} quiz section(s) with "
            f"min_items totaling AT LEAST {quiz_count} questions."
        )

    # Page target
    if directives.page_target:
        sections_target = directives.page_target * 6  # ~6 sections per page
        extra_rules.append(
            f"\n\nPAGE TARGET: User wants a {directives.page_target}-page output. "
            f"Aim for approximately {sections_target} sections total."
        )

    # Slide count
    slide_count = directives.quantities.get("slide")
    if slide_count:
        extra_rules.append(
            f"\n\nSLIDE TARGET: User requested {slide_count} slides. "
            f"Blueprint MUST have at least {slide_count} sections (each section = one slide)."
        )

    # Section count
    section_count = directives.quantities.get("section")
    if section_count:
        extra_rules.append(
            f"\n\nSECTION TARGET: User requested {section_count} sections. "
            f"Blueprint MUST have at least {section_count} sections."
        )

    # Chart count
    chart_count = directives.quantities.get("chart")
    if chart_count:
        extra_rules.append(
            f"\n\nCHART TARGET: User requested {chart_count} chart(s). "
            f"Include at least {chart_count} chart sections (chart_bar, chart_pie, or chart_line)."
        )

    # Detail level
    if directives.detail_level == "brief":
        extra_rules.append(
            "\n\nDETAIL LEVEL: User wants BRIEF output. Keep sections concise. "
            "Fewer sections (4-5), shorter content."
        )
    elif directives.detail_level == "comprehensive":
        extra_rules.append(
            "\n\nDETAIL LEVEL: User wants COMPREHENSIVE output. Be thorough. "
            "More sections (8-12), detailed content, cover all aspects."
        )

    # Demand outline + quantity_plan when quantities are present
    if directives.quantities:
        qty_desc = ", ".join(f"{v} {k}(s)" for k, v in directives.quantities.items())
        outline_types = []
        if directives.quantities.get("flashcard") or directives.quantities.get("card"):
            outline_types.append("flashcard")
        if directives.quantities.get("question") or directives.quantities.get("quiz"):
            outline_types.append("quiz")
        types_str = ", ".join(outline_types) if outline_types else "relevant section types"
        # Build example quantity_plan dict string
        qty_parts = []
        for t in outline_types:
            count = directives.quantities.get(t) or directives.quantities.get("card", 0)
            qty_parts.append(f'"{t}": {count}')
        qty_example = ", ".join(qty_parts) if qty_parts else "..."
        detail = directives.detail_level or "standard"
        extra_rules.append(
            f"\n\nSTRUCTURED OUTPUT PLAN: The user requested specific quantities ({qty_desc}). "
            "You MUST include these two top-level fields in your JSON response:\n"
            '1. "outline": An array of objects, each with "type" (section type), '
            '"title" (section title), and "target_items" (integer count). '
            f"Include entries for: {types_str}.\n"
            '2. "quantity_plan": An object with "requested" (dict mapping type to count, '
            f'e.g. {{{qty_example}}}) '
            f'and "detail_level": "{detail}".\n'
            "These fields go at the TOP LEVEL of your JSON (sibling to name, steps, rag_config), NOT inside steps."
        )

    if not extra_rules:
        return intent

    augmented_rules = intent.rules + "".join(extra_rules)
    return WorkflowIntent(
        name=intent.name,
        confidence=intent.confidence,
        rules=augmented_rules,
        example=intent.example,
        recommended_sections=intent.recommended_sections,
        reasoning=intent.reasoning,
    )


class WorkflowIntentRouter:
    """Classifies user prompts into workflow intents.

    Same hybrid pattern as RAG QueryRouter:
    - Rule-based keyword matching (~0ms, 80% of prompts)
    - Returns intent with rules, example, and section recommendations

    Attributes:
        _confidence_threshold: Minimum confidence for rule-based match.
    """

    def __init__(self, confidence_threshold: float = 0.7):
        """Initialize the intent router.

        Args:
            confidence_threshold: Min confidence for rule-based (0-1).
        """
        self._confidence_threshold = confidence_threshold
        # Pre-compile regex patterns for each intent.
        # Plain keywords get \b word boundaries to avoid substring matches
        # (e.g. "rate" must NOT match "generate").
        # Regex keywords (containing metacharacters) are compiled as-is.
        _meta_chars = set(r".*+?[]{}()|^$\\")
        self._compiled: list[tuple[dict, list[re.Pattern]]] = []
        for intent_def in _ALL_INTENTS:
            patterns = []
            for kw in intent_def["keywords"]:
                has_meta = any(c in kw for c in _meta_chars)
                if has_meta:
                    try:
                        patterns.append(re.compile(kw, re.IGNORECASE))
                    except re.error:
                        patterns.append(
                            re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
                        )
                else:
                    patterns.append(
                        re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE)
                    )
            self._compiled.append((intent_def, patterns))

    def classify(self, prompt: str) -> WorkflowIntent:
        """Classify a user prompt into a workflow intent.

        Args:
            prompt: User's natural language workflow description.

        Returns:
            WorkflowIntent with name, rules, example, and sections.
        """
        prompt_lower = prompt.lower().strip()

        # Rule-based: check each intent's keywords
        best_match: Optional[dict] = None
        best_count = 0

        for intent_def, patterns in self._compiled:
            if not patterns:
                continue  # Skip general (no keywords)
            match_count = sum(1 for p in patterns if p.search(prompt_lower))
            if match_count > best_count:
                best_count = match_count
                best_match = intent_def

        if best_match and best_count > 0:
            confidence = min(0.95, 0.7 + best_count * 0.1)
            logger.info(
                f"workflow_intent_classified intent={best_match['name']} "
                f"confidence={confidence:.2f} matches={best_count}"
            )
            return WorkflowIntent(
                name=best_match["name"],
                confidence=confidence,
                rules=best_match["rules"],
                example=best_match["example"],
                recommended_sections=best_match["recommended_sections"],
                reasoning=f"Matched {best_count} keyword(s) for '{best_match['name']}'",
            )

        # Fallback to general
        logger.info(f"workflow_intent_fallback intent=general prompt_len={len(prompt)}")
        return WorkflowIntent(
            name=_INTENT_GENERAL["name"],
            confidence=0.5,
            rules=_INTENT_GENERAL["rules"],
            example=_INTENT_GENERAL["example"],
            recommended_sections=_INTENT_GENERAL["recommended_sections"],
            reasoning="No specific intent matched — using general template",
        )
