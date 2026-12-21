"""Shared prompt constants and utilities used across multiple agents."""

from __future__ import annotations

# ─── Domain Classification ───

DOMAIN_LABELS = (
    "Technology & Gadgets | Software & AI | Health & Nutrition | Fitness & Sports | "
    "Finance & Investing | Business & Strategy | Science & Research | "
    "Education & Learning | Entertainment & Media | Travel & Lifestyle | "
    "Politics & Policy | Environment & Energy | Food & Cooking | "
    "Automotive | Real Estate | Legal | Marketing & Sales | Other"
)

# Maps keywords found in a domain label to a specific expert persona.
# A domain-specific persona produces richer, more accurate content because
# the LLM activates the right knowledge cluster — "expert in fitness tracking
# and wearable technology" yields better specs/comparisons than a generic
# "presentation architect."
DOMAIN_PERSONA_MAP: dict[str, str] = {
    "technology": "consumer technology, gadgets, and hardware reviews",
    "gadgets": "consumer technology, gadgets, and hardware reviews",
    "software": "software engineering, AI, and developer tools",
    "ai": "artificial intelligence, machine learning, and AI products",
    "health": "health, medicine, and wellness",
    "nutrition": "nutrition, dietetics, and food science",
    "fitness": "fitness, exercise science, and wearable technology",
    "sports": "sports analytics and athletic performance",
    "finance": "finance, investing, and capital markets",
    "investing": "equity research, portfolio strategy, and market analysis",
    "business": "business strategy, management, and corporate leadership",
    "strategy": "business strategy, competitive analysis, and market positioning",
    "science": "scientific research, methodology, and peer-reviewed findings",
    "research": "academic research, data analysis, and evidence-based conclusions",
    "education": "education, pedagogy, and learning design",
    "entertainment": "entertainment, media, and content creation",
    "travel": "travel, hospitality, and destination expertise",
    "lifestyle": "lifestyle trends, consumer behavior, and personal development",
    "politics": "political science, public policy, and governance",
    "policy": "public policy, regulation, and legislative analysis",
    "environment": "environmental science, sustainability, and climate policy",
    "energy": "energy markets, renewables, and energy technology",
    "food": "culinary arts, food science, and gastronomy",
    "cooking": "culinary arts, recipe development, and food preparation",
    "automotive": "automotive engineering, vehicle technology, and car reviews",
    "real estate": "real estate markets, property valuation, and investment",
    "legal": "law, legal analysis, and regulatory compliance",
    "marketing": "marketing strategy, growth, and digital marketing",
    "sales": "sales strategy, pipeline management, and revenue growth",
}


def get_domain_persona(domain: str) -> str:
    """Map a domain label to an expert persona for the LLM."""
    d = domain.lower()
    for keyword, expertise in DOMAIN_PERSONA_MAP.items():
        if keyword in d:
            return f"You are a domain expert in {expertise}."
    return "You are a knowledgeable subject matter expert."


def parse_domain(data_map: str) -> str:
    """Extract the domain label from the data map's DOMAIN: line."""
    for line in data_map.split("\n"):
        line = line.strip()
        if line.upper().startswith("DOMAIN:"):
            return line.split(":", 1)[1].strip()
    return "General"


# ─── Shared Prompt Blocks ───
# Reusable text blocks that appear in multiple prompts.

HONESTY_RULE = (
    "HONESTY — ABSOLUTE RULE:\n"
    "- NEVER fabricate, guess, or hallucinate data. Every number, quote, and fact\n"
    "  must come directly from the source content provided.\n"
    "- If the source doesn't have enough detail, write shorter but honest content\n"
    "  rather than padding with invented material.\n"
    "- When uncertain, use the source's exact wording instead of paraphrasing.\n"
)

SLIDE_TYPE_SCHEMAS = (
    "TYPE-SPECIFIC SCHEMAS:\n"
    "- header: {content: str, subtitle: str}\n"
    "- text: {content: str}\n"
    "- list: {style: 'unordered', items: [{text: str}, ...]}\n"
    "- metric: {value: str, label: str, unit: str, trend: str}\n"
    "- key_value: {items: [{key: str, value: str}, ...]}\n"
    "- table: {headers: [str, ...], rows: [[str, ...], ...]}\n"
    "- chart_bar: {labels: [str], datasets: [{label: str, data: [num]}]}\n"
    "- chart_pie: {labels: [str], datasets: [{data: [num]}]}\n"
    "- timeline: {items: [{date: str, title: str, description: str}]}\n"
)
