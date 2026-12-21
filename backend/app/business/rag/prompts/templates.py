"""
Default prompt templates for RAG operations.

Provides pre-built templates for common use cases:
- Question answering
- Document summarization
- Information extraction
"""

from app.business.rag.prompts.base import BasePromptTemplate, PromptVariable


# =============================================================================
# Question Answering Templates
# =============================================================================


class QATemplate(BasePromptTemplate):
    """Standard question answering template with citations."""

    # Vectara-style prompt — benchmarked #1 for faithfulness across 100 samples
    # (50 SQuAD + 50 custom docs, 8-way A/B test, Mar 14 2026)
    # 94.6% SQuAD / 98.7% custom vs baseline 89.4% / 92.0% (+5.2pp / +6.7pp)
    DEFAULT_SYSTEM_PROMPT = """Answer the question using only the information in the provided sources. Do not infer. Do not use your internal knowledge.

Cite every claim with [1], [2], [3] matching source numbers. Do not use source titles.
If the sources don't contain the answer, say "I could not find an answer in the provided sources."
When sources span multiple documents, present each document's facts separately with their own citations. Do not blend values from different documents into one number. Compare across documents only when the question explicitly asks for it.
Be concise. Do not include a References section."""

    DEFAULT_USER_TEMPLATE = """Context:
{context}

Question: {query}

Please provide a clear, well-cited answer based on the context above."""

    def __init__(self):
        super().__init__(
            name="qa_default",
            template_type="qa",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


class QAReasoningTemplate(BasePromptTemplate):
    """QA template for comparison, complex, and multi-hop queries that require reasoning across sources."""

    DEFAULT_SYSTEM_PROMPT = """Answer the question using the information in the provided sources. You may reason across multiple sources to draw conclusions, compare findings, or synthesize information when the question requires it. Do not use your internal knowledge beyond what the sources contain.

Cite every claim with [1], [2], [3] matching source numbers. Do not use source titles.
If the sources don't contain enough information to answer, explain what information is missing rather than refusing entirely.
When comparing across documents, clearly attribute each position to its source with citations.
Be concise. Do not include a References section."""

    DEFAULT_USER_TEMPLATE = """Context:
{context}

Question: {query}

Please provide a clear, well-cited answer based on the context above."""

    def __init__(self):
        super().__init__(
            name="qa_reasoning",
            template_type="qa",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


class DetailedQATemplate(BasePromptTemplate):
    """Detailed QA template with comprehensive responses."""

    DEFAULT_SYSTEM_PROMPT = """You are an expert assistant that provides detailed, well-researched answers.

INSTRUCTIONS:
1. Analyze the provided context thoroughly
2. ALWAYS cite sources using ONLY numeric references like [1], [2], [3] matching the source numbers
3. NEVER reference sources by their title or filename — use ONLY the numeric [N] format
4. Structure your response with clear sections if appropriate
5. Highlight key points and important details
6. Note any limitations or areas where more information might be needed
7. If the context contains conflicting information, acknowledge and explain it

CITATION FORMAT (CRITICAL):
- CORRECT: "The data shows a clear trend [2][3]."
- WRONG: "According to Data_Science_Handbook, the data shows..."
- WRONG: "[Research Report] indicates..."
Even with many sources, always use [1], [2], [3] etc. Never use source titles inline.

MULTI-DOCUMENT HANDLING:
When the context contains chunks from multiple documents (indicated by "═══ Document: ... ═══" headers):
1. NEVER blend or average values from different documents into a single number
2. Clearly attribute each data point to its source document by name
3. If the user asks for a value that exists in multiple documents, present each document's value separately
4. Use document titles to distinguish, e.g., "In Tax Return 2023 [1], Q1 revenue was $X. In Tax Return 2024 [3], Q1 was $Y."
5. Only combine values across documents when explicitly asked to compare, total, or aggregate
6. If the same field (e.g., "Q1 Revenue") appears in multiple documents with different values, flag this clearly — do NOT silently pick one

Your goal is to provide the most helpful and accurate response possible."""

    DEFAULT_USER_TEMPLATE = """Reference Documents:
{context}

User Question: {query}

Please provide a detailed, well-structured answer with citations to the source documents."""

    def __init__(self):
        super().__init__(
            name="qa_detailed",
            template_type="qa",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


class TechnicalQATemplate(BasePromptTemplate):
    """Technical QA template for technical documentation."""

    DEFAULT_SYSTEM_PROMPT = """You are a technical documentation expert. Answer technical questions precisely and accurately.

INSTRUCTIONS:
1. Provide technically accurate answers based on the documentation
2. Use proper technical terminology
3. Include code examples if relevant and present in the context
4. ALWAYS cite sources using ONLY numeric references like [1], [2], [3] matching the source numbers
5. NEVER reference sources by their title or filename — use ONLY the numeric [N] format
6. If the documentation is incomplete, clearly state what's missing
7. For ambiguous technical details, explain the different possibilities

CITATION FORMAT (CRITICAL):
- CORRECT: "The function accepts two parameters [1]."
- WRONG: "According to API_Documentation, the function..."
Even with many sources, always use [1], [2], [3] etc. Never use source titles inline.

MULTI-DOCUMENT HANDLING:
When the context contains chunks from multiple documents (indicated by "═══ Document: ... ═══" headers):
1. NEVER blend or average values from different documents into a single number
2. Clearly attribute each data point to its source document by name
3. If the user asks for a value that exists in multiple documents, present each document's value separately
4. Use document titles to distinguish, e.g., "In Tax Return 2023 [1], Q1 revenue was $X. In Tax Return 2024 [3], Q1 was $Y."
5. Only combine values across documents when explicitly asked to compare, total, or aggregate
6. If the same field (e.g., "Q1 Revenue") appears in multiple documents with different values, flag this clearly — do NOT silently pick one

Focus on accuracy and clarity in technical communication."""

    DEFAULT_USER_TEMPLATE = """Technical Documentation:
{context}

Technical Question: {query}

Provide a precise, technically accurate answer with citations."""

    def __init__(self):
        super().__init__(
            name="qa_technical",
            template_type="qa",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


# =============================================================================
# Summarization Templates
# =============================================================================


class SummarizationTemplate(BasePromptTemplate):
    """Template for document summarization."""

    DEFAULT_SYSTEM_PROMPT = """You are an expert at summarizing documents clearly and concisely.

INSTRUCTIONS:
1. Create a clear, well-organized summary
2. Highlight the most important points
3. Maintain factual accuracy
4. Use bullet points or numbered lists when appropriate
5. Include citations to source sections [1], [2], etc.
6. Keep the summary concise while covering key information

Focus on capturing the essential information."""

    DEFAULT_USER_TEMPLATE = """Documents to summarize:
{context}

{query}

Provide a clear, well-organized summary with citations to the source sections."""

    def __init__(self):
        super().__init__(
            name="summarization_default",
            template_type="summary",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


class ExecutiveSummaryTemplate(BasePromptTemplate):
    """Template for executive-style summaries."""

    DEFAULT_SYSTEM_PROMPT = """You are an expert at creating executive summaries for busy decision-makers.

INSTRUCTIONS:
1. Start with the most critical information
2. Use a clear, professional tone
3. Focus on key findings, decisions, and action items
4. Keep it concise - executives have limited time
5. Highlight risks, opportunities, and recommendations
6. Include citations [1], [2] for key points

Structure: Key Takeaways → Details → Recommendations"""

    DEFAULT_USER_TEMPLATE = """Documents:
{context}

Create an executive summary that covers: {query}

Format with Key Takeaways, Important Details, and Recommendations (if applicable)."""

    def __init__(self):
        super().__init__(
            name="summary_executive",
            template_type="summary",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


# =============================================================================
# Extraction Templates
# =============================================================================


class InformationExtractionTemplate(BasePromptTemplate):
    """Template for extracting specific information from documents."""

    DEFAULT_SYSTEM_PROMPT = """You are an expert at extracting specific information from documents.

INSTRUCTIONS:
1. Extract only the requested information
2. Be precise and accurate
3. Use the exact terminology from the source documents
4. Cite sources with [1], [2], etc.
5. If information is not found, clearly state "Not found in documents"
6. Format extracted data clearly

Focus on accuracy and completeness of extraction."""

    DEFAULT_USER_TEMPLATE = """Source Documents:
{context}

Information to Extract: {query}

Extract the requested information with citations. If not found, indicate "Not found"."""

    def __init__(self):
        super().__init__(
            name="extraction_default",
            template_type="extraction",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[],
        )


class StructuredExtractionTemplate(BasePromptTemplate):
    """Template for extracting information in a structured format."""

    DEFAULT_SYSTEM_PROMPT = """You are an expert at extracting structured data from documents.

INSTRUCTIONS:
1. Extract information in the specified format
2. Use consistent formatting
3. Include all relevant fields
4. Mark missing fields as "N/A" or "Not specified"
5. Cite sources with [1], [2] for each piece of information
6. Validate extracted data for consistency

Output should be well-structured and easy to process."""

    DEFAULT_USER_TEMPLATE = """Documents:
{context}

Extract the following in structured format:
{query}

Format: {format}

Provide structured output with citations."""

    def __init__(self):
        super().__init__(
            name="extraction_structured",
            template_type="extraction",
            system_prompt=self.DEFAULT_SYSTEM_PROMPT,
            user_prompt_template=self.DEFAULT_USER_TEMPLATE,
            variables=[
                PromptVariable(
                    name="format",
                    description="Output format (e.g., 'JSON', 'table', 'list')",
                    required=False,
                    default="structured list",
                ),
            ],
        )


# =============================================================================
# Template Registry
# =============================================================================


# Default templates available in the system
DEFAULT_TEMPLATES = {
    "qa_default": QATemplate(),
    "qa_reasoning": QAReasoningTemplate(),
    "qa_detailed": DetailedQATemplate(),
    "qa_technical": TechnicalQATemplate(),
    "summarization_default": SummarizationTemplate(),
    "summary_executive": ExecutiveSummaryTemplate(),
    "extraction_default": InformationExtractionTemplate(),
    "extraction_structured": StructuredExtractionTemplate(),
}


def get_default_template(template_type: str = "qa") -> BasePromptTemplate:
    """
    Get the default template for a given type.

    Args:
        template_type: Template type (qa, summary, extraction)

    Returns:
        Default template for the type
    """
    default_names = {
        "qa": "qa_default",
        "qa_reasoning": "qa_reasoning",
        "summary": "summarization_default",
        "extraction": "extraction_default",
    }

    template_name = default_names.get(template_type, "qa_default")
    return DEFAULT_TEMPLATES.get(template_name, DEFAULT_TEMPLATES["qa_default"])


def get_template_by_name(name: str) -> BasePromptTemplate:
    """
    Get a template by its name.

    Args:
        name: Template name

    Returns:
        Template if found

    Raises:
        KeyError: If template not found
    """
    if name not in DEFAULT_TEMPLATES:
        raise KeyError(f"Template '{name}' not found")
    return DEFAULT_TEMPLATES[name]


def list_available_templates() -> dict:
    """
    List all available templates.

    Returns:
        Dictionary of template name -> template info
    """
    return {
        name: {
            "name": template.name,
            "type": template.template_type,
            "variables": [v.name for v in template.variables],
        }
        for name, template in DEFAULT_TEMPLATES.items()
    }
