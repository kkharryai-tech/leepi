"""
Prompt templates for RAG operations.

Provides:
- Base template classes and protocols
- Default templates for QA, summarization, extraction
- Template factory for centralized access
"""

from app.business.rag.prompts.base import (
    IPromptTemplate,
    BasePromptTemplate,
    PromptVariable,
    RenderedPrompt,
)
from app.business.rag.prompts.templates import (
    QATemplate,
    QAReasoningTemplate,
    DetailedQATemplate,
    TechnicalQATemplate,
    SummarizationTemplate,
    ExecutiveSummaryTemplate,
    InformationExtractionTemplate,
    StructuredExtractionTemplate,
    DEFAULT_TEMPLATES,
    get_default_template,
    get_template_by_name,
    list_available_templates,
)
from app.business.rag.prompts.factory import (
    IPromptTemplateFactory,
    PromptTemplateFactory,
    get_prompt_factory,
)

__all__ = [
    # Base classes
    "IPromptTemplate",
    "BasePromptTemplate",
    "PromptVariable",
    "RenderedPrompt",
    # Templates
    "QATemplate",
    "QAReasoningTemplate",
    "DetailedQATemplate",
    "TechnicalQATemplate",
    "SummarizationTemplate",
    "ExecutiveSummaryTemplate",
    "InformationExtractionTemplate",
    "StructuredExtractionTemplate",
    "DEFAULT_TEMPLATES",
    # Helpers
    "get_default_template",
    "get_template_by_name",
    "list_available_templates",
    # Factory
    "IPromptTemplateFactory",
    "PromptTemplateFactory",
    "get_prompt_factory",
]
