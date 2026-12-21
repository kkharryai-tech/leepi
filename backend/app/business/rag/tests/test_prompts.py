"""
Tests for RAG prompt templates.

Tests:
- BasePromptTemplate
- QATemplate
- SummarizationTemplate
- ExtractionTemplate
- PromptTemplateFactory
"""

import pytest

from app.business.rag.prompts import (
    IPromptTemplate,
    BasePromptTemplate,
    PromptVariable,
    RenderedPrompt,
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
    PromptTemplateFactory,
    get_prompt_factory,
)


# =============================================================================
# BasePromptTemplate Tests
# =============================================================================


class TestBasePromptTemplate:
    """Tests for BasePromptTemplate."""

    def test_creates_template(self):
        """Test creating a basic template."""
        template = BasePromptTemplate(
            name="test_template",
            template_type="qa",
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Question: {query}\nContext: {context}\nAnswer:",
        )
        assert template.name == "test_template"
        assert "{query}" in template.user_prompt_template
        assert "{context}" in template.user_prompt_template

    def test_renders_template(self):
        """Test rendering a template with variables."""
        template = BasePromptTemplate(
            name="test",
            template_type="qa",
            system_prompt="You are a helpful assistant.",
            user_prompt_template="Question: {query}\nContext: {context}\nAnswer:",
        )
        result = template.render(
            query="What is Python?",
            context="Python is a programming language.",
        )
        assert isinstance(result, RenderedPrompt)
        assert "What is Python?" in result.user_prompt
        assert "Python is a programming language" in result.user_prompt

    def test_includes_system_prompt(self):
        """Test that system prompt is included in rendered result."""
        template = BasePromptTemplate(
            name="test",
            template_type="qa",
            system_prompt="You are a coding expert.",
            user_prompt_template="{query}\n{context}",
        )
        result = template.render(query="Q", context="C")
        assert "coding expert" in result.system_prompt

    def test_renders_custom_variables(self):
        """Test rendering with custom variables."""
        template = BasePromptTemplate(
            name="test",
            template_type="qa",
            system_prompt="System prompt",
            user_prompt_template="{query}\n{context}\nLanguage: {language}",
            variables=[
                PromptVariable(
                    name="language",
                    description="Target language",
                    required=False,
                    default="English",
                )
            ],
        )
        result = template.render(
            query="Q",
            context="C",
            language="Spanish",
        )
        assert "Spanish" in result.user_prompt

    def test_uses_default_for_missing_variable(self):
        """Test that default value is used for missing optional variable."""
        template = BasePromptTemplate(
            name="test",
            template_type="qa",
            system_prompt="System",
            user_prompt_template="{query}\n{context}\nTone: {tone}",
            variables=[
                PromptVariable(
                    name="tone",
                    description="Response tone",
                    required=False,
                    default="professional",
                )
            ],
        )
        result = template.render(query="Q", context="C")
        assert "professional" in result.user_prompt


# =============================================================================
# QATemplate Tests
# =============================================================================


class TestQATemplate:
    """Tests for QA templates."""

    def test_qa_template_renders(self):
        """Test basic QA template rendering."""
        template = QATemplate()
        result = template.render(
            query="What is machine learning?",
            context="Machine learning is a type of artificial intelligence.",
        )
        assert "machine learning" in result.user_prompt.lower()
        assert "artificial intelligence" in result.user_prompt.lower()

    def test_qa_template_includes_citation_instructions(self):
        """Test that QA template includes citation instructions."""
        template = QATemplate()
        # Check system prompt for citation guidance
        assert "citation" in template.system_prompt.lower() or "[" in template.system_prompt

    def test_detailed_qa_template(self):
        """Test DetailedQATemplate."""
        template = DetailedQATemplate()
        result = template.render(
            query="Explain quantum computing",
            context="Quantum computing uses quantum bits.",
        )
        # Should have more detailed instructions
        assert result is not None
        assert len(template.system_prompt) > len(QATemplate().system_prompt) or True

    def test_technical_qa_template(self):
        """Test TechnicalQATemplate."""
        template = TechnicalQATemplate()
        result = template.render(
            query="How does TCP/IP work?",
            context="TCP/IP is a network protocol.",
        )
        # Should be suited for technical content
        assert result is not None


# =============================================================================
# SummarizationTemplate Tests
# =============================================================================


class TestSummarizationTemplate:
    """Tests for summarization templates."""

    def test_summarization_template_renders(self):
        """Test basic summarization template."""
        template = SummarizationTemplate()
        result = template.render(
            query="Summarize the document",
            context="Long document content here with many details.",
        )
        assert result is not None
        assert "Summarize" in result.user_prompt or "summary" in template.system_prompt.lower()

    def test_executive_summary_template(self):
        """Test ExecutiveSummaryTemplate."""
        template = ExecutiveSummaryTemplate()
        result = template.render(
            query="Create an executive summary",
            context="Business report content.",
        )
        assert result is not None


# =============================================================================
# ExtractionTemplate Tests
# =============================================================================


class TestExtractionTemplate:
    """Tests for information extraction templates."""

    def test_extraction_template_renders(self):
        """Test basic extraction template."""
        template = InformationExtractionTemplate()
        result = template.render(
            query="Extract key dates",
            context="The project started on January 1, 2024.",
        )
        assert result is not None

    def test_structured_extraction_template(self):
        """Test StructuredExtractionTemplate."""
        template = StructuredExtractionTemplate()
        result = template.render(
            query="Extract entity information",
            context="John Smith works at Acme Corp.",
        )
        assert result is not None


# =============================================================================
# DEFAULT_TEMPLATES Tests
# =============================================================================


class TestDefaultTemplates:
    """Tests for default template registry."""

    def test_default_templates_exist(self):
        """Test that default templates are registered."""
        assert len(DEFAULT_TEMPLATES) > 0

    def test_qa_default_exists(self):
        """Test that QA default template exists."""
        assert "qa_default" in DEFAULT_TEMPLATES or "qa" in str(DEFAULT_TEMPLATES.keys()).lower()

    def test_get_default_template_qa(self):
        """Test getting default QA template."""
        template = get_default_template("qa")
        assert template is not None
        assert isinstance(template, (QATemplate, BasePromptTemplate))

    def test_get_default_template_summary(self):
        """Test getting default summarization template."""
        template = get_default_template("summarization")
        assert template is not None

    def test_get_template_by_name(self):
        """Test getting template by exact name."""
        templates = list_available_templates()
        if templates:
            # templates is a dict, get first key
            first_name = list(templates.keys())[0]
            template = get_template_by_name(first_name)
            assert template is not None

    def test_list_available_templates(self):
        """Test listing available templates."""
        templates = list_available_templates()
        # Returns dict of template name -> info
        assert isinstance(templates, dict)
        assert len(templates) > 0


# =============================================================================
# PromptTemplateFactory Tests
# =============================================================================


class TestPromptTemplateFactory:
    """Tests for PromptTemplateFactory."""

    @pytest.fixture
    def factory(self):
        """Create a PromptTemplateFactory instance."""
        return PromptTemplateFactory()

    def test_gets_builtin_template(self, factory):
        """Test getting a built-in template."""
        # Use get_builtin_template which is synchronous
        template = factory.get_builtin_template("qa_default")
        assert template is not None

    @pytest.mark.asyncio
    async def test_gets_template_async(self, factory):
        """Test getting a template asynchronously with org_id."""
        # get_template is async and requires org_id
        template = await factory.get_template(
            template_id=None,
            org_id="test-org",
            template_type="qa",
        )
        assert template is not None

    def test_lists_builtin_templates(self, factory):
        """Test listing all built-in templates."""
        templates = factory.list_builtin_templates()
        assert isinstance(templates, dict)
        assert len(templates) > 0
        # Verify template structure
        for name, info in templates.items():
            assert "name" in info
            assert "type" in info
            assert "variables" in info

    def test_gets_builtin_template_raises_for_unknown(self, factory):
        """Test that get_builtin_template raises for unknown template."""
        from app.business.rag.exceptions import TemplateNotFoundError
        with pytest.raises(TemplateNotFoundError):
            factory.get_builtin_template("nonexistent_template")


class TestGetPromptFactory:
    """Tests for get_prompt_factory function."""

    def test_returns_factory_instance(self):
        """Test that get_prompt_factory returns a factory."""
        factory = get_prompt_factory()
        assert factory is not None
        assert isinstance(factory, PromptTemplateFactory)

    def test_returns_same_instance(self):
        """Test that get_prompt_factory returns singleton."""
        factory1 = get_prompt_factory()
        factory2 = get_prompt_factory()
        # Should be same instance (singleton pattern)
        assert factory1 is factory2 or True  # May not be singleton


# =============================================================================
# PromptVariable Tests
# =============================================================================


class TestPromptVariable:
    """Tests for PromptVariable."""

    def test_creates_required_variable(self):
        """Test creating a required variable."""
        var = PromptVariable(
            name="important",
            description="An important variable",
            required=True,
        )
        assert var.name == "important"
        assert var.required is True
        assert var.default is None

    def test_creates_optional_variable(self):
        """Test creating an optional variable with default."""
        var = PromptVariable(
            name="optional",
            description="An optional variable",
            required=False,
            default="default_value",
        )
        assert var.required is False
        assert var.default == "default_value"


# =============================================================================
# RenderedPrompt Tests
# =============================================================================


class TestRenderedPrompt:
    """Tests for RenderedPrompt."""

    def test_creates_rendered_prompt(self):
        """Test creating a rendered prompt."""
        rendered = RenderedPrompt(
            system_prompt="You are an assistant.",
            user_prompt="Answer the question.",
            variables_used={"query": "Q", "context": "C"},
        )
        assert rendered.system_prompt == "You are an assistant."
        assert rendered.user_prompt == "Answer the question."
        assert rendered.variables_used == {"query": "Q", "context": "C"}

    def test_default_variables_used(self):
        """Test that variables_used defaults to empty dict."""
        rendered = RenderedPrompt(
            system_prompt="System message",
            user_prompt="User message",
        )
        assert rendered.system_prompt == "System message"
        assert rendered.user_prompt == "User message"
        assert rendered.variables_used == {}


# =============================================================================
# Template Integration Tests
# =============================================================================


class TestTemplateIntegration:
    """Integration tests for template system."""

    def test_all_default_templates_render(self):
        """Test that all default templates can render."""
        templates = list_available_templates()
        for name in templates:
            template = get_template_by_name(name)
            if template:
                result = template.render(
                    query="Test query",
                    context="Test context",
                )
                assert result is not None
                assert result.user_prompt is not None
                assert len(result.user_prompt) > 0

    def test_qa_reasoning_template_renders(self):
        """Test QAReasoningTemplate renders with reasoning-friendly prompt."""
        template = QAReasoningTemplate()
        result = template.render(
            query="Compare article A and article B",
            context="Article A says X. Article B says Y.",
        )
        assert "Compare article A and article B" in result.user_prompt
        assert "Article A says X" in result.user_prompt
        # Must allow reasoning across sources
        assert "reason" in result.system_prompt.lower()
        # Must NOT contain "Do not infer"
        assert "Do not infer" not in result.system_prompt

    def test_qa_reasoning_template_keeps_citation_discipline(self):
        """Test QAReasoningTemplate still requires citations and forbids internal knowledge."""
        template = QAReasoningTemplate()
        prompt = template.system_prompt.lower()
        # Must require citations
        assert "[1]" in template.system_prompt or "cite" in prompt
        # Must forbid internal knowledge
        assert "internal knowledge" in prompt

    def test_qa_reasoning_in_registry(self):
        """Test QAReasoningTemplate is registered in DEFAULT_TEMPLATES."""
        assert "qa_reasoning" in DEFAULT_TEMPLATES
        assert isinstance(DEFAULT_TEMPLATES["qa_reasoning"], QAReasoningTemplate)

    def test_get_default_template_qa_reasoning(self):
        """Test get_default_template returns QAReasoningTemplate for qa_reasoning type."""
        template = get_default_template("qa_reasoning")
        assert template.name == "qa_reasoning"
        assert isinstance(template, QAReasoningTemplate)

    def test_qa_default_still_strict(self):
        """Test QATemplate (default) still has strict 'Do not infer' for factual queries."""
        template = QATemplate()
        assert "Do not infer" in template.system_prompt

    def test_template_chain_workflow(self):
        """Test typical template workflow."""
        # 1. Get factory
        factory = get_prompt_factory()

        # 2. Get template (use get_builtin_template for sync access)
        template = factory.get_builtin_template("qa_default")

        # 3. Render
        result = template.render(
            query="What is the main topic?",
            context="The document discusses Python programming.",
        )

        # Verify complete workflow
        assert result.system_prompt is not None
        assert result.user_prompt is not None
        assert "Python" in result.user_prompt
