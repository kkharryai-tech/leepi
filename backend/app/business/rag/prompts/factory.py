"""
Prompt template factory.

Provides centralized access to prompt templates from various sources.
"""

from typing import Optional, Protocol

from app.platform.logging import get_logger
from app.business.rag.prompts.base import BasePromptTemplate, IPromptTemplate
from app.business.rag.prompts.templates import (
    DEFAULT_TEMPLATES,
    get_default_template,
    QATemplate,
)
from app.business.rag.models import PromptTemplate as PromptTemplateModel
from app.business.rag.repository import PromptTemplateRepository
from app.business.rag.exceptions import TemplateNotFoundError

logger = get_logger(__name__)


class IPromptTemplateFactory(Protocol):
    """Protocol for prompt template factory."""

    async def get_template(
        self,
        template_id: Optional[str],
        org_id: str,
        template_type: str = "qa",
    ) -> IPromptTemplate:
        """
        Get a prompt template by ID or default.

        Args:
            template_id: Optional template ID (uses default if None)
            org_id: Organization context
            template_type: Template type for default selection

        Returns:
            Prompt template
        """
        ...


class PromptTemplateFactory:
    """
    Factory for creating and retrieving prompt templates.

    Supports:
    - Built-in default templates
    - Custom templates from database
    - Org-specific default templates
    """

    def __init__(
        self,
        template_repository: Optional[PromptTemplateRepository] = None,
    ):
        """
        Initialize the factory.

        Args:
            template_repository: Repository for custom templates
        """
        self._template_repo = template_repository

    async def get_template(
        self,
        template_id: Optional[str],
        org_id: str,
        template_type: str = "qa",
    ) -> BasePromptTemplate:
        """
        Get a prompt template by ID or default.

        Priority:
        1. Specific template_id from database
        2. Org's default template
        3. Built-in default for template_type

        Args:
            template_id: Optional template ID
            org_id: Organization context
            template_type: Template type for default selection

        Returns:
            Prompt template

        Raises:
            TemplateNotFoundError: If specified template not found
        """
        # 1. Try specific template ID
        if template_id:
            template = await self._get_custom_template(template_id, org_id)
            if template:
                return template
            raise TemplateNotFoundError(template_id)

        # 2. Try org's default template
        if self._template_repo:
            org_default = await self._template_repo.get_default(org_id)
            if org_default:
                return self._convert_model_to_template(org_default)

        # 3. Fall back to built-in default
        return get_default_template(template_type)

    async def _get_custom_template(
        self,
        template_id: str,
        org_id: str,
    ) -> Optional[BasePromptTemplate]:
        """Get a custom template from database."""
        if not self._template_repo:
            return None

        model = await self._template_repo.get_by_id(template_id, org_id)
        if not model:
            return None

        return self._convert_model_to_template(model)

    def _convert_model_to_template(
        self,
        model: PromptTemplateModel,
    ) -> BasePromptTemplate:
        """Convert database model to template object."""
        from app.business.rag.prompts.base import PromptVariable

        variables = []
        for v in model.variables or []:
            variables.append(
                PromptVariable(
                    name=v.get("name", ""),
                    description=v.get("description", ""),
                    required=v.get("required", True),
                    default=v.get("default"),
                )
            )

        return BasePromptTemplate(
            name=model.name,
            template_type=model.template_type,
            system_prompt=model.system_prompt,
            user_prompt_template=model.user_prompt_template,
            variables=variables,
        )

    def get_builtin_template(
        self,
        name: str,
    ) -> BasePromptTemplate:
        """
        Get a built-in template by name.

        Args:
            name: Template name (e.g., "qa_default", "summary_executive")

        Returns:
            Built-in template

        Raises:
            TemplateNotFoundError: If not found
        """
        if name not in DEFAULT_TEMPLATES:
            raise TemplateNotFoundError(name)
        return DEFAULT_TEMPLATES[name]

    def list_builtin_templates(self) -> dict:
        """
        List all built-in templates.

        Returns:
            Dict of template name -> info
        """
        return {
            name: {
                "name": t.name,
                "type": t.template_type,
                "variables": [v.name for v in t.variables],
            }
            for name, t in DEFAULT_TEMPLATES.items()
        }


# Default factory instance
_default_factory: Optional[PromptTemplateFactory] = None


def get_prompt_factory(
    template_repository: Optional[PromptTemplateRepository] = None,
) -> PromptTemplateFactory:
    """
    Get or create the prompt template factory.

    Args:
        template_repository: Optional repository for custom templates

    Returns:
        PromptTemplateFactory instance
    """
    global _default_factory

    if template_repository:
        return PromptTemplateFactory(template_repository)

    if _default_factory is None:
        _default_factory = PromptTemplateFactory()

    return _default_factory
