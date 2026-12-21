"""
Base classes for prompt templates.

Defines the interface and base implementation for prompt templates.
"""

from typing import Protocol, Dict, Any, List, Optional
from dataclasses import dataclass, field


@dataclass
class PromptVariable:
    """Definition of a template variable."""

    name: str
    description: str
    required: bool = True
    default: Optional[str] = None


@dataclass
class RenderedPrompt:
    """A rendered prompt ready for LLM."""

    system_prompt: str
    user_prompt: str
    variables_used: Dict[str, str] = field(default_factory=dict)


class IPromptTemplate(Protocol):
    """Protocol for prompt templates."""

    @property
    def name(self) -> str:
        """Template name."""
        ...

    @property
    def template_type(self) -> str:
        """Template type (qa, summary, extraction, custom)."""
        ...

    @property
    def variables(self) -> List[PromptVariable]:
        """List of template variables."""
        ...

    def render(
        self,
        query: str,
        context: str,
        **kwargs,
    ) -> RenderedPrompt:
        """
        Render the template with provided values.

        Args:
            query: The user's question
            context: The retrieved context
            **kwargs: Additional template variables

        Returns:
            RenderedPrompt with system and user prompts
        """
        ...


class BasePromptTemplate:
    """
    Base implementation of a prompt template.

    Provides default rendering behavior that can be overridden.
    """

    def __init__(
        self,
        name: str,
        template_type: str,
        system_prompt: str,
        user_prompt_template: str,
        variables: Optional[List[PromptVariable]] = None,
    ):
        """
        Initialize a prompt template.

        Args:
            name: Template name
            template_type: Template type
            system_prompt: System prompt text
            user_prompt_template: User prompt with placeholders
            variables: List of template variables
        """
        self._name = name
        self._template_type = template_type
        self._system_prompt = system_prompt
        self._user_prompt_template = user_prompt_template
        self._variables = variables or []

    @property
    def name(self) -> str:
        return self._name

    @property
    def template_type(self) -> str:
        return self._template_type

    @property
    def variables(self) -> List[PromptVariable]:
        return self._variables

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def user_prompt_template(self) -> str:
        return self._user_prompt_template

    def render(
        self,
        query: str,
        context: str,
        **kwargs,
    ) -> RenderedPrompt:
        """Render the template with provided values."""
        # Start with user prompt template
        user_prompt = self._user_prompt_template

        # Replace required placeholders
        user_prompt = user_prompt.replace("{query}", query)
        user_prompt = user_prompt.replace("{context}", context)

        # Track variables used
        variables_used = {"query": query}

        # Apply custom variables
        for var in self._variables:
            var_name = var.name
            var_value = kwargs.get(var_name)

            if var_value is None:
                if var.required and var.default is None:
                    raise ValueError(f"Required variable '{var_name}' not provided")
                var_value = var.default or ""

            user_prompt = user_prompt.replace(f"{{{var_name}}}", str(var_value))
            variables_used[var_name] = str(var_value)

        return RenderedPrompt(
            system_prompt=self._system_prompt,
            user_prompt=user_prompt,
            variables_used=variables_used,
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert template to dictionary."""
        return {
            "name": self._name,
            "template_type": self._template_type,
            "system_prompt": self._system_prompt,
            "user_prompt_template": self._user_prompt_template,
            "variables": [
                {
                    "name": v.name,
                    "description": v.description,
                    "required": v.required,
                    "default": v.default,
                }
                for v in self._variables
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BasePromptTemplate":
        """Create template from dictionary."""
        variables = [
            PromptVariable(
                name=v["name"],
                description=v["description"],
                required=v.get("required", True),
                default=v.get("default"),
            )
            for v in data.get("variables", [])
        ]

        return cls(
            name=data["name"],
            template_type=data["template_type"],
            system_prompt=data["system_prompt"],
            user_prompt_template=data["user_prompt_template"],
            variables=variables,
        )
