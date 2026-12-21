"""
Custom exceptions for the templates module.

Provides a hierarchy of exceptions for template-related errors.
"""

from typing import Optional


class TemplateError(Exception):
    """Base exception for template errors."""

    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class TemplateNotFoundError(TemplateError):
    """Raised when a template is not found."""

    def __init__(self, template_id: str):
        super().__init__(
            f"Template not found: {template_id}",
            {"template_id": template_id},
        )
        self.template_id = template_id


class TemplateDuplicateNameError(TemplateError):
    """Raised when attempting to create a template with a duplicate name."""

    def __init__(self, name: str, org_id: str):
        super().__init__(
            f"Template with name '{name}' already exists",
            {"name": name, "org_id": org_id},
        )
        self.name = name
        self.org_id = org_id


class TemplateValidationError(TemplateError):
    """Raised when template validation fails."""

    def __init__(self, message: str, field: Optional[str] = None):
        super().__init__(message, {"field": field} if field else {})
        self.field = field


class TemplateRenderError(TemplateError):
    """Raised when template rendering fails."""

    def __init__(self, message: str, template_id: Optional[str] = None):
        super().__init__(
            message,
            {"template_id": template_id} if template_id else {},
        )
        self.template_id = template_id


class TemplateForbiddenError(TemplateError):
    """Raised when access to a template is forbidden."""

    def __init__(self, template_id: str, reason: str = "Access denied"):
        super().__init__(
            f"Access to template {template_id} forbidden: {reason}",
            {"template_id": template_id, "reason": reason},
        )
        self.template_id = template_id


class CategoryNotFoundError(TemplateError):
    """Raised when a category is not found."""

    def __init__(self, category_id: str):
        super().__init__(
            f"Category not found: {category_id}",
            {"category_id": category_id},
        )
        self.category_id = category_id


class CategoryDuplicateNameError(TemplateError):
    """Raised when attempting to create a category with a duplicate name."""

    def __init__(self, name: str, org_id: str):
        super().__init__(
            f"Category with name '{name}' already exists",
            {"name": name, "org_id": org_id},
        )
        self.name = name
        self.org_id = org_id


class CategoryNotEmptyError(TemplateError):
    """Raised when attempting to delete a category that contains templates."""

    def __init__(self, category_id: str, template_count: int):
        super().__init__(
            f"Category contains {template_count} templates and cannot be deleted",
            {"category_id": category_id, "template_count": template_count},
        )
        self.category_id = category_id
        self.template_count = template_count


class VersionNotFoundError(TemplateError):
    """Raised when a template version is not found."""

    def __init__(self, template_id: str, version_number: int):
        super().__init__(
            f"Version {version_number} not found for template {template_id}",
            {"template_id": template_id, "version_number": version_number},
        )
        self.template_id = template_id
        self.version_number = version_number
