"""
Base Pydantic schemas with camelCase alias support.

All response schemas should extend CamelCaseModel to ensure
frontend receives camelCase JSON while backend uses snake_case.
"""

from pydantic import BaseModel, ConfigDict


def to_camel(string: str) -> str:
    """
    Convert snake_case to camelCase.

    Example:
        to_camel("org_id") -> "orgId"
        to_camel("full_name") -> "fullName"
        to_camel("created_at") -> "createdAt"
    """
    components = string.split('_')
    return components[0] + ''.join(x.title() for x in components[1:])


class CamelCaseModel(BaseModel):
    """
    Base model that converts snake_case to camelCase in JSON responses.

    Backend Python code uses snake_case:
        class UserResponse(CamelCaseModel):
            org_id: str
            full_name: str

    API JSON response uses camelCase:
        {
            "orgId": "676cce55...",
            "fullName": "John Doe"
        }

    This allows:
    - Backend: Follow Python conventions (snake_case)
    - Frontend: Follow JavaScript conventions (camelCase)
    - No transformation layer needed in frontend
    """

    model_config = ConfigDict(
        alias_generator=to_camel,
        populate_by_name=True,  # Accept both snake_case and camelCase in requests
        from_attributes=True,   # Allow ORM models to be converted
    )
