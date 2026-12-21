"""
Team submodule for tenants.

Provides team management and hierarchy functionality.
"""

from app.identity.tenants.team.manager import (
    ITeamManager,
    TeamManager,
    validate_team_name,
)
from app.identity.tenants.team.hierarchy import (
    TeamNode,
    TeamHierarchy,
)

__all__ = [
    # Manager
    "ITeamManager",
    "TeamManager",
    "validate_team_name",
    # Hierarchy
    "TeamNode",
    "TeamHierarchy",
]
