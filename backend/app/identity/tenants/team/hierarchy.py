"""
Team hierarchy management.

Handles parent-child team relationships and hierarchical
team structures for organizations.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class TeamNode:
    """
    Represents a team in the hierarchy tree.

    Used for building and navigating team hierarchies.
    """

    team_id: str
    name: str
    parent_id: Optional[str] = None
    children: List["TeamNode"] = field(default_factory=list)
    depth: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_child(self, child: "TeamNode") -> None:
        """Add a child team node."""
        child.parent_id = self.team_id
        child.depth = self.depth + 1
        self.children.append(child)

    def remove_child(self, team_id: str) -> Optional["TeamNode"]:
        """Remove a child team node by ID."""
        for i, child in enumerate(self.children):
            if child.team_id == team_id:
                return self.children.pop(i)
        return None

    def get_all_descendants(self) -> List["TeamNode"]:
        """Get all descendant team nodes."""
        descendants = []
        for child in self.children:
            descendants.append(child)
            descendants.extend(child.get_all_descendants())
        return descendants

    def get_all_ancestor_ids(self) -> List[str]:
        """Get all ancestor team IDs (requires tree context)."""
        # Note: This would need tree context to work properly
        # In practice, you'd traverse up the tree from the current node
        return []

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "team_id": self.team_id,
            "name": self.name,
            "parent_id": self.parent_id,
            "depth": self.depth,
            "metadata": self.metadata,
            "children": [child.to_dict() for child in self.children],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TeamNode":
        """Create from dictionary representation."""
        node = cls(
            team_id=data["team_id"],
            name=data["name"],
            parent_id=data.get("parent_id"),
            depth=data.get("depth", 0),
            metadata=data.get("metadata", {}),
        )
        for child_data in data.get("children", []):
            node.children.append(cls.from_dict(child_data))
        return node


class TeamHierarchy:
    """
    Manages hierarchical team structures.

    Provides methods for building, navigating, and modifying
    team hierarchies within an organization.
    """

    # Maximum allowed hierarchy depth
    MAX_DEPTH = 5

    def __init__(self):
        """Initialize the hierarchy manager."""
        self._nodes: Dict[str, TeamNode] = {}
        self._root_nodes: List[TeamNode] = []

    @property
    def roots(self) -> List[TeamNode]:
        """Get root nodes (teams with no parent)."""
        return self._root_nodes

    def add_team(
        self,
        team_id: str,
        name: str,
        parent_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TeamNode:
        """
        Add a team to the hierarchy.

        Args:
            team_id: Team ID
            name: Team name
            parent_id: Optional parent team ID
            metadata: Optional additional metadata

        Returns:
            The created TeamNode

        Raises:
            ValueError: If parent not found or max depth exceeded
        """
        if team_id in self._nodes:
            raise ValueError(f"Team {team_id} already exists in hierarchy")

        node = TeamNode(
            team_id=team_id,
            name=name,
            parent_id=parent_id,
            metadata=metadata or {},
        )

        if parent_id:
            parent = self._nodes.get(parent_id)
            if not parent:
                raise ValueError(f"Parent team {parent_id} not found")

            if parent.depth >= self.MAX_DEPTH - 1:
                raise ValueError(
                    f"Maximum hierarchy depth of {self.MAX_DEPTH} exceeded"
                )

            parent.add_child(node)
        else:
            self._root_nodes.append(node)

        self._nodes[team_id] = node
        return node

    def remove_team(self, team_id: str, reassign_children: bool = True) -> bool:
        """
        Remove a team from the hierarchy.

        Args:
            team_id: Team ID to remove
            reassign_children: If True, reassign children to grandparent

        Returns:
            True if removed, False if not found
        """
        node = self._nodes.get(team_id)
        if not node:
            return False

        if reassign_children and node.children:
            # Reassign children to grandparent or make them roots
            for child in node.children:
                child.parent_id = node.parent_id
                child.depth = node.depth
                self._update_depths(child)

                if node.parent_id:
                    parent = self._nodes.get(node.parent_id)
                    if parent:
                        parent.children.append(child)
                else:
                    self._root_nodes.append(child)

        # Remove from parent or roots
        if node.parent_id:
            parent = self._nodes.get(node.parent_id)
            if parent:
                parent.remove_child(team_id)
        else:
            self._root_nodes = [n for n in self._root_nodes if n.team_id != team_id]

        del self._nodes[team_id]
        return True

    def move_team(self, team_id: str, new_parent_id: Optional[str]) -> bool:
        """
        Move a team to a new parent.

        Args:
            team_id: Team ID to move
            new_parent_id: New parent team ID (None for root)

        Returns:
            True if moved, False if not found

        Raises:
            ValueError: If move would create cycle or exceed depth
        """
        node = self._nodes.get(team_id)
        if not node:
            return False

        # Check for circular reference
        if new_parent_id:
            if new_parent_id == team_id:
                raise ValueError("Cannot set team as its own parent")

            if self.is_descendant(new_parent_id, team_id):
                raise ValueError("Cannot move team under its own descendant")

            new_parent = self._nodes.get(new_parent_id)
            if not new_parent:
                raise ValueError(f"New parent team {new_parent_id} not found")

            # Check depth
            max_child_depth = self._get_max_descendant_depth(node)
            depth_increase = new_parent.depth + 1 - node.depth
            if max_child_depth + depth_increase >= self.MAX_DEPTH:
                raise ValueError(
                    f"Move would exceed maximum hierarchy depth of {self.MAX_DEPTH}"
                )

        # Remove from current parent
        if node.parent_id:
            old_parent = self._nodes.get(node.parent_id)
            if old_parent:
                old_parent.remove_child(team_id)
        else:
            self._root_nodes = [n for n in self._root_nodes if n.team_id != team_id]

        # Add to new parent
        if new_parent_id:
            new_parent = self._nodes[new_parent_id]
            new_parent.add_child(node)
        else:
            node.parent_id = None
            node.depth = 0
            self._root_nodes.append(node)

        # Update depths of all descendants
        self._update_depths(node)

        return True

    def get_team(self, team_id: str) -> Optional[TeamNode]:
        """Get a team node by ID."""
        return self._nodes.get(team_id)

    def get_ancestors(self, team_id: str) -> List[TeamNode]:
        """
        Get all ancestors of a team.

        Args:
            team_id: Team ID

        Returns:
            List of ancestor nodes from immediate parent to root
        """
        ancestors = []
        node = self._nodes.get(team_id)

        while node and node.parent_id:
            parent = self._nodes.get(node.parent_id)
            if parent:
                ancestors.append(parent)
                node = parent
            else:
                break

        return ancestors

    def get_descendants(self, team_id: str) -> List[TeamNode]:
        """
        Get all descendants of a team.

        Args:
            team_id: Team ID

        Returns:
            List of all descendant nodes
        """
        node = self._nodes.get(team_id)
        if not node:
            return []
        return node.get_all_descendants()

    def get_siblings(self, team_id: str) -> List[TeamNode]:
        """
        Get siblings of a team (teams with same parent).

        Args:
            team_id: Team ID

        Returns:
            List of sibling nodes
        """
        node = self._nodes.get(team_id)
        if not node:
            return []

        if node.parent_id:
            parent = self._nodes.get(node.parent_id)
            if parent:
                return [c for c in parent.children if c.team_id != team_id]
            return []
        else:
            return [n for n in self._root_nodes if n.team_id != team_id]

    def is_descendant(self, team_id: str, potential_ancestor_id: str) -> bool:
        """
        Check if a team is a descendant of another.

        Args:
            team_id: Team ID to check
            potential_ancestor_id: Potential ancestor team ID

        Returns:
            True if team_id is a descendant of potential_ancestor_id
        """
        ancestors = self.get_ancestors(team_id)
        return any(a.team_id == potential_ancestor_id for a in ancestors)

    def get_path(self, team_id: str) -> List[TeamNode]:
        """
        Get the path from root to a team.

        Args:
            team_id: Team ID

        Returns:
            List of nodes from root to the team
        """
        ancestors = self.get_ancestors(team_id)
        node = self._nodes.get(team_id)

        if not node:
            return []

        path = list(reversed(ancestors))
        path.append(node)
        return path

    def get_path_string(self, team_id: str, separator: str = " / ") -> str:
        """
        Get a string representation of the path to a team.

        Args:
            team_id: Team ID
            separator: Path separator

        Returns:
            Path string like "Engineering / Backend / API"
        """
        path = self.get_path(team_id)
        return separator.join(node.name for node in path)

    def to_dict(self) -> Dict[str, Any]:
        """Convert hierarchy to dictionary representation."""
        return {
            "roots": [node.to_dict() for node in self._root_nodes],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TeamHierarchy":
        """Create hierarchy from dictionary representation."""
        hierarchy = cls()

        def add_node(node_data: Dict[str, Any], parent_id: Optional[str] = None):
            node = hierarchy.add_team(
                team_id=node_data["team_id"],
                name=node_data["name"],
                parent_id=parent_id,
                metadata=node_data.get("metadata", {}),
            )
            for child_data in node_data.get("children", []):
                add_node(child_data, node.team_id)

        for root_data in data.get("roots", []):
            add_node(root_data)

        return hierarchy

    def _update_depths(self, node: TeamNode) -> None:
        """Recursively update depths of a node and its descendants."""
        for child in node.children:
            child.depth = node.depth + 1
            self._update_depths(child)

    def _get_max_descendant_depth(self, node: TeamNode) -> int:
        """Get the maximum depth among a node's descendants."""
        max_depth = node.depth
        for child in node.children:
            child_max = self._get_max_descendant_depth(child)
            max_depth = max(max_depth, child_max)
        return max_depth

    def get_all_teams(self) -> List[TeamNode]:
        """Get all teams in the hierarchy."""
        return list(self._nodes.values())

    def get_teams_at_depth(self, depth: int) -> List[TeamNode]:
        """
        Get all teams at a specific depth.

        Args:
            depth: Depth level (0 = root)

        Returns:
            List of teams at that depth
        """
        return [node for node in self._nodes.values() if node.depth == depth]

    def clear(self) -> None:
        """Clear the entire hierarchy."""
        self._nodes.clear()
        self._root_nodes.clear()
