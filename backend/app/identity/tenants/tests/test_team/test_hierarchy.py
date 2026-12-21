"""
Tests for team hierarchy module.
"""

import pytest

from app.identity.tenants.team.hierarchy import (
    TeamNode,
    TeamHierarchy,
)


class TestTeamNode:
    """Tests for TeamNode dataclass."""

    def test_create_node(self):
        """Test creating a team node."""
        node = TeamNode(team_id="team-123", name="Engineering")

        assert node.team_id == "team-123"
        assert node.name == "Engineering"
        assert node.parent_id is None
        assert node.children == []
        assert node.depth == 0

    def test_add_child(self):
        """Test adding a child node."""
        parent = TeamNode(team_id="parent", name="Engineering")
        child = TeamNode(team_id="child", name="Backend")

        parent.add_child(child)

        assert len(parent.children) == 1
        assert parent.children[0] == child
        assert child.parent_id == "parent"
        assert child.depth == 1

    def test_remove_child(self):
        """Test removing a child node."""
        parent = TeamNode(team_id="parent", name="Engineering")
        child = TeamNode(team_id="child", name="Backend")
        parent.add_child(child)

        removed = parent.remove_child("child")

        assert removed == child
        assert len(parent.children) == 0

    def test_remove_nonexistent_child(self):
        """Test removing nonexistent child returns None."""
        parent = TeamNode(team_id="parent", name="Engineering")

        result = parent.remove_child("nonexistent")

        assert result is None

    def test_get_all_descendants(self):
        """Test getting all descendants."""
        root = TeamNode(team_id="root", name="Company")
        child1 = TeamNode(team_id="child1", name="Engineering")
        child2 = TeamNode(team_id="child2", name="Sales")
        grandchild = TeamNode(team_id="grandchild", name="Backend")

        root.add_child(child1)
        root.add_child(child2)
        child1.add_child(grandchild)

        descendants = root.get_all_descendants()

        assert len(descendants) == 3
        assert child1 in descendants
        assert child2 in descendants
        assert grandchild in descendants

    def test_to_dict(self):
        """Test conversion to dictionary."""
        node = TeamNode(
            team_id="team-123",
            name="Engineering",
            metadata={"color": "blue"},
        )

        result = node.to_dict()

        assert result["team_id"] == "team-123"
        assert result["name"] == "Engineering"
        assert result["metadata"]["color"] == "blue"

    def test_from_dict(self):
        """Test creation from dictionary."""
        data = {
            "team_id": "team-123",
            "name": "Engineering",
            "depth": 1,
            "metadata": {"color": "blue"},
            "children": [],
        }

        node = TeamNode.from_dict(data)

        assert node.team_id == "team-123"
        assert node.name == "Engineering"
        assert node.depth == 1


class TestTeamHierarchy:
    """Tests for TeamHierarchy class."""

    @pytest.fixture
    def hierarchy(self):
        """Create empty hierarchy."""
        return TeamHierarchy()

    def test_add_root_team(self, hierarchy):
        """Test adding a root team."""
        node = hierarchy.add_team("team-1", "Engineering")

        assert node.team_id == "team-1"
        assert node.depth == 0
        assert len(hierarchy.roots) == 1

    def test_add_child_team(self, hierarchy):
        """Test adding a child team."""
        hierarchy.add_team("parent", "Engineering")
        child = hierarchy.add_team("child", "Backend", parent_id="parent")

        assert child.parent_id == "parent"
        assert child.depth == 1

    def test_add_team_parent_not_found(self, hierarchy):
        """Test adding team with nonexistent parent."""
        with pytest.raises(ValueError) as exc_info:
            hierarchy.add_team("child", "Backend", parent_id="nonexistent")

        assert "not found" in str(exc_info.value).lower()

    def test_add_team_exceeds_max_depth(self, hierarchy):
        """Test adding team that exceeds max depth."""
        current = None
        for i in range(TeamHierarchy.MAX_DEPTH):
            node = hierarchy.add_team(
                f"team-{i}",
                f"Team {i}",
                parent_id=current,
            )
            current = node.team_id

        with pytest.raises(ValueError) as exc_info:
            hierarchy.add_team("too-deep", "Too Deep", parent_id=current)

        assert "depth" in str(exc_info.value).lower()

    def test_add_duplicate_team(self, hierarchy):
        """Test adding duplicate team ID."""
        hierarchy.add_team("team-1", "Engineering")

        with pytest.raises(ValueError) as exc_info:
            hierarchy.add_team("team-1", "Duplicate")

        assert "already exists" in str(exc_info.value).lower()

    def test_remove_team(self, hierarchy):
        """Test removing a team."""
        hierarchy.add_team("team-1", "Engineering")

        result = hierarchy.remove_team("team-1")

        assert result is True
        assert len(hierarchy.roots) == 0

    def test_remove_nonexistent_team(self, hierarchy):
        """Test removing nonexistent team."""
        result = hierarchy.remove_team("nonexistent")

        assert result is False

    def test_remove_team_reassigns_children(self, hierarchy):
        """Test that removing team reassigns children to grandparent."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("parent", "Engineering", parent_id="root")
        hierarchy.add_team("child", "Backend", parent_id="parent")

        hierarchy.remove_team("parent", reassign_children=True)

        child = hierarchy.get_team("child")
        assert child.parent_id == "root"

    def test_move_team(self, hierarchy):
        """Test moving a team to new parent."""
        hierarchy.add_team("root1", "Engineering")
        hierarchy.add_team("root2", "Sales")
        hierarchy.add_team("team", "Backend", parent_id="root1")

        result = hierarchy.move_team("team", "root2")

        assert result is True
        team = hierarchy.get_team("team")
        assert team.parent_id == "root2"

    def test_move_team_to_root(self, hierarchy):
        """Test moving a team to root level."""
        hierarchy.add_team("parent", "Engineering")
        hierarchy.add_team("child", "Backend", parent_id="parent")

        hierarchy.move_team("child", None)

        child = hierarchy.get_team("child")
        assert child.parent_id is None
        assert child.depth == 0

    def test_move_team_prevents_cycle(self, hierarchy):
        """Test that moving team under descendant is prevented."""
        hierarchy.add_team("parent", "Engineering")
        hierarchy.add_team("child", "Backend", parent_id="parent")

        with pytest.raises(ValueError) as exc_info:
            hierarchy.move_team("parent", "child")

        assert "descendant" in str(exc_info.value).lower()

    def test_move_team_prevents_self_parent(self, hierarchy):
        """Test that team cannot be its own parent."""
        hierarchy.add_team("team", "Engineering")

        with pytest.raises(ValueError) as exc_info:
            hierarchy.move_team("team", "team")

        assert "own parent" in str(exc_info.value).lower()

    def test_get_team(self, hierarchy):
        """Test getting a team."""
        hierarchy.add_team("team-1", "Engineering")

        result = hierarchy.get_team("team-1")

        assert result.team_id == "team-1"

    def test_get_ancestors(self, hierarchy):
        """Test getting ancestors."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("parent", "Engineering", parent_id="root")
        hierarchy.add_team("child", "Backend", parent_id="parent")

        ancestors = hierarchy.get_ancestors("child")

        assert len(ancestors) == 2
        assert ancestors[0].team_id == "parent"
        assert ancestors[1].team_id == "root"

    def test_get_descendants(self, hierarchy):
        """Test getting descendants."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child1", "Engineering", parent_id="root")
        hierarchy.add_team("child2", "Sales", parent_id="root")

        descendants = hierarchy.get_descendants("root")

        assert len(descendants) == 2

    def test_get_siblings(self, hierarchy):
        """Test getting siblings."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child1", "Engineering", parent_id="root")
        hierarchy.add_team("child2", "Sales", parent_id="root")

        siblings = hierarchy.get_siblings("child1")

        assert len(siblings) == 1
        assert siblings[0].team_id == "child2"

    def test_is_descendant(self, hierarchy):
        """Test checking if team is descendant."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child", "Engineering", parent_id="root")
        hierarchy.add_team("grandchild", "Backend", parent_id="child")

        assert hierarchy.is_descendant("grandchild", "root") is True
        assert hierarchy.is_descendant("child", "root") is True
        assert hierarchy.is_descendant("root", "grandchild") is False

    def test_get_path(self, hierarchy):
        """Test getting path to team."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child", "Engineering", parent_id="root")
        hierarchy.add_team("grandchild", "Backend", parent_id="child")

        path = hierarchy.get_path("grandchild")

        assert len(path) == 3
        assert path[0].team_id == "root"
        assert path[1].team_id == "child"
        assert path[2].team_id == "grandchild"

    def test_get_path_string(self, hierarchy):
        """Test getting path as string."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child", "Engineering", parent_id="root")
        hierarchy.add_team("grandchild", "Backend", parent_id="child")

        path_str = hierarchy.get_path_string("grandchild")

        assert path_str == "Company / Engineering / Backend"

    def test_to_dict_and_from_dict(self, hierarchy):
        """Test serialization round trip."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child", "Engineering", parent_id="root")

        data = hierarchy.to_dict()
        restored = TeamHierarchy.from_dict(data)

        assert len(restored.roots) == 1
        assert restored.get_team("root") is not None
        assert restored.get_team("child") is not None

    def test_get_all_teams(self, hierarchy):
        """Test getting all teams."""
        hierarchy.add_team("team1", "Engineering")
        hierarchy.add_team("team2", "Sales")
        hierarchy.add_team("team3", "Backend", parent_id="team1")

        all_teams = hierarchy.get_all_teams()

        assert len(all_teams) == 3

    def test_get_teams_at_depth(self, hierarchy):
        """Test getting teams at specific depth."""
        hierarchy.add_team("root", "Company")
        hierarchy.add_team("child1", "Engineering", parent_id="root")
        hierarchy.add_team("child2", "Sales", parent_id="root")
        hierarchy.add_team("grandchild", "Backend", parent_id="child1")

        depth_1_teams = hierarchy.get_teams_at_depth(1)

        assert len(depth_1_teams) == 2

    def test_clear(self, hierarchy):
        """Test clearing the hierarchy."""
        hierarchy.add_team("team1", "Engineering")
        hierarchy.add_team("team2", "Sales")

        hierarchy.clear()

        assert len(hierarchy.roots) == 0
        assert len(hierarchy.get_all_teams()) == 0
