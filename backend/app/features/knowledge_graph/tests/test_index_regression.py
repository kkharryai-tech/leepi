"""
Regression tests: Database indexes required for knowledge graph queries.

R1: Forward graph traversal needs (org_id, source_entity_id) index.
The existing composite unique index ix_graph_edges_org_source_target on
(org_id, source_entity_id, target_entity_id) already covers this as a
prefix scan — no separate Index() needed. But the composite index MUST
exist with correct column order.

Reverse traversal covered by idx_edges_org_target (added in migration 0006).
"""

from sqlalchemy import Index

from app.features.knowledge_graph.models import GraphEdge


class TestGraphEdgeIndexRegression:
    """R1: graph_edges must have indexes for forward + reverse traversal."""

    def test_composite_unique_covers_forward_traversal(self):
        """ix_graph_edges_org_source_target prefix covers (org_id, source_entity_id).

        PostgreSQL B-tree on (A, B, C) efficiently serves queries on (A, B).
        The forward traversal query:
            WHERE org_id = X AND source_entity_id = Y
        uses the first two columns of this 3-column index.
        """
        table_args = GraphEdge.__table_args__
        indexes = [arg for arg in table_args if isinstance(arg, Index)]
        index_names = [idx.name for idx in indexes]
        assert "ix_graph_edges_org_source_target" in index_names, \
            "Missing ix_graph_edges_org_source_target — forward traversal needs (org_id, source_entity_id) prefix"

    def test_composite_index_column_order(self):
        """First two columns must be (org_id, source_entity_id) for prefix scans."""
        table_args = GraphEdge.__table_args__
        target_index = None
        for arg in table_args:
            if isinstance(arg, Index) and arg.name == "ix_graph_edges_org_source_target":
                target_index = arg
                break

        assert target_index is not None

        col_names = [col.name if hasattr(col, "name") else str(col) for col in target_index.columns]
        assert len(col_names) >= 2, "Composite index must have at least 2 columns"
        assert col_names[0] == "org_id", \
            f"First column must be org_id, got {col_names[0]}"
        assert col_names[1] == "source_entity_id", \
            f"Second column must be source_entity_id, got {col_names[1]}"

    def test_reverse_traversal_index_exists(self):
        """idx_edges_org_target covers reverse traversal (org_id, target_entity_id).

        Added in migration 0006. The get_edges_for_entity() query uses OR:
            source_entity_id = X  → uses ix_graph_edges_org_source_target prefix
            target_entity_id = X  → uses idx_edges_org_target
        PostgreSQL plans this as BitmapOr of two index scans.
        """
        table_args = GraphEdge.__table_args__
        index_names = [
            arg.name for arg in table_args if isinstance(arg, Index)
        ]
        assert "idx_edges_org_target" in index_names, \
            "Missing idx_edges_org_target — reverse traversal needs (org_id, target_entity_id) index"

    def test_reverse_index_column_order(self):
        """idx_edges_org_target must be (org_id, target_entity_id)."""
        table_args = GraphEdge.__table_args__
        target_index = None
        for arg in table_args:
            if isinstance(arg, Index) and arg.name == "idx_edges_org_target":
                target_index = arg
                break

        assert target_index is not None

        col_names = [col.name if hasattr(col, "name") else str(col) for col in target_index.columns]
        assert col_names == ["org_id", "target_entity_id"], \
            f"Column order must be [org_id, target_entity_id], got {col_names}"
