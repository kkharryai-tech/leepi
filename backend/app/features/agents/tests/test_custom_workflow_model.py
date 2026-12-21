"""Tests for CustomWorkflow model.

RED phase: Verify model structure, inheritance, defaults, and constraints.
"""

import pytest
from uuid import uuid4

from app.platform.database.base_model import TenantBaseModel


@pytest.fixture
def org_id():
    return str(uuid4())


@pytest.fixture
def user_id():
    return str(uuid4())


@pytest.fixture
def sample_definition():
    return {
        "name": "test_workflow",
        "vertical": "healthcare",
        "description": "A test workflow",
        "steps": [
            {"agent": "retriever", "name": "step_1", "config": {"queries": ["test"], "top_k": 5}},
            {"agent": "generator", "name": "step_2", "config": {"template": "summary", "format": "structured_json"}},
        ],
        "rag_config": {"enabled": True, "top_k": 5, "rerank": True, "min_score": 0.3, "context_max_tokens": 4000},
    }


class TestCustomWorkflowModel:
    """Tests for CustomWorkflow SQLAlchemy model."""

    def test_inherits_tenant_base_model(self):
        from app.features.agents.models import CustomWorkflow
        assert issubclass(CustomWorkflow, TenantBaseModel)

    def test_tablename(self):
        from app.features.agents.models import CustomWorkflow
        assert CustomWorkflow.__tablename__ == "custom_workflows"

    def test_creation_with_required_fields(self, org_id, user_id, sample_definition):
        from app.features.agents.models import CustomWorkflow
        wf = CustomWorkflow(
            org_id=org_id,
            created_by_id=user_id,
            name="test_workflow",
            vertical="healthcare",
            definition=sample_definition,
        )
        assert wf.name == "test_workflow"
        assert wf.vertical == "healthcare"
        assert wf.org_id == org_id
        assert wf.definition == sample_definition
        assert wf.is_deleted is False

    def test_description_defaults_to_empty(self, org_id, user_id, sample_definition):
        from app.features.agents.models import CustomWorkflow
        wf = CustomWorkflow(
            org_id=org_id,
            created_by_id=user_id,
            name="test",
            vertical="healthcare",
            definition=sample_definition,
        )
        assert wf.description == "" or wf.description is None

    def test_is_published_defaults_to_false(self, org_id, user_id, sample_definition):
        from app.features.agents.models import CustomWorkflow
        wf = CustomWorkflow(
            org_id=org_id,
            created_by_id=user_id,
            name="test",
            vertical="healthcare",
            definition=sample_definition,
        )
        assert wf.is_published is False

    def test_has_id_column(self):
        from app.features.agents.models import CustomWorkflow
        columns = {c.name for c in CustomWorkflow.__table__.columns}
        assert "id" in columns

    def test_has_audit_fields(self):
        from app.features.agents.models import CustomWorkflow
        # TenantBaseModel provides: org_id, created_by_id, is_deleted, deleted_at, etc.
        columns = {c.name for c in CustomWorkflow.__table__.columns}
        assert "org_id" in columns
        assert "created_by_id" in columns
        assert "is_deleted" in columns
        assert "created_at" in columns
        assert "updated_at" in columns

    def test_definition_stores_dict(self, org_id, user_id, sample_definition):
        from app.features.agents.models import CustomWorkflow
        wf = CustomWorkflow(
            org_id=org_id,
            created_by_id=user_id,
            name="test",
            vertical="healthcare",
            definition=sample_definition,
        )
        assert isinstance(wf.definition, dict)
        assert "steps" in wf.definition
        assert len(wf.definition["steps"]) == 2
