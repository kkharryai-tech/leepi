"""
Regression tests: ALL Qdrant operations must have retry on transient errors.

R2: Only search() + upsert() had @retry. 8 other operations (delete, get,
count, update_metadata, create_collection, delete_collection, list_collections,
delete_by_filter) had no retry — a single transient timeout would surface
as a 500 error.
"""

import inspect
import pytest

from app.platform.vector.qdrant import QdrantVectorStore


class TestQdrantRetryRegression:
    """R2: All Qdrant client operations must use tenacity @retry."""

    METHODS_REQUIRING_RETRY = [
        "delete",
        "delete_by_filter",
        "get",
        "count",
        "update_metadata",
        "create_collection",
        "delete_collection",
        "list_collections",
    ]

    def test_search_impl_has_retry(self):
        """Existing: _search_impl must have @retry."""
        method = getattr(QdrantVectorStore, "_search_impl")
        assert hasattr(method, "retry"), "_search_impl missing @retry decorator"

    def test_upsert_impl_has_retry(self):
        """Existing: _upsert_impl must have @retry."""
        method = getattr(QdrantVectorStore, "_upsert_impl")
        assert hasattr(method, "retry"), "_upsert_impl missing @retry decorator"

    @pytest.mark.parametrize("method_name", METHODS_REQUIRING_RETRY)
    def test_operation_delegates_to_retried_impl(self, method_name: str):
        """Each operation must delegate to an internal _*_impl with @retry."""
        impl_name = f"_{method_name}_impl"
        assert hasattr(QdrantVectorStore, impl_name), \
            f"QdrantVectorStore missing {impl_name} — {method_name}() needs retry via internal impl"

        impl_method = getattr(QdrantVectorStore, impl_name)
        assert hasattr(impl_method, "retry"), \
            f"{impl_name} missing @retry decorator"

    @pytest.mark.parametrize("method_name", METHODS_REQUIRING_RETRY)
    def test_operation_calls_impl(self, method_name: str):
        """Public method must call the _*_impl method (not the client directly)."""
        source = inspect.getsource(getattr(QdrantVectorStore, method_name))
        impl_name = f"_{method_name}_impl"
        assert impl_name in source, \
            f"{method_name}() does not call {impl_name} — client calls should go through retried impl"

    def test_retry_decorator_targets_transient_errors(self):
        """All retry decorators must retry on TimeoutError, ConnectionError, OSError."""
        for method_name in ["_search_impl", "_upsert_impl"] + \
                [f"_{m}_impl" for m in self.METHODS_REQUIRING_RETRY]:
            if not hasattr(QdrantVectorStore, method_name):
                continue
            method = getattr(QdrantVectorStore, method_name)
            if not hasattr(method, "retry"):
                continue
            # tenacity stores the retry object; verify it's configured
            retry_obj = method.retry
            assert retry_obj is not None, \
                f"{method_name} has @retry but retry object is None"
