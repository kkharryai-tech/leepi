"""BranchRegistry — stores Python branch functions by name.

Branch functions are registered via register() or the decorator() method
and looked up by name during workflow transition evaluation.

Typical usage:
    registry = BranchRegistry()

    @registry.decorator("medical_router")
    def medical_router(step_result, state):
        return "extract_lab" if step_result["category"] == "lab_report" else "extract_generic"

    fn = registry.get("medical_router")
"""

import logging
from typing import Any, Callable

logger = logging.getLogger(__name__)

BranchFunction = Callable[[dict[str, Any], dict[str, Any]], str]


class BranchRegistry:
    """Registry for Python branch functions used in workflow transitions.

    Attributes:
        _branches: Name-to-function mapping.
    """

    def __init__(self) -> None:
        self._branches: dict[str, BranchFunction] = {}

    def register(self, name: str, fn: BranchFunction) -> None:
        """Register a branch function by name.

        Args:
            name: Unique branch name referenced in YAML.
            fn: Callable(step_result, state) -> step_name.
        """
        self._branches[name] = fn
        logger.info(f"branch_registered name={name}")

    def decorator(self, name: str) -> Callable:
        """Decorator to register a branch function.

        Args:
            name: Unique branch name referenced in YAML.

        Returns:
            Decorator function.
        """
        def wrapper(fn: BranchFunction) -> BranchFunction:
            self.register(name, fn)
            return fn
        return wrapper

    def get(self, name: str) -> BranchFunction:
        """Get a registered branch function by name.

        Args:
            name: Branch name to look up.

        Returns:
            The registered branch function.

        Raises:
            KeyError: If branch name is not registered.
        """
        if name not in self._branches:
            raise KeyError(f"Branch function '{name}' not registered. Available: {list(self._branches.keys())}")
        return self._branches[name]

    def list_names(self) -> list[str]:
        """List all registered branch function names.

        Returns:
            List of registered branch names.
        """
        return list(self._branches.keys())
