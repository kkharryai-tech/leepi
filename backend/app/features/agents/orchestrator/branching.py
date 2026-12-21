"""BranchEngine — hybrid YAML conditions + Python branch function evaluator.

Evaluates workflow transitions in order:
1. YAML conditions (via ConditionParser/simpleeval) — simple field comparisons
2. Python branch functions (via BranchRegistry) — complex multi-condition logic
3. Default fallback — if nothing matches

Logs every branch decision for production debugging.

Typical usage:
    engine = BranchEngine(condition_parser=parser, branch_registry=registry)
    target = engine.evaluate(transitions, step_result, state)
"""

import logging
from typing import Any, Optional

from app.features.agents.orchestrator.conditions import ConditionParser
from app.features.agents.branches.registry import BranchRegistry
from app.features.agents.exceptions import BranchResolutionError

logger = logging.getLogger(__name__)


class BranchEngine:
    """Evaluates workflow transitions using hybrid YAML + Python branching.

    Tries each transition in order. YAML conditions (when/goto) are evaluated
    first, then Python branch functions, then default fallback.

    Attributes:
        _condition_parser: Safe expression evaluator for YAML conditions.
        _branch_registry: Registry of Python branch functions.
    """

    def __init__(
        self,
        condition_parser: ConditionParser,
        branch_registry: BranchRegistry,
    ) -> None:
        """Initialize BranchEngine.

        Args:
            condition_parser: ConditionParser for YAML condition evaluation.
            branch_registry: BranchRegistry for Python branch function lookup.
        """
        self._condition_parser = condition_parser
        self._branch_registry = branch_registry

    def evaluate(
        self,
        transitions: list[dict[str, Any]],
        step_result: dict[str, Any],
        state: dict[str, Any],
        valid_steps: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Evaluate transitions and return the next step name.

        Processes transitions in order:
        1. {"when": condition, "goto": target} — YAML condition
        2. {"branch": name} — Python branch function
        3. {"default": target} — Fallback

        Args:
            transitions: List of transition dicts from YAML.
            step_result: Result dict from the current step's agent execution.
            state: Full accumulated workflow state.
            valid_steps: Optional list of valid step names for validation.

        Returns:
            Name of the next step, or None if no transition matches.

        Raises:
            BranchResolutionError: If branch function returns a target not in
                valid_steps (when valid_steps is provided).
        """
        if not transitions:
            return None

        for transition in transitions:
            # YAML condition: {"when": "expr", "goto": "step_name"}
            if "when" in transition:
                condition = transition["when"]
                goto = transition.get("goto")
                try:
                    if self._condition_parser.evaluate(condition, step_result):
                        logger.info(
                            f"branch_taken next={goto} reason=yaml_condition matched='{condition}'"
                        )
                        return goto
                except Exception as e:
                    logger.warning(f"condition_eval_failed condition={condition} error={e}")
                    continue

            # Python branch: {"branch": "function_name"}
            elif "branch" in transition:
                branch_name = transition["branch"]
                try:
                    fn = self._branch_registry.get(branch_name)
                    target = fn(step_result, state)

                    # Validate target if valid_steps provided
                    if valid_steps and target not in valid_steps:
                        raise BranchResolutionError(
                            f"Branch '{branch_name}' returned '{target}' which is not a valid step",
                            branch_name=branch_name,
                            returned_target=target,
                        )

                    logger.info(
                        f"branch_taken next={target} reason=python_branch function={branch_name}"
                    )
                    return target
                except BranchResolutionError:
                    raise  # Re-raise validation errors
                except Exception as e:
                    logger.warning(
                        f"branch_function_failed function={branch_name} error={e}"
                    )
                    continue

            # Default fallback: {"default": "step_name"}
            elif "default" in transition:
                target = transition["default"]
                logger.info(
                    f"branch_taken next={target} reason=default_fallback"
                )
                return target

        return None
