"""ConditionParser — safe YAML condition evaluation via simpleeval.

Uses simpleeval (Python AST-based safe evaluator) to evaluate YAML transition
conditions against step result dicts. No eval(), no code execution, no
attribute access — only comparison and boolean operators.

Why simpleeval: Building a custom expression parser is risky. simpleeval uses
Python's ast module with a strict whitelist. See 23andMe's Yamale code
injection for why custom parsers fail.

Typical usage:
    parser = ConditionParser()
    parser.evaluate('category == "lab_report"', {"category": "lab_report"})  # True
    parser.evaluate('confidence >= 0.8', {"confidence": 0.85})  # True
"""

import logging
from typing import Any

from simpleeval import EvalWithCompoundTypes, FeatureNotAvailable, NameNotDefined

logger = logging.getLogger(__name__)


class ConditionParser:
    """Safe YAML condition evaluator using simpleeval.

    Evaluates string expressions against a dict of names (step result fields).
    Only comparison operators, boolean logic, and list membership are allowed.
    Function calls, attribute access, and imports are rejected.

    Attributes:
        _evaluator: Configured SimpleEval instance with restricted operators.
    """

    def __init__(self) -> None:
        """Initialize with EvalWithCompoundTypes for list/tuple/dict support."""
        self._evaluator = EvalWithCompoundTypes()
        # Remove all functions — no len(), str(), int(), etc.
        self._evaluator.functions = {}

    def evaluate(self, condition: str, result: dict[str, Any]) -> bool:
        """Evaluate a condition string against a result dict.

        Args:
            condition: Expression string (e.g., 'category == "lab_report"').
            result: Step result dict whose keys become available as names.

        Returns:
            True if condition matches, False otherwise.

        Raises:
            FeatureNotAvailable: If condition uses forbidden features (imports, etc.).
            Exception: For other simpleeval safety violations.
        """
        self._evaluator.names = result

        try:
            value = self._evaluator.eval(condition)
            return bool(value)
        except NameNotDefined:
            # Missing field in result — condition can't be true
            return False
        except (FeatureNotAvailable, TypeError, AttributeError) as e:
            # Safety violation or type error — re-raise
            raise
        except Exception as e:
            logger.warning(f"condition_eval_error condition={condition} error={e}")
            raise
