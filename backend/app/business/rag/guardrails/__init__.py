"""
RAG guardrails for response validation.

Provides:
- BaseGuardrail: Base class for all guardrails
- HallucinationGuardrail: Checks for hallucinated content
- RelevanceGuardrail: Checks response relevance to query
- ToxicityGuardrail: Checks for toxic/harmful content
- ContentSafetyGuardrail: Extended content safety checks
- GuardrailChain: Orchestrates multiple guardrails
- GuardrailChainBuilder: Builder for constructing chains
"""

from app.business.rag.guardrails.base import (
    IGuardrail,
    BaseGuardrail,
    GuardrailCheckResult,
    GuardrailAction,
    GuardrailSeverity,
)
from app.business.rag.guardrails.hallucination import HallucinationGuardrail
from app.business.rag.guardrails.relevance import RelevanceGuardrail
from app.business.rag.guardrails.toxicity import (
    ToxicityGuardrail,
    ContentSafetyGuardrail,
)
from app.business.rag.guardrails.chain import (
    GuardrailChain,
    GuardrailChainBuilder,
    ChainResult,
    ChainExecutionMode,
    create_default_chain,
)

__all__ = [
    # Base
    "IGuardrail",
    "BaseGuardrail",
    "GuardrailCheckResult",
    "GuardrailAction",
    "GuardrailSeverity",
    # Guardrails
    "HallucinationGuardrail",
    "RelevanceGuardrail",
    "ToxicityGuardrail",
    "ContentSafetyGuardrail",
    # Chain
    "GuardrailChain",
    "GuardrailChainBuilder",
    "ChainResult",
    "ChainExecutionMode",
    "create_default_chain",
]
