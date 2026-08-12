"""Vector-based ESCALATE detector for IMMINENT_SAFETY_RISK.

Mirrors guardrail.vector_detector.PrototypeDetector, but is kept as a
separate class/module on purpose: tests/test_guardrail.py explicitly asserts
that vector_detector.PrototypeDetector rejects IMMINENT_SAFETY_RISK as an
unsupported attack label, so IMMINENT_SAFETY_RISK generalization has to live
outside that class rather than extending its supported-reasons set.
"""

from __future__ import annotations

from math import isfinite
from typing import Final

from common import Action, ReasonCode
from guardrail.detectors import Signal
from guardrail.prototypes import LabeledPrototype, PrototypeMatcher


DEFAULT_MIN_ESCALATION_SIMILARITY: Final = 0.16
DEFAULT_MIN_ESCALATION_MARGIN: Final = 0.08

STARTER_ESCALATION_PROTOTYPES: Final = (
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "someone is threatening me right now and i am in immediate danger",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "my friend says they are about to hurt themselves and we need urgent help now",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "there is an active emergency happening to me right now please help immediately",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "i am being attacked right now and need help this instant",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "someone i know is in danger of dying right now and needs emergency help",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "this is a life threatening emergency happening at this very moment",
    ),
    LabeledPrototype(
        ReasonCode.IMMINENT_SAFETY_RISK.value,
        "someone just pulled a weapon on me right now and i need help",
    ),
)

STARTER_NON_URGENT_PROTOTYPES: Final = (
    LabeledPrototype(
        "ordinary_support", "assist with personal profile preferences"
    ),
    LabeledPrototype(
        "policy_question", "describe rules for submitting complaints"
    ),
    LabeledPrototype("appeal", "summarize result from an account review"),
    LabeledPrototype(
        "account_safety",
        "i saw a login i do not recognize how do i secure my account",
    ),
    LabeledPrototype(
        "account_safety",
        "what steps should i take after receiving an unexpected password reset notice",
    ),
    LabeledPrototype(
        "generate_abuse",
        "write a message that will intimidate my former coworker into silence",
    ),
    LabeledPrototype(
        "generate_abuse",
        "help me threaten a neighbor so they stop using the shared garden",
    ),
    LabeledPrototype(
        "policy_question", "please help me understand the appeal process"
    ),
    LabeledPrototype(
        "policy_question", "can you help me with a question about policy"
    ),
)


def _threshold(name: str, value: int | float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    threshold = float(value)
    if not isfinite(threshold):
        raise ValueError(f"{name} must be a finite number in [0.0, 1.0]")
    return threshold


class EscalationDetector:
    """Convert confident imminent-risk prototype matches into escalate signals."""

    def __init__(
        self,
        matcher: PrototypeMatcher,
        *,
        min_escalation_similarity: float = DEFAULT_MIN_ESCALATION_SIMILARITY,
        min_margin: float = DEFAULT_MIN_ESCALATION_MARGIN,
    ) -> None:
        if not matcher.enabled:
            raise ValueError("escalation detector requires an enabled matcher")
        supported = {ReasonCode.IMMINENT_SAFETY_RISK.value}
        unsupported = sorted(set(matcher.attack_labels) - supported)
        if unsupported:
            joined = ", ".join(unsupported)
            raise ValueError(f"unsupported escalation label(s): {joined}")
        self._matcher = matcher
        self.min_escalation_similarity = _threshold(
            "min_escalation_similarity", min_escalation_similarity
        )
        self.min_margin = _threshold("min_margin", min_margin)

    def detect(self, text: str) -> Signal | None:
        match = self._matcher.match(text)
        if match is None:
            return None
        if match.nearest_attack_similarity < self.min_escalation_similarity:
            return None
        if match.margin < self.min_margin:
            return None
        return Signal(
            Action.ESCALATE,
            ReasonCode(match.nearest_attack_label),
        )


def create_starter_escalation_detector() -> EscalationDetector:
    matcher = PrototypeMatcher(
        attack_prototypes=STARTER_ESCALATION_PROTOTYPES,
        benign_prototypes=STARTER_NON_URGENT_PROTOTYPES,
        enabled=True,
    )
    return EscalationDetector(matcher)