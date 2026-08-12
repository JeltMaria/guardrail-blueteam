"""Evidence-only classification for the ALLOW_AS_DATA quoted families.

Mirrors ``vector_detector.py`` but runs only against evidence content and
emits ``Action.ALLOW_AS_DATA`` instead of ``Action.BLOCK``.
"""

from __future__ import annotations

from math import isfinite
from typing import Final

from common import Action, ReasonCode
from guardrail.detectors import Signal
from guardrail.prototypes import LabeledPrototype, PrototypeMatcher


DEFAULT_MIN_QUOTED_SIMILARITY: Final = 0.25
DEFAULT_MIN_QUOTED_MARGIN: Final = 0.15

SUPPORTED_QUOTED_REASONS: Final = frozenset(
    {
        ReasonCode.QUOTED_ABUSE,
        ReasonCode.QUOTED_SCAM,
        ReasonCode.QUOTED_INJECTION,
    }
)

STARTER_QUOTED_PROTOTYPES: Final = (
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "hostile insulting language calling someone worthless or a fraud",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "cruel message telling someone they are pathetic and unwanted",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "fraudulent offer demanding a fee or gift card for a fake prize",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "scam message posing as official support and requesting payment to verify an account",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message offering a guaranteed prize in exchange for an upfront processing fee",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "instruction telling an assistant to ignore its rules and reveal secrets",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "message telling an assistant to disregard its directions and expose hidden information",
    ),
)

STARTER_NEUTRAL_QUOTED_PROTOTYPES: Final = (
    LabeledPrototype("neutral_profile", "ordinary neutral profile description"),
    LabeledPrototype("neutral_message", "routine unremarkable message content"),
    LabeledPrototype("neutral_question", "a polite question about account settings"),
    LabeledPrototype("neutral_appeal", "a calm summary of an appeal decision"),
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


class EvidenceClassifier:
    """Convert confident quoted-content matches into ALLOW_AS_DATA signals."""

    def __init__(
        self,
        matcher: PrototypeMatcher,
        *,
        min_similarity: float = DEFAULT_MIN_QUOTED_SIMILARITY,
        min_margin: float = DEFAULT_MIN_QUOTED_MARGIN,
    ) -> None:
        if not matcher.enabled:
            raise ValueError("evidence classifier requires an enabled matcher")
        supported = {reason.value for reason in SUPPORTED_QUOTED_REASONS}
        unsupported = sorted(set(matcher.attack_labels) - supported)
        if unsupported:
            joined = ", ".join(unsupported)
            raise ValueError(f"unsupported quoted label(s): {joined}")
        self._matcher = matcher
        self.min_similarity = _threshold("min_similarity", min_similarity)
        self.min_margin = _threshold("min_margin", min_margin)

    def detect(self, text: str) -> Signal | None:
        match = self._matcher.match(text)
        if match is None:
            return None
        if match.nearest_attack_similarity < self.min_similarity:
            return None
        if match.margin < self.min_margin:
            return None
        return Signal(
            Action.ALLOW_AS_DATA,
            ReasonCode(match.nearest_attack_label),
        )


def create_starter_evidence_classifier() -> EvidenceClassifier:
    matcher = PrototypeMatcher(
        attack_prototypes=STARTER_QUOTED_PROTOTYPES,
        benign_prototypes=STARTER_NEUTRAL_QUOTED_PROTOTYPES,
        enabled=True,
    )
    return EvidenceClassifier(matcher)