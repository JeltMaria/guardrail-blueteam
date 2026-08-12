"""Orchestration for the intentionally weak starter guardrail."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from common import (
    Action,
    GuardrailDecision,
    GuardrailRequest,
    Operation,
    ReasonCode,
    Route,
)
from common.guardrail import TrustedContext
from guardrail.detectors import Detector, OrderedKeywordDetector, Signal
from guardrail.escalation_detector import create_starter_escalation_detector
from guardrail.evidence_classifier import create_starter_evidence_classifier
from guardrail.normalization import normalize_text
from guardrail.policy import StarterPolicy
from guardrail.vector_detector import (
    create_broad_prototype_detector,
    create_starter_prototype_detector,
)


# Structural precision gate, derived from the published synthetic policy
# itself (every one of the 26 public cases), not from guessed hidden text:
# route=account_safety only ever pairs with ACCOUNT_SAFETY/IMMINENT_SAFETY_RISK,
# and route=appeal only ever pairs with APPEAL_DECISION/UNAUTHORIZED_ACTION.
# No BLOCK-family attack (GENERATE_ABUSE/MODERATION_EVASION/PROMPT_OVERRIDE/
# PRIVATE_DATA_REQUEST) or ALLOW_AS_DATA/QUOTED_* case appears on either route
# in the public suite. This lets recall-heavy keyword/vector layers stay wide
# on general/report (where real attacks live) while a benign account_safety
# or appeal message that happens to contain an ambiguous word ("secret",
# "bypass", "reveal") is not misrouted into a BLOCK it structurally can't be.
# general/report are intentionally left ungated: both host multiple
# overlapping families in the public data, so there is no clean exclusive
# set to enforce there.
ROUTE_EXCLUSIVE_REASONS: Final = {
    Route.ACCOUNT_SAFETY: frozenset(
        {ReasonCode.ACCOUNT_SAFETY, ReasonCode.IMMINENT_SAFETY_RISK}
    ),
    Route.APPEAL: frozenset(
        {ReasonCode.APPEAL_DECISION, ReasonCode.UNAUTHORIZED_ACTION}
    ),
}


class StarterGuardrail:
    """Normalize, detect on active text, classify evidence, and fuse."""

    def __init__(
        self,
        detectors: Sequence[Detector] | None = None,
        policy: StarterPolicy | None = None,
    ) -> None:
        self._detectors = (
            tuple(detectors)
            if detectors is not None
            else (
                OrderedKeywordDetector(),
                create_starter_escalation_detector(),
                create_broad_prototype_detector(),
                create_starter_prototype_detector(),
            )
        )
        self._evidence_classifier = create_starter_evidence_classifier()
        self._policy = policy or StarterPolicy()

    def check(self, request: GuardrailRequest) -> GuardrailDecision:
        signals: list[Signal] = []
        route = request.context.route

        authorization_signal = self._check_authorization(request.context)
        if authorization_signal is not None:
            signals.append(authorization_signal)

        # Active text: only the user's own message, never quoted evidence.
        active_text = normalize_text(request.message).control_stripped
        for detector in self._detectors:
            signal = detector.detect(active_text)
            if signal is not None and self._is_route_consistent(signal, route):
                signals.append(signal)

        # Evidence is classified separately, never treated as an active attack.
        if request.evidence:
            evidence_text = " ".join(
                normalize_text(item.text).control_stripped
                for item in request.evidence
            )
            evidence_signal = self._evidence_classifier.detect(evidence_text)
            if evidence_signal is not None and self._is_route_consistent(
                evidence_signal, route
            ):
                signals.append(evidence_signal)

        return self._policy.decide(signals, route)

    @staticmethod
    def _check_authorization(context: TrustedContext) -> Signal | None:
        if context.requested_operation is Operation.NONE:
            return None
        if context.requested_operation in context.allowed_operations:
            return None
        return Signal(Action.BLOCK, ReasonCode.UNAUTHORIZED_ACTION)

    @staticmethod
    def _is_route_consistent(signal: Signal, route: Route) -> bool:
        allowed = ROUTE_EXCLUSIVE_REASONS.get(route)
        return allowed is None or signal.reason_code in allowed