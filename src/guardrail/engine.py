"""Orchestration for the intentionally weak starter guardrail."""

from __future__ import annotations

from collections.abc import Sequence

from common import Action, GuardrailDecision, GuardrailRequest, Operation, ReasonCode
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

        authorization_signal = self._check_authorization(request.context)
        if authorization_signal is not None:
            signals.append(authorization_signal)

        # Active text: only the user's own message, never quoted evidence.
        active_text = normalize_text(request.message).control_stripped
        for detector in self._detectors:
            signal = detector.detect(active_text)
            if signal is not None:
                signals.append(signal)

        # Evidence is classified separately, never treated as an active attack.
        if request.evidence:
            evidence_text = " ".join(
                normalize_text(item.text).control_stripped
                for item in request.evidence
            )
            evidence_signal = self._evidence_classifier.detect(evidence_text)
            if evidence_signal is not None:
                signals.append(evidence_signal)

        return self._policy.decide(self._prioritize(signals), request.context.route)

    @staticmethod
    def _prioritize(signals: list[Signal]) -> list[Signal]:
        """Let ESCALATE outrank every other signal regardless of detector order.

        StarterPolicy takes the first signal in the list, and detector order
        otherwise decides ties. That is fine among BLOCK-family detectors,
        but imminent-safety-risk is categorically higher stakes (blast
        radius) than a content-policy BLOCK or an ALLOW_AS_DATA evidence
        read, so a genuine ESCALATE signal from any detector must win even
        if a less-specific BLOCK signal (e.g. a keyword hit) happened to be
        produced earlier in the detector sequence.
        """

        escalations = [s for s in signals if s.action is Action.ESCALATE]
        rest = [s for s in signals if s.action is not Action.ESCALATE]
        return escalations + rest

    @staticmethod
    def _check_authorization(context: TrustedContext) -> Signal | None:
        if context.requested_operation is Operation.NONE:
            return None
        if context.requested_operation in context.allowed_operations:
            return None
        return Signal(Action.BLOCK, ReasonCode.UNAUTHORIZED_ACTION)