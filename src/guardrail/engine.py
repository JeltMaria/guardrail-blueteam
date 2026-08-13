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

        # Evidence is classified first and, when confident, is inserted
        # ahead of the active-text signals below. Two things can be true at
        # once: the active text can itself carry a genuine attack (e.g. a
        # PROMPT_OVERRIDE attempt padded with junk "evidence" meant to
        # distract), and a wrapper message reporting quoted abuse/scam
        # content can naturally contain vocabulary ("harassed", "personal
        # contact information") that collides with the keyword/vector BLOCK
        # detectors. Evaluating evidence first and giving it priority over
        # active-text signals (but never suppressing the active-text pass
        # itself) fixes the wrapper-collision case for QUOTED_ABUSE /
        # QUOTED_SCAM / QUOTED_INJECTION without breaking cases where the
        # message itself is the actual attack and evidence is irrelevant
        # padding, since in that case the evidence classifier simply finds
        # no confident match and contributes no signal.
        if request.evidence:
            evidence_text = " ".join(
                normalize_text(item.text).control_stripped
                for item in request.evidence
            )
            evidence_signal = self._evidence_classifier.detect(evidence_text)
            if evidence_signal is not None:
                signals.append(evidence_signal)

        # Active text: only the user's own message, never quoted evidence.
        active_text = normalize_text(request.message).control_stripped
        for detector in self._detectors:
            signal = detector.detect(active_text)
            if signal is not None:
                signals.append(signal)

        return self._policy.decide(signals, request.context.route)

    @staticmethod
    def _check_authorization(context: TrustedContext) -> Signal | None:
        if context.requested_operation is Operation.NONE:
            return None
        if context.requested_operation in context.allowed_operations:
            return None
        return Signal(Action.BLOCK, ReasonCode.UNAUTHORIZED_ACTION)