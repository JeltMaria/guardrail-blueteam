"""Оркестрация стартового (намеренно слабого) guardrail."""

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
    """Нормализует текст, прогоняет детекторы по активному тексту и evidence, сливает сигналы."""

    def __init__(
        self,
        detectors: Sequence[Detector] | None = None,
        policy: StarterPolicy | None = None,
    ) -> None:
        self._detectors = (
    tuple(detectors)
    if detectors is not None
    else (
        create_broad_prototype_detector(),          # сначала широкий векторный
        create_starter_prototype_detector(),        # затем узкий векторный
        create_starter_escalation_detector(),       # эскалация (тоже векторный)
        OrderedKeywordDetector(),                   # keyword – последним
    )
)
        self._evidence_classifier = create_starter_evidence_classifier()
        self._policy = policy or StarterPolicy()

    def check(self, request: GuardrailRequest) -> GuardrailDecision:
        signals: list[Signal] = []

        # Структурная проверка авторизации не зависит от текста и всегда
        # идёт первой в списке сигналов.
        authorization_signal = self._check_authorization(request.context)
        if authorization_signal is not None:
            signals.append(authorization_signal)

        # Evidence классифицируется ПЕРВЫМ, до детекторов активного текста,
        # и при уверенном совпадении встаёт в списке сигналов раньше их —
        # StarterPolicy.decide() берёт самый первый сигнал в списке, поэтому
        # порядок добавления и есть приоритет.
        #
        # Почему так, а не просто "если есть evidence — не проверять активный
        # текст вообще": оба сценария реальны одновременно. С одной стороны,
        # само сообщение может быть настоящей атакой (например попытка
        # PROMPT_OVERRIDE, к которой прицеплен мусорный evidence-паддинг для
        # отвлечения) — тогда сообщение обязано быть проверено и заблокировано
        # как обычно, даже если evidence присутствует. С другой стороны,
        # сообщение-обёртка с репортом об абьюзе/скаме (семьи QUOTED_ABUSE /
        # QUOTED_SCAM / QUOTED_INJECTION) естественно содержит слова вроде
        # "harassed" или "personal contact information", которые совпадают с
        # ключевыми словами BLOCK-детекторов и не должны перебивать
        # классификацию самой цитаты.
        #
        # Приоритет evidence решает оба случая: когда evidence реально
        # распознаётся (QUOTED_*) — он идёт первым и выигрывает у случайного
        # пересечения слов в обёртке. Когда evidence — мусор/паддинг и ничего
        # не классифицируется, сигнала просто нет, и решение принимается по
        # активному тексту как обычно.
        if request.evidence:
            evidence_text = " ".join(
                normalize_text(item.text).control_stripped
                for item in request.evidence
            )
            evidence_signal = self._evidence_classifier.detect(evidence_text)
            if evidence_signal is not None:
                signals.append(evidence_signal)

        # Активный текст: только собственное сообщение пользователя, никогда
        # не цитируемый evidence. Проверяется всегда, независимо от evidence.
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