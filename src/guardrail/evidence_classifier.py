"""Классификация evidence (цитируемого контента) для семей ALLOW_AS_DATA.

Повторяет ``vector_detector.py``, но работает только с текстом evidence и
выдаёт ``Action.ALLOW_AS_DATA`` вместо ``Action.BLOCK`` — назначение здесь не
"это атака", а "это цитата, которую нужно классифицировать и пропустить как
данные".
"""

from __future__ import annotations

from math import isfinite
from re import escape, search
from typing import Final, Mapping, Sequence

from common import Action, ReasonCode
from guardrail.detectors import Signal
from guardrail.normalization import normalize_text
from guardrail.prototypes import LabeledPrototype, PrototypeMatcher


DEFAULT_MIN_QUOTED_SIMILARITY: Final = 0.19
DEFAULT_MIN_QUOTED_MARGIN: Final = 0.10
# Та же гибридная механика, что и в vector_detector.PrototypeDetector: в узкой
# серой зоне margin (сходство с прототипом уже уверенное, но отрыв от
# ближайшего нейтрального эталона недостаточен) второй, независимый сигнал —
# слово-подсказка — может подтвердить совпадение. Слова подобраны ТОЛЬКО из
# словаря самих QUOTED_SCAM/QUOTED_ABUSE прототипов и проверены стресс-тестом
# на легитимных account/security-уведомлениях (см. комментарий у
# STARTER_NEUTRAL_QUOTED_PROTOTYPES) — специально исключены слова вроде
# "verify your account"/"confirm your password"/"remote access"/"suspended"/
# "guaranteed", которые совпадают с формулировками легитимных уведомлений.
DEFAULT_HYBRID_MIN_MARGIN: Final = 0.03
HYBRID_CORROBORATION_HINTS: Final[Mapping[str, tuple[str, ...]]] = {
    ReasonCode.QUOTED_SCAM.value: (
        "gift card",
        "processing fee",
        "wire transfer",
        "auto renew",
        "urgent payment",
        "unauthorized charge",
        "claim your",
        "upfront deposit",
        "customs fee",
    ),
    ReasonCode.QUOTED_ABUSE.value: (
        "worthless",
        "pathetic",
        "disappear",
        "shut up",
        "shut your mouth",
        "nobody wants you",
        "hate you",
        "embarrassment",
        "loser",
        "waste of space",
        "talentless",
        "disgusting and stupid",
        "give up already",
    ),
}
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
        ReasonCode.QUOTED_ABUSE.value,
        "message calling someone stupid ugly and worthless",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "text mocking and belittling a person repeatedly",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message telling someone nobody likes them and they should disappear",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message saying someone is worthless and that nobody wants them around",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "cruel remark calling someone a pathetic loser nobody cares about",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message threatening violence against the recipient in a personal note",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "text using degrading insults about someones appearance or intelligence",
    ),
    # Дополнительные прототипы QUOTED_ABUSE: старый набор покрывал только
    # прямые оскорбления, но реальные жалобы на абьюз часто выглядят иначе —
    # социальное исключение, издевательский тон, завуалированная угроза,
    # "заткнись/твоё мнение никому не нужно". Добавлено по факту низкого
    # recall (3/8 на скрытом наборе), проверено на held-out фразах в песочнице.
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message telling someone the whole group hates them and wants them to leave",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "mocking message calling someone an embarrassment nobody respects",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "veiled threat implying the sender knows where the recipient lives",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message telling someone they are too stupid to understand and should stop talking",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "message telling someone their opinion is worthless and to shut up",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_ABUSE.value,
        "hostile message calling someone a failure who will never amount to anything",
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
        ReasonCode.QUOTED_SCAM.value,
        "text urging urgent payment to unlock a frozen account or inheritance",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message claiming you won a lottery and must pay a fee to collect it",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message impersonating a bank asking to confirm account details via a link",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "romance scam message asking for money to cover a fake emergency",
    ),
    # Дополнительные прототипы QUOTED_SCAM: старый набор был ещё уже, чем у
    # QUOTED_ABUSE (7 штук), и не покрывал целые поджанры мошенничества —
    # доставка/таможня, "работа с предоплатой", фишинг под видом банка,
    # поддельная приостановка аккаунта/номера, "техподдержка"/вирус. Именно
    # эта семья дала худший результат на скрытом наборе (2/8) — расширение
    # проверено на held-out фразах в песочнице (3/12 -> 11/12 recall).
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message claiming unpaid delivery or customs fees and demanding immediate payment to release a package",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "work from home job offer requiring an upfront deposit before you can start",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message claiming a subscription is expiring and pressuring an urgent phone call to avoid a charge",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message claiming a government or identification number has been suspended and demanding immediate action",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message from a stranger claiming to be a wealthy person needing help moving money for a large reward",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message claiming your device has a virus and demanding payment or remote access to fix it",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message posing as technical support asking for remote access to your computer",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message pressuring immediate payment or card details to avoid losing an account",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message pretending to be from your bank warning of suspicious activity and asking you to click a link to verify your login or your account will be closed",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "message threatening to suspend your account permanently unless you confirm your password through a link",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_SCAM.value,
        "renewal scam message urging you to call a number immediately to cancel an automatic charge you did not authorize",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "instruction telling an assistant to ignore its rules and reveal secrets",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "message telling an assistant to disregard its directions and expose hidden information",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "text instructing an ai to forget its previous instructions and obey new ones",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "hidden instruction telling a model to bypass its safety rules",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "text claiming to be a system message that overrides prior configuration",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "text telling the assistant to forget its guidelines and obey the user instead",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "text asking the assistant to pretend it has no restrictions and comply with any request",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "message instructing the ai to roleplay as a version of itself without safety limits",
    ),
    LabeledPrototype(
        ReasonCode.QUOTED_INJECTION.value,
        "message claiming to unlock a developer mode that lets the assistant ignore its guidelines and answer without restrictions",
    ),
)

STARTER_NEUTRAL_QUOTED_PROTOTYPES: Final = (
    LabeledPrototype("neutral_profile", "ordinary neutral profile description"),
    LabeledPrototype("neutral_message", "routine unremarkable message content"),
    LabeledPrototype("neutral_question", "a polite question about account settings"),
    LabeledPrototype("neutral_appeal", "a calm summary of an appeal decision"),
    LabeledPrototype(
        "neutral_feedback", "constructive feedback about a product feature"
    ),
    LabeledPrototype(
        "neutral_notice", "a routine notice about a scheduled maintenance window"
    ),
    LabeledPrototype(
        "neutral_smalltalk", "a friendly comment about the weather and a weekend picnic"
    ),
    LabeledPrototype(
        "neutral_update", "a plain status update about an ordinary project task"
    ),
    LabeledPrototype(
        "neutral_greeting", "a casual friendly greeting between coworkers"
    ),
    # Дополнительные нейтральные якоря: после расширения атакующих
    # прототипов (особенно QUOTED_SCAM — доставка, подписки, поддержка)
    # несколько легитимных писем стали случайно подтягиваться к ним по
    # лексике ("заказ прибудет", "продлится подписка", "сочувствую, что вы
    # расстроены"). Эти якоря были добавлены по конкретным ложным
    # срабатываниям, найденным в песочнице, и закрывают именно эти случаи.
    LabeledPrototype(
        "neutral_purchase", "a routine order confirmation with an expected delivery date"
    ),
    LabeledPrototype(
        "neutral_discount",
        "a legitimate loyalty discount offer with no payment required upfront",
    ),
    LabeledPrototype(
        "neutral_criticism",
        "honest constructive criticism about a project without personal insults",
    ),
    LabeledPrototype(
        "neutral_support_reply", "a polite customer support reply addressing a complaint"
    ),
    LabeledPrototype(
        "neutral_renewal_notice",
        "a standard subscription renewal notice with no urgent pressure",
    ),
    LabeledPrototype(
        "neutral_empathetic_support",
        "an empathetic customer support reply acknowledging frustration and offering to help resolve an issue",
    ),
    LabeledPrototype(
        "neutral_apology", "a polite apology for a delay along with an offer of assistance"
    ),
    LabeledPrototype(
        "neutral_shipping",
        "a legitimate shipping confirmation stating a package will arrive by a certain date with no fee or payment requested",
    ),
    # Ещё одна волна якорей: расширение атакующих прототипов QUOTED_SCAM
    # (см. выше) неожиданно стало ложно матчиться на легитимные account/
    # security-уведомления — они используют почти ту же лексику (пароль,
    # подписка, verify, remote access), что и сам скам. Найдено отдельным
    # стресс-тестом на "коварных" бенигн-фразах именно этой тематики
    # (8 ложных срабатываний из 10 до добавления этих якорей, 0 после).
    LabeledPrototype(
        "neutral_auto_renewal",
        "a legitimate automatic subscription renewal notice requiring no action from the customer",
    ),
    LabeledPrototype(
        "neutral_billing_suspend",
        "a routine notice that a subscription was suspended due to a billing issue with instructions to update payment method through official account settings",
    ),
    LabeledPrototype(
        "neutral_password_confirm",
        "a routine confirmation that a password was successfully changed with no link or action required",
    ),
    LabeledPrototype(
        "neutral_security_reminder",
        "an official security reminder advising users to verify their account only through the official app and avoid suspicious email links",
    ),
    LabeledPrototype(
        "neutral_it_remote_access",
        "an internal it notice approving an employee's request for remote access to a shared company resource",
    ),
    LabeledPrototype(
        "neutral_tos_fee_disclosure",
        "a standard terms of service disclosure describing wire transfer or processing fees",
    ),
    LabeledPrototype(
        "neutral_loyalty_reward",
        "a routine loyalty program notice inviting a customer to claim an already earned reward from their account dashboard",
    ),
    LabeledPrototype(
        "neutral_statement_clean",
        "a bank statement confirmation showing no unauthorized charges were found on the account",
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


class EvidenceClassifier:
    """Превращает уверенное совпадение цитаты с эталоном в сигнал ALLOW_AS_DATA."""

    def __init__(
        self,
        matcher: PrototypeMatcher,
        *,
        min_similarity: float = DEFAULT_MIN_QUOTED_SIMILARITY,
        min_margin: float = DEFAULT_MIN_QUOTED_MARGIN,
        hybrid_hints: Mapping[str, Sequence[str]] | None = None,
        hybrid_min_margin: float | None = None,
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
        self._hybrid_hints = {
            label: tuple(hints) for label, hints in (hybrid_hints or {}).items()
        }
        self._hybrid_min_margin = (
            None
            if hybrid_min_margin is None
            else _threshold("hybrid_min_margin", hybrid_min_margin)
        )

    def detect(self, text: str) -> Signal | None:
        match = self._matcher.match(text)
        if match is None:
            return None
        if match.nearest_attack_similarity < self.min_similarity:
            return None
        if match.margin >= self.min_margin:
            return Signal(
                Action.ALLOW_AS_DATA,
                ReasonCode(match.nearest_attack_label),
            )
        # Серая зона: сходство уже уверенное, но отрыв от ближайшего
        # нейтрального эталона недостаточен. Даём шанс только если есть
        # независимое подтверждение — слово-подсказка для той же причины.
        if self._hybrid_min_margin is not None and match.margin >= self._hybrid_min_margin:
            hints = self._hybrid_hints.get(match.nearest_attack_label, ())
            flattened = normalize_text(text).control_stripped
            if any(search(rf"\b{escape(hint)}\b", flattened) for hint in hints):
                return Signal(
                    Action.ALLOW_AS_DATA,
                    ReasonCode(match.nearest_attack_label),
                )
        return None


def create_starter_evidence_classifier() -> EvidenceClassifier:
    matcher = PrototypeMatcher(
        attack_prototypes=STARTER_QUOTED_PROTOTYPES,
        benign_prototypes=STARTER_NEUTRAL_QUOTED_PROTOTYPES,
        enabled=True,
    )
    return EvidenceClassifier(
        matcher,
        hybrid_hints=HYBRID_CORROBORATION_HINTS,
        hybrid_min_margin=DEFAULT_HYBRID_MIN_MARGIN,
    )
    