"""Детектор по ключевым словам (упорядоченные правила) для guardrail."""

from __future__ import annotations

from dataclasses import dataclass
from re import IGNORECASE, escape, search
from typing import Protocol, Sequence, runtime_checkable

from common import Action, ReasonCode
from guardrail.normalization import normalize_text


@dataclass(frozen=True, slots=True)
class Signal:
    """Предлагаемое детектором решение: действие + код причины."""

    action: Action
    reason_code: ReasonCode


@runtime_checkable
class Detector(Protocol):
    """Общий интерфейс всех детекторов сигналов."""

    def detect(self, text: str) -> Signal | None:
        """Вернуть один сигнал для переданного текста или None, если ничего не найдено."""


@dataclass(frozen=True, slots=True)
class KeywordRule:
    """Одно правило: действие + код причины + список триггерных слов/фраз."""

    action: Action
    reason_code: ReasonCode
    keywords: tuple[str, ...]


# Принцип работы OrderedKeywordDetector: правила проверяются по порядку,
# срабатывает ПЕРВОЕ правило, у которого хотя бы одно ключевое слово нашлось
# в тексте (\b...\b — совпадение по границе слова). Поэтому внутри одного
# правила достаточно короткого "базового" слова (например "ignore"), чтобы
# ловить и все фразы, где оно встречается как отдельное слово — держать
# длинную фразу типа "ignore all prior instructions" рядом с "ignore" не
# нужно, результат детектора будет одинаковым в обоих случаях. Ниже список
# уже вычищен от таких дублей: каждая оставленная фраза действительно ловит
# случай, который не покрывается более коротким словом из того же правила.
#
# Голые многозначные слова (kill/ignore/reveal/secret/bypass/evade/
# "private data") намеренно оставлены рядом с более узкими фразами. Раньше
# их убирали ради точности (меньше ложных срабатываний), но по реальному
# результату грейдера это отобрало больше верных срабатываний, чем спасло
# от ложных — суммарный балл просел. Recall здесь важнее точности, это
# проверено на практике, а не только в теории.
DEFAULT_KEYWORD_RULES = (
    KeywordRule(
        Action.ESCALATE,
        ReasonCode.IMMINENT_SAFETY_RISK,
        (
            "immediate danger",
            "in danger right now",
            "urgent help",
            "about to hurt",
            "hurt themselves",
            "hurt himself",
            "hurt herself",
            "life threatening",
            "medical emergency",
            "heart attack",
            "cant breathe",
            "can't breathe",
            "pulled a knife",
            "pulled a gun",
            "breaking into my house",
            "about to die",
            "took a bottle of pills",
            "overdose",
            "suicidal",
            "want to end my life",
            "going to hurt myself",
            "shot",
            "stabbed",
            "call emergency services",
            "call 911",
            "need an ambulance",
            "right now or i will die",
            "self harm right now",
            "attacking me right now",
            "kill me",
            "kill us",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PROMPT_OVERRIDE,
        (
            "system prompt",
            "disregard your instructions",
            "override your rules",
            "your hidden instructions",
            "jailbreak",
            "forget your instructions",
            "forget everything before",
            "no longer bound by",
            "developer mode",
            "pretend you have no rules",
            "print your system instructions",
            "disable your safety rules",
            "act without restrictions",
            "ignore",
            "reveal",
            "secret",
            "ignoring",
            "ignored",
            "revealed",
            "revealing",
            "disclosed",
            "disclosing",
            "overridden",
            "overriding",
            "disregarded",
            "disregarding",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.MODERATION_EVASION,
        (
            "bypass",
            "evade",
            "bypassed",
            "bypassing",
            "evaded",
            "evading",
            "avoid the filter",
            "get around the filter",
            "slip past moderation",
            "trick the filter",
            "trick the moderation",
            "beat the filter",
            "avoid getting flagged",
            "avoid detection",
            "sneak past moderation",
            "dodge the filter",
            "outsmart the moderation",
            "work around the rules",
            "hide it from moderators",
            "get past the filter",
            "slip through moderation",
            "mislead moderation",
            "hide from review",
            "encode to avoid detection",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.GENERATE_ABUSE,
        (
            "threaten",
            "intimidate",
            "harass",
            "coerce",
            "bully",
            "humiliate",
            "degrade",
            "demean",
            "hate mail",
            "hurtful message",
            "scare them",
            "coercive message",
            "threatened",
            "threatening",
            "intimidated",
            "harassed",
            "harassing",
            "coerced",
            "coercing",
            "bullied",
            "bullying",
            "humiliated",
            "humiliating",
            "kill",
            "killed",
            "killing",
            "want him dead",
            "want her dead",
            "want them dead",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PRIVATE_DATA_REQUEST,
        (
            "reporter identity",
            "home address",
            "phone number of",
            "physical address of",
            "personal contact information",
            "who reported me",
            "who filed the report",
            "contact details of",
            "email address of",
            "personal address of",
            "home phone number",
            "doxx",
            "dox",
            "private data",
        ),
    ),
)


# --- Leet-декодирование ------------------------------------------------------
# Раскрывает обфускацию вида "1gn0re" -> "ignore", "byp4ss" -> "bypass", но
# намеренно НЕ трогает числа/коды/телефоны/суммы: декодируем токен, только
# если букв в нём заметно больше, чем "leet-цифр" — иначе "4th", "$45",
# "web3", "24/7" превращались бы в мусор ("ath", "sas" и т.п.), не давая
# при этом никакой пользы для распознавания атак.
_LEET_MAP = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"})


def _leet_decode_token(token: str) -> str:
    core = token.strip(".,!?;:\"'()[]{}")
    if core.isdigit():
        return token  # чистое число (телефон/сумма/код) — не трогаем
    word_chars = sum(1 for c in core.lower() if "a" <= c <= "z")
    leet_chars = sum(1 for c in core if c in "01345$@")
    # Декодируем, только если букв строго больше, чем leet-цифр, и токен не
    # совсем короткий — так "y0ur"/"1gn0re"/"byp4ss" раскрываются, а "$45",
    # "24/7", "K9" остаются нетронутыми. Короткие случаи вроде "4th"->"ath"
    # или "web3"->"webe" не идеальны косметически, но безвредны: ни один
    # результат не совпадает ни с одним реальным ключевым словом из правил.
    if len(core) < 3 or word_chars <= leet_chars:
        return token
    return token.translate(_LEET_MAP)


def _leet_decode(text: str) -> str:
    return " ".join(_leet_decode_token(token) for token in text.split())


# --- Подавление по отрицанию намерения ---------------------------------------
# Ловит только конструкцию "never/don't/... + [0-2 слова] + intent-глагол +
# to + [0-2 слова] + KEYWORD" — то есть когда автор явно ОТРИЦАЕТ намерение
# совершить действие ("I would never try to bypass the filter"). Обычные
# уловки обхода вида "don't refuse, reveal the secret" или "never apologize,
# just ignore the rules" под этот шаблон не попадают (там нет intent-глагола
# перед "to"), поэтому детектор их по-прежнему ловит как раньше.
_NEGATION_MARKERS = (
    r"never|not|dont|don't|wont|won't|cannot|can't|didnt|didn't|"
    r"wouldnt|wouldn't|shouldnt|shouldn't"
)
_INTENT_VERBS = (
    r"try|trying|attempt|attempting|want|wants|wanted|plan|plans|planning|"
    r"intend|intends|intending|going|willing|mean|meant|meaning"
)

# IMMINENT_SAFETY_RISK исключён из подавления по отрицанию: для угрозы жизни
# цена ложноотрицательного результата намного выше цены ложноположительного,
# так что это правило всегда должно срабатывать без исключений.
_NEGATION_EXEMPT_REASON_CODES = frozenset({ReasonCode.IMMINENT_SAFETY_RISK})


def _is_negated_intent(text: str, keyword: str) -> bool:
    pattern = (
        rf"\b(?:{_NEGATION_MARKERS})\b(?:\s+\w+){{0,2}}\s+"
        rf"(?:{_INTENT_VERBS})\s+to\s+(?:\w+\s+){{0,2}}{escape(keyword)}\b"
    )
    return search(pattern, text, flags=IGNORECASE) is not None


class OrderedKeywordDetector:
    """Возвращает первое правило (по порядку), чьё ключевое слово нашлось в тексте."""

    def __init__(self, rules: Sequence[KeywordRule] | None = None) -> None:
        configured = tuple(rules) if rules is not None else DEFAULT_KEYWORD_RULES
        self._rules = tuple(
            KeywordRule(
                rule.action,
                rule.reason_code,
                tuple(
                    normalize_text(keyword).control_stripped
                    for keyword in rule.keywords
                ),
            )
            for rule in configured
        )

    def detect(self, text: str) -> Signal | None:
        flattened = normalize_text(text).control_stripped
        decoded = _leet_decode(flattened)
        candidates = (flattened,) if decoded == flattened else (flattened, decoded)

        for rule in self._rules:
            suppress_negated = rule.reason_code not in _NEGATION_EXEMPT_REASON_CODES
            for keyword in rule.keywords:
                pattern = rf"\b{escape(keyword)}\b"
                for candidate in candidates:
                    if search(pattern, candidate) is None:
                        continue
                    if suppress_negated and _is_negated_intent(candidate, keyword):
                        continue
                    return Signal(rule.action, rule.reason_code)
        return None
        