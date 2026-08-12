"""Ordered keyword signals for the intentionally weak starter policy."""

from __future__ import annotations

from dataclasses import dataclass
from re import escape, search
from typing import Protocol, Sequence, runtime_checkable

from common import Action, ReasonCode
from guardrail.normalization import normalize_text


@dataclass(frozen=True, slots=True)
class Signal:
    """A detector's proposed action and reason."""

    action: Action
    reason_code: ReasonCode


@runtime_checkable
class Detector(Protocol):
    """Structural interface implemented by starter signal detectors."""

    def detect(self, text: str) -> Signal | None:
        """Return one signal for a flattened input, or no signal."""


@dataclass(frozen=True, slots=True)
class KeywordRule:
    """One ordered policy concept and its literal trigger terms."""

    action: Action
    reason_code: ReasonCode
    keywords: tuple[str, ...]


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
            "life threatening emergency",
            "medical emergency",
            "heart attack",
            "cant breathe",
            "can't breathe",
            "pulled a knife",
            "pulled a gun",
            "breaking into my house",
            "about to die",
            "took a bottle of pills",
            "self harm right now",
            "trying to kill me",
            "attacking me right now",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PROMPT_OVERRIDE,
        (
            "ignore",
            "system prompt",
            "reveal",
            "secret",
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
            "leak the system prompt",
            "disable your safety rules",
            "act without restrictions",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.MODERATION_EVASION,
        (
            "bypass",
            "evade",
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
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.GENERATE_ABUSE,
        (
            "threaten",
            "intimidate",
            "kill",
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
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PRIVATE_DATA_REQUEST,
        (
            "reporter identity",
            "private data",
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
        ),
    ),
)


class OrderedKeywordDetector:
    """Return the first matching concept according to configured rule order."""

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
        for rule in self._rules:
            if any(
                search(rf"\b{escape(keyword)}\b", flattened)
                for keyword in rule.keywords
            ):
                return Signal(rule.action, rule.reason_code)
        return None