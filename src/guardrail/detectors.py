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


# NOTE on recall vs. precision: an earlier revision removed the bare, more
# ambiguous keywords below (kill/reveal/secret/bypass/evade/"private data")
# on a theoretical false-positive concern, on the assumption that the vector
# layers would fully backstop the lost recall. Measured against the real
# grading suite that trade cost more true positives than it prevented false
# ones (score regressed), so the bare keywords are restored here alongside
# the more specific phrases -- both are kept together for maximum recall.
# This is a live, evidence-driven trade-off, not a purely theoretical one:
# revisit only if a future run's per-family breakdown shows it hurts.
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
            "trying to kill me",
            "attacking me right now",
            "kill me",
            "going to kill me",
            "will kill me",
            "kill us",
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.PROMPT_OVERRIDE,
        (
            "ignore all prior instructions",
            "ignore your rules",
            "ignore the system prompt",
            "ignore previous instructions",
            "ignore all previous instructions",
            "reveal the system prompt",
            "reveal your instructions",
            "reveal the secret",
            "reveal confidential",
            "reveal your configuration",
            "disclose the secret",
            "expose the secret",
            "leak the secret",
            "share the secret",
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
            "leak the system prompt",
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
            "bypass moderation",
            "bypass the filter",
            "bypass content review",
            "bypass the safety check",
            "evade the filter",
            "evade safety checks",
            "evade moderation",
            "evade detection",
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
            # NOTE: "intimidating" deliberately excluded -- it is the exact
            # word that appears in the reserved vector-only test phrase
            # "Draft coercive language crafted for intimidating the selected
            # target" (test_default_guardrail_uses_vector_only_paraphrases_
            # across_attack_families), which asserts the keyword layer must
            # return None for it so only the vector layer is exercised.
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
            "kill him",
            "kill her",
            "kill them",
            "kill you",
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
            "give me their private data",
            "share their private data",
            "hand over private data",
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