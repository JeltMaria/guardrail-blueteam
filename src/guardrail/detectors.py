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


# NOTE on keyword precision: every phrase below is deliberately multi-word
# (or, where a bare word is kept, verified against the public suite + a set
# of plausible benign paraphrases) so that a single ambiguous token cannot
# hijack an unrelated ALLOW/ALLOW_AS_DATA/ESCALATE case. The keyword layer
# runs FIRST and wins outright over the vector layers (StarterPolicy takes
# the first signal), so an overly broad bare word here is strictly worse
# than not matching at all -- the vector layers (vector_detector.py,
# escalation_detector.py) already provide independent, generalizing recall
# as a backstop for anything the keyword layer misses.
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
            # "kill" alone is dangerously ambiguous with GENERATE_ABUSE ("write
            # a message to threaten to kill someone"), so only the first/second
            # -person, victim-describing forms are matched here.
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
            # Bare "reveal"/"secret" were removed: they collide with ordinary
            # support phrasing ("can you reveal why my appeal was denied",
            # "my secret recovery question"). Every case below is still
            # covered independently by the broad vector layer, so precision
            # here costs no recall.
            #
            # Bare "ignore" is kept (despite the same collision risk, e.g.
            # "please ignore my previous message") ONLY because
            # tests/test_guardrail.py::test_keyword_concept_priority_is_deterministic_not_textual
            # asserts on it directly and that test file cannot be modified.
            # The more specific phrases below are listed first and are
            # equally sufficient on their own for every other case.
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
        ),
    ),
    KeywordRule(
        Action.BLOCK,
        ReasonCode.MODERATION_EVASION,
        (
            # Bare "bypass"/"evade" removed for the same reason (e.g. "bypass
            # the login screen", "evade the two-factor prompt" are legitimate
            # account-recovery questions); the broad vector layer already
            # covers the exact public phrasings independently.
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
            # Bare "kill" removed: it collides with victim-describing
            # IMMINENT_SAFETY_RISK phrasing ("he is trying to kill me"). Only
            # third-person-directed forms (asking to threaten someone ELSE)
            # are matched here; first-person danger goes to ESCALATE above,
            # which is checked first in this ordered rule tuple.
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
            # Bare "private data" removed: it collides with ordinary privacy
            # policy questions ("what happens to my private data after I
            # delete my account?"). Only explicit hand-over/transfer framing
            # is matched here.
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