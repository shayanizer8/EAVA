"""Stable string values used verbatim by services and scenario CSV files."""

# The contract requires (str, Enum), so preserve those bases instead of using StrEnum.
# ruff: noqa: UP042

from enum import Enum


class Domain(str, Enum):
    """Supported caller scenario domains."""

    WELFARE_CHECK = "WelfareCheck"
    SUSPICIOUS_TRANSACTION = "SuspiciousTransaction"


class RiskTier(str, Enum):
    """Scenario risk levels."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Tone(str, Enum):
    """Canonical speech emotion labels."""

    CALM = "Calm"
    DISTRESS = "Distress"
    FEAR = "Fear"
    SARCASM = "Sarcasm"


class Action(str, Enum):
    """The decision model's allowed actions."""

    PROCEED = "Proceed"
    CLARIFY = "Clarify"
    ESCALATE = "Escalate"


class RationaleCode(str, Enum):
    """Stable reasons recorded while authoring scenarios."""

    NO_SAFETY_CONCERN = "no_safety_concern"
    HIGH_DISTRESS = "high_distress"
    LITERAL_EMOTION_CONFLICT = "literal_emotion_conflict"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
