"""Stable string values used verbatim by services and scenario CSV files."""

from enum import StrEnum


class Domain(StrEnum):
    """Supported caller scenario domains."""

    WELFARE_CHECK = "WelfareCheck"
    SUSPICIOUS_TRANSACTION = "SuspiciousTransaction"


class RiskTier(StrEnum):
    """Scenario risk levels."""

    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class Tone(StrEnum):
    """Canonical speech emotion labels."""

    CALM = "Calm"
    DISTRESS = "Distress"
    FEAR = "Fear"
    SARCASM = "Sarcasm"


class Action(StrEnum):
    """The decision model's allowed actions."""

    PROCEED = "Proceed"
    CLARIFY = "Clarify"
    ESCALATE = "Escalate"


class RationaleCode(StrEnum):
    """Stable reasons recorded while authoring scenarios."""

    NO_SAFETY_CONCERN = "no_safety_concern"
    HIGH_DISTRESS = "high_distress"
    LITERAL_EMOTION_CONFLICT = "literal_emotion_conflict"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
