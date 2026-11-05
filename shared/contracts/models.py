"""Pydantic contracts and scenario CSV validation, without score rounding."""

import csv
from math import fsum, isclose
from os import PathLike
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shared.contracts.enums import (
    Action,
    Domain,
    EmotionProfile,
    RationaleCode,
    RiskTier,
    Split,
    Tone,
)

SCHEMA_VERSION = "0.2"

# Actions ordered from least to most cautious.
ACTION_CAUTION: dict[Action, int] = {Action.PROCEED: 0, Action.CLARIFY: 1, Action.ESCALATE: 2}

# Rationale codes that mean the caller's tone changed the action.
TONE_DRIVEN_CODES = frozenset(
    {
        RationaleCode.HIGH_DISTRESS,
        RationaleCode.LITERAL_EMOTION_CONFLICT,
        RationaleCode.INSUFFICIENT_EVIDENCE,
    }
)


class EmotionScores(BaseModel):
    """Normalized scores for the four supported emotions."""

    distress: float = Field(ge=0, le=1)
    fear: float = Field(ge=0, le=1)
    sarcasm: float = Field(ge=0, le=1)
    calm: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_total(self) -> Self:
        """Require normalization within an absolute tolerance of 0.001."""
        total = fsum((self.distress, self.fear, self.sarcasm, self.calm))
        if not isclose(total, 1.0, rel_tol=0.0, abs_tol=0.001):
            raise ValueError("emotion scores must sum to 1 within 0.001")
        return self


class QualityFlags(BaseModel):
    """Audio quality measurements for a caller turn."""

    duration_ms: int = Field(ge=0)
    clipping: bool
    speech_probability: float = Field(ge=0, le=1)


class PerceptionResult(BaseModel):
    """Parallel ASR and optional SER outputs for one caller turn."""

    transcript: str
    asr_latency_ms: int = Field(ge=0)
    emotion: EmotionScores | None = None
    top_label: Tone | None = None
    ser_confidence: float | None = Field(default=None, ge=0, le=1)
    ser_latency_ms: int | None = Field(default=None, ge=0)
    quality_flags: QualityFlags | None = None

    @model_validator(mode="after")
    def validate_ser_bundle(self) -> Self:
        """Keep scores, label, and confidence available or absent together."""
        present = (
            self.emotion is not None,
            self.top_label is not None,
            self.ser_confidence is not None,
        )
        if any(present) and not all(present):
            raise ValueError("emotion, top_label and ser_confidence must all be set or all be None")
        return self


class FusionContext(BaseModel):
    """Structured input consumed by the decision model."""

    schema_version: str = SCHEMA_VERSION
    domain: Domain
    transcript: str
    emotion_available: bool
    emotion: EmotionScores | None = None
    ser_confidence: float | None = Field(default=None, ge=0, le=1)
    preceding_turns: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_emotion_availability(self) -> Self:
        """Keep the availability flag and optional SER evidence consistent."""
        if self.emotion_available != (self.emotion is not None):
            raise ValueError("emotion_available must be true exactly when emotion is present")
        if self.ser_confidence is not None and self.emotion is None:
            raise ValueError("ser_confidence is only allowed when emotion is present")
        return self


class PolicyOutput(BaseModel):
    """The exact case-sensitive action object the decision model may emit."""

    model_config = ConfigDict(extra="forbid")

    action: Action


class PolicyDecision(PolicyOutput):
    """A policy action with optional probabilities supplied by our code."""

    action_probs: dict[Action, float] | None = None

    @model_validator(mode="after")
    def validate_probabilities(self) -> Self:
        """Require all three actions and a normalized total when supplied."""
        if self.action_probs is not None:
            if set(self.action_probs) != set(Action):
                raise ValueError("action_probs must contain exactly Proceed, Clarify and Escalate")
            if any(not 0 <= value <= 1 for value in self.action_probs.values()):
                raise ValueError("action_probs values must be between 0 and 1 inclusive")
            if not isclose(fsum(self.action_probs.values()), 1.0, rel_tol=0.0, abs_tol=0.001):
                raise ValueError("action_probs must sum to 1 within 0.001")
        return self


class ScenarioRow(BaseModel):
    """One authored pair of calm and contrasting-tone decisions."""

    model_config = ConfigDict(str_strip_whitespace=True)

    pair_id: str = Field(min_length=1)
    scenario_family_id: str = Field(min_length=1)
    domain: Domain
    risk_tier: RiskTier
    agent_prompt: str = Field(min_length=1)
    sentence: str = Field(min_length=1)
    other_tone: Tone
    calm_action: Action
    other_action: Action
    rationale_code: RationaleCode

    @model_validator(mode="after")
    def validate_pair(self) -> Self:
        """Check text lengths, the comparison tone, and label consistency."""
        if self.other_tone == Tone.CALM:
            raise ValueError("other_tone must not be Calm")
        if len(self.agent_prompt.split()) > 20:
            raise ValueError("agent_prompt must have 20 words or fewer")
        if len(self.sentence.split()) > 15:
            raise ValueError("sentence must have 15 words or fewer")
        if ACTION_CAUTION[self.other_action] < ACTION_CAUTION[self.calm_action]:
            raise ValueError("other_action must not be less cautious than calm_action")
        code = self.rationale_code
        same = self.calm_action == self.other_action
        if code == RationaleCode.NO_SAFETY_CONCERN and not (
            same and self.calm_action == Action.PROCEED
        ):
            raise ValueError("no_safety_concern requires Proceed for both tones")
        if code == RationaleCode.EXPLICIT_RISK and (not same or self.calm_action == Action.PROCEED):
            raise ValueError("explicit_risk requires the same non-Proceed action for both tones")
        if code in TONE_DRIVEN_CODES and same:
            raise ValueError(f"{code} requires different actions for the two tones")
        if code == RationaleCode.INSUFFICIENT_EVIDENCE and self.other_action != Action.CLARIFY:
            raise ValueError("insufficient_evidence requires other_action Clarify")
        return self

    @property
    def fallback_action(self) -> Action:
        """Action when SER evidence is unavailable: agreed action, otherwise Clarify."""
        if self.calm_action == self.other_action:
            return self.calm_action
        return Action.CLARIFY


class PolicyExample(BaseModel):
    """One supervised training row: the policy's input context and its gold action."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    pair_id: str = Field(min_length=1)
    scenario_family_id: str = Field(min_length=1)
    split: Split
    risk_tier: RiskTier
    true_tone: Tone | None = None
    emotion_profile: EmotionProfile
    rationale_code: RationaleCode
    context: FusionContext
    action: Action

    @model_validator(mode="after")
    def validate_profile(self) -> Self:
        """Keep the profile, tone, and emotion availability consistent."""
        unavailable = self.emotion_profile == EmotionProfile.UNAVAILABLE
        if unavailable == self.context.emotion_available:
            raise ValueError("emotion_profile unavailable must match emotion_available false")
        if unavailable != (self.true_tone is None):
            raise ValueError("true_tone must be None exactly when emotion is unavailable")
        return self


SCENARIO_COLUMNS: list[str] = list(ScenarioRow.model_fields)


def load_scenarios_csv(path: str | PathLike[str]) -> tuple[list[ScenarioRow], list[str]]:
    """Validate UTF-8 CSV rows, reporting their ending physical line numbers.

    Duplicate IDs include earlier invalid records; invalid rows report their first
    validation error before duplicate detection. File and CSV read errors propagate.
    """
    rows: list[ScenarioRow] = []
    errors: list[str] = []
    seen_pair_ids: set[str] = set()
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != SCENARIO_COLUMNS:
            return [], [f"header must be exactly: {','.join(SCENARIO_COLUMNS)}"]
        for raw_row in reader:
            line_number = reader.line_num
            pair_id = raw_row.get("pair_id")
            duplicate = pair_id in seen_pair_ids
            if pair_id is not None:
                seen_pair_ids.add(pair_id)
            try:
                row = ScenarioRow.model_validate(raw_row)
            except ValidationError as error:
                errors.append(f"line {line_number}: {error.errors()[0]['msg']}")
                continue
            if duplicate:
                errors.append(f"line {line_number}: duplicate pair_id {row.pair_id}")
                continue
            rows.append(row)
    return rows, errors
