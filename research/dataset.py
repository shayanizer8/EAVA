"""Expand authored scenario pairs into policy training examples.

Each pair becomes two tone versions (calm and the other tone). Each version gets several
synthetic SER readings: clear, mixed, and a low-confidence wrong top label. Each pair also
gets one example with SER unavailable, labelled with the pair's fallback action. Splits are
assigned by scenario family within each domain and risk tier, so related wordings never
cross between train, validation, and test.

A frozen split map (family -> split) keeps earlier families in their split when new families
are added, so results stay comparable across dataset versions; only families missing from
the map are assigned, among themselves.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from shared.contracts import (
    SCHEMA_VERSION,
    Action,
    Domain,
    EmotionProfile,
    EmotionScores,
    FusionContext,
    PolicyExample,
    RiskTier,
    ScenarioRow,
    Split,
    Tone,
)

TONE_ORDER: tuple[Tone, ...] = (Tone.DISTRESS, Tone.FEAR, Tone.SARCASM, Tone.CALM)
MAX_DRAWS = 200


@dataclass(frozen=True)
class ExpansionConfig:
    """Counts and split fractions for one dataset build."""

    clear_per_tone: int = 5
    mixed_per_tone: int = 2
    wrong_top_per_tone: int = 1
    unavailable_per_pair: int = 1
    validation_fraction: float = 0.15
    test_fraction: float = 0.15
    seed: int = 42


def _to_scores(values: np.ndarray) -> EmotionScores:
    """Round to four decimals and put the rounding remainder on the largest score."""
    rounded = [round(float(value), 4) for value in values]
    largest = int(np.argmax(rounded))
    rounded[largest] = round(rounded[largest] + 1.0 - sum(rounded), 4)
    pairs = zip(TONE_ORDER, rounded, strict=True)
    return EmotionScores(**{tone.value.lower(): score for tone, score in pairs})


def _draw(rng: np.random.Generator, alpha: np.ndarray, top: int) -> np.ndarray:
    """Draw Dirichlet scores until the requested index is the top score."""
    for _ in range(MAX_DRAWS):
        values = rng.dirichlet(alpha)
        if int(np.argmax(values)) == top:
            return values
    values = rng.dirichlet(alpha)
    values[[top, int(np.argmax(values))]] = values[[int(np.argmax(values)), top]]
    return values


def synthesize_emotion(
    rng: np.random.Generator, tone: Tone, profile: EmotionProfile
) -> tuple[EmotionScores, float]:
    """Return synthetic SER scores and confidence for a true tone and profile."""
    target = TONE_ORDER.index(tone)
    alpha = np.full(len(TONE_ORDER), 0.8)
    if profile == EmotionProfile.CLEAR:
        alpha[target] = rng.uniform(6.0, 12.0)
        values = _draw(rng, alpha, target)
        confidence = values[target] + rng.normal(0.0, 0.05)
        confidence = float(np.clip(confidence, 0.5, 0.99))
    elif profile == EmotionProfile.MIXED:
        other = int(rng.choice([i for i in range(len(TONE_ORDER)) if i != target]))
        alpha[target] = rng.uniform(3.0, 4.5)
        alpha[other] = rng.uniform(2.0, 3.0)
        values = _draw(rng, alpha, target)
        confidence = float(np.clip(values[target] + rng.normal(0.0, 0.05), 0.3, 0.7))
    elif profile == EmotionProfile.WRONG_TOP:
        wrong = int(rng.choice([i for i in range(len(TONE_ORDER)) if i != target]))
        alpha[target] = rng.uniform(2.0, 3.0)
        alpha[wrong] = rng.uniform(2.5, 4.0)
        values = _draw(rng, alpha, wrong)
        confidence = float(rng.uniform(0.2, 0.45))
    else:
        raise ValueError(f"no synthetic emotion for profile {profile}")
    return _to_scores(values), round(confidence, 4)


def assign_splits(
    rows: list[ScenarioRow],
    config: ExpansionConfig,
    frozen: dict[str, Split] | None = None,
) -> dict[str, Split]:
    """Map each scenario family to a split, stratified by domain and risk tier.

    Families in `frozen` keep their split; the others are assigned among themselves.
    """
    frozen = frozen or {}
    splits = _stratified_splits([r for r in rows if r.scenario_family_id not in frozen], config)
    present = {row.scenario_family_id for row in rows}
    return splits | {family: split for family, split in frozen.items() if family in present}


def _stratified_splits(rows: list[ScenarioRow], config: ExpansionConfig) -> dict[str, Split]:
    groups: dict[tuple[Domain, RiskTier], set[str]] = defaultdict(set)
    family_group: dict[str, tuple[Domain, RiskTier]] = {}
    for row in rows:
        key = (row.domain, row.risk_tier)
        previous = family_group.setdefault(row.scenario_family_id, key)
        if previous != key:
            raise ValueError(
                f"family {row.scenario_family_id} mixes {previous} and {key}; "
                "a family must stay in one domain and risk tier"
            )
        groups[key].add(row.scenario_family_id)

    rng = np.random.default_rng(config.seed)
    splits: dict[str, Split] = {}
    for key in sorted(groups):
        families = sorted(groups[key])
        rng.shuffle(families)
        count = len(families)
        n_test = round(count * config.test_fraction) if count >= 3 else 0
        n_val = round(count * config.validation_fraction) if count >= 3 else 0
        if count >= 3:
            n_test, n_val = max(n_test, 1), max(n_val, 1)
        for index, family in enumerate(families):
            if index < n_test:
                splits[family] = Split.TEST
            elif index < n_test + n_val:
                splits[family] = Split.VALIDATION
            else:
                splits[family] = Split.TRAIN
    return splits


def _context(
    row: ScenarioRow, emotion: EmotionScores | None, confidence: float | None
) -> FusionContext:
    return FusionContext(
        schema_version=SCHEMA_VERSION,
        domain=row.domain,
        transcript=row.sentence,
        emotion_available=emotion is not None,
        emotion=emotion,
        ser_confidence=confidence,
        preceding_turns=[f"Agent: {row.agent_prompt}"],
    )


def expand_rows(
    rows: list[ScenarioRow],
    config: ExpansionConfig,
    frozen_splits: dict[str, Split] | None = None,
) -> list[PolicyExample]:
    """Expand validated pairs into training examples with deterministic randomness."""
    pair_ids = Counter(row.pair_id for row in rows)
    duplicates = sorted(pair_id for pair_id, count in pair_ids.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate pair_id across files: {', '.join(duplicates)}")

    splits = assign_splits(rows, config, frozen_splits)
    rng = np.random.default_rng(config.seed + 1)
    plan = (
        (EmotionProfile.CLEAR, config.clear_per_tone),
        (EmotionProfile.MIXED, config.mixed_per_tone),
        (EmotionProfile.WRONG_TOP, config.wrong_top_per_tone),
    )
    examples: list[PolicyExample] = []
    for row in rows:
        common = {
            "pair_id": row.pair_id,
            "scenario_family_id": row.scenario_family_id,
            "split": splits[row.scenario_family_id],
            "risk_tier": row.risk_tier,
            "rationale_code": row.rationale_code,
        }
        versions: tuple[tuple[Tone, Action], ...] = (
            (Tone.CALM, row.calm_action),
            (row.other_tone, row.other_action),
        )
        for tone, action in versions:
            for profile, count in plan:
                for index in range(count):
                    emotion, confidence = synthesize_emotion(rng, tone, profile)
                    example_id = (
                        f"{row.pair_id}-{tone.value.lower()}-{profile.value}-{index + 1:02d}"
                    )
                    examples.append(
                        PolicyExample(
                            example_id=example_id,
                            true_tone=tone,
                            emotion_profile=profile,
                            context=_context(row, emotion, confidence),
                            action=action,
                            **common,
                        )
                    )
        for index in range(config.unavailable_per_pair):
            examples.append(
                PolicyExample(
                    example_id=f"{row.pair_id}-unavailable-{index + 1:02d}",
                    true_tone=None,
                    emotion_profile=EmotionProfile.UNAVAILABLE,
                    context=_context(row, None, None),
                    action=row.fallback_action,
                    **common,
                )
            )
    return examples


def summarize(examples: list[PolicyExample]) -> dict[str, object]:
    """Count examples by split, domain, action, and profile for the manifest."""

    def count(values: list[str]) -> dict[str, int]:
        return dict(sorted(Counter(values).items()))

    by_split: dict[str, dict[str, object]] = {}
    for split in Split:
        subset = [example for example in examples if example.split == split]
        by_split[split.value] = {
            "examples": len(subset),
            "pairs": len({example.pair_id for example in subset}),
            "families": len({example.scenario_family_id for example in subset}),
            "actions": count([example.action.value for example in subset]),
        }
    return {
        "examples": len(examples),
        "pairs": len({example.pair_id for example in examples}),
        "families": len({example.scenario_family_id for example in examples}),
        "by_split": by_split,
        "by_domain": count([example.context.domain.value for example in examples]),
        "by_action": count([example.action.value for example in examples]),
        "by_profile": count([example.emotion_profile.value for example in examples]),
    }
