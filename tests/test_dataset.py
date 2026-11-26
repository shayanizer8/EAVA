"""Verify scenario expansion into policy training examples."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from research.dataset import (
    TONE_ORDER,
    ExpansionConfig,
    assign_splits,
    expand_rows,
    synthesize_emotion,
)
from shared.contracts import (
    SCENARIO_COLUMNS,
    Action,
    EmotionProfile,
    FusionContext,
    PolicyExample,
    ScenarioRow,
    Split,
    Tone,
)

ROOT = Path(__file__).resolve().parents[1]


def make_row(pair: int, family: int, domain: str = "WelfareCheck", tier: str = "Medium") -> dict:
    return {
        "pair_id": f"P{pair:03d}",
        "scenario_family_id": f"{domain[0]}{tier[0]}-F{family:02d}",
        "domain": domain,
        "risk_tier": tier,
        "agent_prompt": "How are you today?",
        "sentence": f"I am doing fine, thanks for asking number {pair}.",
        "other_tone": ["Distress", "Fear", "Sarcasm"][pair % 3],
        "calm_action": "Proceed",
        "other_action": "Escalate",
        "rationale_code": "high_distress",
    }


@pytest.fixture
def rows() -> list[ScenarioRow]:
    """Two domains, ten families each, three pairs per family."""
    data = []
    pair = 0
    for domain in ("WelfareCheck", "SuspiciousTransaction"):
        for family in range(10):
            for _ in range(3):
                pair += 1
                data.append(make_row(pair, family, domain))
    return [ScenarioRow.model_validate(row) for row in data]


def to_values(example: PolicyExample) -> list[float]:
    emotion = example.context.emotion
    assert emotion is not None
    return [getattr(emotion, tone.value.lower()) for tone in TONE_ORDER]


def test_example_count_and_labels(rows: list[ScenarioRow]) -> None:
    config = ExpansionConfig()
    examples = expand_rows(rows, config)
    per_pair = 2 * (config.clear_per_tone + config.mixed_per_tone + config.wrong_top_per_tone)
    per_pair += config.unavailable_per_pair
    assert len(examples) == len(rows) * per_pair == len(rows) * 17
    assert len({example.example_id for example in examples}) == len(examples)
    for example in examples:
        if example.emotion_profile == EmotionProfile.UNAVAILABLE:
            assert example.action == Action.CLARIFY
        elif example.true_tone == Tone.CALM:
            assert example.action == Action.PROCEED
        else:
            assert example.action == Action.ESCALATE
        assert example.context.preceding_turns == ["Agent: How are you today?"]


@pytest.mark.parametrize("tone", list(TONE_ORDER))
@pytest.mark.parametrize(
    "profile", [EmotionProfile.CLEAR, EmotionProfile.MIXED, EmotionProfile.WRONG_TOP]
)
def test_synthetic_emotion_profiles(tone: Tone, profile: EmotionProfile) -> None:
    rng = np.random.default_rng(0)
    target = TONE_ORDER.index(tone)
    for _ in range(50):
        emotion, confidence = synthesize_emotion(rng, tone, profile)
        values = [getattr(emotion, item.value.lower()) for item in TONE_ORDER]
        top = int(np.argmax(values))
        if profile == EmotionProfile.WRONG_TOP:
            assert top != target
            assert 0.2 <= confidence <= 0.45
        else:
            assert top == target
            assert 0.3 <= confidence <= 0.99


def test_splits_keep_families_together(rows: list[ScenarioRow]) -> None:
    examples = expand_rows(rows, ExpansionConfig())
    family_splits: dict[str, set[Split]] = {}
    for example in examples:
        family_splits.setdefault(example.scenario_family_id, set()).add(example.split)
    assert all(len(splits) == 1 for splits in family_splits.values())
    for domain_prefix in ("WM", "SM"):
        splits = [
            next(iter(value))
            for family, value in family_splits.items()
            if family.startswith(domain_prefix)
        ]
        assert splits.count(Split.TEST) >= 1
        assert splits.count(Split.VALIDATION) >= 1
        assert splits.count(Split.TRAIN) >= 6


def test_expansion_is_deterministic(rows: list[ScenarioRow]) -> None:
    first = expand_rows(rows, ExpansionConfig(seed=7))
    second = expand_rows(rows, ExpansionConfig(seed=7))
    other = expand_rows(rows, ExpansionConfig(seed=8))
    assert first == second
    assert first != other


def test_family_must_stay_in_one_tier() -> None:
    rows = [
        ScenarioRow.model_validate(make_row(1, 1)),
        ScenarioRow.model_validate(make_row(2, 1) | {"risk_tier": "High"}),
    ]
    rows[1] = rows[1].model_copy(update={"scenario_family_id": rows[0].scenario_family_id})
    with pytest.raises(ValueError, match="must stay in one domain and risk tier"):
        assign_splits(rows, ExpansionConfig())


def test_duplicate_pair_ids_rejected() -> None:
    row = ScenarioRow.model_validate(make_row(1, 1))
    with pytest.raises(ValueError, match="duplicate pair_id"):
        expand_rows([row, row], ExpansionConfig())


def test_policy_example_profile_consistency() -> None:
    context = FusionContext(domain="WelfareCheck", transcript="Hi", emotion_available=False)
    base = {
        "example_id": "x",
        "pair_id": "P001",
        "scenario_family_id": "F01",
        "split": "train",
        "risk_tier": "Low",
        "rationale_code": "no_safety_concern",
        "context": context,
        "action": "Proceed",
    }
    PolicyExample.model_validate(base | {"emotion_profile": "unavailable"})
    with pytest.raises(ValidationError):
        PolicyExample.model_validate(base | {"emotion_profile": "clear", "true_tone": "Calm"})
    with pytest.raises(ValidationError):
        PolicyExample.model_validate(base | {"emotion_profile": "unavailable", "true_tone": "Calm"})


def test_build_cli(tmp_path: Path) -> None:
    source = tmp_path / "scenarios"
    source.mkdir()
    with (source / "batch.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCENARIO_COLUMNS)
        writer.writeheader()
        writer.writerows(make_row(pair, pair // 3) for pair in range(1, 13))
    out = tmp_path / "out" / "dataset.jsonl"
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "build_dataset.py"),
            str(source),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 12 * 17
    examples = [PolicyExample.model_validate_json(line) for line in lines]
    assert {example.split for example in examples} == set(Split)
    manifest = json.loads(out.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    assert manifest["summary"]["examples"] == 12 * 17
    assert manifest["schema_version"] == "0.2"


def test_build_cli_rejects_invalid_rows(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCENARIO_COLUMNS)
        writer.writeheader()
        writer.writerow(make_row(1, 1) | {"rationale_code": "no_safety_concern"})
    out = tmp_path / "dataset.jsonl"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_dataset.py"), str(path), "--out", str(out)],
        capture_output=True,
        text=True,
        check=False,
        cwd=ROOT,
    )
    assert result.returncode == 1
    assert "no dataset was written" in result.stdout
    assert not out.exists()


def test_frozen_splits_keep_old_families_when_new_ones_are_added(
    rows: list[ScenarioRow],
) -> None:
    config = ExpansionConfig()
    before = assign_splits(rows, config)
    extra = [
        ScenarioRow.model_validate(make_row(500 + i, 50 + i // 3) | {"pair_id": f"N{i:03d}"})
        for i in range(12)
    ]
    after = assign_splits(rows + extra, config, frozen=before)
    assert {family: after[family] for family in before} == before
    new_families = {row.scenario_family_id for row in extra}
    assert set(after) == set(before) | new_families
    # Without the frozen map, adding families reshuffles the old ones.
    assert assign_splits(rows + extra, config) != after


def test_frozen_splits_drop_families_no_longer_present(rows: list[ScenarioRow]) -> None:
    frozen = {"GONE-F01": Split.TEST} | assign_splits(rows, ExpansionConfig())
    assert "GONE-F01" not in assign_splits(rows, ExpansionConfig(), frozen=frozen)
