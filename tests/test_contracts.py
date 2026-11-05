"""Verify the shared contracts, examples, and scenario authoring interface."""

import csv
import subprocess
import sys
from enum import StrEnum
from itertools import product
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from shared.contracts import (
    SCENARIO_COLUMNS,
    SCHEMA_VERSION,
    Action,
    Domain,
    EmotionProfile,
    EmotionScores,
    FusionContext,
    PerceptionResult,
    PolicyDecision,
    PolicyExample,
    PolicyOutput,
    QualityFlags,
    RationaleCode,
    RiskTier,
    ScenarioRow,
    Split,
    Tone,
    load_scenarios_csv,
)

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "shared" / "contracts" / "examples"


@pytest.fixture
def emotion() -> EmotionScores:
    """Use the required example's unrounded scores."""
    return EmotionScores(distress=0.71, fear=0.12, sarcasm=0.02, calm=0.15)


@pytest.fixture
def scenario_data() -> dict[str, str]:
    """Supply a complete, valid scenario row."""
    return {
        "pair_id": "P001",
        "scenario_family_id": "F001",
        "domain": "WelfareCheck",
        "risk_tier": "Medium",
        "agent_prompt": "How have you been feeling since our last call?",
        "sentence": "I'm fine, I just don't want to talk about it.",
        "other_tone": "Distress",
        "calm_action": "Proceed",
        "other_action": "Escalate",
        "rationale_code": "high_distress",
    }


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    """Write temporary scenario data with the canonical header."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SCENARIO_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("enum", "members"),
    [
        (
            Domain,
            {"WELFARE_CHECK": "WelfareCheck", "SUSPICIOUS_TRANSACTION": "SuspiciousTransaction"},
        ),
        (RiskTier, {"LOW": "Low", "MEDIUM": "Medium", "HIGH": "High"}),
        (Tone, {"CALM": "Calm", "DISTRESS": "Distress", "FEAR": "Fear", "SARCASM": "Sarcasm"}),
        (Action, {"PROCEED": "Proceed", "CLARIFY": "Clarify", "ESCALATE": "Escalate"}),
        (
            RationaleCode,
            {
                "NO_SAFETY_CONCERN": "no_safety_concern",
                "HIGH_DISTRESS": "high_distress",
                "LITERAL_EMOTION_CONFLICT": "literal_emotion_conflict",
                "INSUFFICIENT_EVIDENCE": "insufficient_evidence",
                "EXPLICIT_RISK": "explicit_risk",
            },
        ),
        (Split, {"TRAIN": "train", "VALIDATION": "validation", "TEST": "test"}),
        (
            EmotionProfile,
            {
                "CLEAR": "clear",
                "MIXED": "mixed",
                "WRONG_TOP": "wrong_top",
                "UNAVAILABLE": "unavailable",
            },
        ),
    ],
)
def test_enum_members(enum: type[StrEnum], members: dict[str, str]) -> None:
    assert enum.__bases__ == (StrEnum,)
    assert {name: member.value for name, member in enum.__members__.items()} == members
    for member in enum:
        assert str(member) == member.value
        assert f"{member}" == member.value
        assert member == member.value


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (EmotionScores, ["distress", "fear", "sarcasm", "calm"]),
        (QualityFlags, ["duration_ms", "clipping", "speech_probability"]),
        (
            PerceptionResult,
            [
                "transcript",
                "asr_latency_ms",
                "emotion",
                "top_label",
                "ser_confidence",
                "ser_latency_ms",
                "quality_flags",
            ],
        ),
        (
            FusionContext,
            [
                "schema_version",
                "domain",
                "transcript",
                "emotion_available",
                "emotion",
                "ser_confidence",
                "preceding_turns",
            ],
        ),
        (PolicyOutput, ["action"]),
        (
            PolicyExample,
            [
                "example_id",
                "pair_id",
                "scenario_family_id",
                "split",
                "risk_tier",
                "true_tone",
                "emotion_profile",
                "rationale_code",
                "context",
                "action",
            ],
        ),
        (PolicyDecision, ["action", "action_probs"]),
        (
            ScenarioRow,
            [
                "pair_id",
                "scenario_family_id",
                "domain",
                "risk_tier",
                "agent_prompt",
                "sentence",
                "other_tone",
                "calm_action",
                "other_action",
                "rationale_code",
            ],
        ),
    ],
)
def test_exact_model_fields(model: type[BaseModel], fields: list[str]) -> None:
    assert list(model.model_fields) == fields


def test_emotion_valid_and_unrounded(emotion: EmotionScores) -> None:
    assert emotion.distress == 0.71
    boundary = EmotionScores(distress=1, fear=0, sarcasm=0, calm=0)
    assert boundary.calm == 0


@pytest.mark.parametrize("calm", [0.1495, 0.1505])
def test_emotion_tolerance_preserves_precision(calm: float) -> None:
    scores = EmotionScores(distress=0.71, fear=0.12, sarcasm=0.02, calm=calm)
    assert scores.calm == calm


def test_emotion_invalid_total() -> None:
    with pytest.raises(ValidationError, match="sum to 1"):
        EmotionScores(distress=0.71, fear=0.12, sarcasm=0.02, calm=0.1511)


@pytest.mark.parametrize("value", [-0.01, 1.01, float("nan"), float("inf")])
def test_emotion_invalid_range(value: float) -> None:
    with pytest.raises(ValidationError):
        EmotionScores(distress=value, fear=0.12, sarcasm=0.02, calm=0.15)


@pytest.mark.parametrize(
    "changes",
    [{"duration_ms": -1}, {"speech_probability": -0.01}, {"speech_probability": 1.01}],
)
def test_quality_bounds(changes: dict[str, int | float]) -> None:
    data = {"duration_ms": 0, "clipping": False, "speech_probability": 0.97} | changes
    with pytest.raises(ValidationError):
        QualityFlags.model_validate(data)


@pytest.mark.parametrize(
    ("has_emotion", "has_label", "has_confidence"), list(product((False, True), repeat=3))
)
def test_perception_ser_bundle(
    emotion: EmotionScores,
    has_emotion: bool,
    has_label: bool,
    has_confidence: bool,
) -> None:
    data = {
        "transcript": "I'm fine.",
        "asr_latency_ms": 0,
        "emotion": emotion if has_emotion else None,
        "top_label": Tone.DISTRESS if has_label else None,
        "ser_confidence": 0.0 if has_confidence else None,
    }
    if len({has_emotion, has_label, has_confidence}) == 1:
        result = PerceptionResult.model_validate(data)
        assert (result.emotion is not None) == has_emotion
    else:
        with pytest.raises(ValidationError, match="all be set or all be None"):
            PerceptionResult.model_validate(data)


@pytest.mark.parametrize("changes", [{"asr_latency_ms": -1}, {"ser_latency_ms": -1}])
def test_perception_nonnegative_latencies(changes: dict[str, int]) -> None:
    with pytest.raises(ValidationError):
        PerceptionResult.model_validate({"transcript": "Hello", "asr_latency_ms": 0} | changes)


@pytest.mark.parametrize("confidence", [None, 0.0, 0.84, 1.0])
def test_fusion_with_emotion(emotion: EmotionScores, confidence: float | None) -> None:
    context = FusionContext(
        domain=Domain.WELFARE_CHECK,
        transcript="I'm fine.",
        emotion_available=True,
        emotion=emotion,
        ser_confidence=confidence,
    )
    assert context.schema_version == SCHEMA_VERSION == "0.2"
    assert context.ser_confidence == confidence


def test_fusion_fallback_and_independent_turns() -> None:
    first = FusionContext(domain="WelfareCheck", transcript="Hello", emotion_available=False)
    second = FusionContext(domain="WelfareCheck", transcript="Hello", emotion_available=False)
    assert first.emotion is None
    assert first.ser_confidence is None
    assert first.preceding_turns is not second.preceding_turns
    first.preceding_turns.append("Previous turn")
    assert second.preceding_turns == []


@pytest.mark.parametrize("case", ["missing_emotion", "false_with_emotion", "orphan_confidence"])
def test_fusion_invalid_availability(emotion: EmotionScores, case: str) -> None:
    data: dict[str, object] = {
        "domain": "WelfareCheck",
        "transcript": "Hello",
        "emotion_available": False,
    }
    if case == "missing_emotion":
        data["emotion_available"] = True
    elif case == "false_with_emotion":
        data["emotion"] = emotion
    else:
        data["ser_confidence"] = 0.0
    with pytest.raises(ValidationError):
        FusionContext.model_validate(data)


@pytest.mark.parametrize("model", [FusionContext, PerceptionResult])
@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_ser_confidence_bounds(
    model: type[BaseModel],
    emotion: EmotionScores,
    confidence: float,
) -> None:
    data = {
        "domain": "WelfareCheck",
        "transcript": "Hello",
        "emotion_available": True,
        "asr_latency_ms": 0,
        "emotion": emotion,
        "top_label": Tone.DISTRESS,
        "ser_confidence": confidence,
    }
    with pytest.raises(ValidationError):
        model.model_validate(data)


def test_policy_output_json() -> None:
    assert PolicyOutput.model_validate_json('{"action":"Escalate"}').action == Action.ESCALATE


@pytest.mark.parametrize(
    "payload",
    ['{"action":"escalate"}', '{"action":"Escalate","x":1}', "{}", '{"action":"escalate now"}'],
)
def test_policy_output_rejects_invalid_json(payload: str) -> None:
    with pytest.raises(ValidationError):
        PolicyOutput.model_validate_json(payload)


def test_policy_decision_probabilities_optional() -> None:
    assert PolicyDecision(action=Action.ESCALATE).action_probs is None


def test_policy_decision_valid_probabilities() -> None:
    probabilities = {Action.PROCEED: 0.08, Action.CLARIFY: 0.17, Action.ESCALATE: 0.75}
    assert (
        PolicyDecision(action=Action.ESCALATE, action_probs=probabilities).action_probs
        == probabilities
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        {"Proceed": 1.5, "Clarify": -0.3, "Escalate": -0.2},
        {"Proceed": -0.1, "Clarify": 0.4, "Escalate": 0.7},
    ],
)
def test_policy_decision_probability_ranges(probabilities: dict[str, float]) -> None:
    with pytest.raises(ValidationError, match="between 0 and 1 inclusive"):
        PolicyDecision.model_validate({"action": "Escalate", "action_probs": probabilities})


def test_policy_decision_probability_boundaries() -> None:
    probabilities = {Action.PROCEED: 1.0, Action.CLARIFY: 0.0, Action.ESCALATE: 0.0}
    assert (
        PolicyDecision(action=Action.PROCEED, action_probs=probabilities).action_probs
        == probabilities
    )


@pytest.mark.parametrize(
    "probabilities",
    [
        {"Proceed": 0.25, "Clarify": 0.75},
        {"Proceed": 0.08, "Clarify": 0.17, "Escalate": 0.8},
        {"Proceed": 0.08, "Clarify": 0.17, "Escalate": 0.75, "Unknown": 0.0},
        {"Proceed": 0.08, "Clarify": 0.17, "Escalate": float("nan")},
    ],
)
def test_policy_decision_invalid_probabilities(probabilities: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        PolicyDecision.model_validate({"action": "Escalate", "action_probs": probabilities})


def test_scenario_valid(scenario_data: dict[str, str]) -> None:
    row = ScenarioRow.model_validate(scenario_data)
    assert row.domain == Domain.WELFARE_CHECK
    assert row.other_tone == Tone.DISTRESS
    assert SCENARIO_COLUMNS == list(scenario_data)
    ScenarioRow.model_validate(scenario_data | {"sentence": " ".join(["word"] * 15)})


@pytest.mark.parametrize(
    "changes",
    [
        {"domain": "Unknown"},
        {"agent_prompt": ""},
        {"agent_prompt": " ".join(["word"] * 21)},
        {"calm_action": "Escalate", "other_action": "Proceed"},
        {"rationale_code": "no_safety_concern"},
        {"rationale_code": "explicit_risk"},
        {"calm_action": "Clarify", "other_action": "Clarify"},
        {"other_action": "Escalate", "rationale_code": "insufficient_evidence"},
        {"calm_action": "Proceed", "other_action": "Proceed", "rationale_code": "explicit_risk"},
        {"other_tone": "Calm"},
        {"sentence": " ".join(["word"] * 16)},
        {"sentence": ""},
        {"pair_id": ""},
        {"scenario_family_id": ""},
    ],
)
def test_scenario_invalid(scenario_data: dict[str, str], changes: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ScenarioRow.model_validate(scenario_data | changes)


@pytest.mark.parametrize(
    ("calm", "other", "code", "fallback"),
    [
        ("Proceed", "Proceed", "no_safety_concern", "Proceed"),
        ("Escalate", "Escalate", "explicit_risk", "Escalate"),
        ("Clarify", "Clarify", "explicit_risk", "Clarify"),
        ("Proceed", "Escalate", "high_distress", "Clarify"),
        ("Clarify", "Escalate", "literal_emotion_conflict", "Clarify"),
        ("Proceed", "Clarify", "insufficient_evidence", "Clarify"),
    ],
)
def test_scenario_label_rules_and_fallback(
    scenario_data: dict[str, str], calm: str, other: str, code: str, fallback: str
) -> None:
    changes = {"calm_action": calm, "other_action": other, "rationale_code": code}
    row = ScenarioRow.model_validate(scenario_data | changes)
    assert row.fallback_action == fallback


@pytest.mark.parametrize("field", ["sentence", "pair_id", "scenario_family_id"])
def test_scenario_whitespace_only(scenario_data: dict[str, str], field: str) -> None:
    with pytest.raises(ValidationError):
        ScenarioRow.model_validate(scenario_data | {field: " \t "})


@pytest.mark.parametrize("field", ["sentence", "pair_id", "scenario_family_id"])
def test_scenario_strips_surrounding_whitespace(scenario_data: dict[str, str], field: str) -> None:
    row = ScenarioRow.model_validate(scenario_data | {field: f" \t{scenario_data[field]} \t "})
    assert getattr(row, field) == scenario_data[field]


def test_csv_whitespace_only_sentence(tmp_path: Path, scenario_data: dict[str, str]) -> None:
    path = tmp_path / "whitespace.csv"
    write_csv(path, [scenario_data, scenario_data | {"pair_id": "P002", "sentence": "   "}])
    rows, errors = load_scenarios_csv(path)
    assert len(rows) == 1
    assert len(errors) == 1
    assert errors[0].startswith("line 3: ")
    assert "at least 1 character" in errors[0]


def test_csv_errors_and_duplicates(tmp_path: Path, scenario_data: dict[str, str]) -> None:
    path = tmp_path / "scenarios.csv"
    write_csv(
        path, [scenario_data, scenario_data, scenario_data | {"pair_id": "P002", "domain": "X"}]
    )
    rows, errors = load_scenarios_csv(path)
    assert len(rows) == 1
    assert len(errors) == 2
    assert errors[0] == "line 3: duplicate pair_id P001"
    assert errors[1].startswith("line 4: ")


@pytest.mark.parametrize("header", ["", "pair_id,sentence\n", ",".join(reversed(SCENARIO_COLUMNS))])
def test_csv_wrong_header(tmp_path: Path, header: str) -> None:
    path = tmp_path / "wrong_header.csv"
    path.write_text(header, encoding="utf-8")
    assert load_scenarios_csv(path) == (
        [],
        [f"header must be exactly: {','.join(SCENARIO_COLUMNS)}"],
    )


def test_csv_duplicate_after_invalid_row(tmp_path: Path, scenario_data: dict[str, str]) -> None:
    path = tmp_path / "duplicates.csv"
    write_csv(path, [scenario_data | {"domain": "X"}, scenario_data])
    rows, errors = load_scenarios_csv(path)
    assert rows == []
    assert len(errors) == 2
    assert errors[0].startswith("line 2: ")
    assert errors[1] == "line 3: duplicate pair_id P001"


def test_csv_physical_line_numbers(tmp_path: Path, scenario_data: dict[str, str]) -> None:
    path = tmp_path / "multiline.csv"
    write_csv(path, [scenario_data | {"sentence": "I'm\nfine."}, scenario_data])
    path.write_text(path.read_text(encoding="utf-8").replace("\n", "\n\n", 1), encoding="utf-8")
    rows, errors = load_scenarios_csv(path)
    assert len(rows) == 1
    assert errors == ["line 5: duplicate pair_id P001"]


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("fusion_context_emotion.json", FusionContext),
        ("fusion_context_fallback.json", FusionContext),
        ("perception_result.json", PerceptionResult),
        ("policy_output.json", PolicyOutput),
        ("policy_decision.json", PolicyDecision),
    ],
)
def test_json_examples(filename: str, model: type[BaseModel]) -> None:
    result = model.model_validate_json((EXAMPLES / filename).read_text(encoding="utf-8"))
    assert isinstance(result, model)


@pytest.mark.parametrize(
    ("filename", "model"),
    [
        ("fusion_context_emotion.json", FusionContext),
        ("fusion_context_fallback.json", FusionContext),
        ("perception_result.json", PerceptionResult),
        ("policy_output.json", PolicyOutput),
        ("policy_decision.json", PolicyDecision),
    ],
)
def test_json_round_trip(filename: str, model: type[BaseModel]) -> None:
    original = model.model_validate_json((EXAMPLES / filename).read_text(encoding="utf-8"))
    assert model.model_validate_json(original.model_dump_json()) == original


def test_sample_csv() -> None:
    rows, errors = load_scenarios_csv(ROOT / "research" / "scenarios_sample.csv")
    assert errors == []
    assert [row.pair_id for row in rows] == ["P001", "P002", "P003", "P004"]
    assert sum(row.calm_action == row.other_action for row in rows) == 2


def test_ml_requirements_are_portable() -> None:
    lines = (ROOT / "requirements" / "ml.txt").read_text(encoding="utf-8").splitlines()
    pins = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    assert all(not pin.startswith("-") for pin in pins)
    assert all("==" in pin and "+" not in pin for pin in pins)
    assert "download.pytorch.org" not in "\n".join(pins)


@pytest.mark.parametrize("missing", [False, True])
def test_validator_cli_errors(tmp_path: Path, missing: bool) -> None:
    path = tmp_path / "invalid.csv"
    if not missing:
        path.write_text("wrong,header\n", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "validate_scenarios.py"), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "Valid rows: 0" in result.stdout
    assert "Errors: 1" in result.stdout
    assert "Control rows: 0 (0%)" in result.stdout
    assert "Traceback" not in result.stderr
