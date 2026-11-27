"""Verify policy prompts, configs, and evaluation metrics (no model download needed)."""

from pathlib import Path

import pytest

from research.policy.config import TrainConfig
from research.policy.metrics import Prediction, decision_metrics, mcnemar, paired_correctness
from research.policy.prompt import ACTIONS, format_context
from research.policy.dropout import fallback_actions, hide_emotion
from research.policy.subsample import subsample_families
from shared.contracts import Action, EmotionScores, FusionContext, PolicyExample, Split

ROOT = Path(__file__).resolve().parents[1]


def context(with_emotion: bool) -> FusionContext:
    emotion = EmotionScores(distress=0.72, fear=0.1, sarcasm=0.03, calm=0.15)
    return FusionContext(
        domain="WelfareCheck",
        transcript="Nobody's come in ten days.",
        emotion_available=with_emotion,
        emotion=emotion if with_emotion else None,
        ser_confidence=0.85 if with_emotion else None,
        preceding_turns=["Agent: Has anyone visited you this week?"],
    )


def test_emotion_prompt_contains_scores() -> None:
    text = format_context(context(True), use_emotion=True)
    assert "Domain: WelfareCheck" in text
    assert "Agent: Has anyone visited you this week?" in text
    assert "Caller: Nobody's come in ten days." in text
    assert "distress 0.72, fear 0.10, sarcasm 0.03, calm 0.15 (confidence 0.85)" in text
    assert text.endswith("Action:")


def test_unavailable_emotion_is_stated() -> None:
    assert "Voice emotion: unavailable" in format_context(context(False), use_emotion=True)


@pytest.mark.parametrize("with_emotion", [True, False])
def test_baseline_never_sees_emotion(with_emotion: bool) -> None:
    text = format_context(context(with_emotion), use_emotion=False)
    assert "emotion" not in text.lower()
    assert "0.72" not in text


def test_baseline_prompt_identical_with_or_without_ser() -> None:
    assert format_context(context(True), False) == format_context(context(False), False)


def test_action_order_is_fixed() -> None:
    assert ACTIONS == (Action.PROCEED, Action.CLARIFY, Action.ESCALATE)


@pytest.mark.parametrize("name", ["policy_emotion", "policy_baseline"])
def test_configs_load_and_differ_only_in_emotion(name: str) -> None:
    config = TrainConfig.from_yaml(ROOT / "configs" / f"{name}.yaml")
    other = TrainConfig.from_yaml(
        ROOT
        / "configs"
        / ("policy_baseline.yaml" if name == "policy_emotion" else "policy_emotion.yaml")
    )
    differing = {k for k, v in config.to_dict().items() if other.to_dict()[k] != v}
    assert differing == {"run_name", "use_emotion"}
    assert config.use_emotion == (name == "policy_emotion")


def test_config_rejects_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("run_name: x\nuse_emotion: true\nlearning_rat: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="learning_rat"):
        TrainConfig.from_yaml(path)


def pred(example_id: str, gold: Action, predicted: Action) -> Prediction:
    return Prediction(example_id, gold, predicted, {action: 1 / 3 for action in Action})


def test_decision_metrics_perfect_and_counts() -> None:
    items = [pred(f"P{i}", action, action) for i, action in enumerate(ACTIONS)]
    report = decision_metrics(items)
    assert report["accuracy"] == 1.0
    assert report["macro_f1"] == 1.0
    assert report["confusion_matrix"]["rows_gold_cols_predicted"] == [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]


def test_paired_correctness_matches_calm_and_other_rows() -> None:
    p, e, c = Action.PROCEED, Action.ESCALATE, Action.CLARIFY
    items = [
        pred("WM001-calm-clear-01", p, p),
        pred("WM001-distress-clear-01", e, e),  # pair 1: both right
        pred("WM001-calm-clear-02", p, p),
        pred("WM001-distress-clear-02", e, p),  # pair 2: other tone wrong
        pred("WM002-calm-mixed-01", p, p),
        pred("WM002-distress-wrong_top-01", e, e),  # no matching calm row -> unpaired
        pred("WM001-unavailable-01", c, c),  # excluded
    ]
    assert paired_correctness(items) == {"pairs": 2, "both_correct": 1, "rate": 0.5}


def test_mcnemar_counts_discordant_examples() -> None:
    p, e = Action.PROCEED, Action.ESCALATE
    first = [pred(f"X{i}", e, e) for i in range(10)] + [pred("Y", e, p)]
    second = [pred(f"X{i}", e, p) for i in range(10)] + [pred("Y", e, e)]
    result = mcnemar(first, second)
    assert result["examples"] == 11
    assert result["first_only_correct"] == 10
    assert result["second_only_correct"] == 1
    assert result["p_value"] < 0.05
    assert mcnemar(first, first)["p_value"] == 1.0


@pytest.mark.parametrize("weights", [[1.0, 2.0], [1.0, 0.0, 2.0], [1.0, 1.0, -1.0]])
def test_config_rejects_bad_class_weights(weights: list[float]) -> None:
    with pytest.raises(ValueError, match="class_weights"):
        TrainConfig(run_name="x", use_emotion=True, class_weights=weights)


def test_configs_weight_escalate() -> None:
    config = TrainConfig.from_yaml(ROOT / "configs" / "policy_emotion.yaml")
    assert config.class_weights == [1.0, 1.0, 2.0]


@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
def test_config_rejects_bad_train_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="train_fraction"):
        TrainConfig(run_name="x", use_emotion=True, train_fraction=fraction)


def _train_rows() -> list[PolicyExample]:
    path = ROOT / "data" / "policy_dataset.jsonl"
    if not path.exists():
        pytest.skip("dataset not built")
    with path.open(encoding="utf-8") as handle:
        rows = [PolicyExample.model_validate_json(line) for line in handle if line.strip()]
    return [row for row in rows if row.split == Split.TRAIN]


def test_subsample_keeps_whole_families_per_domain() -> None:
    rows = _train_rows()
    kept = subsample_families(rows, 0.5, seed=42)
    kept_families = {row.scenario_family_id for row in kept}
    # Every row of a kept family is kept, so families are never split.
    assert kept == [row for row in rows if row.scenario_family_id in kept_families]
    for domain in {row.context.domain for row in rows}:
        all_fams = {r.scenario_family_id for r in rows if r.context.domain == domain}
        kept_fams = {r.scenario_family_id for r in kept if r.context.domain == domain}
        assert len(kept_fams) == -(-len(all_fams) // 2)


def test_subsample_is_seeded_and_full_fraction_is_identity() -> None:
    rows = _train_rows()
    assert subsample_families(rows, 1.0, seed=1) == rows
    assert subsample_families(rows, 0.25, seed=3) == subsample_families(rows, 0.25, seed=3)
    assert subsample_families(rows, 0.25, seed=3) != subsample_families(rows, 0.25, seed=4)


def test_dropout_config_differs_from_emotion_config_only_in_dropout() -> None:
    main = TrainConfig.from_yaml(ROOT / "configs" / "policy_emotion.yaml").to_dict()
    drop = TrainConfig.from_yaml(ROOT / "configs" / "policy_emotion_dropout.yaml").to_dict()
    assert {k for k in main if main[k] != drop[k]} == {"run_name", "emotion_dropout"}
    assert drop["emotion_dropout"] == 0.3 and main["emotion_dropout"] == 0.0


@pytest.mark.parametrize(
    ("use_emotion", "dropout"), [(True, -0.1), (True, 1.0), (False, 0.3)]
)
def test_config_rejects_bad_emotion_dropout(use_emotion: bool, dropout: float) -> None:
    with pytest.raises(ValueError, match="emotion_dropout"):
        TrainConfig(run_name="x", use_emotion=use_emotion, emotion_dropout=dropout)


def test_hidden_context_reads_as_unavailable() -> None:
    hidden = hide_emotion(context(True))
    assert "Voice emotion: unavailable" in format_context(hidden, use_emotion=True)
    assert format_context(hidden, False) == format_context(context(True), False)


def test_fallback_actions_match_dataset_unavailable_labels() -> None:
    rows = _train_rows()
    fallback = fallback_actions(rows)
    tone_rows = [r for r in rows if r.emotion_profile.value != "unavailable"]
    derived = fallback_actions(tone_rows)
    assert derived == fallback
    escalate_both = next(r for r in rows if r.rationale_code.value == "explicit_risk")
    assert fallback[escalate_both.pair_id] == escalate_both.action
    tone_driven = next(r for r in rows if r.rationale_code.value == "high_distress")
    assert fallback[tone_driven.pair_id] == Action.CLARIFY
