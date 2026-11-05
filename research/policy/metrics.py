"""Decision metrics, paired correctness, and McNemar's test between two agents."""

import re
from collections import defaultdict
from dataclasses import dataclass

from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from research.policy.prompt import ACTIONS
from shared.contracts import Action, EmotionProfile, PolicyExample, Tone

LABELS = [action.value for action in ACTIONS]
# example_id looks like "<pair_id>-<tone>-<profile>-<NN>"; this key links the calm and
# other-tone rows of the same pair that share a profile and reading number.
_ID_PATTERN = re.compile(r"^(?P<pair>.+)-(?P<tone>[a-z]+)-(?P<profile>[a-z_]+)-(?P<index>\d+)$")


@dataclass(frozen=True)
class Prediction:
    """One model output on one example."""

    example_id: str
    gold: Action
    predicted: Action
    probabilities: dict[Action, float]


def decision_metrics(predictions: list[Prediction]) -> dict[str, object]:
    """Accuracy, macro-F1, per-class precision/recall, and the confusion matrix."""
    gold = [item.gold.value for item in predictions]
    predicted = [item.predicted.value for item in predictions]
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, predicted, labels=LABELS, zero_division=0
    )
    return {
        "examples": len(predictions),
        "accuracy": float(accuracy_score(gold, predicted)) if predictions else 0.0,
        "macro_f1": float(
            f1_score(gold, predicted, labels=LABELS, average="macro", zero_division=0)
        ),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(LABELS)
        },
        "confusion_matrix": {
            "labels": LABELS,
            "rows_gold_cols_predicted": confusion_matrix(gold, predicted, labels=LABELS).tolist(),
        },
    }


def paired_correctness(predictions: list[Prediction]) -> dict[str, float | int]:
    """Share of calm/other-tone pairs (same pair, profile, reading) where both are correct."""
    groups: dict[tuple[str, str, str], dict[str, bool]] = defaultdict(dict)
    for item in predictions:
        match = _ID_PATTERN.match(item.example_id)
        if match is None or match["profile"] == EmotionProfile.UNAVAILABLE.value:
            continue
        side = "calm" if match["tone"] == Tone.CALM.value.lower() else "other"
        groups[(match["pair"], match["profile"], match["index"])][side] = (
            item.gold == item.predicted
        )
    complete = [group for group in groups.values() if len(group) == 2]
    both = sum(group["calm"] and group["other"] for group in complete)
    return {
        "pairs": len(complete),
        "both_correct": both,
        "rate": both / len(complete) if complete else 0.0,
    }


def mcnemar(first: list[Prediction], second: list[Prediction]) -> dict[str, float | int]:
    """Exact McNemar test on the examples both agents were scored on.

    b = first correct and second wrong; c = first wrong and second correct.
    """
    second_by_id = {item.example_id: item for item in second}
    b = c = 0
    shared = 0
    for item in first:
        other = second_by_id.get(item.example_id)
        if other is None:
            continue
        shared += 1
        first_ok = item.predicted == item.gold
        second_ok = other.predicted == other.gold
        b += first_ok and not second_ok
        c += second_ok and not first_ok
    p_value = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {
        "examples": shared,
        "first_only_correct": b,
        "second_only_correct": c,
        "p_value": float(p_value),
    }


def full_report(
    predictions: list[Prediction], examples: dict[str, PolicyExample]
) -> dict[str, object]:
    """Overall metrics plus breakdowns by domain, risk tier, emotion profile, and tone."""
    report = decision_metrics(predictions) | {"paired": paired_correctness(predictions)}
    breakdowns: dict[str, dict[str, list[Prediction]]] = defaultdict(lambda: defaultdict(list))
    for item in predictions:
        example = examples[item.example_id]
        breakdowns["domain"][example.context.domain.value].append(item)
        breakdowns["risk_tier"][example.risk_tier.value].append(item)
        breakdowns["emotion_profile"][example.emotion_profile.value].append(item)
        tone = example.true_tone.value if example.true_tone else "unknown"
        breakdowns["true_tone"][tone].append(item)
    report["by"] = {
        name: {
            key: {
                "examples": len(items),
                "accuracy": sum(i.gold == i.predicted for i in items) / len(items),
                "macro_f1": decision_metrics(items)["macro_f1"],
            }
            for key, items in sorted(groups.items())
        }
        for name, groups in breakdowns.items()
    }
    return report
