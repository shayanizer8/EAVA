"""Deeper analysis of the emotion-aware vs baseline comparison on one split.

Adds what evaluate_policy.py leaves out:
- where each agent's errors go (confusion matrices, Escalate misses);
- accuracy by emotion profile, tone, domain, and risk tier;
- a pair-level McNemar test (one unit per pair and tone version, so the
  17 near-duplicate rows of a pair are not counted as independent evidence);
- a 95% bootstrap confidence interval for the accuracy gain, resampling
  whole scenario families;
- the scenario versions the emotion-aware agent most often gets wrong.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from research.policy.model import load_examples
from shared.contracts import PolicyExample

ID = re.compile(r"^(?P<pair>.+)-(?P<tone>[a-z]+)-(?:(?P<profile>[a-z_]+)-)?(?P<index>\d+)$")
ACTIONS = ["Proceed", "Clarify", "Escalate"]


def read(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return {row["example_id"]: row["predicted"] for row in rows}


def version(example: PolicyExample) -> str:
    """calm, other, or unavailable: the unit a human would label once."""
    if example.true_tone is None:
        return "unavailable"
    return "calm" if example.true_tone.value == "Calm" else "other"


def confusion(examples: list[PolicyExample], predicted: dict[str, str]) -> list[list[int]]:
    matrix = [[0] * 3 for _ in ACTIONS]
    for example in examples:
        matrix[ACTIONS.index(example.action.value)][
            ACTIONS.index(predicted[example.example_id])
        ] += 1
    return matrix


def accuracy(examples: list[PolicyExample], predicted: dict[str, str]) -> float:
    if not examples:
        return float("nan")
    return sum(predicted[e.example_id] == e.action.value for e in examples) / len(examples)


def breakdown(examples, emotion, baseline, key) -> dict[str, dict[str, float]]:
    groups: dict[str, list[PolicyExample]] = defaultdict(list)
    for example in examples:
        groups[key(example)].append(example)
    return {
        name: {
            "examples": len(rows),
            "baseline": accuracy(rows, baseline),
            "emotion": accuracy(rows, emotion),
        }
        for name, rows in sorted(groups.items())
    }


def unit_correct(examples, predicted) -> dict[tuple[str, str], bool]:
    """Majority vote over a unit's readings: is the agent right for this pair version?"""
    votes: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for example in examples:
        votes[(example.pair_id, version(example))].append(
            predicted[example.example_id] == example.action.value
        )
    return {unit: sum(v) * 2 > len(v) for unit, v in votes.items()}


def pair_level_mcnemar(examples, emotion, baseline) -> dict[str, float | int]:
    e, b = unit_correct(examples, emotion), unit_correct(examples, baseline)
    emotion_only = sum(e[u] and not b[u] for u in e)
    baseline_only = sum(b[u] and not e[u] for u in e)
    n = emotion_only + baseline_only
    return {
        "units": len(e),
        "emotion_correct": sum(e.values()),
        "baseline_correct": sum(b.values()),
        "emotion_only_correct": emotion_only,
        "baseline_only_correct": baseline_only,
        "p_value": float(binomtest(min(emotion_only, baseline_only), n, 0.5).pvalue) if n else 1.0,
    }


def family_bootstrap(examples, emotion, baseline, reps: int, seed: int) -> dict[str, float]:
    families: dict[str, list[PolicyExample]] = defaultdict(list)
    for example in examples:
        families[example.scenario_family_id].append(example)
    names = sorted(families)
    per_family = {
        name: (
            sum(emotion[e.example_id] == e.action.value for e in rows),
            sum(baseline[e.example_id] == e.action.value for e in rows),
            len(rows),
        )
        for name, rows in families.items()
    }
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(reps):
        sample = rng.choice(names, size=len(names), replace=True)
        e = sum(per_family[n][0] for n in sample)
        b = sum(per_family[n][1] for n in sample)
        total = sum(per_family[n][2] for n in sample)
        gains.append((e - b) / total)
    low, high = np.percentile(gains, [2.5, 97.5])
    return {
        "families": len(names),
        "accuracy_gain": accuracy(examples, emotion) - accuracy(examples, baseline),
        "ci95_low": float(low),
        "ci95_high": float(high),
    }


def hardest_units(examples, emotion, limit: int) -> list[dict[str, object]]:
    units: dict[tuple[str, str], list[PolicyExample]] = defaultdict(list)
    for example in examples:
        units[(example.pair_id, version(example))].append(example)
    rows = []
    for (pair_id, kind), items in units.items():
        wrong = [i for i in items if emotion[i.example_id] != i.action.value]
        if not wrong:
            continue
        first = items[0]
        rows.append(
            {
                "pair_id": pair_id,
                "version": kind,
                "tone": first.true_tone.value if first.true_tone else "unavailable",
                "gold": first.action.value,
                "predicted": dict(Counter(emotion[i.example_id] for i in wrong)),
                "wrong": f"{len(wrong)}/{len(items)}",
                "rationale": first.rationale_code.value,
                "turn": first.context.preceding_turns[0] if first.context.preceding_turns else "",
                "transcript": first.context.transcript,
            }
        )
    rows.sort(key=lambda r: -int(str(r["wrong"]).split("/")[0]))
    return rows[:limit]


def print_matrix(name: str, matrix: list[list[int]]) -> None:
    print(f"\n{name} (rows = correct action, columns = predicted)")
    print(f"{'':>10}" + "".join(f"{a:>10}" for a in ACTIONS))
    for action, row in zip(ACTIONS, matrix, strict=True):
        print(f"{action:>10}" + "".join(f"{v:>10}" for v in row))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--emotion", type=Path, default=Path("runs/policy_emotion"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/policy_baseline"))
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="JSON report (default runs/analysis_<split>.json)")
    args = parser.parse_args()

    emotion = read(args.emotion / f"predictions_{args.split}.jsonl")
    baseline = read(args.baseline / f"predictions_{args.split}.jsonl")
    examples = [e for e in load_examples(args.data) if e.example_id in emotion]

    report = {
        "split": args.split,
        "confusion": {
            "labels": ACTIONS,
            "emotion": confusion(examples, emotion),
            "baseline": confusion(examples, baseline),
        },
        "by_emotion_profile": breakdown(
            examples, emotion, baseline, lambda e: e.emotion_profile.value
        ),
        "by_tone": breakdown(
            examples,
            emotion,
            baseline,
            lambda e: e.true_tone.value if e.true_tone else "unavailable",
        ),
        "by_domain": breakdown(examples, emotion, baseline, lambda e: e.context.domain.value),
        "by_risk_tier": breakdown(examples, emotion, baseline, lambda e: e.risk_tier.value),
        "by_rationale": breakdown(examples, emotion, baseline, lambda e: e.rationale_code.value),
        "pair_level_mcnemar": pair_level_mcnemar(examples, emotion, baseline),
        "family_bootstrap": family_bootstrap(
            examples, emotion, baseline, args.bootstrap, args.seed
        ),
        "hardest_units_emotion": hardest_units(examples, emotion, 25),
    }
    out = args.out or Path("runs") / f"analysis_{args.split}.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Split: {args.split} ({len(examples)} examples)")
    print_matrix("Emotion-aware", report["confusion"]["emotion"])
    print_matrix("Baseline", report["confusion"]["baseline"])
    for title in ("by_emotion_profile", "by_tone", "by_domain", "by_risk_tier", "by_rationale"):
        print(f"\n{title.replace('_', ' ')}: {'n':>5}{'baseline':>10}{'emotion':>10}")
        for name, stats in report[title].items():
            print(
                f"  {name:<26}{stats['examples']:>5}"
                f"{stats['baseline']:>10.3f}{stats['emotion']:>10.3f}"
            )
    m = report["pair_level_mcnemar"]
    print(
        f"\nPair-level McNemar ({m['units']} pair versions): emotion right {m['emotion_correct']}, "
        f"baseline right {m['baseline_correct']}; emotion-only {m['emotion_only_correct']}, "
        f"baseline-only {m['baseline_only_correct']}, p = {m['p_value']:.3g}"
    )
    b = report["family_bootstrap"]
    print(
        f"Accuracy gain {b['accuracy_gain'] * 100:+.1f} pt, 95% CI over {b['families']} families: "
        f"[{b['ci95_low'] * 100:+.1f}, {b['ci95_high'] * 100:+.1f}] pt"
    )
    print(f"\nFull report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
