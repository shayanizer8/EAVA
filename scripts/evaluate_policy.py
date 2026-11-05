"""Compare the emotion-aware policy with the transcript-only baseline on one split."""

import argparse
import json
from pathlib import Path

from research.policy.metrics import Prediction, full_report, mcnemar
from research.policy.model import load_examples
from shared.contracts import Action


def read_predictions(path: Path) -> list[Prediction]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    return [
        Prediction(
            example_id=row["example_id"],
            gold=Action(row["gold"]),
            predicted=Action(row["predicted"]),
            probabilities={Action(k): v for k, v in row["probabilities"].items()},
        )
        for row in rows
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emotion", type=Path, default=Path("runs/policy_emotion"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/policy_baseline"))
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--out", type=Path, default=Path("runs/comparison_test.json"))
    args = parser.parse_args()

    examples = {example.example_id: example for example in load_examples(args.data)}
    emotion = read_predictions(args.emotion / f"predictions_{args.split}.jsonl")
    baseline = read_predictions(args.baseline / f"predictions_{args.split}.jsonl")
    report = {
        "split": args.split,
        "emotion_aware": full_report(emotion, examples),
        "baseline": full_report(baseline, examples),
        "mcnemar_emotion_vs_baseline": mcnemar(emotion, baseline),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    e, b = report["emotion_aware"], report["baseline"]
    test = report["mcnemar_emotion_vs_baseline"]
    print(f"Split: {args.split} ({e['examples']} examples)")
    print(f"{'metric':<28}{'baseline':>10}{'emotion':>10}{'gain':>9}")
    rows = [
        ("accuracy", b["accuracy"], e["accuracy"]),
        ("macro-F1", b["macro_f1"], e["macro_f1"]),
        ("paired correctness", b["paired"]["rate"], e["paired"]["rate"]),
    ]
    rows += [
        (f"recall {label}", b["per_class"][label]["recall"], e["per_class"][label]["recall"])
        for label in ("Proceed", "Clarify", "Escalate")
    ]
    for name, base_value, emotion_value in rows:
        gain = (emotion_value - base_value) * 100
        print(f"{name:<28}{base_value:>10.3f}{emotion_value:>10.3f}{gain:>+8.1f}pt")
    print(
        f"McNemar: emotion-only correct {test['first_only_correct']}, "
        f"baseline-only correct {test['second_only_correct']}, p = {test['p_value']:.3g}"
    )
    print(f"Full report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
