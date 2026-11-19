"""Learning curve: train the policy on growing shares of the training families.

Trains one run per (fraction, seed), always evaluating on the full validation and test
splits, then writes a summary table. If test accuracy is still climbing between the last
two fractions, more data is likely to help; if it has flattened, gains must come from
elsewhere (labels, loss weights, emotion recognition).

Finished runs are skipped, so a restarted session resumes where it stopped.
"""

import argparse
import gc
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from research.policy.config import TrainConfig
from research.policy.model import load_examples, train
from shared.contracts import PolicyExample


def run_name(fraction: float, seed: int) -> str:
    return f"f{round(fraction * 100):03d}_s{seed}"


def rationale_accuracy(
    predictions_path: Path, examples: dict[str, PolicyExample]
) -> dict[str, float]:
    groups: dict[str, list[bool]] = defaultdict(list)
    with predictions_path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                code = examples[row["example_id"]].rationale_code.value
                groups[code].append(row["gold"] == row["predicted"])
    return {code: sum(hits) / len(hits) for code, hits in sorted(groups.items())}


def run_record(run_dir: Path, examples: dict[str, PolicyExample]) -> dict[str, object]:
    summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "train_config.json").read_text(encoding="utf-8"))
    test = summary["test"]
    return {
        "run": run_dir.name,
        "fraction": config["train_fraction"],
        "seed": config["seed"],
        "train_examples": summary.get("train_examples"),
        "train_families": summary.get("train_families"),
        "val_macro_f1": summary["best_val_macro_f1"],
        "test_accuracy": test["accuracy"],
        "test_macro_f1": test["macro_f1"],
        "test_recall": {k: v["recall"] for k, v in test["per_class"].items()},
        "test_by_rationale": rationale_accuracy(run_dir / "predictions_test.jsonl", examples),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/policy_emotion.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/learning_curve"))
    parser.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7])
    parser.add_argument("--base-model", help="override base_model (smoke tests)")
    parser.add_argument("--epochs", type=int, help="override epochs (smoke tests)")
    parser.add_argument("--limit", type=int, help="cap examples per split (smoke tests)")
    args = parser.parse_args()

    base = TrainConfig.from_yaml(args.config)
    examples = {example.example_id: example for example in load_examples(args.data)}
    records = []
    for seed in args.seeds:
        for fraction in sorted(args.fractions):
            name = run_name(fraction, seed)
            out = args.out / name
            if not (out / "train_summary.json").exists():
                overrides = {
                    "run_name": f"{base.run_name}_{name}",
                    "train_fraction": fraction,
                    "seed": seed,
                }
                if args.base_model:
                    overrides["base_model"] = args.base_model
                if args.epochs:
                    overrides["epochs"] = args.epochs
                print(f"=== training {name} ===", flush=True)
                train(TrainConfig(**(base.to_dict() | overrides)), args.data, out, args.limit)
                gc.collect()
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
            else:
                print(f"=== {name} already done, skipping ===", flush=True)
            records.append(run_record(out, examples))

    by_fraction: dict[float, list[dict]] = defaultdict(list)
    for record in records:
        by_fraction[record["fraction"]].append(record)
    curve = []
    for fraction in sorted(by_fraction):
        runs = by_fraction[fraction]
        codes = sorted({code for r in runs for code in r["test_by_rationale"]})
        curve.append(
            {
                "fraction": fraction,
                "runs": len(runs),
                "train_families": mean(r["train_families"] for r in runs),
                "test_accuracy_mean": mean(r["test_accuracy"] for r in runs),
                "test_accuracy_min": min(r["test_accuracy"] for r in runs),
                "test_accuracy_max": max(r["test_accuracy"] for r in runs),
                "test_macro_f1_mean": mean(r["test_macro_f1"] for r in runs),
                "val_macro_f1_mean": mean(r["val_macro_f1"] for r in runs),
                "test_by_rationale_mean": {
                    code: mean(r["test_by_rationale"][code] for r in runs) for code in codes
                },
            }
        )
    args.out.mkdir(parents=True, exist_ok=True)
    summary_path = args.out / "summary.json"
    summary_path.write_text(
        json.dumps({"curve": curve, "runs": records}, indent=2), encoding="utf-8"
    )

    print(f"\n{'fraction':>9}{'families':>10}{'test acc':>10}{'(min-max)':>16}"
          f"{'test F1':>9}{'val F1':>8}")
    for point in curve:
        spread = f"{point['test_accuracy_min']:.3f}-{point['test_accuracy_max']:.3f}"
        print(
            f"{point['fraction']:>9.2f}{point['train_families']:>10.1f}"
            f"{point['test_accuracy_mean']:>10.3f}{spread:>16}"
            f"{point['test_macro_f1_mean']:>9.3f}{point['val_macro_f1_mean']:>8.3f}"
        )
    print("\nTest accuracy by rationale code (mean over seeds):")
    codes = list(curve[-1]["test_by_rationale_mean"]) if curve else []
    print(f"{'fraction':>9}" + "".join(f"{code[:14]:>16}" for code in codes))
    for point in curve:
        values = point["test_by_rationale_mean"]
        print(f"{point['fraction']:>9.2f}" + "".join(f"{values.get(c, 0):>16.3f}" for c in codes))
    if len(curve) >= 2:
        last, prev = curve[-1], curve[-2]
        step = (last["test_accuracy_mean"] - prev["test_accuracy_mean"]) * 100
        print(
            f"\nLast step ({prev['fraction']:.2f} -> {last['fraction']:.2f}): "
            f"{step:+.1f} pts test accuracy."
        )
    print(f"Summary: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
