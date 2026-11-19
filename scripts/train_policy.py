"""Train one decision policy (emotion-aware or transcript-only baseline) from a config."""

import argparse
import json
from pathlib import Path

from research.policy.config import TrainConfig
from research.policy.model import train


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="YAML file in configs/")
    parser.add_argument("--data", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--out", type=Path, help="run folder (default runs/<run_name>)")
    parser.add_argument(
        "--base-model", help="override base_model, e.g. a tiny model for smoke tests"
    )
    parser.add_argument("--epochs", type=int, help="override epochs")
    parser.add_argument("--seed", type=int, help="override seed")
    parser.add_argument(
        "--train-fraction", type=float, help="keep this share of training families (0-1]"
    )
    parser.add_argument("--limit", type=int, help="cap examples per split (smoke tests only)")
    args = parser.parse_args()

    config = TrainConfig.from_yaml(args.config)
    overrides = {}
    if args.base_model:
        overrides["base_model"] = args.base_model
    if args.epochs:
        overrides["epochs"] = args.epochs
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.train_fraction is not None:
        overrides["train_fraction"] = args.train_fraction
    if overrides:
        config = TrainConfig(**(config.to_dict() | overrides))
    out = args.out or Path("runs") / config.run_name
    summary = train(config, args.data, out, limit=args.limit)
    print(
        json.dumps(
            {key: summary[key] for key in ("best_val_macro_f1", "latency", "device")}, indent=2
        )
    )
    print(f"Run saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
