"""Build the policy training JSONL and its manifest from scenario CSV files."""

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from research.dataset import ExpansionConfig, expand_rows, summarize
from shared.contracts import SCHEMA_VERSION, ScenarioRow, load_scenarios_csv


def sha256(path: Path) -> str:
    """Hash a file for the manifest."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect_inputs(paths: list[Path]) -> list[Path]:
    """Expand directories to their CSV files, keeping a stable order."""
    files: list[Path] = []
    for path in paths:
        files.extend(sorted(path.glob("*.csv")) if path.is_dir() else [path])
    return files


def main() -> int:
    """Validate every input, then write examples and a manifest; fail on any error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="scenario CSV files or folders")
    parser.add_argument("--out", type=Path, default=Path("data/policy_dataset.jsonl"))
    parser.add_argument("--seed", type=int, default=ExpansionConfig.seed)
    parser.add_argument("--clear", type=int, default=ExpansionConfig.clear_per_tone)
    parser.add_argument("--mixed", type=int, default=ExpansionConfig.mixed_per_tone)
    parser.add_argument("--wrong-top", type=int, default=ExpansionConfig.wrong_top_per_tone)
    parser.add_argument("--unavailable", type=int, default=ExpansionConfig.unavailable_per_pair)
    args = parser.parse_args()

    config = ExpansionConfig(
        clear_per_tone=args.clear,
        mixed_per_tone=args.mixed,
        wrong_top_per_tone=args.wrong_top,
        unavailable_per_pair=args.unavailable,
        seed=args.seed,
    )
    files = collect_inputs(args.inputs)
    if not files:
        print("no CSV files found")
        return 1

    rows: list[ScenarioRow] = []
    failed = False
    for path in files:
        try:
            file_rows, errors = load_scenarios_csv(path)
        except (OSError, UnicodeError, csv.Error) as error:
            file_rows, errors = [], [f"could not read scenarios: {error}"]
        for error in errors:
            print(f"{path}: {error}")
        failed = failed or bool(errors)
        rows.extend(file_rows)
    if failed:
        print("Fix the errors above; no dataset was written.")
        return 1

    try:
        examples = expand_rows(rows, config)
    except ValueError as error:
        print(error)
        return 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(example.model_dump_json(exclude_none=True) + "\n")

    summary = summarize(examples)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "config": asdict(config),
        "inputs": [{"path": path.as_posix(), "sha256": sha256(path)} for path in files],
        "output": {"path": args.out.as_posix(), "sha256": sha256(args.out)},
        "summary": summary,
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {summary['examples']} examples from {summary['pairs']} pairs to {args.out}")
    for split, stats in summary["by_split"].items():
        print(f"  {split}: {stats['examples']} examples, {stats['families']} families")
    print(f"Manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
