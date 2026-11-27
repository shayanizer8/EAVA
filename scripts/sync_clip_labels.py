"""Bring the audio test set and its stored results in line with the current scenario labels.

After scenario labels change (e.g. the label audit), this updates, in place:
- the clip manifest's gold_action and rationale_code (what the Demo screen calls the
  expected action);
- the stored audio evaluation (clips.jsonl gold, and the decision metrics, paired
  correctness and McNemar test in summary.json), rescored from the recorded decisions;
- optionally the text test comparison, rebuilt from saved policy predictions.

The models' decisions are not changed; only the gold labels they are scored against.
Originals are copied to *.bak the first time.
"""

import argparse
import csv
import glob
import json
import shutil
from dataclasses import replace
from pathlib import Path

from research.audio.tts import read_manifest, write_manifest
from research.policy.metrics import Prediction, decision_metrics, mcnemar, paired_correctness
from shared.contracts import Action


def backup(path: Path) -> None:
    bak = path.with_name(path.name + ".bak")
    if path.exists() and not bak.exists():
        shutil.copy2(path, bak)


def scenario_labels(pattern: str) -> dict[str, dict[str, str]]:
    rows = {}
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8", newline="") as handle:
            rows.update({row["pair_id"]: row for row in csv.DictReader(handle)})
    return rows


def gold_for(row: dict[str, str], tone: str) -> str:
    return row["calm_action"] if tone == "Calm" else row["other_action"]


def sync_manifest(manifest: Path, labels: dict) -> int:
    clips = read_manifest(manifest)
    changed = 0
    updated = []
    for clip in clips:
        row = labels[clip.pair_id]
        new = replace(clip, gold_action=gold_for(row, clip.tone), rationale_code=row["rationale_code"])
        changed += new.gold_action != clip.gold_action
        updated.append(new)
    backup(manifest)
    write_manifest(manifest, updated)
    return changed


def sync_audio_results(results: Path, labels: dict) -> int:
    clips_path, summary_path = results / "clips.jsonl", results / "summary.json"
    rows = [json.loads(line) for line in clips_path.read_text(encoding="utf-8").splitlines() if line]
    changed = 0
    for row in rows:
        pair_id, tone = row["clip_id"].rsplit("-", 1)
        new = gold_for(labels[pair_id], row["tone"])
        changed += new != row["gold"]
        row["gold"] = new

    def scored(key: str) -> list[Prediction]:
        return [
            Prediction(
                f"{r['clip_id'].rsplit('-', 1)[0]}-{r['tone'].lower()}-audio-01",
                Action(r["gold"]),
                Action(r[key]),
                {},
            )
            for r in rows
        ]

    emotion, baseline = scored("emotion_policy"), scored("baseline_policy")
    oracle = scored("emotion_policy_oracle_transcript")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["emotion_aware"] = decision_metrics(emotion) | {"paired": paired_correctness(emotion)}
    summary["baseline"] = decision_metrics(baseline) | {"paired": paired_correctness(baseline)}
    summary["emotion_aware_oracle_transcript"] = decision_metrics(oracle) | {
        "paired": paired_correctness(oracle)
    }
    summary["mcnemar_emotion_vs_baseline"] = mcnemar(emotion, baseline)
    summary["labels"] = "rescored on the current scenario labels by scripts/sync_clip_labels.py"
    for path in (clips_path, summary_path):
        backup(path)
    with clips_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return changed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios", default="research/scenarios/*.csv")
    parser.add_argument("--manifest", type=Path, default=Path("data/audio_gemini/manifest.csv"))
    parser.add_argument("--audio-results", type=Path, nargs="*", default=[Path("runs/audio_eval")])
    args = parser.parse_args()

    labels = scenario_labels(args.scenarios)
    print(f"manifest: {sync_manifest(args.manifest, labels)} expected actions changed")
    for results in args.audio_results:
        if (results / "clips.jsonl").exists():
            print(f"{results}: {sync_audio_results(results, labels)} gold labels changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
