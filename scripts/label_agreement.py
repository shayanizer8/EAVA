"""Agreement between the dataset labels and a second annotator's blind labels.

The second annotator's CSV has columns pair_id, calm_action, other_action. Each pair gives
two labelling decisions (calm and other tone). Reports raw agreement and Cohen's kappa
overall, per version, and per rationale code, and writes every disagreement to a CSV for
the team to settle.
"""

import argparse
import csv
import glob
from collections import Counter, defaultdict
from pathlib import Path

ACTIONS = ("Proceed", "Clarify", "Escalate")


def cohen_kappa(first: list[str], second: list[str]) -> float:
    n = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / n
    count_a, count_b = Counter(first), Counter(second)
    expected = sum(count_a[k] * count_b[k] for k in ACTIONS) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator", type=Path, help="CSV of the second annotator's labels")
    parser.add_argument("--scenarios", default="research/scenarios/*.csv")
    parser.add_argument("--out", type=Path, default=Path("research/label_audit/disagreements.csv"))
    args = parser.parse_args()

    gold = {row["pair_id"]: row for f in sorted(glob.glob(args.scenarios)) for row in read_csv(f)}
    second = {row["pair_id"]: row for row in read_csv(args.annotator)}
    missing = sorted(set(gold) ^ set(second))
    if missing:
        raise SystemExit(f"pair ids differ between files: {missing[:10]}")

    decisions = []  # (pair_id, version, tone, rationale, dataset label, annotator label)
    for pid in sorted(gold):
        g, s = gold[pid], second[pid]
        decisions.append((pid, "calm", "Calm", g["rationale_code"], g["calm_action"], s["calm_action"]))
        decisions.append(
            (pid, "other", g["other_tone"], g["rationale_code"], g["other_action"], s["other_action"])
        )

    def report(name: str, rows: list[tuple]) -> None:
        a, b = [r[4] for r in rows], [r[5] for r in rows]
        agree = sum(x == y for x, y in zip(a, b)) / len(rows)
        print(f"{name:<28}{len(rows):>6}{agree:>10.1%}{cohen_kappa(a, b):>9.3f}")

    print(f"{'group':<28}{'labels':>6}{'agree':>10}{'kappa':>9}")
    report("all decisions", decisions)
    for version in ("calm", "other"):
        report(f"version: {version}", [d for d in decisions if d[1] == version])
    by_code: dict[str, list[tuple]] = defaultdict(list)
    by_tone: dict[str, list[tuple]] = defaultdict(list)
    for d in decisions:
        by_code[d[3]].append(d)
        by_tone[d[2]].append(d)
    for code in sorted(by_code):
        report(f"rationale: {code}", by_code[code])
    for tone in sorted(by_tone):
        report(f"tone: {tone}", by_tone[tone])

    confusion = Counter((d[4], d[5]) for d in decisions if d[4] != d[5])
    print("\nDisagreements (dataset -> annotator):")
    for (a, b), n in confusion.most_common():
        print(f"  {a:>8} -> {b:<8} {n}")
    pairs_disagreeing = sorted({d[0] for d in decisions if d[4] != d[5]})
    print(f"Pairs with at least one disagreement: {len(pairs_disagreeing)} of {len(gold)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(
            ["pair_id", "rationale_code", "agent_prompt", "sentence", "other_tone",
             "dataset_calm", "dataset_other", "annotator_calm", "annotator_other", "decision"]
        )
        for pid in pairs_disagreeing:
            g, s = gold[pid], second[pid]
            writer.writerow(
                [pid, g["rationale_code"], g["agent_prompt"], g["sentence"], g["other_tone"],
                 g["calm_action"], g["other_action"], s["calm_action"], s["other_action"], ""]
            )
    print(f"Disagreements written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
