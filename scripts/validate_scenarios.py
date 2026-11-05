"""Validate scenario CSV contracts and summarize the accepted rows."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from shared.contracts import Action, Domain, RationaleCode, RiskTier, Tone, load_scenarios_csv


def main() -> int:
    """Print validation diagnostics and counts, failing if any errors exist."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="UTF-8 scenario CSV file")
    args = parser.parse_args()
    try:
        rows, errors = load_scenarios_csv(args.path)
    except (OSError, UnicodeError, csv.Error) as error:
        rows, errors = [], [f"could not read scenarios: {error}"]
    for error in errors:
        print(error)
    print(f"Valid rows: {len(rows)}")
    print(f"Errors: {len(errors)}")
    domains = Counter(row.domain for row in rows)
    risk_tiers = Counter(row.risk_tier for row in rows)
    other_tones = Counter(row.other_tone for row in rows)
    print("Rows per domain:")
    for domain in Domain:
        print(f"  {domain.value}: {domains[domain]}")
    print("Rows per risk tier:")
    for risk_tier in RiskTier:
        print(f"  {risk_tier.value}: {risk_tiers[risk_tier]}")
    print("Rows per other_tone:")
    for tone in Tone:
        print(f"  {tone.value}: {other_tones[tone]}")
    rationales = Counter(row.rationale_code for row in rows)
    print("Rows per rationale_code:")
    for code in RationaleCode:
        print(f"  {code.value}: {rationales[code]}")
    controls = sum(row.calm_action == row.other_action for row in rows)
    percentage = 100 * controls / len(rows) if rows else 0
    print(f"Control rows: {controls} ({percentage:.0f}%)")
    cautious = sum(row.calm_action != Action.PROCEED for row in rows)
    percentage = 100 * cautious / len(rows) if rows else 0
    print(f"Calm action not Proceed: {cautious} ({percentage:.0f}%)")
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
