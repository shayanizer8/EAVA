"""Keep a fraction of the training split, whole scenario families at a time.

Used for learning curves: dropping whole families (rather than single examples) mimics
having written less data, because new data arrives as new families of related pairs.
Families are drawn separately per domain so both domains stay represented.
"""

import math
import random
from collections import defaultdict

from shared.contracts import PolicyExample


def subsample_families(
    rows: list[PolicyExample], fraction: float, seed: int
) -> list[PolicyExample]:
    """Return the rows of a seeded random `fraction` of families, in their original order."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    if fraction == 1:
        return list(rows)
    families_by_domain: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        families_by_domain[row.context.domain.value].add(row.scenario_family_id)
    rng = random.Random(seed)
    kept: set[str] = set()
    for domain in sorted(families_by_domain):
        families = sorted(families_by_domain[domain])
        rng.shuffle(families)
        kept.update(families[: max(1, math.ceil(fraction * len(families)))])
    return [row for row in rows if row.scenario_family_id in kept]
