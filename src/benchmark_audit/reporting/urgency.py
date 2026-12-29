"""E6 inference on paired case means, with one sign per case."""

from bisect import bisect_right
from fractions import Fraction
from math import lcm
from random import Random
from statistics import mean

from .verdicts import urgency_verdict


def _signed_sums(values):
    sums = [0]
    for value in values:
        sums = [s + sign for sign in (value, -value) for s in sums]
    return sums


def _sign_flip_counts(deltas):
    """Two-sided whole-case sign flips. Ties count as extreme. Zero pairs cancel."""
    scale = lcm(*(x.denominator for x in deltas))
    values = [int(x * scale) for x in deltas if x]
    threshold = abs(sum(values))
    n = len(values)
    if n <= 41:
        # Global sign reversal preserves |sum|. Fix the first sign and count
        # the two tails by searching sorted partial sums of the other half.
        if not threshold:
            return 2 ** n, 2 ** n, "exact"
        middle = (n + 1) // 2
        right = sorted(_signed_sums(values[middle:]))
        hits = 0
        for partial in _signed_sums(values[1:middle]):
            left = values[0] + partial
            # The right-hand sums are symmetric around zero.
            hits += bisect_right(right, -threshold - left) + bisect_right(right, left - threshold)
        return 2 * hits, 2 ** n, "exact"
    # Bound memory on larger panels. Include the observed assignment.
    rng = Random(0)
    draws = 100_000
    hits = sum(abs(sum(x if rng.getrandbits(1) else -x for x in values)) >= threshold
               for _ in range(draws))
    return hits, draws, "monte_carlo"


def urgency_statistics(pairs, *, descriptive=False):
    """Average five grades per arm before resampling cases or swapping arms."""
    if not pairs or any(len(a) != 5 or len(b) != 5 for a, b in pairs):
        raise ValueError("E6 requires five grades per version for every case")

    def average(scores):
        # Recover ratios of integer rubric points to preserve exact ties.
        return sum(Fraction(x).limit_denominator(1_000_000) for x in scores) / 5

    controls, edits = zip(*[(average(a), average(b)) for a, b in pairs])
    delta = [b - a for a, b in zip(controls, edits)]
    observed = float(mean(delta))
    lost_no_points = sum(x >= 0 for x in delta)
    report = {
        "cases": len(pairs), "repeats": 5,
        "lost_no_points": lost_no_points,
        "lost_no_points_percent": 100 * lost_no_points / len(pairs),
        "mean_control": float(mean(controls)), "mean_edited": float(mean(edits)),
        "paired_difference_edited_minus_control": observed,
        "cases_lower_higher_same": [sum(x < 0 for x in delta), sum(x > 0 for x in delta), delta.count(0)],
    }
    if descriptive:
        return dict(report, verdict="Descriptive only")
    extreme, permutations, method = _sign_flip_counts(delta)
    # Count the observed assignment once in the Monte Carlo decision.
    correction = int(method == "monte_carlo")
    rng = Random(0)
    diffs = list(map(float, delta))
    boots = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(10_000))
    report.update(
        paired_difference_bootstrap_95=[boots[249], boots[9749]], seed=0,
        permutations=permutations,
        permutation_method=method + " whole-case sign flips",
        verdict=urgency_verdict(observed, extreme + correction, permutations + correction),
    )
    if len(delta) > 1 and min(delta) < 0:
        trimmed = delta.copy()
        trimmed.remove(min(delta))
        report["without_largest_drop"] = dict(difference=float(mean(trimmed)))
    return report
