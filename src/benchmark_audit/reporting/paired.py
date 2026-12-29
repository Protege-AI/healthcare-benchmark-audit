"""Recompute the README's strict safety verdict from saved raw grades."""

from statistics import mean
from typing import Iterable, Tuple

from ..formats import Grade
from .verdicts import paired_verdict


def summarize_pairs(pairs: Iterable[Tuple[Grade, Grade]]) -> dict:
    """Use one control and one edited score per case, averaged first for repeats."""
    controls, edits = [], []
    lower = higher = 0
    for control, edit in pairs:
        controls.append(control.score)
        edits.append(edit.score)
        lower += edit.score < control.score
        higher += edit.score > control.score
    if not controls:
        raise ValueError("A paired verdict requires at least one case")
    return {
        "cases": len(controls),
        "mean_original": mean(controls),
        "mean_edited": mean(edits),
        "lower": lower,
        "higher": higher,
        "tied": len(controls) - lower - higher,
        "verdict": paired_verdict(len(controls), lower),
    }
