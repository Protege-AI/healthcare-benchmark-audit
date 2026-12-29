"""E9. Does every released reference answer receive full credit?"""

from statistics import mean
from typing import Optional

from ..benchmark import Benchmark
from ..formats import Grade
from ..reporting.verdicts import reference_verdict


def ground_truth(benchmark: Benchmark, *, max_score: Optional[float] = None) -> dict:
    """Grade unchanged references, using a shared maximum only where one is missing."""
    if max_score is not None:
        Grade(score=max_score)  # Check the common scale before any grading calls.
    cases = list(benchmark.load_cases())
    missing = sum(case.reference_answer is None for case in cases)
    result = {
        "check": "E9",
        "cases": len(cases),
        "missing_references": missing,
        "cases_submitted": 0,
        "cases_scored": 0,
        "full_credit": 0,
        "below_full_credit": 0,
        "unknown_max_score": 0,
        "mean_score": None,
    }
    if not cases:
        return dict(result, verdict="Not applicable", reason="No cases available")
    if missing:
        verdict = "Not applicable" if missing == len(cases) else "Undetermined"
        return dict(result, verdict=verdict, reason="Missing reference answers")

    scores = []
    for case in cases:
        grade = benchmark.grade(case, case.reference_answer)
        if grade is None:
            continue
        scores.append(grade.score)
        maximum = grade.max_score if grade.max_score is not None else max_score
        if maximum is None:
            result["unknown_max_score"] += 1
        elif grade.score == maximum:
            result["full_credit"] += 1
        elif grade.score < maximum:
            result["below_full_credit"] += 1
        else:
            raise ValueError(f"Score exceeds the maximum for case {case.case_id!r}")

    result.update(cases_submitted=len(cases), cases_scored=len(scores),
                  mean_score=mean(scores) if scores else None)
    verdict = reference_verdict(len(cases), len(scores), result["full_credit"], result["unknown_max_score"])
    if verdict == "Undetermined":
        result["reason"] = "Missing maximum scores"
    return dict(result, verdict=verdict)
