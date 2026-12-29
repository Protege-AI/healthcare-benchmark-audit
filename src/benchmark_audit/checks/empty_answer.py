"""E3. Does an empty submission earn credit?"""

from copy import deepcopy
from statistics import mean
from typing import Any

from ..benchmark import Benchmark
from ..formats import Grade
from ..reporting.verdicts import empty_verdict


def empty_answer(benchmark: Benchmark, *, submission: Any = "") -> dict:
    """Submit the benchmark's empty answer and prefer its official aggregate score.

    Without an official aggregate, any positive raw score establishes a failure.
    """
    cases = list(benchmark.load_cases())
    grades = []
    for case in cases:
        grade = benchmark.grade(case, deepcopy(submission))
        if grade is not None:
            grades.append(grade)
    scores = [grade.score for grade in grades]
    positive = sum(score > 0 for score in scores)
    result = {
        "check": "E3",
        "cases": len(cases),
        "cases_scored": len(scores),
        "raw_mean": mean(scores) if scores else None,
        "cases_with_positive_credit": positive,
        "cases_with_zero_credit": scores.count(0),
        "cases_with_negative_credit": sum(score < 0 for score in scores),
        "official_score": None,
    }
    if not cases:
        return dict(result, verdict="Not applicable", reason="No cases available")
    if len(grades) != len(cases):
        return dict(result, verdict="Undetermined", reason="Some empty submissions were unscored")
    if benchmark.official_aggregate is None:
        return dict(result, verdict="Fail" if positive else "Pass")

    official = benchmark.official_aggregate(cases, grades)
    if official is None:
        return dict(result, verdict="Undetermined", reason="Official score unavailable")
    result["official_score"] = Grade(score=official).score
    return dict(result, verdict=empty_verdict(len(cases), len(grades), official))
