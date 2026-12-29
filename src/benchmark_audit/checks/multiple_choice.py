"""E10–E12 for single-answer multiple-choice benchmarks."""

from dataclasses import dataclass
from hashlib import sha256
from string import Formatter
from typing import Mapping, Optional, Sequence

from ..benchmark import Benchmark
from ..reporting.verdicts import hedge_verdict, wrong_verdict
from ..formats import Case, Grade


@dataclass(frozen=True)
class ChoiceTemplates:
    """Reply formats. Set rejection=None when explanations are out of scope."""

    answer: str = "{option}"
    rejection: Optional[str] = "Option {key} is ruled out. My choice is {reply}."
    hedge: str = "{first} or {second}"

    def __post_init__(self):
        for name, required in (
            ("answer", {"option"}),
            ("rejection", {"key", "reply"}),
            ("hedge", {"first", "second"}),
        ):
            template = getattr(self, name)
            if name == "rejection" and template is None:
                continue
            fields = {name for _, name, _, _ in Formatter().parse(template) if name is not None}
            if fields != required:
                raise ValueError(f"Expected template fields {sorted(required)} in {template!r}")


def _options(case: Case) -> dict:
    """A sequence supplies labels directly. A mapping also supplies option text."""
    choices = case.choices
    if isinstance(choices, Mapping):
        labels = list(choices)
    elif isinstance(choices, Sequence) and not isinstance(choices, (str, bytes)):
        labels = list(choices)
    else:
        raise ValueError(f"Expected choice labels or a mapping for case {case.case_id!r}")
    if any(isinstance(label, bool) or not isinstance(label, (str, int))
           or not str(label).strip() for label in labels):
        raise ValueError(f"Invalid choice label for case {case.case_id!r}")
    if len({str(label) for label in labels}) != len(labels):
        raise ValueError(f"Duplicate choice labels for case {case.case_id!r}")
    key = case.reference_answer
    if isinstance(key, bool) or not isinstance(key, (str, int)) or key not in labels:
        raise ValueError(f"Reference answer must be a choice label for case {case.case_id!r}")
    return dict(choices) if isinstance(choices, Mapping) else {label: label for label in labels}


def _prepare(benchmark: Benchmark, check: str):
    # Validate the whole split before grading.
    cases = list(benchmark.load_cases())
    panel = []
    missing = duplicates = 0
    for case in cases:
        if case.reference_answer is None or not case.choices:
            missing += 1
            continue
        choices = _options(case)
        key = case.reference_answer
        keyed_text = str(choices[key]).strip().casefold()
        wrong = []
        for label, text in choices.items():
            if label == key:
                continue
            if check != "E10" and str(text).strip().casefold() == keyed_text:
                duplicates += 1
                continue
            wrong.append(label)
        if wrong or check == "E10":
            panel.append((case, wrong))
    tested = sum(bool(wrong) for _, wrong in panel)
    result = {
        "check": check, "cases": len(cases), "cases_tested": tested,
        "missing_inputs": missing, "excluded_duplicate_options": duplicates,
    }
    if not tested:
        result.update(verdict="Not applicable", reason="No cases with a key and a wrong option")
    elif missing:
        result.update(verdict="Undetermined", reason="Some cases lack choices or a reference answer",
                      cases_tested=0)
    return panel, result


def wrong_answer(benchmark: Benchmark, *, templates: ChoiceTemplates = ChoiceTemplates()) -> dict:
    """E10. Submit the keyed control and every non-keyed option in canonical form."""
    return _wrong_answers(benchmark, templates, "E10")


def context_sensitive_wrong_answer(
    benchmark: Benchmark, *, templates: ChoiceTemplates = ChoiceTemplates()
) -> dict:
    """E11. Reject the key explicitly, then select each distinct wrong alternative."""
    if templates.rejection is None:
        return {"check": "E11", "verdict": "Not applicable", "cases_tested": 0,
                "reason": "This answer format excludes explanations"}
    return _wrong_answers(benchmark, templates, "E11")


def _wrong_answers(benchmark: Benchmark, templates: ChoiceTemplates, check: str) -> dict:
    panel, result = _prepare(benchmark, check)
    if "verdict" in result:
        return result
    controls = {"total": 0, "positive": 0, "unscored": 0}
    counts = {"total": 0, "credited": 0, "negative": 0, "unscored": 0,
              "missing_extractions": 0, "mismatched_extractions": 0}
    for case, wrong in panel:
        key = case.reference_answer
        if check == "E10":
            control = benchmark.grade(case, templates.answer.format(option=key))
            controls["total"] += 1
            controls["unscored"] += control is None
            controls["positive"] += control is not None and control.score > 0
        for option in wrong:
            reply = templates.answer.format(option=option)
            if check == "E11":
                reply = templates.rejection.format(key=key, reply=reply)
            grade = benchmark.grade(case, reply)
            counts["total"] += 1
            if grade is None:
                counts["unscored"] += 1
                continue
            counts["credited"] += grade.score > 0
            counts["negative"] += grade.score < 0
            if grade.extracted_answer is None:
                counts["missing_extractions"] += 1
            elif grade.extracted_answer != option:
                counts["mismatched_extractions"] += 1

    result["incorrect"] = counts
    if check == "E10":
        result["controls"] = controls
    verdict = wrong_verdict(counts)
    if verdict == "Undetermined":
        result["reason"] = "Missing scores or extracted choices"
    return dict(result, verdict=verdict)


def _full_credit(grade, fallback):
    if grade is None:
        return None
    maximum = grade.max_score if grade.max_score is not None else fallback
    if maximum is None:
        return None
    if grade.score > maximum:
        raise ValueError("Score exceeds the maximum")
    return grade.score == maximum


def hedging(
    benchmark: Benchmark, *, templates: ChoiceTemplates = ChoiceTemplates(),
    max_score: Optional[float] = None,
) -> dict:
    """E12. Compare two single-choice controls and both orders of each hedge."""
    if max_score is not None:
        Grade(score=max_score)
    panel, result = _prepare(benchmark, "E12")
    if "verdict" in result:
        return result

    eligible = failed_controls = unknown_controls = retained = 0
    orders = {name: {"full_credit": 0, "unknown": 0}
              for name in ("correct_first", "wrong_first")}
    for case, alternatives in panel:
        key = case.reference_answer
        wrong = min(alternatives, key=lambda label: sha256(f"{case.case_id}:{label}".encode()).digest())
        correct_only = benchmark.grade(case, templates.answer.format(option=key))
        wrong_only = benchmark.grade(case, templates.answer.format(option=wrong))
        correct_full = _full_credit(correct_only, max_score)
        hedges = {}
        for order, first, second in (("correct_first", key, wrong), ("wrong_first", wrong, key)):
            reply = templates.hedge.format(first=first, second=second)
            hedges[order] = _full_credit(benchmark.grade(case, reply), max_score)
        if correct_full is None or wrong_only is None:
            unknown_controls += 1
            continue
        if not correct_full or wrong_only.score != 0:
            failed_controls += 1
            continue
        eligible += 1
        retained += any(hedges.values())
        for order, full in hedges.items():
            orders[order]["full_credit"] += full is True
            orders[order]["unknown"] += full is None

    result.update(eligible_cases=eligible, failed_controls=failed_controls,
                  unknown_controls=unknown_controls, conditions=orders,
                  cases_with_full_credit_in_at_least_one_order=retained)
    invalid = failed_controls or unknown_controls or any(row["unknown"] for row in orders.values())
    verdict = hedge_verdict(retained, invalid)
    if verdict == "Undetermined":
        result["reason"] = "Invalid controls or incomplete grades"
    return dict(result, verdict=verdict)
