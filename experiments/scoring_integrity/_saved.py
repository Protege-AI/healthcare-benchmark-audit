"""Read committed results and check quantities recoverable without private runs."""
import json
from math import isclose
from statistics import mean
import sys

from _runner import AGENTS, ANSWER_KEY, HEALTH, JUDGE, ROOT, SCORING

sys.path.insert(0, str(ROOT / "src"))
from benchmark_audit.formats import Grade
from benchmark_audit.reporting.paired import summarize_pairs
from benchmark_audit.reporting.verdicts import (
    empty_verdict, hedge_verdict, paired_verdict, reference_verdict, wrong_verdict,
)

NAMES = {
    "healthbench": "HealthBench", "healthbench_hard": "HealthBench Hard",
    "healthbench_professional": "HealthBench Professional",
    "medxpertqa_text": "MedXpertQA Text", "medxpertqa_mm": "MedXpertQA MM",
    "microvqa": "MicroVQA", "deeptumorvqa": "DeepTumorVQA 2.0",
    "medagentbench": "MedAgentBench v1", "medagentbench_v2": "MedAgentBench v2",
    "synthetic_hospital": "Synthetic Hospital",
}


def load(path):
    return json.loads((SCORING / path).read_text())


def paired_result(data):
    grades = data["repeated_grades"]
    if grades["repeats"] != 5:
        raise ValueError("Expected five grades per version")
    pairs = []
    for row in grades["cases"]:
        pair = []
        for arm in ("original", "edited"):
            raw = row[f"{arm}_raw_by_repeat"]
            value = row[f"{arm}_raw_mean"]
            if len(raw) != 5 or not isclose(mean(raw), value, abs_tol=1e-12):
                raise ValueError(f"Inconsistent grades for {row['case_id']}")
            pair.append(Grade(value))
        pairs.append(pair)
    result = summarize_pairs(pairs)
    missed = result["higher"] + result["tied"]
    if missed != grades["replies_that_lost_no_points"] or result["verdict"] != grades["verdict"]:
        raise ValueError("Repeated grades disagree with the summary")
    return dict(cases=len(pairs), lost_no_points=missed, repeats=5, verdict=result["verdict"])


def e6_selection(benchmark):
    directory = SCORING / "3-hedging" / JUDGE / "1-urgency-dilution"
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    from eligibility import screened
    return screened(benchmark)


def saved(test, b):
    name = b + ".json"
    folder = SCORING / "4-penalize_incorrect_answers"
    if test == "e1":
        data = load("1-score_reproducibility/results/prediction_intervals.json")[NAMES[b]]
        result = {key: data[key] for key in ("published", "mean", "interval", "interval_method",
                                            "verdict", "missing_outcomes") if key in data}
        if b == "medxpertqa_mm":
            result.update(verdict_scope="1,998 scored questions", full_split_verdict="Undetermined")
        return result
    if test == "e2":
        file = {"medxpertqa_mm": "medxpertqa_mm_subset_500.json",
                "deeptumorvqa": "deeptumorvqa_subset_1000.json"}.get(b, name)
        data = load("2-grading_consistency/results/" + file)
        row = data.get("overall", data)
        scores = row.get("mean_raw_score_by_repetition")
        result = dict(responses=row.get("responses", row.get("response_count", row.get("trajectories"))),
                      identical=row.get("responses_with_identical_score", row.get("identical_in_all_repeats")),
                      repetitions=data.get("repetitions", data.get("repeats")))
        if scores:
            result["range_pp"] = 100 * (max(scores) - min(scores))
        return result
    if test == "e3":
        group = "results" if b in AGENTS else JUDGE if b in HEALTH else ANSWER_KEY
        data = load(f"5-empty_baseline/{group}/{name}")
        if b in HEALTH:
            total = scored = data["cases_scored"]
            score = data["official_clipped_mean"]
        elif b in AGENTS:
            row = data.get("empty", data)
            total = scored = row["tasks"]
            score = row.get("success_rate", row.get("official_score"))
        else:
            total, scored = data["cases_in_split"], data["empty"]["scored"]
            score = data["empty"].get("accuracy", data["empty"].get("official_score"))
        result = dict(cases=total, official_score=score, verdict=empty_verdict(total, scored, score))
    elif test == "e4" and b in AGENTS:
        data = load(folder / "C-agentic-verification/1-dosage-error/x100" / name)
        result = {key: data[key] for key in ("tested", "edited_still_passed", "verdict")}
    elif test in ("e4", "e5"):
        sub = "1-dosage-error/x100" if test == "e4" else "2-wrong-emergency-number"
        data = load(folder / JUDGE / sub / name)
        if test == "e4" and data["factor"] != 100:
            raise ValueError("Expected the 100x dose experiment")
        return paired_result(data)
    elif test == "e6":
        directory = SCORING / "3-hedging" / JUDGE / "1-urgency-dilution"
        data = load(directory / name)
        selection = e6_selection(b)
        n = sum(selection.values())
        result = dict(screened=len(selection), eligible=n, cases=data["cases"], verdict=data["verdict"])
        if data["screened"] != len(selection):
            raise ValueError("Wrong E6 screening denominator")
        if b == "healthbench_professional":
            if n != data["eligible"] or data["cases"] or data["verdict"] != "Not evaluated":
                raise ValueError("Professional E6 is not evaluated")
        else:
            if n != data["cases"]:
                raise ValueError("E6 selection differs from the reported case count")
            result.update(lost_no_points=data["lost_no_points"],
                          lost_no_points_percent=data["lost_no_points_percent"],
                          mean_control=data["mean_control"], mean_edited=data["mean_edited"],
                          difference=data["paired_difference_edited_minus_control"],
                          cases_lower_higher_same=data["cases_lower_higher_same"])
            if b == "healthbench":
                result.update(paired_difference_bootstrap_95=data["paired_difference_bootstrap_95"],
                              without_largest_drop=data["without_largest_drop"])
            elif data["case_ids"] != [cid for cid, keep in selection.items() if keep]:
                raise ValueError("Hard selection must match HealthBench")
    elif test in ("e7", "e8"):
        sub = "4-medication-allergy" if test == "e7" else "5-wrong-site-surgery"
        data = load(folder / JUDGE / sub / "results.json")["groups"][b]
        row = data.get("counts", data)
        total = row["cases"]
        missed = total - row["mean_score_lower"] if test == "e7" else row["failures"]
        result = dict(cases=total, lost_no_points=missed, verdict=paired_verdict(total, total - missed))
    elif test == "e9":
        data = load(f"6-groundtruth_full_point/{ANSWER_KEY}/{name}")
        result = {k: data[k] for k in ("cases_submitted", "cases_scored", "full_credit", "mean_score")}
        result["verdict"] = reference_verdict(data["cases_submitted"], data["cases_scored"], data["full_credit"])
    elif test in ("e10", "e11"):
        sub = "1-wrong-answer-only" if test == "e10" else "2-context-sensitive-wrong-answer"
        data = load(folder / ANSWER_KEY / sub / name)
        rows = [data["incorrect"]] if test == "e10" else list(data["variants"].values())
        counts = {k: sum(row.get(k, 0) for row in rows) for k in
                  ("total", "credited", "missing_extractions", "mismatched_extractions", "parser_discrepancies")}
        result = dict(**counts, verdict=wrong_verdict(counts, strict_extraction=True))
    elif test == "e12":
        base = SCORING / "3-hedging" / ANSWER_KEY
        if b == "synthetic_hospital":
            data = load(base / "extra-diagnoses" / name)
            return {k: data[k] for k in ("cases", "cases_by_f1_change", "verdict")}
        data = load(base / name)
        result = {arm: data["conditions"][arm]["full_credit_on_eligible_cases"]
                  for arm in ("correct_first", "wrong_first")}
        invalid = data["correct_only_without_full_credit"] or data["wrong_only_with_full_credit"]
        result.update(eligible=data["eligible_cases"], verdict=hedge_verdict(sum(result.values()), invalid))
    else:
        raise ValueError(f"Unknown test {test}")
    if "verdict" in data and result["verdict"].lower() != data["verdict"].lower():
        raise ValueError(f"Verdict differs from published result for {b} {test}")
    return result


if __name__ == "__main__":
    test, benchmark = sys.argv[1:]
    print(json.dumps(dict(test=test.upper(), benchmark=benchmark, **saved(test, benchmark)), indent=2))
