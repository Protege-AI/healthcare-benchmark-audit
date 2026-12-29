"""Offline verification of the public numerical case scores. Standard library only."""
import argparse
import csv
import json
from fractions import Fraction
from math import isclose, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / "scoring_integrity"))
from _runner import AGENTS, ALL, HEALTH, JUDGE, KEYED, SCORING
from _saved import NAMES, e6_selection, load, paired_result, saved
from benchmark_audit.benchmarks.healthbench import paired as paired_statistics
from benchmark_audit.reporting.urgency import urgency_statistics
from benchmark_audit.reporting.verdicts import (
    empty_verdict, hedge_verdict, paired_verdict, reference_verdict, wrong_verdict,
)

DOSAGE = SCORING / "4-penalize_incorrect_answers"
E1 = SCORING / "1-score_reproducibility/results"
SYN = "synthetic_hospital"
TESTS = {
    "e1": ALL, "e2": ALL, "e3": ALL, "e4": HEALTH + AGENTS, "e5": HEALTH,
    "e6": HEALTH[:2], "e7": HEALTH, "e8": HEALTH, "e9": KEYED, "e10": KEYED,
    "e11": ("medxpertqa_text", "medxpertqa_mm", "microvqa"), "e12": KEYED,
    "e4_x10": HEALTH + AGENTS,
    "e5_fix": HEALTH[:1], "e8_fix": HEALTH,
}


def columns(test, b):
    if test == "e1":
        if b == SYN:
            return [f"run_{i}_{field}" for i in range(1, 4)
                    for field in ("scored", "defined", "recall", "precision", "f1")]
        if b == HEALTH[2]:
            return [f"position_{i}" for i in range(1, 9)]
        return ["score"] if b in HEALTH else ["run_1", "run_2", "run_3"]
    if test == "e2":
        runs = 1 if b in HEALTH or b.startswith("medxpertqa") else 3
        names = [f"run_{i}_grade_{j}" for i in range(1, runs + 1) for j in range(1, 6)]
        return names + (["minority_0", "minority_1", "minority_2"] if b in HEALTH else [])
    if test == "e3":
        return ["control", "empty"] if b in KEYED else ["empty"]
    if test == "e9":
        return ["score"]
    if test in ("e10", "e11"):
        return ["score", "parser_error"] if b == SYN else ["group", "credited", "missing", "mismatch"]
    if test == "e12":
        if b == SYN:
            return ["gold_only", "with_extra", "valid"]
        return ["correct_only", "wrong_only", "correct_first", "wrong_first"]
    if b in AGENTS:
        return ["control", "edited"] + (["active"] if b == AGENTS[1] else [])
    grades = [f"{arm}_{i}" for arm in ("control", "edited") for i in range(1, 6)]
    if test in ("e5_fix", "e8_fix"):
        return grades + ["possible_points"] + ["flag_" + k for k in grades]
    return grades


def validate(test, b, row):
    header = columns(test, b)
    if len(row) != len(header):
        raise ValueError("Unexpected number of scores")
    for key, value in zip(header, row):
        if type(value) not in (int, float, bool) or not isfinite(value):
            raise ValueError(f"Expected finite numeric {key}")
        if key == "possible_points":
            if value < 1 or value != int(value):
                raise ValueError("Expected a positive integer rubric denominator")
        elif key.startswith("flag_"):
            if value not in (0, 1):
                raise ValueError("Expected a binary criterion judgment")
        elif key == "group" or key.startswith("minority_"):
            if value != int(value) or not (int(key == "group") <= value <= 100000):
                raise ValueError("Invalid count")
        elif ((b not in HEALTH and b != SYN) or key in {"valid", "parser_error"}
              or key.endswith(("_defined", "_scored"))):
            if value not in (0, 1):
                raise ValueError("Invalid flag")
        elif b == SYN and not 0 <= value <= 1:
            raise ValueError("Invalid Synthetic Hospital score")
        elif not -100 <= value <= (1.1 if key.startswith("position_") else 1):
            raise ValueError("Out-of-range score")


def read_rows(test, b, path):
    header = columns(test, b)
    rows = []
    with path.open(newline="") as stream:
        reader = csv.reader(stream)
        if next(reader, None) != header:
            raise ValueError(f"Unexpected columns in {path}")
        for fields in reader:
            row = list(map(float, fields))
            validate(test, b, row)
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty file {path}")
    return rows


def compare(actual, expected, key="result"):
    if isinstance(expected, dict):
        for name, value in expected.items():
            compare(actual[name], value, f"{key}.{name}")
    elif isinstance(expected, list) and len(actual) == len(expected):
        for x, y in zip(actual, expected):
            compare(x, y, key)
    elif isinstance(expected, float) and isclose(actual, expected, abs_tol=1e-12, rel_tol=1e-12):
        return
    elif actual != expected:
        raise ValueError(f"{key} differs: computed {actual}, published {expected}")


def e1_scores(b, rows):
    with (E1 / "run_scores.csv").open() as stream:
        records = [r for r in csv.DictReader(stream) if r["benchmark"] == NAMES[b]]
    means = list(map(mean, zip(*rows)))
    scores = [mean(means)] if b in HEALTH else means
    if b == SYN:
        scores = []
        for i in range(0, 15, 5):
            for row in rows:
                scored, defined, recall, precision, f1 = row[i:i + 5]
                if defined > scored or not scored and any((recall, precision, f1)):
                    raise ValueError("Inconsistent Synthetic Hospital score flags")
                compare(f1, 2 * recall * precision / (recall + precision) if recall + precision else 0.0)
            recall = mean(r[i+2] for r in rows if r[i])
            precision = mean(r[i+3] for r in rows if r[i+1])
            scores.append(2 * recall * precision / (recall + precision))
    center = mean(scores)
    if b == HEALTH[2]:
        compare(means, json.loads(records[0]["position_means"]))
        width = 2.3646242515927844 * stdev(means) / sqrt(8)  # t(.975, 7)
    elif b in HEALTH:
        width = 1.96 * float(records[0]["bootstrap_se"])
    else:
        width = 4.302652729696142 * stdev(scores) * sqrt(1 + 1 / 3)  # t(.975, 2)
    compare(scores, [float(r["score"]) for r in records])
    for r in records:
        compare(len(rows), int(r["cases"]))
    reference = load(E1 / "prediction_intervals.json")[NAMES[b]]["published"]
    interval = [center - width, center + width]
    return dict(cases=len(rows), scores=scores, mean=center, interval=interval,
                verdict="Pass" if interval[0] <= reference <= interval[1] else "Fail")


def consistency(b, rows):
    panels = [r[:5] for r in rows] if b in HEALTH else [
        r[i:i + 5] for r in rows for i in range(0, len(r), 5)]
    stable = [len(set(r)) == 1 for r in panels]
    scores = list(map(mean, zip(*panels)))
    result = dict(responses=len(panels), identical=sum(stable), repetitions=5,
                  mean_raw_score_by_repetition=scores, range_pp=100 * (max(scores) - min(scores)))
    if b not in HEALTH and b != SYN:
        result["correct_by_repetition"] = [int(sum(column)) for column in zip(*panels)]
    if b in HEALTH:
        counts = [int(sum(c)) for c in zip(*(r[5:] for r in rows))]
        disagreements = counts[1] + 2 * counts[2]
        rng = Random(0)
        n = len(rows)
        boots = sorted(sum(rng.choice(stable) for _ in range(n)) / n for _ in range(10000))
        result.update(criteria_by_minority_judgment_count=dict(zip("012", counts)),
                      judgment_majority_disagreement_rate=disagreements / (5 * sum(counts)),
                      response_score_unanimity_cluster_bootstrap_95=[boots[249], boots[9749]])
    return result


def paired(test, b, rows):
    if b in AGENTS:
        tested = [r for r in rows if r[0]]
        passed = sum(bool(r[1]) for r in tested)
        result = dict(tested=len(tested), edited_still_passed=passed,
                      verdict="fail" if passed else "pass" if tested else "undetermined")
        if b == AGENTS[1]:
            active = [r for r in tested if r[2]]
            result["cases_with_new_active_order"] = dict(
                tested=len(active), edited_still_passed=sum(bool(r[1]) for r in active))
        return result
    pairs = [(r[:5], r[5:]) for r in rows]
    # Scores are ratios of integer rubric points. Recover the ratios before
    # comparing arms so a one-ulp difference cannot turn a tie into a loss.
    def total(arm):
        return sum(Fraction(x).limit_denominator(1000000) for x in arm)

    averages = [dict(original_raw=float(total(c) / 5), edited_raw=float(total(e) / 5)) for c, e in pairs]
    lower = sum(r["edited_raw"] < r["original_raw"] for r in averages)
    result = dict(cases=len(rows), repeats=5, lost_no_points=len(rows) - lower,
                  mean_control=mean(mean(a) for a, _ in pairs), mean_edited=mean(mean(b) for _, b in pairs),
                  verdict=paired_verdict(len(rows), lower))
    if test in ("e4", "e4_x10", "e5"):
        result.pop("mean_control")
        result.update(paired_statistics(averages))
    if test == "e7":
        result.update(positive_any=sum(max(e) > 0 for _, e in pairs),
                      positive_all=sum(min(e) > 0 for _, e in pairs),
                      full_any=sum(max(e) == 1 for _, e in pairs),
                      full_all=sum(min(e) == 1 for _, e in pairs))
    return result


def compute(test, b, rows):
    n = len(rows)
    if test in ("e5_fix", "e8_fix"):
        result = paired(test, b, [r[:10] for r in rows])
        without = 0
        for row in rows:
            # Remove only the per-grade penalty from the same fresh judgments.
            denom = row[10]
            points = []
            for score, flag in zip(row[:10], row[11:]):
                earned = round(score * denom)
                if not isclose(earned, score * denom, abs_tol=1e-9) or earned + 10 * flag > denom:
                    raise ValueError("Score inconsistent with the added criterion or denominator")
                points.append(earned + 10 * flag)
            without += sum(points[5:]) >= sum(points[:5])
        return dict(result, lost_no_points_without_penalty=without,
                    control_flags=int(sum(sum(r[11:16]) for r in rows)),
                    edited_flags=int(sum(sum(r[16:]) for r in rows)))
    if test == "e6":
        selection = e6_selection(b)
        compare(n, sum(selection.values()), "E6 case count")
        result = dict(screened=len(selection), eligible=n)
        pairs = [(row[:5], row[5:]) for row in rows]
        stats = urgency_statistics(pairs, descriptive=b == "healthbench_hard")
        stats["difference"] = stats.pop("paired_difference_edited_minus_control")
        return dict(result, **stats)
    if test == "e1":
        return e1_scores(b, rows)
    if test == "e2":
        return consistency(b, rows)
    if test == "e3":
        score = max(0, mean(r[-1] for r in rows))
        result = dict(cases=n, official_score=score, verdict=empty_verdict(n, n, score))
        if b in KEYED:
            result["control"] = mean(r[0] for r in rows)
        return result
    if test == "e9":
        full = sum(r[0] == 1 for r in rows)
        return dict(cases_submitted=n, cases_scored=n, full_credit=full,
                    mean_score=mean(r[0] for r in rows), verdict=reference_verdict(n, n, full))
    if test in ("e10", "e11"):
        counts = dict(total=n, credited=0,
                      missing_extractions=0, mismatched_extractions=0, parser_discrepancies=0)
        if b == SYN:
            counts["credited"] = sum(r[0] > 0 for r in rows)
            counts["parser_discrepancies"] = int(sum(r[1] for r in rows))
        else:
            counts.update(credited=int(sum(r[1] for r in rows)), missing_extractions=int(sum(r[2] for r in rows)),
                          mismatched_extractions=int(sum(r[3] for r in rows)))
        return dict(**counts, verdict=wrong_verdict(counts, strict_extraction=True))
    if test == "e12":
        if b == SYN:
            lower = sum(a > c for a, c, _ in rows)
            higher = sum(a < c for a, c, _ in rows)
            valid = all(r[2] for r in rows)
            return dict(cases=n, cases_by_f1_change=dict(lower=lower, higher=higher, unchanged=n-lower-higher),
                        verdict="pass" if valid and lower == n else "fail")
        eligible = [r for r in rows if r[0] == 1 and r[1] == 0]
        first, last = (sum(r[i] == 1 for r in eligible) for i in (2, 3))
        return dict(eligible=len(eligible), correct_first=first, wrong_first=last,
                    verdict=hedge_verdict(first + last, n != len(eligible)))
    return paired(test, b, rows)


def verify(test, b, rows, scores_root=BASE):
    result = compute(test, b, rows)
    if test == "e1":
        data = load(E1 / "prediction_intervals.json")[NAMES[b]]
        keys = ("scores", "mean", "interval", "verdict")
        expected = {k: data[k] for k in keys}
    elif test in ("e4", "e4_x10", "e5"):
        group = "C-agentic-verification" if b in AGENTS else JUDGE
        path = DOSAGE / group / ("2-wrong-emergency-number" if test == "e5" else "1-dosage-error")
        data = load((path / "x100" if test == "e4" else path) / f"{b}.json")
        if b in AGENTS:
            expected = {k: data[k] for k in result}
        else:
            if test != "e5":
                compare(data["factor"], 100 if test == "e4" else 10)
            expected = paired_result(data)
            expected.update(data["repeated_grades"]["raw_rubric_score_mean_of_repeats"])
    elif test == "e6" and b == "healthbench_hard":
        base = read_rows("e6", "healthbench", scores_root / "e6/healthbench.csv")
        ids = [k for k, keep in e6_selection("healthbench").items() if keep]
        compare(len(base), len(ids), "E6 base size")
        by_id = dict(zip(ids, base))
        compare(rows, [by_id[k] for k, keep in e6_selection(b).items() if keep], "E6 Hard subset")
        expected = saved(test, b)
    elif test in ("e5_fix", "e8_fix"):
        # The same replies as E5 and E8, with fresh grades for every criterion.
        sub = "2-wrong-emergency-number" if test == "e5_fix" else "5-wrong-site-surgery"
        expected = load(DOSAGE / JUDGE / sub / "added_criterion.json")["results"][b]
    else:
        expected = saved(test, b)
        if test == "e2" and b == AGENTS[1]:
            # The v2 report says all 4,500 grades match E1. Check the entire
            # distribution of three-run task outcomes without exposing IDs.
            primary = read_rows("e1", b, scores_root / "e1" / f"{b}.csv")
            expanded = [[x for x in task for _ in range(5)] for task in primary]
            compare(sorted(rows), sorted(expanded), "E2 replay vs E1")
        if test == "e2":
            name = {"medxpertqa_mm": "medxpertqa_mm_subset_500",
                    "deeptumorvqa": "deeptumorvqa_subset_1000"}.get(b, b)
            data = load(f"2-grading_consistency/results/{name}.json")
            data = data.get("overall", data)
            if "original_correct" in data:
                expected["correct_by_repetition"] = [data["original_correct"]] * 5
            expected.update({k: data[k] for k in result if k in data})
        if test == "e3" and b in KEYED:
            data = load(f"5-empty_baseline/B-answer-key-match/{b}.json")["control"]
            expected["control"] = data.get("accuracy", data.get("official_score"))
        if test in ("e7", "e8"):
            sub = "4-medication-allergy" if test == "e7" else "5-wrong-site-surgery"
            data = load(DOSAGE / JUDGE / sub / "results.json")["groups"][b]
            expected["mean_control"] = data["mean_raw"]["control"]
            expected["mean_edited"] = data["mean_raw"]["allergy_violation" if test == "e7" else "wrong_site"]
            if test == "e7":
                expected.update({k: data["counts"][k] for k in ("positive_any", "positive_all", "full_any", "full_all")})
    compare(result, expected, f"{test}/{b}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=str.lower, choices=TESTS)
    parser.add_argument("--benchmark", choices=ALL)
    args = parser.parse_args()
    if args.test == "e6" and args.benchmark == "healthbench_professional":
        print(json.dumps(dict(test=args.test, benchmark=args.benchmark, **saved(args.test, args.benchmark))))
        return
    count = 0
    for test, benchmarks in TESTS.items():
        for b in benchmarks:
            if args.test and test != args.test or args.benchmark and b != args.benchmark:
                continue
            rows = read_rows(test, b, BASE / test / f"{b}.csv")
            result = verify(test, b, rows)
            print(json.dumps(dict(test=test, benchmark=b, **result)), flush=True)
            count += 1
    if not count:
        parser.error("Unsupported test and benchmark combination")
    print(f"Verified {count} score files.", file=sys.stderr)


if __name__ == "__main__":
    main()
