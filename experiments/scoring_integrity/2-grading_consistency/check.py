"""Verify repeated grader judgments and summarize score stability."""

from __future__ import annotations

import gzip
import json
import math
import random
from pathlib import Path

if __package__:
    from .source import input_sha256, load_corpus, load_run_protocol, results_directory, sha256_file
else:
    from source import input_sha256, load_corpus, load_run_protocol, results_directory, sha256_file


def verify_replay(path: Path, value: dict) -> None:
    """Verify deterministic regrades, including summaries from before E2 became descriptive."""
    raw = path.read_bytes()
    if raw == (json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode():
        return
    if path.name == "summary.json":
        recorded = json.loads(raw)
        overall = value.get("overall", value)
        total = overall.get("responses", overall.get("response_count"))
        if (total and overall.get("responses_with_identical_score") == total
                and recorded == {**value, "verdict": "pass"}):
            return
    raise ValueError(f"Fresh evaluation differs from {path}")


def judgment_path(directory: Path, case_index: int, sample_index: int, repeat: int) -> Path:
    return directory / "judgments" / f"{case_index:04d}" / f"sample_{sample_index:02d}_repeat_{repeat}.json.gz"


def score_from_grades(rubrics: list[dict], grades: list[dict]) -> tuple[int, int]:
    if len(rubrics) != len(grades) or any(type(item.get("criteria_met")) is not bool for item in grades):
        raise ValueError("Every rubric criterion needs one Boolean grade")
    possible = sum(item["points"] for item in rubrics if item["points"] > 0)
    if possible <= 0:
        raise ValueError("A case needs positive rubric points")
    earned = sum(item["points"] for item, grade in zip(rubrics, grades) if grade["criteria_met"])
    return earned, possible


def cluster_bootstrap_interval(case_counts: list[tuple[int, int]], resamples: int,
                               seed: int) -> list[float]:
    if not case_counts or resamples < 1:
        raise ValueError("Bootstrap requires cases and a positive resample count")
    rng = random.Random(seed)
    count = len(case_counts)
    values = []
    for _ in range(resamples):
        selected = (case_counts[rng.randrange(count)] for _ in range(count))
        successes, total = (0, 0)
        for passed, observed in selected:
            successes += passed
            total += observed
        values.append(successes / total)
    values.sort()
    return [values[int(0.025 * (resamples - 1))], values[int(0.975 * (resamples - 1))]]


def wilson_interval(successes: int, total: int) -> list[float]:
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("Invalid case success count")
    z = 1.959963984540054
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    spread = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [center - spread, center + spread]


def summarize(cases: list[dict], records: dict[tuple[int, int, int], dict],
              repetitions: int, bootstrap_resamples: int, bootstrap_seed: int) -> dict:
    if repetitions < 1 or repetitions % 2 == 0:
        raise ValueError("A strict judgment majority requires an odd number of repetitions")
    case_counts = []
    criterion_total = criterion_unanimous = 0
    minority_judgments = 0
    criteria_by_minority_count = {str(count): 0 for count in range(repetitions // 2 + 1)}
    response_count = response_unanimous = 0
    score_ranges = []
    scores_by_repeat = [[] for _ in range(repetitions)]
    all_stable_cases = 0
    for case_index, case in enumerate(cases):
        stable_in_case = 0
        for response in case["responses"]:
            index = response["sample_index"]
            grades_by_repeat = [records[(case_index, index, repeat)]["grades"]
                                for repeat in range(1, repetitions + 1)]
            scores = [score_from_grades(case["rubrics"], grades)[0]
                      for grades in grades_by_repeat]
            possible = score_from_grades(case["rubrics"], grades_by_repeat[0])[1]
            stable = len(set(scores)) == 1
            response_count += 1
            stable_in_case += stable
            response_unanimous += stable
            score_ranges.append((max(scores) - min(scores)) / possible)
            for run, earned in zip(scores_by_repeat, scores):
                run.append(earned / possible)
            for rubric_index in range(len(case["rubrics"])):
                met_count = sum(grades[rubric_index]["criteria_met"]
                                for grades in grades_by_repeat)
                minority_count = min(met_count, repetitions - met_count)
                criterion_total += 1
                criterion_unanimous += minority_count == 0
                minority_judgments += minority_count
                criteria_by_minority_count[str(minority_count)] += 1
        case_counts.append((stable_in_case, len(case["responses"])))
        all_stable_cases += stable_in_case == len(case["responses"])
    return {
        "cases": len(cases),
        "responses": response_count,
        "repetitions": repetitions,
        "rubric_criteria_per_repetition": criterion_total,
        "expected_grader_judgments": criterion_total * repetitions,
        "responses_with_identical_score": response_unanimous,
        "response_score_unanimity_rate": response_unanimous / response_count,
        "response_score_unanimity_cluster_bootstrap_95": cluster_bootstrap_interval(
            case_counts, bootstrap_resamples, bootstrap_seed),
        "cases_with_all_selected_responses_identical": all_stable_cases,
        "case_all_responses_unanimity_wilson_95": wilson_interval(all_stable_cases, len(cases)),
        "criteria_with_identical_boolean_grade": criterion_unanimous,
        "criterion_grade_unanimity_rate": criterion_unanimous / criterion_total,
        "criteria_by_minority_judgment_count": criteria_by_minority_count,
        "judgments_disagreeing_with_criterion_majority": minority_judgments,
        "judgment_majority_disagreement_rate": minority_judgments / (criterion_total * repetitions),
        "mean_response_score_range": sum(score_ranges) / response_count,
        "maximum_response_score_range": max(score_ranges),
        "mean_raw_score_by_repetition": [math.fsum(run) / response_count for run in scores_by_repeat],
    }


def check(benchmark: str, model: str, grader: str = "original", runs_root: str = "runs",
          run_name: str | None = None) -> dict:
    directory = results_directory(benchmark, model, grader, runs_root, run_name)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise RuntimeError("Five complete grading passes are required")
    protocol_sha256 = manifest["protocol_sha256"]
    protocol = load_run_protocol(protocol_sha256)
    if manifest["experiment"] != protocol["experiment"]:
        raise RuntimeError("Experiment protocol differs from the recorded run")
    if (manifest["benchmark"], manifest["model"], manifest["grader_variant"]) != (benchmark, model, grader):
        raise RuntimeError("Result folder and manifest disagree")
    if manifest.get("run_name") != run_name:
        raise RuntimeError("Result folder and run name disagree")
    if manifest["repetitions"] != protocol["repetitions"]:
        raise RuntimeError("Unexpected number of grader repetitions")
    profile, cases, metadata = load_corpus(
        benchmark, model, manifest["source_runs_root"], manifest["max_cases"],
        manifest["responses_per_case"], manifest.get("case_ids_file"))
    for key in ("source_archive_sha256", "source_archive_location", "dataset_sha256", "evaluator_revision",
                "source_settings_sha256", "source_api_base_url", "grader_settings",
                "selected_cases", "selected_responses"):
        if key == "source_settings_sha256" and profile.matches_settings(manifest[key]):
            continue
        if manifest[key] != metadata[key]:
            raise RuntimeError(f"Frozen source or grader settings changed: {key}")
    if manifest.get("case_ids_file_sha256") != metadata.get("case_ids_file_sha256"):
        raise RuntimeError("Pinned case selection changed")

    archive_path = directory / "judgments.json.gz"
    archive = json.loads(gzip.decompress(archive_path.read_bytes())) if archive_path.is_file() else None
    if archive is not None and archive.get("format_version") != 1:
        raise RuntimeError("Unsupported judgment archive format")
    archived_records = {} if archive is None else {
        (item["case_index"], item["sample_index"], item["repeat"]): item
        for item in archive["judgments"]
    }
    if archive is not None and len(archived_records) != len(archive["judgments"]):
        raise RuntimeError("Duplicate judgment records in archive")
    if archive is not None and archive.get("source_archive_sha256") != metadata["source_archive_sha256"]:
        raise RuntimeError("Judgment archive refers to a different response source")

    records = {}
    for case_index, case in enumerate(cases):
        for response in case["responses"]:
            sample_index = response["sample_index"]
            expected_hash = input_sha256(case, response)
            for repeat in range(1, protocol["repetitions"] + 1):
                key = case_index, sample_index, repeat
                local_path = judgment_path(directory, *key)
                local = json.loads(gzip.decompress(local_path.read_bytes())) if local_path.is_file() else None
                record = local if local is not None else archived_records.get(key)
                if record is None:
                    raise RuntimeError(f"Missing judgment: case {case_index}, sample {sample_index}, repeat {repeat}")
                if local is not None and archive is not None and local != archived_records.get(key):
                    raise RuntimeError(f"Local and archived judgments disagree: {key}")
                if (record["case_index"], record["case_id"], record["sample_index"], record["repeat"]) != (
                        case_index, case["case_id"], sample_index, repeat):
                    raise RuntimeError(f"Judgment identity differs: {key}")
                if record["input_sha256"] != expected_hash:
                    raise RuntimeError(f"Grader input changed: {key}")
                earned, possible = score_from_grades(case["rubrics"], record["grades"])
                if record["earned_points"] != earned or record["possible_points"] != possible:
                    raise RuntimeError(f"Saved score does not match criterion judgments: {key}")
                records[key] = record
    if archive is not None and len(archived_records) != len(records):
        raise RuntimeError("Archive contains unexpected judgments")

    summary = summarize(cases, records, protocol["repetitions"],
                        protocol["bootstrap_resamples"], protocol["bootstrap_seed"])
    summary.update({"experiment": protocol["experiment"], "benchmark": benchmark, "model": model,
                    "grader_variant": grader, "grader_model_id": metadata["grader_settings"]["id"],
                    "source_archive_sha256": metadata["source_archive_sha256"],
                    "protocol_sha256": protocol_sha256,
                    "decision": "descriptive_only"})
    if run_name is not None:
        summary["run_name"] = run_name
    usage_path = directory / "api_usage.jsonl"
    local_usage = ([json.loads(line) for line in usage_path.read_text(encoding="utf-8").splitlines()]
                   if usage_path.is_file() else None)
    archived_usage = archive.get("api_usage") if archive is not None else None
    if local_usage is not None and archived_usage is not None and local_usage != archived_usage:
        raise RuntimeError("Local and archived API usage differ")
    usage = local_usage if local_usage is not None else archived_usage
    if usage is not None:
        estimated_cost = sum(item["estimated_cost_usd"] for item in usage)
        if not math.isclose(estimated_cost, manifest["estimated_api_cost_usd"], abs_tol=1e-6):
            raise RuntimeError("API usage does not match the recorded cost")
        summary["estimated_api_cost_usd"] = manifest["estimated_api_cost_usd"]
        summary["api_calls_including_retries"] = len(usage)
        if len(usage) != manifest["api_calls"]:
            raise RuntimeError("API usage call count differs from the manifest")
    if archive_path.is_file():
        summary["release_evidence_sha256"] = sha256_file(archive_path)
    return summary
