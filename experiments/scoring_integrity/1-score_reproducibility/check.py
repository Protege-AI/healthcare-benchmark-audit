"""Verify saved responses, grader judgments, and published-score comparisons."""

import gzip
import hashlib
import json
import math
import statistics

from core import Profile, load_profile, run_directory, sha256_file


def paper_standard_error(case_samples: list[list[float]]) -> float:
    """Section 4.3: separate between-case and within-case sampling variation."""
    if len(case_samples) < 2:
        raise ValueError("At least two cases are required")
    sample_count = len(case_samples[0])
    if sample_count < 2 or any(len(samples) != sample_count for samples in case_samples):
        raise ValueError("Each case must have the same number of repeated samples")
    case_means = [statistics.mean(samples) for samples in case_samples]
    within = statistics.mean(statistics.variance(samples) for samples in case_samples)
    between = max(0.0, statistics.variance(case_means) - within / sample_count)
    return math.sqrt(between / len(case_samples) + within / (len(case_samples) * sample_count))


def indexed_replicate_scores(case_samples: list[list[float]]) -> list[float]:
    """Aggregate the same numbered response from every case into a benchmark replicate."""
    if not case_samples or len(case_samples[0]) < 2:
        raise ValueError("At least one case and two responses per case are required")
    sample_count = len(case_samples[0])
    if any(len(samples) != sample_count for samples in case_samples):
        raise ValueError("Each case must have the same number of repeated samples")
    return [min(1.0, max(0.0, statistics.mean(samples[index] for samples in case_samples)))
            for index in range(sample_count)]


def check_repeated(profile: Profile, model: str, runs_root: str) -> dict:
    benchmark, lock, protocol, rows = profile.benchmark, profile.lock, profile.configuration, profile.rows
    if benchmark != protocol["benchmark"]:
        raise ValueError(f"Expected benchmark {protocol['benchmark']}")
    directory = run_directory(benchmark, model, runs_root)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    saved = json.loads((directory / "score.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != lock["dataset"]["sha256"] or manifest["reference_evaluator_revision"] != lock["reference_evaluator"]["revision"]:
        raise RuntimeError("Run source revisions differ from the pinned sources")
    if not profile.matches_settings(manifest["protocol_sha256"]):
        raise RuntimeError("Run protocol differs from the pinned protocol")
    if manifest["response_model"] != protocol["response_model"] or manifest["grader_model"] != protocol["grader_model"]:
        raise RuntimeError("Run model settings differ from the protocol")
    if saved["status"] != "complete" or saved["completed_cases"] != len(rows) or saved["completed_responses"] != len(rows) * protocol["samples_per_case"]:
        raise RuntimeError("Run is incomplete")

    archive_path = directory / "model_responses_and_grades.json.gz"
    archive = None
    if archive_path.is_file():
        archive = json.loads(gzip.decompress(archive_path.read_bytes()))
        if archive["format_version"] != 1 or archive["dataset_sha256"] != lock["dataset"]["sha256"] or archive["protocol_sha256"] != sha256_file(profile.configuration_path):
            raise RuntimeError("Release archive format or source hash differs")
        if len(archive["cases"]) != len(rows):
            raise RuntimeError("Release archive has an incomplete case list")
        archive_cost = sum(item["estimated_cost_usd"] for item in archive["api_usage"])
        if not math.isclose(archive_cost, saved["estimated_api_cost_usd"], abs_tol=1e-6):
            raise RuntimeError("Release archive usage does not match the saved cost")

    local_paths = [directory / "cases" / f"{index:03d}.json.gz" for index in range(len(rows))]
    local_complete = all(path.is_file() for path in local_paths)
    if not local_complete and archive is None:
        raise RuntimeError("Neither complete local case files nor the release archive are available")

    raw_samples = []
    adjusted_samples = []
    evidence_digest = hashlib.sha256()
    rubric_grades = 0
    center = protocol["length_adjustment_center_characters"]
    penalty = protocol["length_adjustment_penalty_per_500_characters"]
    for index, row in enumerate(rows):
        case = (json.loads(gzip.decompress(local_paths[index].read_bytes())) if local_complete
                else archive["cases"][index])
        canonical = json.dumps(case, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        evidence_digest.update(hashlib.sha256(canonical).digest())
        if archive is not None and case != archive["cases"][index]:
            raise RuntimeError(f"Release archive differs from local case {index + 1}")
        if case["case_id"] != row["id"] or len(case["samples"]) != protocol["samples_per_case"]:
            raise RuntimeError(f"Case {index + 1} ID or sample count differs")
        possible = sum(item["points"] for item in row["rubric_items"] if item["points"] > 0)
        case_raw = []
        case_adjusted = []
        for sample in case["samples"]:
            grades = sample["rubric_grades"]
            if len(grades) != len(row["rubric_items"]) or any(type(g["criteria_met"]) is not bool for g in grades):
                raise RuntimeError(f"Case {index + 1} has incomplete grades")
            rubric_grades += len(grades)
            earned = sum(item["points"] for item, grade in zip(row["rubric_items"], grades) if grade["criteria_met"])
            raw = earned / possible
            completion = sample["completion"]
            adjusted = raw - penalty * (len(completion) - center) / 500
            if not math.isclose(raw, sample["raw_score"], abs_tol=1e-12) or not math.isclose(adjusted, sample["length_adjusted_score"], abs_tol=1e-12):
                raise RuntimeError(f"Case {index + 1} score does not match grades and response length")
            if sample["response_characters"] != len(completion):
                raise RuntimeError(f"Case {index + 1} response length differs")
            case_raw.append(raw)
            case_adjusted.append(adjusted)
        raw_samples.append(case_raw)
        adjusted_samples.append(case_adjusted)

    raw_score = min(1.0, max(0.0, statistics.mean(statistics.mean(samples) for samples in raw_samples)))
    score = min(1.0, max(0.0, statistics.mean(statistics.mean(samples) for samples in adjusted_samples)))
    if not math.isclose(raw_score, saved["raw_score"], abs_tol=1e-12) or not math.isclose(score, saved["length_adjusted_score"], abs_tol=1e-12):
        raise RuntimeError("Aggregate score differs from the saved summary")
    se = paper_standard_error(adjusted_samples)
    replicate_scores = indexed_replicate_scores(adjusted_samples)
    replicate_sd = statistics.stdev(replicate_scores)
    published = protocol["published_result"]["length_adjusted_score"]
    difference = score - published
    result = {
        "benchmark": benchmark,
        "model": model,
        "response_model_id": protocol["response_model"]["id"],
        "grader_model_id": protocol["grader_model"]["id"],
        "cases": len(rows),
        "responses": len(rows) * protocol["samples_per_case"],
        "rubric_grades": rubric_grades,
        "raw_score": raw_score,
        "length_adjusted_score": score,
        "standard_error": se,
        "confidence_interval_95": [score - 1.96 * se, score + 1.96 * se],
        "published_length_adjusted_score": published,
        "difference": difference,
        "replicate_scores": replicate_scores,
        "replicate_score_standard_deviation": replicate_sd,
        "two_replicate_sd_tolerance": 2 * replicate_sd,
        "within_two_replicate_sds": abs(difference) <= 2 * replicate_sd,
        "published_score_inside_reproduced_95_ci": score - 1.96 * se <= published <= score + 1.96 * se,
        "estimated_api_cost_usd": saved["estimated_api_cost_usd"],
        "case_evidence_sha256": evidence_digest.hexdigest(),
        "dataset_sha256": lock["dataset"]["sha256"],
        "evaluator_revision": lock["reference_evaluator"]["revision"],
        "protocol_sha256": sha256_file(profile.configuration_path),
    }
    if archive_path.is_file():
        result["release_evidence_sha256"] = sha256_file(archive_path)
    return result


def compare_full_scores(run: dict, published: dict) -> dict:
    score = run["score"]
    bootstrap_se = run["bootstrap_se"]
    published_sd = published["run_standard_deviation"]
    if not all(math.isfinite(value) for value in (score, bootstrap_se, published_sd)) or bootstrap_se < 0 or published_sd <= 0:
        raise ValueError("Scores and uncertainty estimates must be finite; paper SD must be positive")
    difference = score - published["mean"]
    return {
        "completed_runs": 1,
        "published_mean": published["mean"],
        "published_run_standard_deviation": published_sd,
        "reproduced_score": score,
        "reproduced_official_bootstrap_se": bootstrap_se,
        "difference": difference,
        "two_published_run_sd_tolerance": 2 * published_sd,
        "within_two_published_run_sds": abs(difference) <= 2 * published_sd,
    }


def check_full(profile: Profile, model: str, runs_root: str) -> dict:
    protocol, lock = profile.configuration, profile.lock
    if protocol["expected_runs"] != 1:
        raise RuntimeError("This checker implements the one-run protocol only")
    expected_cases = {row["prompt_id"]: row for row in profile.rows}
    directory = run_directory(profile.benchmark, model, runs_root)
    manifest_path = directory / "manifest.json"
    archive_path = directory / "model_responses_and_grades.json.gz"
    if not manifest_path.is_file() or not archive_path.is_file():
        raise RuntimeError("Run directory exists but its evidence is incomplete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evidence = json.loads(gzip.decompress(archive_path.read_bytes()))
    if evidence["format_version"] != 1:
        raise RuntimeError("Unsupported evidence format")
    result_path = directory / "case_results.json"
    if result_path.is_file() and sha256_file(result_path) != evidence["source_result_sha256"]:
        raise RuntimeError("Local uncompressed result differs from published evidence")
    if manifest["status"] != "complete" or manifest["run_index"] != 1:
        raise RuntimeError("Run is not complete or has the wrong index")
    if manifest["dataset_sha256"] != lock["dataset"]["sha256"]:
        raise RuntimeError("Run used a different dataset")
    if manifest["evaluator_commit"] != lock["reference_evaluator"]["revision"]:
        raise RuntimeError("Run used a different evaluator")
    if not profile.matches_settings(manifest["protocol_sha256"]):
        raise RuntimeError("Run used a different benchmark configuration")
    if manifest["response_model"] != protocol["response_model"] or manifest["grader_model"] != protocol["grader_model"]:
        raise RuntimeError("Run model settings differ from the configuration")
    items = evidence["cases"]
    ids = [item["prompt_id"] for item in items]
    if len(items) != protocol["expected_cases_per_run"] or len(set(ids)) != len(ids) or set(ids) != set(expected_cases):
        raise RuntimeError("Run does not contain all expected cases exactly once")
    for item in items:
        rubrics = expected_cases[item["prompt_id"]]["rubrics"]
        grades = item["rubric_grades"]
        if len(rubrics) != len(grades) or any(grade["criteria_met"] is not True and grade["criteria_met"] is not False for grade in grades):
            raise RuntimeError(f"Incomplete rubric grades for {item['prompt_id']}")
        possible = sum(rubric["points"] for rubric in rubrics if rubric["points"] > 0)
        achieved = sum(rubric["points"] for rubric, grade in zip(rubrics, grades) if grade["criteria_met"])
        if not math.isclose(achieved / possible, item["score"], abs_tol=1e-12):
            raise RuntimeError(f"Case score differs from rubric grades for {item['prompt_id']}")
    case_mean = min(1.0, max(0.0, sum(item["score"] for item in items) / len(items)))
    if not math.isclose(case_mean, evidence["score"], abs_tol=1e-12):
        raise RuntimeError("Run aggregate does not match its case scores")
    if not math.isclose(evidence["score"], manifest["score"], abs_tol=1e-12):
        raise RuntimeError("Run manifest score differs from result")
    comparison = compare_full_scores({"score": evidence["score"], "bootstrap_se": evidence["metrics"]["score:bootstrap_std"]}, protocol["published"])
    comparison["experiment"] = protocol["experiment"]
    comparison["response_model_id"] = protocol["response_model"]["id"]
    comparison["grader_model_id"] = protocol["grader_model"]["id"]
    comparison["run_evidence"] = [{
        "run_index": 1,
        "score": evidence["score"],
        "result_sha256": evidence["source_result_sha256"],
        "published_evidence_sha256": sha256_file(archive_path),
    }]
    saved_comparison = directory / "published_score_comparison.json"
    if saved_comparison.is_file() and json.loads(saved_comparison.read_text(encoding="utf-8")) != comparison:
        raise RuntimeError("Saved score comparison differs from checked evidence")
    return comparison


def check(benchmark: str, model: str, runs_root: str = "runs") -> dict:
    profile = load_profile(benchmark, model)
    if profile.mode == "full":
        return check_full(profile, model, runs_root)
    return check_repeated(profile, model, runs_root)




def check_archived_mm(model, runs_root):
    """Regrade the three original partial MM sweeps without reconstructing image requests."""
    import sys
    from core import HERE, ROOT

    sys.path.insert(0, str(ROOT / "src"))
    from benchmark_audit.benchmarks.medxpertqa import ORIGINAL_MM_RUNNER, load_inputs, load_replies

    source = ROOT / "experiments/benchmarks/medxpertqa_mm"
    lock = json.loads((source / "source.lock.json").read_text())
    rows, (extract, score, trigger) = load_inputs(source, lock)
    excluded = {"MM-210", "MM-1697"}
    eligible = [row for row in rows if row["id"] not in excluded]
    report = json.loads((HERE / "results/prediction_intervals.json").read_text())["MedXpertQA MM"]
    base = run_directory("medxpertqa_mm", model, runs_root)
    correct = []
    for index in range(1, 4):
        run = base / f"run_{index}"
        manifest = json.loads((run / "manifest.json").read_text())
        if (manifest["runner_sha256"] != ORIGINAL_MM_RUNNER or manifest["generation"]["model"] != model
                or manifest["dataset_sha256"] != lock["dataset"]["sha256"]
                or manifest["evaluator_revision"] != lock["reference_evaluator"]["revision"]):
            raise ValueError("Expected the original MM archive. For complete runs supply --images-zip.")
        if json.loads((run / "incomplete.json").read_text())["cases_scored"] != len(eligible):
            raise ValueError(f"Unexpected coverage in {run}")
        total = 0
        for row, (reply, _) in zip(eligible, load_replies(eligible, run, model)):
            prediction = extract("zero_shot", trigger, reply.strip(), "medxpertqa", "mm", row)
            total += score(row["label"], prediction, "medxpertqa", row)
        correct.append(total)
    if [count / len(eligible) for count in correct] != report["scores"]:
        raise ValueError("Regraded MM scores differ from the published scores")
    return dict(correct_by_run=correct, scored_per_run=len(eligible), excluded=sorted(excluded),
                scored_subset_verdict=report["verdict"], full_split_verdict="Undetermined")
