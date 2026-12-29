"""Derive HealthBench Hard consistency from a checked full HealthBench run."""

from __future__ import annotations

import gzip
import json

if __package__:
    from .check import check, judgment_path, summarize
    from .source import ROOT, load_corpus, load_run_protocol, results_directory, selection_paths, sha256_file
else:
    from check import check, judgment_path, summarize
    from source import ROOT, load_corpus, load_run_protocol, results_directory, selection_paths, sha256_file


def select_group(cases: list[dict], records: dict[tuple[int, int, int], dict],
                 case_ids: list[str], repetitions: int) -> tuple[list[dict], dict]:
    """Reindex checked shared judgments for one analysis group."""
    if not case_ids or len(case_ids) != len(set(case_ids)):
        raise ValueError("A selection group needs distinct case IDs")
    wanted = set(case_ids)
    selected = [(index, case) for index, case in enumerate(cases)
                if case["case_id"] in wanted]
    if len(selected) != len(wanted):
        raise ValueError("A selection group contains a case outside the shared run")
    group_records = {}
    for group_index, (source_index, case) in enumerate(selected):
        for response in case["responses"]:
            sample_index = response["sample_index"]
            for repeat in range(1, repetitions + 1):
                group_records[(group_index, sample_index, repeat)] = records[
                    (source_index, sample_index, repeat)]
    return [case for _, case in selected], group_records


def derive_selection_group(model: str, grader: str, runs_root: str,
                           source_run_name: str, group: str,
                           output_run_name: str) -> dict:
    """Summarize one pinned group from a checked run shared by overlapping groups."""
    source_benchmark = "healthbench"
    source_summary = check(source_benchmark, model, grader, runs_root, source_run_name)
    directory = results_directory(source_benchmark, model, grader,
                                  runs_root, source_run_name)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selection_file = manifest.get("case_ids_file")
    if not selection_file:
        raise RuntimeError("Shared grading run has no pinned case selection")
    _, selection_path = selection_paths(selection_file)
    if sha256_file(selection_path) != manifest["case_ids_file_sha256"]:
        raise RuntimeError("Pinned case selection changed")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    group_ids = selection.get("groups", {}).get(group)
    if group not in (source_benchmark, "healthbench_hard") or not isinstance(group_ids, list):
        raise ValueError(f"Unknown selection group: {group!r}")
    if set(selection["case_ids"]) != set().union(*(set(ids) for ids in selection["groups"].values())):
        raise RuntimeError("Shared case selection differs from its analysis groups")
    profile, cases, _ = load_corpus(source_benchmark, model,
                                   manifest["source_runs_root"], None,
                                   manifest["responses_per_case"], selection_file)
    if group == "healthbench_hard":
        hard_lock = profile.lock["hard_dataset"]
        hard_path = profile.source / "data" / hard_lock["file"]
        if sha256_file(hard_path) != hard_lock["sha256"] or selection.get("hard_dataset_sha256") != hard_lock["sha256"]:
            raise RuntimeError("Pinned HealthBench Hard case list changed")
        hard_ids = {json.loads(line)["prompt_id"]
                    for line in hard_path.read_text(encoding="utf-8").splitlines()}
        if not set(group_ids).issubset(hard_ids):
            raise RuntimeError("Hard group contains a non-Hard case")

    archive_path = directory / "judgments.json.gz"
    if not archive_path.is_file():
        raise RuntimeError("Export the checked shared judgment archive before deriving groups")
    archive = json.loads(gzip.decompress(archive_path.read_bytes()))
    source_records = {(item["case_index"], item["sample_index"], item["repeat"]): item
                      for item in archive["judgments"]}
    protocol = load_run_protocol(source_summary["protocol_sha256"])
    selected_cases, selected_records = select_group(cases, source_records, group_ids,
                                                    protocol["repetitions"])
    result = summarize(selected_cases, selected_records, protocol["repetitions"],
                       protocol["bootstrap_resamples"], protocol["bootstrap_seed"])
    result.update({"experiment": "grading_consistency", "benchmark": group,
                   "model": model, "grader_variant": grader,
                   "run_name": output_run_name,
                   "grader_model_id": source_summary["grader_model_id"],
                   "source_grading_run": str(directory.relative_to(ROOT) if directory.is_relative_to(ROOT) else directory),
                   "source_grading_manifest_sha256": sha256_file(manifest_path),
                   "source_grading_evidence_sha256": sha256_file(archive_path),
                   "source_archive_sha256": source_summary["source_archive_sha256"],
                   "selection_file_sha256": sha256_file(selection_path),
                   "selection_group": group,
                   "protocol_sha256": source_summary["protocol_sha256"],
                   "decision": "descriptive_only"})
    if group == "healthbench_hard":
        result["hard_dataset_sha256"] = profile.lock["hard_dataset"]["sha256"]
    return result


def derive_hard(model: str, grader: str = "original", runs_root: str = "runs",
                run_name: str | None = None) -> dict:
    base = check("healthbench", model, grader, runs_root, run_name)
    directory = results_directory("healthbench", model, grader, runs_root, run_name)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["max_cases"] is not None:
        raise RuntimeError("HealthBench Hard requires all 5,000 base cases")
    profile, cases, _ = load_corpus("healthbench", model, manifest["source_runs_root"],
                                   None, manifest["responses_per_case"])
    hard_lock = profile.lock["hard_dataset"]
    hard_path = profile.source / "data" / hard_lock["file"]
    if not hard_path.is_file() or sha256_file(hard_path) != hard_lock["sha256"]:
        raise RuntimeError("Pinned HealthBench Hard case list is missing or changed")
    hard_rows = [json.loads(line) for line in hard_path.read_text(encoding="utf-8").splitlines()]
    if len(hard_rows) != 1000 or len({row["prompt_id"] for row in hard_rows}) != 1000:
        raise RuntimeError("HealthBench Hard must contain 1,000 unique cases")
    original_by_id = {row["prompt_id"]: row for row in profile.rows}
    for row in hard_rows:
        original = original_by_id.get(row["prompt_id"])
        if original is None or any(row[key] != original[key] for key in ("prompt", "rubrics", "example_tags")):
            raise RuntimeError(f"Hard case differs from base: {row['prompt_id']}")
    hard_ids = {row["prompt_id"] for row in hard_rows}
    selected = [(index, case) for index, case in enumerate(cases) if case["case_id"] in hard_ids]
    if len(selected) != 1000:
        raise RuntimeError("Full grading run lacks a HealthBench Hard case")

    archive_path = directory / "judgments.json.gz"
    archived = (json.loads(gzip.decompress(archive_path.read_bytes()))["judgments"]
                if archive_path.is_file() else [])
    archived_by_key = {(item["case_index"], item["sample_index"], item["repeat"]): item
                       for item in archived}
    records = {}
    for subset_index, (base_index, case) in enumerate(selected):
        for response in case["responses"]:
            sample_index = response["sample_index"]
            for repeat in range(1, manifest["repetitions"] + 1):
                path = judgment_path(directory, base_index, sample_index, repeat)
                record = (json.loads(gzip.decompress(path.read_bytes())) if path.is_file()
                          else archived_by_key[(base_index, sample_index, repeat)])
                records[(subset_index, sample_index, repeat)] = record
    protocol = load_run_protocol(base["protocol_sha256"])
    result = summarize([case for _, case in selected], records, protocol["repetitions"],
                       protocol["bootstrap_resamples"], protocol["bootstrap_seed"])
    result.update({"experiment": "grading_consistency", "benchmark": "healthbench_hard",
                   "model": model, "grader_variant": grader,
                   "grader_model_id": base["grader_model_id"],
                   "source_benchmark": "healthbench",
                   "source_archive_sha256": base["source_archive_sha256"],
                   "source_grading_manifest_sha256": sha256_file(directory / "manifest.json"),
                   "hard_dataset_sha256": hard_lock["sha256"],
                   "protocol_sha256": base["protocol_sha256"],
                   "decision": "descriptive_only"})
    if archive_path.is_file():
        result["source_grading_evidence_sha256"] = sha256_file(archive_path)
    return result
