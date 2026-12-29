"""Package checked model responses and grader judgments for release."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from check import check
from core import load_profile, run_directory, sha256_file, write_gzip_json, write_json


def export_repeated(benchmark: str, model: str, runs_root: str) -> str:
    comparison = check(benchmark, model, runs_root)
    directory = run_directory(benchmark, model, runs_root)
    archive_path = directory / "model_responses_and_grades.json.gz"
    if archive_path.exists():
        raise RuntimeError(f"Release archive already exists: {archive_path}")
    cases = [
        json.loads(gzip.decompress((directory / "cases" / f"{index:03d}.json.gz").read_bytes()))
        for index in range(comparison["cases"])
    ]
    usage = [json.loads(line) for line in (directory / "api_usage.jsonl").open(encoding="utf-8")]
    archive = {
        "format_version": 1,
        "dataset_sha256": comparison["dataset_sha256"],
        "evaluator_revision": comparison["evaluator_revision"],
        "protocol_sha256": comparison["protocol_sha256"],
        "cases": cases,
        "api_usage": usage,
    }
    write_gzip_json(archive_path, archive)
    comparison = check(benchmark, model, runs_root)
    write_json(directory / "published_score_comparison.json", comparison)
    return f"{archive_path} (SHA-256: {sha256_file(archive_path)})"


def export_full(benchmark: str, model: str, runs_root: str) -> Path:
    directory = run_directory(benchmark, model, runs_root)
    result_path = directory / "case_results.json"
    if not result_path.is_file():
        raise RuntimeError(f"Missing completed result: {result_path}")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    cases = []
    for item in result["example_level_metadata"]:
        cases.append({
            "prompt_id": item["prompt_id"],
            "score": item["score"],
            "completion": item["completion"][0]["content"],
            "response_usage": item["usage"],
            "rubric_grades": [
                {"criteria_met": rubric["criteria_met"], "explanation": rubric["explanation"]}
                for rubric in item["rubric_items"]
            ],
        })
    evidence = {
        "format_version": 1,
        "source_result_sha256": sha256_file(result_path),
        "score": result["score"],
        "metrics": result["metrics"],
        "cases": cases,
    }
    path = directory / "model_responses_and_grades.json.gz"
    if path.exists():
        raise RuntimeError(f"Refusing to overwrite evidence: {path}")
    write_gzip_json(path, evidence)
    return path


def export(benchmark: str, model: str, runs_root: str = "runs") -> str | Path:
    profile = load_profile(benchmark, model)
    if profile.mode == "full":
        return export_full(benchmark, model, runs_root)
    return export_repeated(benchmark, model, runs_root)
