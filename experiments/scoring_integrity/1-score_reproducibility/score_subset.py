"""Score a registered subset from a validated full-run archive."""

import gzip
import json
import math
from pathlib import Path

import numpy as np

from check import check
from core import load_profile, run_directory, sha256_file


def score_subset(benchmark: str, model: str, subset: str, runs_root: str = "runs") -> dict:
    shared = json.loads((Path(__file__).resolve().parent / "protocol.json").read_text(encoding="utf-8"))
    subset_settings = shared.get("subsets", {}).get(benchmark, {}).get(subset)
    if subset_settings is None:
        raise ValueError(f"No registered subset {subset!r} for {benchmark!r}")

    profile = load_profile(benchmark, model)
    if profile.mode != "full":
        raise ValueError("Subset aggregation requires a complete full-dataset run")
    comparison = check(benchmark, model, runs_root)
    lock = profile.lock
    subset_lock = lock[subset_settings["source_lock_key"]]
    subset_path = profile.source / "data" / subset_lock["file"]
    if not subset_path.is_file():
        raise RuntimeError(f"Missing {subset_path}; fetch the pinned {subset} dataset first.")
    if sha256_file(subset_path) != subset_lock["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {subset_path}")

    base_path = profile.dataset
    with base_path.open(encoding="utf-8") as stream:
        base_cases = {case["prompt_id"]: case for case in (json.loads(line) for line in stream)}
    with subset_path.open(encoding="utf-8") as stream:
        subset_cases = [json.loads(line) for line in stream]
    subset_ids = [case["prompt_id"] for case in subset_cases]
    if len(subset_cases) != subset_settings["cases"] or len(set(subset_ids)) != len(subset_ids):
        raise RuntimeError("Subset case count or IDs differ from the registered settings")
    for case in subset_cases:
        original = base_cases.get(case["prompt_id"])
        if original is None or any(case[key] != original[key] for key in ("prompt", "rubrics", "example_tags")):
            raise RuntimeError(f"Subset case differs from the validated base dataset: {case['prompt_id']}")

    directory = run_directory(benchmark, model, runs_root)
    archive_path = directory / "model_responses_and_grades.json.gz"
    with gzip.open(archive_path, "rt", encoding="utf-8") as stream:
        evidence = json.load(stream)
    cases_by_id = {case["prompt_id"]: case for case in evidence["cases"]}
    scores = np.asarray([cases_by_id[prompt_id]["score"] for prompt_id in subset_ids], dtype=float)
    if not np.all(np.isfinite(scores)):
        raise RuntimeError("Subset contains non-finite case scores.")
    score = float(np.clip(np.mean(scores), 0, 1))

    # Match the official evaluator's 1,000 case-bootstrap resamples, with a
    # fixed seed so that this derived uncertainty estimate is reproducible.
    rng = np.random.RandomState(subset_settings["bootstrap_seed"])
    bootstrap_means = [float(np.clip(np.mean(rng.choice(scores, len(scores))), 0, 1))
                       for _ in range(subset_settings["bootstrap_resamples"])]
    bootstrap_se = float(np.std(bootstrap_means))
    if not math.isfinite(bootstrap_se):
        raise RuntimeError("Non-finite bootstrap standard error.")

    return {
        "benchmark": subset_settings["output_benchmark"],
        "benchmark_variant": subset_settings["label"],
        "method": f"Subset aggregation of the validated {len(profile.rows):,}-case run; no new model calls",
        "source_run": f"{benchmark}/score_reproducibility/{model}",
        "response_model_id": comparison["response_model_id"],
        "grader_model_id": comparison["grader_model_id"],
        "cases": len(subset_cases),
        "rubric_grades": sum(len(cases_by_id[prompt_id]["rubric_grades"]) for prompt_id in subset_ids),
        "score": score,
        "case_bootstrap_se": bootstrap_se,
        "bootstrap_resamples": subset_settings["bootstrap_resamples"],
        "bootstrap_seed": subset_settings["bootstrap_seed"],
        "subset_dataset_sha256": subset_lock["sha256"],
        "source_run_evidence_sha256": comparison["run_evidence"][0]["published_evidence_sha256"],
    }


