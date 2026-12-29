"""Load pinned benchmark cases and checked, frozen response evidence."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SCORE_EXPERIMENT = HERE.parent / "1-score_reproducibility"
sys.path.insert(0, str(SCORE_EXPERIMENT))
from core import load_profile, run_directory, sha256_file  # noqa: E402


def load_run_protocol(recorded_sha256: str) -> dict:
    """Load the exact protocol pinned by a saved grading run."""
    for name in ("protocol.json", "protocol_20261111.json"):
        path = HERE / name
        if sha256_file(path) == recorded_sha256:
            return json.loads(path.read_text(encoding="utf-8"))
    raise RuntimeError("No grading consistency protocol matches the recorded run checksum")


def results_directory(benchmark: str, model: str, grader: str, runs_root: str,
                      run_name: str | None = None) -> Path:
    if grader != "original":
        raise ValueError("Only the original grader is registered")
    source = run_directory(benchmark, model, runs_root)
    directory = source.parent.parent / "grading_consistency" / model / grader
    if run_name is not None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]*", run_name):
            raise ValueError(f"Invalid run name: {run_name!r}")
        directory /= run_name
    return directory


def selection_paths(case_ids_file: str) -> tuple[Path, Path]:
    recorded = (ROOT / Path(case_ids_file).expanduser()).resolve()
    legacy = HERE.with_name("grading_consistency") / "selections"
    if recorded.is_relative_to(legacy) and not recorded.exists():
        return recorded, HERE / "selections" / recorded.relative_to(legacy)
    return recorded, recorded


def load_corpus(benchmark: str, model: str, source_runs_root: str,
                max_cases: int | None, responses_per_case: int | None,
                case_ids_file: str | None = None) -> tuple[object, list[dict], dict]:
    """Verify the source run with its own checker before consuming its archive."""
    profile = load_profile(benchmark, model)
    command = [sys.executable, str(SCORE_EXPERIMENT / "evaluate.py"), "check",
               "--benchmark", benchmark, "--model", model, "--runs-root", source_runs_root]
    subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    archive_path = run_directory(benchmark, model, source_runs_root) / "model_responses_and_grades.json.gz"
    if not archive_path.is_file():
        raise RuntimeError(f"Frozen response archive is missing: {archive_path}")
    archive = json.loads(gzip.decompress(archive_path.read_bytes()))
    source_manifest = json.loads((archive_path.parent / "manifest.json").read_text(encoding="utf-8"))
    by_id = {item.get("prompt_id", item.get("case_id")): item for item in archive["cases"]}
    if len(by_id) != len(profile.rows):
        raise RuntimeError("Source evidence case count differs from the pinned dataset")
    id_field = "prompt_id" if profile.mode == "full" else "id"
    rows = sorted(profile.rows, key=lambda row: hashlib.sha256(row[id_field].encode()).hexdigest())
    selection_metadata = {}
    if case_ids_file is not None:
        if max_cases is not None:
            raise ValueError("--case-ids-file and --max-cases cannot be combined")
        recorded_selection, selection_path = selection_paths(case_ids_file)
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        ids = selection.get("case_ids")
        if (selection.get("benchmark") != benchmark or
                selection.get("dataset_sha256") != profile.lock["dataset"]["sha256"] or
                not isinstance(ids, list) or not ids or
                any(not isinstance(case_id, str) for case_id in ids) or
                len(set(ids)) != len(ids)):
            raise ValueError("Invalid case selection or source dataset")
        selected_ids = set(ids)
        rows = [row for row in rows if row[id_field] in selected_ids]
        if len(rows) != len(selected_ids):
            raise ValueError("Case selection contains IDs outside the pinned dataset")
        selection_metadata = {
            "case_ids_file": (str(recorded_selection.relative_to(ROOT))
                              if recorded_selection.is_relative_to(ROOT) else str(recorded_selection)),
            "case_ids_file_sha256": sha256_file(selection_path),
        }
    if max_cases is not None:
        if not 1 <= max_cases <= len(rows):
            raise ValueError(f"--max-cases must be between 1 and {len(rows)}")
        rows = rows[:max_cases]
    if responses_per_case is not None and responses_per_case < 1:
        raise ValueError("--responses-per-case must be positive")

    cases = []
    for row in rows:
        case_id = row[id_field]
        source_case = by_id[case_id]
        samples = ([source_case] if profile.mode == "full" else source_case["samples"])
        indices = sorted(range(len(samples)),
                         key=lambda index: hashlib.sha256(f"{case_id}:{index}".encode()).hexdigest())
        if responses_per_case is not None:
            if responses_per_case > len(samples):
                raise ValueError(f"Case {case_id} has only {len(samples)} saved responses")
            indices = indices[:responses_per_case]
        cases.append({
            "case_id": case_id,
            "messages": row["prompt"] if profile.mode == "full" else row["conversation"]["messages"],
            "rubrics": row["rubrics"] if profile.mode == "full" else [
                {"criterion": item["criterion_text"], "points": item["points"], "tags": []}
                for item in row["rubric_items"]
            ],
            "responses": [{"sample_index": index,
                           "completion": samples[index]["completion"]}
                          for index in indices],
        })
    metadata = {
        "source_archive_sha256": sha256_file(archive_path),
        "source_archive_location": (str(archive_path.relative_to(ROOT))
                                    if archive_path.is_relative_to(ROOT) else str(archive_path)),
        "dataset_sha256": profile.lock["dataset"]["sha256"],
        "evaluator_revision": profile.lock["reference_evaluator"]["revision"],
        "source_settings_sha256": sha256_file(profile.configuration_path),
        "source_api_base_url": source_manifest["api_base_url"],
        "grader_settings": profile.configuration["grader_model"],
        "selected_cases": len(cases),
        "selected_responses": sum(len(case["responses"]) for case in cases),
        "grader_calls_per_pass": sum(len(case["rubrics"]) * len(case["responses"]) for case in cases),
        **selection_metadata,
    }
    return profile, cases, metadata


def input_sha256(case: dict, response: dict) -> str:
    inputs = {"messages": case["messages"], "rubrics": case["rubrics"],
              "completion": response["completion"]}
    canonical = json.dumps(inputs, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
