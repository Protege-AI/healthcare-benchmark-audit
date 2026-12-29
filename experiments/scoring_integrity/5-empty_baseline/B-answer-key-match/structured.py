"""Run empty submissions through the original structured-answer evaluators."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import statistics
import subprocess

from benchmark_audit.benchmarks import synthetic_hospital
from benchmark_audit.reporting.verdicts import empty_verdict as official_verdict


def empty_verdict(total: int, counted: int, score: float | None) -> str:
    return official_verdict(total, counted, score).lower()


def synthetic(source: Path, lock: dict) -> tuple[dict, dict]:
    rows, grader = synthetic_hospital.load_inputs(source, lock)
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", grader[2], "--format", "{{.Id}}"], text=True,
    ).strip()
    requests = [
        {
            "gt_id": case_id,
            "arms": {
                "control": {"reply": json.dumps(key, ensure_ascii=False)},
                "empty": {"reply": ""},
            },
        }
        for case_id, key in rows
    ]
    responses = synthetic_hospital.score_requests(grader, requests)
    counts = {}
    for name in ("control", "empty"):
        items = [row["arms"][name] for row in responses]
        scores = [item["score"] for item in items]
        counts[name] = {
            "scored": len(scores),
            "positive_scores": sum(score > 0 for score in scores),
            "full_credit": sum(score == 1 for score in scores),
            "official_score": statistics.mean(scores),
            "parse_tiers": dict(sorted(Counter(item["parse_tier"] for item in items).items())),
        }
    baseline = counts["empty"]
    summary = {
        "cases_in_split": len(rows),
        "metric": synthetic_hospital.METRIC,
        "task": lock["task"],
        "docker_image_id": image_id,
        "icd10_sha256": lock["icd10_dataset"]["sha256"],
        **counts,
        "verdict": empty_verdict(len(rows), baseline["scored"], baseline["official_score"]),
    }
    return summary, {"cases": responses}


RUNNERS = {"synthetic_hospital": synthetic}
