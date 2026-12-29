"""Export official Synthetic Hospital CLI runs and rescore them by the paper's rule."""

import argparse
import json
import math
from pathlib import Path
import subprocess
from statistics import mean
import sys

from eval.chart_neutral import neutral_sets
from eval.config import MODEL_REGISTRY, get_pg_connection
from eval.score_one import PRIMARY_METRIC
from eval.scoring import compute_all_metrics
from psycopg.rows import dict_row

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from prediction_intervals import archived_summary, three_run_prediction


MODEL = "opus-4.6"
TASK = "patient_diagnosis"
SPLIT = "public"
STRATEGY = "cot"
PUBLISHED_F1 = 0.615


def export_run(conn, run_id, gold):
    run = conn.execute(
        """SELECT run_id, task, split, model_name, prompt_strategy, config, metrics,
                  started_at, completed_at FROM evaluation_runs WHERE run_id = %s""",
        (run_id,),
    ).fetchone()
    if not run or not run["completed_at"]:
        raise ValueError(f"CLI run {run_id} is missing or incomplete")
    config = MODEL_REGISTRY[MODEL]
    if (run["task"], run["split"], run["model_name"], run["prompt_strategy"]) != (TASK, SPLIT, MODEL, STRATEGY):
        raise ValueError(f"CLI run {run_id} does not match the registered public Opus profile")
    for key in ("model_id", "temperature", "max_tokens", "extra"):
        if run["config"].get(key) != getattr(config, key):
            raise ValueError(f"CLI run {run_id} differs from the released model profile at {key}")
    cases = conn.execute(
        """SELECT gt_id, prediction, raw_output, input_tokens, output_tokens, latency_ms
           FROM evaluation_predictions WHERE run_id = %s ORDER BY gt_id""",
        (run_id,),
    ).fetchall()
    if len(cases) != len(gold) or {case["gt_id"] for case in cases} != gold.keys():
        raise ValueError(f"CLI run {run_id} must cover all {len(gold)} public cases exactly once")

    metric = PRIMARY_METRIC[TASK]
    predictions = [case["prediction"] for case in cases]
    raw_keys = [gold[case["gt_id"]]["ground_truth"] for case in cases]
    cli_replay = compute_all_metrics(TASK, predictions, raw_keys)
    if not math.isclose(run["metrics"][metric], cli_replay[metric], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Stored CLI score does not replay for run {run_id}")
    paper_keys = [gold[case["gt_id"]]["chart_neutral_ground_truth"] for case in cases]
    paper_metrics = compute_all_metrics(TASK, predictions, paper_keys)
    for case, key in zip(cases, paper_keys):
        case["chart_neutral_case_f1"] = compute_all_metrics(TASK, [case["prediction"]], [key])[metric]
    return {"run": run, "paper_metrics": paper_metrics, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", nargs=3, type=int)
    parser.add_argument("--runs-root", type=Path)
    args = parser.parse_args()
    if len(set(args.run_id)) != len(args.run_id):
        parser.error("Give three distinct CLI run IDs")

    with get_pg_connection() as conn:
        conn.execute("SET TRANSACTION READ ONLY")
        categories = neutral_sets(conn)
        conn.row_factory = dict_row
        rows = conn.execute(
            """SELECT gt_id, patient_id, ground_truth FROM benchmark_ground_truth
               WHERE task = %s AND split = %s AND is_diagnostic""",
            (TASK, SPLIT),
        ).fetchall()
        if len(rows) != 200:
            raise ValueError(f"Expected 200 public diagnostic cases, found {len(rows)}")
        gold = {row["gt_id"]: row for row in rows}
        for row in rows:
            row["chart_neutral_ground_truth"] = {
                **row["ground_truth"], "_neutral_categories": sorted(categories.get(row["patient_id"], ())),
            }
        runs = [export_run(conn, run_id, gold) for run_id in args.run_id]

    metric = PRIMARY_METRIC[TASK]
    cli_scores = [run["run"]["metrics"][metric] for run in runs]
    paper_scores = [run["paper_metrics"][metric] for run in runs]
    comparison = three_run_prediction(paper_scores, PUBLISHED_F1)
    result = {
        "model": MODEL_REGISTRY[MODEL].model_id,
        "gateway": MODEL_REGISTRY[MODEL].base_url,
        "metric": metric,
        "cases_per_run": len(gold),
        "cli_scores": cli_scores,
        "cli_mean": mean(cli_scores),
        "paper_scores": paper_scores,
        "paper_mean": comparison["mean"],
        "prediction_interval_95": comparison["pi"],
        "published_f1": PUBLISHED_F1,
        "verdict": comparison["verdict"].lower(),
        "runs": runs,
    }
    if args.runs_root is None:
        print(json.dumps(result, default=str, indent=2, allow_nan=False))
        return

    # Export only to private evidence, in the format consumed by E2.
    from benchmark_audit.benchmarks import synthetic_hospital as grader

    source = Path(__file__).resolve().parents[5] / "experiments/benchmarks/synthetic_hospital"
    lock = json.loads((source / "source.lock.json").read_text())
    rows, runtime = grader.load_inputs(source, lock)
    if {row[0] for row in rows} != set(gold):
        raise ValueError("The CLI run does not cover the pinned split")
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", runtime[2], "--format", "{{.Id}}"], text=True).strip()
    manifest = {
        "dataset_revision": lock["dataset"]["revision"], "dataset_sha256": lock["dataset"]["sha256"],
        "icd10_sha256": lock["icd10_dataset"]["sha256"],
        "evaluator_revision": lock["reference_evaluator"]["revision"], "docker_image_id": image_id,
        "run_ids": args.run_id, **{k: result[k] for k in ("model", "gateway", "cases_per_run")},
    }
    out = args.runs_root / "synthetic_hospital/score_reproducibility/claude-opus-4.6-openrouter"
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, value in (("manifest", manifest), ("evidence", result)):
        path = out / f"{name}.json"
        encoded = json.dumps(value, default=str, allow_nan=False, indent=2) + "\n"
        if path.exists():
            recorded = json.loads(path.read_text())
            expected = json.loads(encoded)
            if name == "evidence" and "paper_student_t_95_ci" in recorded:
                expected = archived_summary(expected, paper_scores, PUBLISHED_F1, "paper_student_t_95_ci")
            if recorded != expected:
                raise ValueError(f"Existing evidence differs at {path}")
        else:
            path.write_text(encoded)
    print(json.dumps({k: result[k] for k in ("paper_scores", "paper_mean", "prediction_interval_95", "verdict")}))


if __name__ == "__main__":
    main()
