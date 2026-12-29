"""Build E1 tables from explicitly supplied run CSVs, offline.

Usage: python prediction_intervals.py path/to/runs.csv [more.csv ...] > report.md
Required columns: benchmark,run,score. Use one aggregate per run, fractional
scores (e.g. 0.45) or explicit percentages (45%). Run IDs are 1, 2, 3.
Optional columns: model, published_run_sd, published_runs. Only supply these
last two for a documented between-run SD. Example-level SEs are ineligible.
Use --json for unrounded scores, provenance and test statistics.
CSV reports require NumPy and SciPy. Three-run benchmark summaries use the standard library.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
from itertools import product
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

# Published reference scores. No reproduced scores.
REFERENCES = {
    "HealthBench": ("GPT-4.1", 0.4778),
    "HealthBench Hard": ("GPT-4.1", 0.16),
    "HealthBench Professional": ("GPT-5", 0.462),
    "MedXpertQA Text": ("GPT-4o", 0.3037),
    "MedXpertQA MM": ("GPT-4o", 0.428),
    "MicroVQA": ("GPT-4o-mini", 0.462),
    "DeepTumorVQA 2.0": ("Qwen3.5-9B", 0.385),
    "MedAgentBench v1": ("GPT-4o-mini", 0.5633),
    "MedAgentBench v2": ("GPT-4.1", 0.8867),
    "Synthetic Hospital": ("Claude Opus 4.6", 0.615),
}
T_975_DF2 = 4.302652729696142


def verdict_for(interval, score):
    if interval is None:
        return "Undetermined"
    return "Pass" if interval[0] <= score <= interval[1] else "Fail"


def prediction_bounds(center, sd, n, critical):
    se = sd * math.sqrt(1 + 1 / n)
    return se, [center - critical * se, center + critical * se]


def three_run_prediction(scores, published):
    """Compare one published score with three complete benchmark runs."""
    if len(scores) != 3 or not all(map(math.isfinite, scores)) or not math.isfinite(published):
        raise ValueError("Expected three finite scores and a finite published score")
    center, sd = mean(scores), stdev(scores)
    _, bounds = prediction_bounds(center, sd, 3, T_975_DF2)
    return dict(mean=center, sd=sd, pi=bounds, verdict=verdict_for(bounds, published))


def archived_summary(summary, scores, published, old_key):
    """Reconstruct the pre-PI format solely to verify an existing private archive."""
    center = mean(scores)
    margin = T_975_DF2 * stdev(scores) / math.sqrt(3)
    ci = [center - margin, center + margin]
    # MicroVQA verifies the complete serialized report, including field order.
    previous = dict((old_key, ci) if k == "prediction_interval_95" else (k, v)
                    for k, v in summary.items())
    verdict = verdict_for(ci, published)
    previous["verdict"] = verdict.lower() if summary["verdict"].islower() else verdict
    return previous


def prediction(scores, published):
    """Compare one published observation with a sample of independent run scores."""
    import numpy as np
    from scipy.stats import t

    x = np.asarray(scores, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or not math.isfinite(published):
        raise ValueError("Expected finite scores and a finite published value")
    n = len(x)
    mean = float(x.mean())
    out = dict(scores=x.tolist(), published=published, n=n, mean=mean, sd=None, df=None,
               se_pred=None, t_crit=None, t_stat=None, p_value=None, pi=None,
               verdict="Undetermined")
    if n > 1:
        # Identical decimal inputs can have a tiny, nonzero floating-point std.
        if np.all(x == x[0]):
            mean = out["mean"] = float(x[0])
            sd = 0.0
        else:
            sd = float(np.std(x, ddof=1))
        crit = float(t.ppf(0.975, df=n - 1))
        se, bounds = prediction_bounds(mean, sd, n, crit)
        stat = (mean - published) / se if se else None
        p = float(2 * t.sf(abs(stat), df=n - 1)) if se else None
        out.update(sd=sd, df=n - 1, t_crit=crit, se_pred=se, t_stat=stat, p_value=p, pi=bounds,
                   verdict=verdict_for(bounds, published))
    return out


def normalized(text):
    return re.sub("[^a-z0-9]", "", text.casefold())


def fraction(text):
    value = float(text[:-1]) / 100 if text.endswith("%") else float(text)
    if not 0 <= value <= 1:
        raise ValueError("Use a fraction in [0,1] or an explicit percentage")
    return value


def analyze(paths):
    """Read only the specified CSVs. Reject repeated IDs and mixed model profiles."""
    import numpy as np
    from scipy.stats import t

    names = {normalized(k): k for k in REFERENCES}
    names.update(deeptumorvqa="DeepTumorVQA 2.0", medagentbench="MedAgentBench v1")
    samples, sources, published_sd, metadata = {}, {}, {}, {}
    for path in map(Path, paths):
        path = path.resolve(strict=True)
        if path.suffix.lower() != ".csv":
            raise ValueError("Expected a run CSV from the author's own experiment")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        if not {"benchmark", "run", "score"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path.name}: expected benchmark,run,score columns")
        for line, r in enumerate(reader, start=2):
            name = names.get(normalized(r["benchmark"]))
            if name is None:
                raise ValueError(f"{path.name}:{line}: unknown benchmark")
            model = r.get("model", "").strip()
            if model and normalized(model) != normalized(REFERENCES[name][0]):
                raise ValueError(f"{name}: unexpected model {model}")
            run = int(r["run"])
            runs = samples.setdefault(name, {})
            if run not in (1, 2, 3) or run in runs:
                raise ValueError(f"{name}: invalid or duplicate run ID {run}")
            runs[run] = fraction(r["score"].strip())
            metadata.setdefault(name, {})[run] = r
            sources.setdefault(name, {})[run] = dict(file=path.name, sha256=digest, row=line)
            if r.get("published_run_sd") or r.get("published_runs"):
                info = (fraction(r["published_run_sd"].strip()), int(r["published_runs"]))
                if info[1] < 2 or published_sd.setdefault(name, info) != info:
                    raise ValueError(f"{name}: invalid or conflicting published runs")
    if not samples:
        raise ValueError("No run records supplied")
    rows = {}
    for name, (model, published) in REFERENCES.items():
        if name not in samples:
            continue
        runs = samples[name]
        row = prediction([runs[i] for i in sorted(runs)], published)
        row.update(model=model, runs=runs, sources=sources[name])
        row.update(interval=row["pi"], interval_method="prediction_t" if row["pi"] else None)
        records = metadata[name]
        if len(runs) == 1:
            record = next(iter(records.values()))
            if name == "HealthBench Professional" and record.get("position_means"):
                positions = np.asarray(json.loads(record["position_means"]), dtype=float)
                if positions.shape != (8,) or not math.isclose(positions.mean(), row["mean"]):
                    raise ValueError("Invalid Professional response-position scores")
                width = float(t.ppf(0.975, 7) * positions.std(ddof=1) / math.sqrt(8))
                row.update(interval_method="response_position_t", position_count=8)
            elif record.get("bootstrap_se"):
                width = 1.96 * fraction(record["bootstrap_se"])
                row.update(interval_method="official_bootstrap_se")
            else:
                width = None
            if width is not None:
                ci = [row["mean"] - width, row["mean"] + width]
                verdict = verdict_for(ci, published)
                row.update(interval=ci, verdict=verdict)
        if name in published_sd:
            sd, m = published_sd[name]
            row.update(published_run_sd=sd, published_runs=m)
        if name == "HealthBench Hard":
            row["rounding_checks"] = [
                dict(published=y, difference=row["mean"] - y, verdict=verdict_for(row["interval"], y))
                for y in (0.155, 0.16, 0.165)
            ]
        if name == "MedXpertQA MM" and len(runs) == 3 and all(
                r.get("cases") == "1998" and r.get("correct") for r in records.values()):
            correct = [int(records[i]["correct"]) for i in (1, 2, 3)]
            if any(not math.isclose(k / 1998, runs[i]) for i, k in enumerate(correct, 1)):
                raise ValueError("MM counts disagree with scores")
            # Enumerate missing outcomes. These are scenarios, not extra runs.
            passing = 0
            for bits in product((0, 1), repeat=6):
                scenario = [(k + sum(bits[2*i:2*i+2])) / 2000 for i, k in enumerate(correct)]
                passing += prediction(scenario, published)["verdict"] == "Pass"
            row["missing_outcomes"] = dict(passing=passing, total=64)
        rows[name] = row
    return rows


def table(rows, diagnostic=False):
    if diagnostic:
        header = ["Benchmark", "Run 1", "Run 2", "Run 3", "Mean", "Sample SD",
                  "95% PI / CI", "&#124;t&#124;", "p-value", "Verdict"]
    else:
        header = ["Benchmark", "Model", "Published", "Ours", "95% interval", "Verdict"]
    labels = 1 if diagnostic else 2
    lines = [header, ["---"] * labels + ["---:"] * (len(header) - labels - 1) + ["---"]]
    for name, row in rows.items():
        def fmt(x):
            if x is None:
                return "—"
            return f"{x:.4f}" if name == "Synthetic Hospital" else f"{x:.2%}"

        def interval(pair):
            return "–".join(map(fmt, pair)) if pair else "—"

        verdict = f"**{row['verdict']}**"
        if "missing_outcomes" in row:
            verdict += "&#42;"
        if diagnostic:
            stat, p = row["t_stat"], row["p_value"]
            cells = [name, *(fmt(row["runs"].get(i)) for i in (1, 2, 3)),
                     fmt(row["mean"]), fmt(row["sd"]), interval(row["interval"]),
                     f"{abs(stat):.4f}" if stat is not None else "—",
                     f"{p:.5g}" if p is not None else "—", verdict]
        else:
            marker = {"official_bootstrap_se": "†", "response_position_t": "††"}.get(row["interval_method"], "")
            published, ours = fmt(row["published"]), fmt(row["mean"])
            if name == "HealthBench Hard":
                published = f"{row['published']:.0%}"
            if name == "Synthetic Hospital":
                published, ours = f"{row['published']:.3f} F1", ours + " F1"
            bounds = interval(row["interval"]).replace("%–", "–")
            cells = [name, row["model"], published, ours, bounds + marker, verdict]
        lines.append(cells)
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def report(rows):
    parts = ["**Results**"]
    if set(rows) == set(REFERENCES):
        passed = sum(row["verdict"] == "Pass" for row in rows.values())
        failed = sum(row["verdict"] == "Fail" for row in rows.values())
        if passed + failed == len(rows):
            note = "&#42;" if "missing_outcomes" in rows["MedXpertQA MM"] else ""
            parts.append(f"**{passed} published scores fell inside the intervals and {failed} fell outside.**{note}")
    parts.append(table(rows))
    if "missing_outcomes" in rows.get("MedXpertQA MM", {}):
        parts.append("&#42; The **MedXpertQA MM** verdict covers 1,998 scored questions. GPT-4o refused the same "
                     "two questions in all three runs for safety reasons. The full 2,000-question verdict "
                     "remains unresolved.")
    methods = {row["interval_method"] for row in rows.values()}
    if "official_bootstrap_se" in methods:
        parts.append("† HealthBench and Hard use a single-run confidence interval based on variation "
                     "across cases. The published Hard score is rounded to 16%.")
    if "response_position_t" in methods:
        parts.append("†† Professional uses a confidence interval across eight response positions. "
                     "Each position includes one reply per case across the same 525 cases.")
    parts.extend(["<details>\n<summary>Individual runs, uncertainty and sensitivity checks</summary>",
                  "## Diagnostics", table(rows, True),
                  "The prediction interval uses the sample SD multiplied by √(1 + 1/n) and the t critical "
                  "value with n − 1 degrees of freedom. A single run gives no estimate of run-to-run SD."])
    missing = [name for name in REFERENCES if name not in rows]
    if missing:
        parts.append("No supplied run scores for " + ", ".join(missing) + ".")
    for name, row in rows.items():
        if "missing_outcomes" in row:
            counts = row["missing_outcomes"]
            parts.append(f"**MedXpertQA MM.** The two missing questions "
                         f"per run admit 64 binary assignments. {counts['passing']} would pass the interval check "
                         f"and {64-counts['passing']} would fail. Each assignment is hypothetical.")
        if "rounding_checks" in row:
            parts.append("HealthBench Hard rounding check at " + ", ".join(
                f"{r['published']:.1%} ({r['verdict']})" for r in row["rounding_checks"]) + ".")
    parts.append("</details>")
    return "\n\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true", help="Emit full precision results and source hashes")
    parser.add_argument("--update-report", action="store_true", help="Refresh E1 README and aggregate files")
    args = parser.parse_args()
    try:
        rows = analyze(args.csv)
    except (OSError, ValueError, KeyError, csv.Error) as exc:
        parser.error(str(exc))
    raw = json.dumps(rows, indent=2, allow_nan=False)
    if args.update_report:
        here = Path(__file__).resolve().parent
        source = here.parents[2] / "runs/run_scores.csv"
        if [x.resolve() for x in args.csv] != [source] or set(rows) != set(REFERENCES):
            parser.error("Updating the report requires the complete local runs/run_scores.csv")
        def update(path, label, content):
            start, end = f"<!-- {label} -->", f"<!-- End {label} -->"
            prefix, body = path.read_text().split(start)
            _, suffix = body.split(end)
            return prefix + start + "\n\n" + content + "\n\n" + end + suffix

        readme = here / "README.md"
        detailed = update(readme, "E1 report", report(rows))
        (here / "results/run_scores.csv").write_bytes(source.read_bytes())
        (here / "results/prediction_intervals.json").write_text(raw + "\n")
        readme.write_text(detailed)
    print(raw if args.json else report(rows))


if __name__ == "__main__":
    main()
