"""Offline tests for the E1 single-observation prediction intervals."""
import importlib.util
import csv
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
HAS_STATS = all(importlib.util.find_spec(name) for name in ("numpy", "scipy"))
spec = importlib.util.spec_from_file_location("prediction_intervals", HERE / "prediction_intervals.py")
e1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e1)


class RunnerIntervalTests(unittest.TestCase):
    def test_published_score_inside_prediction_interval_but_outside_mean_ci(self):
        scores = [0.4, 0.5, 0.6]
        result = e1.three_run_prediction(scores, 0.8)
        self.assertEqual(result["verdict"], "Pass")
        self.assertAlmostEqual(result["pi"][1], 0.5 + 4.3026527297 * 0.1 * math.sqrt(4 / 3))
        for endpoint in result["pi"]:
            self.assertEqual(e1.three_run_prediction(scores, endpoint)["verdict"], "Pass")
        self.assertEqual(e1.three_run_prediction(scores, 1.0)["verdict"], "Fail")
        summary = dict(prediction_interval_95=result["pi"], verdict=result["verdict"])
        archived = e1.archived_summary(summary, scores, 0.8, "student_t_95_ci")
        self.assertLess(archived["student_t_95_ci"][1], 0.8)
        self.assertEqual(archived["verdict"], "Fail")
        self.assertEqual(summary["verdict"], "Pass")

    def test_runner_requires_three_finite_scores(self):
        for scores in ([], [0.2, 0.3], [0.1, 0.2, math.nan], [0.1] * 4):
            with self.assertRaises(ValueError):
                e1.three_run_prediction(scores, 0.2)


@unittest.skipUnless(HAS_STATS, "E1 reporting requires numpy and scipy")
class PredictionIntervalTests(unittest.TestCase):
    def test_three_runs_known_distribution(self):
        r = e1.prediction([1, 2, 3], 5)
        self.assertEqual((r["mean"], r["sd"], r["df"]), (2, 1, 2))
        self.assertAlmostEqual(r["t_crit"], 4.3026527297)
        self.assertAlmostEqual(r["se_pred"], math.sqrt(4 / 3))
        self.assertAlmostEqual(r["t_stat"], -3 / math.sqrt(4 / 3))
        # Closed-form two-sided survival function for Student t with 2 df.
        self.assertAlmostEqual(r["p_value"], 1 - 3 / math.sqrt(9 + 8 / 3))
        self.assertAlmostEqual(r["pi"][1] - 2, r["t_crit"] * r["se_pred"])
        self.assertEqual(r["verdict"], "Pass")

    def test_endpoints_and_direction(self):
        xs = [0.11, 0.13, 0.12]
        lo, hi = e1.prediction(xs, 0)["pi"]
        for y in (lo, hi):
            result = e1.prediction(xs, y)
            self.assertEqual(result["verdict"], "Pass")
            self.assertAlmostEqual(result["p_value"], 0.05)
        for y in (lo - 1e-7, hi + 1e-7):
            self.assertEqual(e1.prediction(xs, y)["verdict"], "Fail")

    def test_zero_sd(self):
        for y, verdict in [(0.1, "Pass"), (0.11, "Fail")]:
            r = e1.prediction([0.1] * 3, y)
            self.assertEqual(r["pi"], [0.1, 0.1])
            self.assertIsNone(r["t_stat"])
            self.assertIsNone(r["p_value"])
            self.assertEqual(r["verdict"], verdict)

    def test_one_run_cannot_estimate_sd(self):
        r = e1.prediction([0.5], 0.51)
        self.assertEqual(r["verdict"], "Undetermined")
        for k in ("pi", "sd", "t_stat", "p_value", "se_pred"):
            self.assertIsNone(r[k])

    def test_invalid_input(self):
        for x in ([], [0.1, math.nan], [math.inf], [[1], [2]]):
            with self.assertRaises(ValueError):
                e1.prediction(x, 0.5)

    def test_csv_provenance_rounding_and_formatting(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.csv"
            path.write_text("benchmark,run,score\n"
                            "HealthBench Hard,3,16.1%\nHealthBench Hard,1,15.9%\n"
                            "HealthBench Hard,2,0.16\nSynthetic Hospital,2,0.1234\n")
            rows = e1.analyze([path])
            hard = rows["HealthBench Hard"]
            self.assertAlmostEqual(hard["mean"], 0.16)
            self.assertEqual(hard["sources"][3]["row"], 2)
            self.assertEqual([r["verdict"] for r in hard["rounding_checks"]], ["Fail", "Pass", "Fail"])
            self.assertIn("| 16% | 16.00% |", e1.report(rows))
            self.assertIn("| Synthetic Hospital | — | 0.1234 | — |", e1.report(rows))
            self.assertEqual(len(rows), 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                e1.analyze([path, path])

    def test_reject_unrelated_files_and_wrong_model(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.csv"
            for content in ["regrade,score\n1,0.2\n", "benchmark,run,score\n",
                            "benchmark,model,run,score\nHealthBench,wrong-model,1,0.1\n"]:
                path.write_text(content)
                with self.assertRaises(ValueError):
                    e1.analyze([path])
            with self.assertRaises(ValueError):
                e1.analyze([])

    def test_exported_csv_matches_report_and_reusable_check(self):
        sys.path.insert(0, str(HERE.parents[2] / "src"))
        try:
            from benchmark_audit.checks import E1Config, E1Run, score_reproducibility
        finally:
            sys.path.pop(0)
        config = E1Config("example", "revision", "high", 0, "test", "grader", {})
        source = HERE / "results/run_scores.csv"
        rows = e1.analyze([source])
        with source.open() as stream:
            inputs = {r["benchmark"]: r for r in csv.DictReader(stream)}
        self.assertEqual(len(rows), 10)
        self.assertEqual(sum(r["n"] for r in rows.values()), 24)
        self.assertEqual(rows["MedXpertQA MM"]["missing_outcomes"], {"passing": 23, "total": 64})
        self.assertEqual(sum(r["verdict"] == "Fail" for r in rows.values()), 4)
        self.assertEqual(sum(r["verdict"] == "Pass" for r in rows.values()), 6)
        self.assertEqual([x["verdict"] for x in rows["HealthBench Hard"]["rounding_checks"]], ["Pass"] * 3)
        for expected in ("47.21–49.14%†", "13.84–17.46%†", "45.79–47.56%††", "0.5792–0.6643"):
            self.assertIn(expected, e1.table(rows))
        self.assertIn(e1.report(rows), (HERE / "README.md").read_text())
        saved = json.loads((HERE / "results/prediction_intervals.json").read_text())
        for name, row in rows.items():
            with self.subTest(name=name):
                se = inputs[name]["bootstrap_se"]
                positions = inputs[name]["position_means"]
                actual = score_reproducibility(published_score=row["published"], published=config,
                    runs=[E1Run(x, config, True, float(se) if se else None,
                                json.loads(positions) if positions else None) for x in row["scores"]])
                self.assertEqual(actual["verdict"], row["verdict"])
                self.assertEqual(saved[name]["verdict"], row["verdict"])
                for saved_value, value in zip(saved[name]["interval"], row["interval"]):
                    self.assertAlmostEqual(saved_value, value, places=9)
                for i, value in enumerate(row["interval"]):
                    self.assertAlmostEqual(actual[actual["verdict_basis"]][i], value, places=9)
                if row["n"] == 1:
                    self.assertEqual(row["verdict"], "Pass")
                    self.assertEqual(actual["verdict_basis"], "confidence_interval_95")
                    self.assertEqual(actual["interval_method"], row["interval_method"])
                    self.assertIsNone(row["p_value"])
                    self.assertIsNone(row["pi"])
                    self.assertNotIn("prediction_interval_95", actual)
                    continue
                runner = e1.three_run_prediction(row["scores"], row["published"])
                self.assertEqual(runner["verdict"], row["verdict"])
                # SciPy's t quantile can differ slightly from the runner's fixed critical value.
                for a, b in zip(runner["pi"], row["interval"]):
                    self.assertAlmostEqual(a, b, delta=1e-12)
                self.assertAlmostEqual(actual["p_value"], row["p_value"], places=12)
                self.assertEqual(actual["verdict_basis"], "prediction_interval_95")

    def test_single_run_outside_ci_fails_without_fabricating_a_pi(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "one.csv"
            path.write_text("benchmark,run,score,bootstrap_se\nHealthBench,1,0.6,0.01\n")
            row = e1.analyze([path])["HealthBench"]
            self.assertEqual(row["verdict"], "Fail")
            self.assertIsNone(row["pi"])
            self.assertIsNone(row["sd"])


if __name__ == "__main__":
    unittest.main()
