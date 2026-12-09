"""CLI provenance/exit-code regressions; no economic simulation is executed.

Original test implementation, AI-assisted by OpenAI tools, 2026-12-08.
Toy observations only exercise statistical plumbing.  Mocked approval paths
and simulated validation records are test fixtures, not research evidence.
"""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from volmemory import cli
from volmemory.config import MarketConfig
from volmemory.experiments import build_design


def _toy_negative_effects(repetitions: int) -> pd.DataFrame:
    """Deterministic unit-test data opposing all three registered alternatives."""
    rows = build_design(repetitions, "confirmatory")
    for row in rows:
        z = np.random.default_rng(row["seed"]).normal(size=4)
        weight = (120 - row["window"]) / 110
        effect = -.003 - .002 * (row["exposure"] - 1) + .0002 * z[1]
        row.update(
            status="ok", error="",
            realized_volatility=.2 + .002 * z[0] + weight * effect,
            hedge_turnover=.04 + .001 * z[2] + weight * (-.002 + .0002 * z[3]),
            hedge_turnover_total=80 + 2 * z[2] + weight * (-4 + .4 * z[3]),
        )
    return pd.DataFrame(rows)


class CliRegressionTests(unittest.TestCase):
    def test_standalone_csv_cannot_promote_a_forged_confirmatory_label(self):
        frame = _toy_negative_effects(30)
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(cli.pd, "read_csv", return_value=frame) as reader, patch.object(cli, "save_json") as save:
            with redirect_stdout(stdout), redirect_stderr(stderr):
                code = cli.main(["analyze", "--runs", "forged.csv"])
            self.assertEqual(code, 2)
            self.assertIn("requires --exploratory", stderr.getvalue())
            reader.assert_not_called()
            save.assert_not_called()

            # Explicit exploratory analysis may inspect the data but cannot
            # inherit its claimed confirmatory status from a CSV phase field.
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = cli.main(["analyze", "--runs", "forged.csv", "--exploratory"])
            self.assertEqual(code, 0)
            saved_analysis = save.call_args.args[1]
            self.assertEqual(saved_analysis["phase"], "confirmatory")
            self.assertEqual(saved_analysis["status"], "exploratory")
            self.assertFalse(saved_analysis["production_requested"])

    def test_blocked_and_incomplete_studies_save_report_and_exit_nonzero(self):
        # Execution and plotting are mocked; this isolates the CLI's distinction
        # between a completed command and a complete confirmatory analysis.
        for status in ("blocked", "confirmatory_incomplete"):
            with self.subTest(status=status):
                analysis = {"status": status, "issues": ["Synthetic incomplete-run fixture"], "tests": {}}
                with patch.object(cli, "load_config", return_value=MarketConfig()), patch.object(cli, "run_study", return_value=pd.DataFrame()), patch.object(cli, "analyze_study", return_value=analysis), patch.object(cli, "save_json") as save, patch("volmemory.reporting.plot_study"):
                    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                        code = cli.main(["study", "--config", "unused.json", "--evidence", "test-fixture-only.json"])
                self.assertEqual(code, 2)
                self.assertEqual(save.call_args.args[1]["status"], status)

    def test_complete_confirmatory_analysis_with_no_rejections_exits_zero(self):
        frame = _toy_negative_effects(50)
        stdout = io.StringIO()
        # The runner/approval path is separately unit-tested in test_statistics;
        # this test keeps the actual analysis and CLI return-code behavior.
        with patch.object(cli, "load_config", return_value=MarketConfig()), patch.object(cli, "run_study", return_value=frame) as runner, patch.object(cli, "save_json") as save, patch("volmemory.reporting.plot_study"):
            with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                code = cli.main(["study", "--config", "unused.json", "--evidence", "test-fixture-only.json"])
        self.assertEqual(code, 0)
        self.assertEqual(runner.call_args.kwargs["phase"], "confirmatory")
        self.assertEqual(runner.call_args.kwargs["repetitions"], 50)
        analysis = save.call_args.args[1]
        self.assertEqual(analysis["status"], "confirmatory")
        self.assertTrue(analysis["all_three_tests_estimable"])
        self.assertTrue(all(test["reject_h0_holm"] is False for test in analysis["tests"].values()))
        self.assertEqual(json.loads(stdout.getvalue())["analysis_status"], "confirmatory")

    def test_debug_scale_validation_cannot_pass_even_if_moments_pass(self):
        config = MarketConfig(n_fundamental=3, n_momentum=3, n_noise=2, n_hedgers=2)
        # Plenty of time steps and replications isolate the agent-count guard.
        period = pd.DataFrame({"log_return": np.linspace(-.01, .01, 800)})
        fake_run = SimpleNamespace(metrics={"realized_volatility": .2, "hedge_turnover": .01, "hedge_turnover_total": 10.0})
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "validation"
            with patch.object(cli, "load_config", return_value=config), patch.object(cli, "read_periods", return_value={"validation": period}), patch.object(cli, "run_simulation", return_value=fake_run) as simulation, patch.object(cli, "block_bootstrap_moments", return_value={"moments": {}, "intervals": {}}), patch.object(cli, "assess_stylized_fact_gate", return_value={"passed": True, "unresolved": []}), patch.object(cli, "file_hash", return_value="unit-test-data-hash"):
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = cli.main(["validate", "--config", "debug-only.json", "--data", "unused.csv", "--out", str(output), "--reps", "30"])
            self.assertEqual(code, 0)  # The diagnostic ran; passing is a separate field.
            self.assertEqual(simulation.call_count, 30)
            report = json.loads((output / "validation_report.json").read_text(encoding="utf-8"))
            self.assertFalse(report["production_scale_valid"])
            self.assertFalse(report["gate"]["passed"])
            self.assertIn("production agent/step", " ".join(report["gate"]["unresolved"]))


if __name__ == "__main__":
    unittest.main()
