"""Tests for SPEC §6 row 7: CLI run/report/normalize, cross-dir normalized diff, report regeneration."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.legacy import with_design

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"
ADVICE_DIR = PLUGIN_ROOT / "fixtures" / "advice"


def _write_experiment(path: Path, holdout_file: str = "holdout.json", history_path: str | None = None) -> None:
    exp = {
        "experiment_id": "record-norm-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "secondary_metrics": ["latency_ms"],
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0", "B": "B0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1"],
                "hypothesis": "Improve A",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1"],
                "hypothesis": "Improve B",
            },
        ],
        "shortlist_k": 3,
        "loop_cap": 10,
        "combination_cap": 10,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / holdout_file),
        "harness": {
            "command": [
                "{python}",
                str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                str(SCENARIOS_DIR / "record.json"),
            ]
        },
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    if history_path is not None:
        exp["holdout_history_path"] = history_path
    path.write_text(json.dumps(with_design(exp), indent=2), encoding="utf-8")


class TestRecordAndCLI(unittest.TestCase):
    """Verify CLI exit codes, report regeneration without harness, and identical normalized records."""

    def test_two_runs_in_different_dirs_produce_identical_normalized_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            exp1 = Path(tmp1) / "exp.json"
            exp2 = Path(tmp2) / "exp.json"
            run1 = Path(tmp1) / "run_alpha"
            run2 = Path(tmp2) / "run_beta"
            _write_experiment(exp1)
            _write_experiment(exp2)

            for exp, rd in ((exp1, run1), (exp2, run2)):
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "eval_loop",
                        "run",
                        "--experiment",
                        str(exp),
                        "--advice",
                        str(ADVICE_DIR / "recorded_default.json"),
                        "--run-dir",
                        str(rd),
                    ],
                    cwd=str(PLUGIN_ROOT),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            norm1 = subprocess.run(
                [sys.executable, "-m", "eval_loop", "normalize", "--run-dir", str(run1)],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            norm2 = subprocess.run(
                [sys.executable, "-m", "eval_loop", "normalize", "--run-dir", str(run2)],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(norm1.returncode, 0, msg=norm1.stderr)
            self.assertEqual(norm2.returncode, 0, msg=norm2.stderr)
            self.assertEqual(norm1.stdout, norm2.stdout)

            # Verify report regeneration from events.jsonl alone (delete reports first).
            (run1 / "report.json").unlink()
            (run1 / "report.md").unlink()
            rep_proc = subprocess.run(
                [sys.executable, "-m", "eval_loop", "report", "--run-dir", str(run1)],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(rep_proc.returncode, 0, msg=rep_proc.stderr)
            self.assertTrue((run1 / "report.json").exists())
            self.assertTrue((run1 / "report.md").exists())
            rep_data = json.loads((run1 / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_data["decision"], "recommend_candidate")

    def test_cli_exit_2_on_preflight_or_declaration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_exp = Path(tmp) / "bad_exp.json"
            _write_experiment(bad_exp, holdout_file="holdout_dup_id.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(bad_exp),
                    "--run-dir",
                    str(Path(tmp) / "run_bad"),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)


if __name__ == "__main__":
    unittest.main()
