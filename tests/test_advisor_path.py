"""Tests for H4: Advisor.from_file raises DeclarationError on missing or invalid JSON path."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from eval_loop.controller import DeclarationError

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


class TestAdvisorPath(unittest.TestCase):
    """Verify Advisor.from_file error handling and CLI exit code 2."""

    def test_none_path_returns_unavailable_mode(self) -> None:
        adv = Advisor.from_file(None)
        self.assertEqual(adv.mode, "unavailable")

    def test_missing_path_raises_declaration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            with self.assertRaises(DeclarationError):
                Advisor.from_file(missing)

    def test_invalid_json_raises_declaration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad_advice.json"
            bad.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(DeclarationError):
                Advisor.from_file(bad)

    def test_cli_exits_2_on_missing_or_invalid_advice_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / "exp.json"
            exp_path.write_text(
                json.dumps(
                    {
                        "experiment_id": "advisor-path-cli",
                        "primary_metric": {"name": "score", "direction": "maximize"},
                        "min_gain": 2.0,
                        "seeds": [1, 2, 3],
                        "baseline_config": {"A": "A0"},
                        "levers": [
                            {"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "h"}
                        ],
                        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                        "harness": {
                            "command": [
                                "{python}",
                                str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                                str(SCENARIOS_DIR / "bounds_recovery.json"),
                            ]
                        },
                        "scorer_revision": "scorer-v1",
                        "harness_revision": "oracle-v1",
                    }
                ),
                encoding="utf-8",
            )

            missing = Path(tmp) / "missing_advice.json"
            proc_missing = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--advice",
                    str(missing),
                    "--run-dir",
                    str(Path(tmp) / "run_missing"),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_missing.returncode, 2)

            bad_json = Path(tmp) / "bad_advice.json"
            bad_json.write_text("not json!", encoding="utf-8")
            proc_bad = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--advice",
                    str(bad_json),
                    "--run-dir",
                    str(Path(tmp) / "run_bad"),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 2)


if __name__ == "__main__":
    unittest.main()
