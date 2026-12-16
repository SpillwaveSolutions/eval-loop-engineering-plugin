"""Tests for H2: resume declaration digest verification."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration, with_design
from eval_loop.controller import DeclarationError, EvalLoopController
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _base_decl(**overrides) -> dict:
    d = {
        "experiment_id": "resume-decl-check",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1"],
                "hypothesis": "Lever A",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


class TestResumeDeclarationCheck(unittest.TestCase):
    """Verify resume rejects mismatched declaration fields with DeclarationError and CLI exit 2."""

    def test_resume_rejects_modified_declaration_fields(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            decl = load_declaration(_base_decl())
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            # Same declaration resumes cleanly.
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            # Each mutated declaration field must raise DeclarationError on resume.
            mutations = [
                {"seeds": [1, 2, 4]},
                {"min_gain": 3.0},
                {"loop_cap": 8},
                {"scorer_revision": "scorer-v2"},
            ]
            for mut in mutations:
                bad_decl = load_declaration(_base_decl(**mut))
                ctrl = EvalLoopController(bad_decl, Advisor(mode="unavailable"), run_dir)
                with self.assertRaises(DeclarationError):
                    ctrl.run()

            # Dataset content change (different digest) must also raise DeclarationError.
            alt_tuning = Path(tmp) / "alt_tuning.json"
            alt_tuning.write_text(
                json.dumps({"cases": [{"id": "t_alt", "content": "different content"}]}),
                encoding="utf-8",
            )
            bad_ds_decl = load_declaration(_base_decl(tuning_dataset=str(alt_tuning)))
            with self.assertRaises(DeclarationError):
                EvalLoopController(bad_ds_decl, Advisor(mode="unavailable"), run_dir).run()

    def test_cli_exits_2_on_resume_declaration_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cli"
            exp_path = Path(tmp) / "exp.json"
            decl_dict = _base_decl(
                harness={
                    "command": [
                        "{python}",
                        str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                        str(SCENARIOS_DIR / "bounds_recovery.json"),
                    ]
                }
            )
            exp_path.write_text(json.dumps(with_design(decl_dict)), encoding="utf-8")

            proc1 = subprocess.run(
                [sys.executable, "-m", "eval_loop", "run", "--experiment", str(exp_path), "--run-dir", str(run_dir)],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc1.returncode, 0, msg=proc1.stderr)

            # Mutate min_gain and rerun via CLI.
            decl_dict["min_gain"] = 5.0
            exp_path.write_text(json.dumps(with_design(decl_dict)), encoding="utf-8")
            proc2 = subprocess.run(
                [sys.executable, "-m", "eval_loop", "run", "--experiment", str(exp_path), "--run-dir", str(run_dir)],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc2.returncode, 2)
            self.assertIn("min_gain", proc2.stderr)


if __name__ == "__main__":
    unittest.main()
