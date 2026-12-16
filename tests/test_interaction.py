"""Tests for SPEC §6 row 2: independent levers and interaction (both Python and command adapters)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"
ADVICE_DIR = PLUGIN_ROOT / "fixtures" / "advice"


def _interaction_decl(harness_spec: dict) -> dict:
    return {
        "experiment_id": "interaction-test",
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
                "candidates": ["A1", "A2"],
                "hypothesis": "Test lever A independently",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1", "B2"],
                "hypothesis": "Test lever B independently",
            },
        ],
        "shortlist_k": 3,
        "loop_cap": 10,
        "combination_cap": 10,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": harness_spec,
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }


class TestInteraction(unittest.TestCase):
    """Verify independent lever tuning and non-additive interaction discovery."""

    def _assert_interaction_run(self, run_dir: Path, report: dict) -> None:
        events = read_events(run_dir / "events.jsonl")

        # Every single-lever trial for A must keep B at B0, and for B must keep A at A0.
        for ev in events:
            if ev["type"] == "reservation" and ev["loop_kind"] == "lever":
                if ev["lever_name"] == "A":
                    self.assertEqual(ev["config"]["B"], "B0")
                elif ev["lever_name"] == "B":
                    self.assertEqual(ev["config"]["A"], "A0")

        # Freeze must be (A2, B1).
        freeze_events = [e for e in events if e["type"] == "freeze"]
        self.assertEqual(len(freeze_events), 1)
        self.assertEqual(freeze_events[0]["config"], {"A": "A2", "B": "B1"})

        # Holdout confirms gain on fresh holdout.
        self.assertEqual(report["decision"], "recommend_candidate")
        self.assertEqual(report["freeze"]["config"], {"A": "A2", "B": "B1"})

    def test_interaction_python_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_py"
            decl = load_declaration(_interaction_decl({"python": "fixtures.oracle_harness:evaluate"}))
            advisor = Advisor.from_file(ADVICE_DIR / "recorded_default.json")
            with oracle_harness.use_scenario(SCENARIOS_DIR / "interaction.json"):
                ctrl = EvalLoopController(decl, advisor, run_dir)
                report = ctrl.run()
            self._assert_interaction_run(run_dir, report)

    def test_interaction_command_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cmd"
            cmd_spec = {
                "command": [
                    "{python}",
                    str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                    str(SCENARIOS_DIR / "interaction.json"),
                ]
            }
            decl = load_declaration(_interaction_decl(cmd_spec))
            advisor = Advisor.from_file(ADVICE_DIR / "recorded_default.json")
            ctrl = EvalLoopController(decl, advisor, run_dir)
            report = ctrl.run()
            self._assert_interaction_run(run_dir, report)


if __name__ == "__main__":
    unittest.main()
