"""Tests for H3: holdout funding check before open, history ordering, and crash recovery."""

from __future__ import annotations

import json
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


def _decl(history_path: str, **overrides) -> dict:
    d = {
        "experiment_id": "holdout-crash",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A_good"],
                "hypothesis": "Test holdout ordering and crash recovery.",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "holdout_history_path": history_path,
        "harness": {
            "python": "fixtures.oracle_harness:evaluate",
            "cost_bound_per_repeat": 2.0,
        },
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


class TestHoldoutCrash(unittest.TestCase):
    """Verify unfunded validation writes no history and crash after holdout_open does not re-score."""

    def test_unfunded_validation_writes_no_holdout_open_and_no_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_unfunded"
            history_path = Path(tmp) / "holdout-history.jsonl"
            # Baseline costs 3.0 (bound 6.0); ceiling 8.0 cannot fund validation (needs 6.0).
            decl = load_declaration(_decl(str(history_path), cost_ceiling=8.0))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json") as call_log:
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()
                holdout_calls = [c for c in call_log if c["stage"] == "holdout"]

            self.assertEqual(holdout_calls, [])
            self.assertFalse(history_path.exists())
            events = read_events(run_dir / "events.jsonl")
            self.assertFalse(any(e["type"] == "holdout_open" for e in events))
            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "incomplete")

    def test_simulated_crash_after_holdout_open_resumes_incomplete_without_second_holdout_call(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed_run"
            seed_history = Path(tmp) / "seed-history.jsonl"
            decl_seed = load_declaration(_decl(str(seed_history)))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                EvalLoopController(decl_seed, Advisor(mode="unavailable"), seed_dir).run()

            # Truncate events right after holdout_open (dropping validation and report).
            seed_events = read_events(seed_dir / "events.jsonl")
            open_idx = next(i for i, e in enumerate(seed_events) if e["type"] == "holdout_open")
            truncated = seed_events[: open_idx + 1]
            holdout_digest = seed_events[open_idx]["dataset_digest"]

            # Simulate resume with a history file that does not yet have the digest (worst-case crash).
            if seed_history.exists():
                seed_history.unlink()
            resume_dir = Path(tmp) / "resume_run"
            resume_dir.mkdir(parents=True, exist_ok=True)
            with (resume_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in truncated:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            decl_resume = load_declaration(_decl(str(seed_history)))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json") as call_log:
                report = EvalLoopController(decl_resume, Advisor(mode="unavailable"), resume_dir).run()
                holdout_calls = [c for c in call_log if c["stage"] == "holdout"]

            # No holdout harness call on resume!
            self.assertEqual(holdout_calls, [])
            # Decision is incomplete with reason "interrupted validation".
            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "interrupted validation")
            # Holdout history must contain the digest.
            self.assertTrue(seed_history.exists())
            hist_lines = [
                json.loads(line)
                for line in seed_history.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(any(h["holdout_digest"] == holdout_digest for h in hist_lines))


if __name__ == "__main__":
    unittest.main()
