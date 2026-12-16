"""Tests for B2: cost accounting on repeat failure, over-bound cost, and cost ceiling."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.harness import HarnessError, validate_repeat_output
from eval_loop.record import read_events

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


def _make_decl(**overrides) -> dict:
    d = {
        "experiment_id": "cost-on-failure",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A_fail", "A_ok1", "A_ok2", "A_ok3"],
                "hypothesis": "Test cost charging on repeat failures.",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 5,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {
            "python": "fixtures.oracle_harness:evaluate",
            "cost_bound_per_repeat": 2.0,
        },
        "scorer_revision": "scorer-v1",
        "harness_revision": "custom-v1",
    }
    d.update(overrides)
    return d


class TestCostOnFailure(unittest.TestCase):
    """Verify real cost charging on failed repeats and hard cost ceiling enforcement."""

    def test_seed1_cost_and_reserved_bound_charged_on_seed2_failure(self) -> None:
        def harness_fn(req: dict) -> dict:
            cfg = req["config"]
            seed = req["seed"]
            if cfg["A"] == "A_fail":
                if seed == 1:
                    return {
                        "primary": 105.0,
                        "guardrails": {"error_rate": 0.01},
                        "cost": 1.5,
                    }
                raise RuntimeError("seed 2 crashed")
            return {
                "primary": 100.0 if cfg["A"] == "A0" else 110.0,
                "guardrails": {"error_rate": 0.01},
                "cost": 1.0,
            }

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            decl = load_declaration(_make_decl(cost_ceiling=30.0))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = harness_fn  # type: ignore[attr-defined]
            report = ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            err_events = [e for e in events if e["type"] == "error"]
            self.assertEqual(len(err_events), 1)
            # Seed 1 returned 1.5, seed 2 failed with unknown cost -> charged reserved bound 2.0.
            self.assertAlmostEqual(err_events[0]["cost"], 3.5)
            self.assertGreaterEqual(ctrl._total_cost_spent, 3.5)
            # Total cost spent must include baseline + error + any subsequent trials/validation
            # and must never exceed cost_ceiling.
            self.assertLessEqual(report["costs"]["total_cost"], 30.0 + 1e-9)
            self.assertLessEqual(ctrl._total_cost_spent, 30.0 + 1e-9)

    def test_cost_ceiling_never_exceeded_with_repeated_failures(self) -> None:
        # Each eval bound = 3 seeds * 2.0 = 6.0.
        # Baseline costs 3.0. Ceiling = 24.0.
        # Reserved validation = 2 * 6.0 = 12.0.
        # After baseline (3.0), remaining before validation = 9.0 -> fits 1 trial (bound 6.0).
        # Trial 1 fails on seed 2 -> charged 1.5 + 2.0 = 3.5 (total spent = 6.5).
        # Next check: 6.5 + 6.0 + 12.0 = 24.5 > 24.0 -> stops with cost_ceiling!
        def harness_fn(req: dict) -> dict:
            cfg = req["config"]
            seed = req["seed"]
            if cfg["A"] == "A0":
                return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}
            if seed == 1:
                return {"primary": 105.0, "guardrails": {"error_rate": 0.01}, "cost": 1.5}
            raise RuntimeError("boom on seed 2")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ceil"
            decl = load_declaration(_make_decl(cost_ceiling=24.0))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = harness_fn  # type: ignore[attr-defined]
            report = ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            err_events = [e for e in events if e["type"] == "error"]
            self.assertEqual(len(err_events), 1)
            self.assertAlmostEqual(err_events[0]["cost"], 3.5)
            a_stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:A")
            self.assertEqual(a_stop["stop_reason"], "cost_ceiling")
            self.assertLessEqual(report["costs"]["total_cost"], 24.0 + 1e-9)
            self.assertLessEqual(ctrl._total_cost_spent, 24.0 + 1e-9)

    def test_reported_cost_exceeding_bound_is_harness_error_charged_at_reported_cost(self) -> None:
        with self.assertRaises(HarnessError) as ctx:
            validate_repeat_output(
                {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 5.5},
                seed=1,
                declared_guardrails=["error_rate"],
                declared_secondary=[],
                max_cost_per_repeat=2.0,
            )
        self.assertAlmostEqual(ctx.exception.charged_cost, 5.5)

        def over_bound_harness(req: dict) -> dict:
            if req["config"]["A"] == "A_fail" and req["seed"] == 2:
                return {"primary": 120.0, "guardrails": {"error_rate": 0.01}, "cost": 5.5}
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_over"
            decl = load_declaration(_make_decl(cost_ceiling=50.0))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = over_bound_harness  # type: ignore[attr-defined]
            ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            err_events = [e for e in events if e["type"] == "error"]
            self.assertEqual(len(err_events), 1)
            # Seed 1 cost 1.0 + seed 2 reported cost 5.5 = 6.5.
            self.assertAlmostEqual(err_events[0]["cost"], 6.5)


if __name__ == "__main__":
    unittest.main()
