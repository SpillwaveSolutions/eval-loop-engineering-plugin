"""Tests for F2: durable reservations for baseline and holdout stages."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


class _SimulatedCrash(BaseException):
    """Unrecoverable crash simulated after a paid repeat (bypasses HarnessError handling)."""


def _make_decl(**overrides) -> dict:
    d = {
        "experiment_id": "stage-reservations",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Improve A",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {
            "python": "fixtures.oracle_harness:evaluate",
            "cost_bound_per_repeat": 2.0,
        },
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


class TestStageReservations(unittest.TestCase):
    """Verify baseline and holdout durable reservations charge their bound on resume."""

    def test_baseline_interrupted_after_paid_repeat_charges_bound_and_holds_ceiling(self) -> None:
        # eval_cost_bound = 3 seeds * 2.0 = 6.0.
        # cost_ceiling = 10.0: enough for 1 baseline (6.0), NOT enough for 2 baselines (12.0).
        paid_repeats: list[tuple[str, int]] = []

        def crashing_baseline_harness(req: dict) -> dict:
            if req["seed"] == 1:
                paid_repeats.append((req["stage"], req["seed"]))
                return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 2.0}
            raise _SimulatedCrash("process killed after paid seed 1")

        def healthy_harness(req: dict) -> dict:
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 2.0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_base_crash"
            decl = load_declaration(_make_decl(cost_ceiling=10.0))

            ctrl1 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl1.harness._callable = crashing_baseline_harness  # type: ignore[attr-defined]
            with self.assertRaises(_SimulatedCrash):
                ctrl1.run()

            # One paid baseline repeat ran, and a durable baseline stage_reservation is on disk.
            self.assertEqual(paid_repeats, [("tuning", 1)])
            events_after_crash = read_events(run_dir / "events.jsonl")
            self.assertTrue(
                any(
                    e["type"] == "stage_reservation" and e["stage"] == "baseline"
                    for e in events_after_crash
                )
            )
            self.assertFalse(any(e["type"] == "baseline" for e in events_after_crash))

            # Resume: unfinished baseline reservation is charged 6.0; 6.0 + 6.0 > 10.0 ceiling,
            # so baseline is NOT re-dispatched and the ceiling holds.
            ctrl2 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl2.harness._callable = healthy_harness  # type: ignore[attr-defined]
            report = ctrl2.run()

            self.assertAlmostEqual(ctrl2._total_cost_spent, 6.0)
            self.assertAlmostEqual(report["costs"]["baseline_cost"], 6.0)
            self.assertLessEqual(ctrl2._total_cost_spent, 10.0 + 1e-9)
            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "incomplete")

    def test_baseline_interrupted_then_resumed_with_room_counts_earlier_charge(self) -> None:
        # eval_cost_bound = 6.0. Ceiling = 25.0.
        # Interrupted baseline charges 6.0. Resumed baseline costs 6.0 (total 12.0).
        # Tuning trial requires 12.0 + 6.0 (trial) + 12.0 (reserved validation) = 30.0 > 25.0,
        # so 0 tuning trials run (whereas without the earlier 6.0 charge, 1 trial would have fit:
        # 6.0 + 6.0 + 12.0 = 24.0 <= 25.0).
        def crashing_baseline_harness(req: dict) -> dict:
            if req["seed"] == 1:
                return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 2.0}
            raise _SimulatedCrash("crash on baseline seed 2")

        def healthy_harness(req: dict) -> dict:
            score = 100.0 if req["config"]["A"] == "A0" else 110.0
            return {"primary": score, "guardrails": {"error_rate": 0.01}, "cost": 2.0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_base_room"
            decl = load_declaration(_make_decl(cost_ceiling=25.0))

            ctrl1 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl1.harness._callable = crashing_baseline_harness  # type: ignore[attr-defined]
            with self.assertRaises(_SimulatedCrash):
                ctrl1.run()

            ctrl2 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl2.harness._callable = healthy_harness  # type: ignore[attr-defined]
            report = ctrl2.run()

            events = read_events(run_dir / "events.jsonl")
            tuning_res = [e for e in events if e["type"] == "reservation"]
            self.assertEqual(len(tuning_res), 0)
            # Interrupted baseline (6.0) + resumed baseline (6.0) + holdout baseline (6.0) = 18.0 <= 25.0.
            self.assertAlmostEqual(ctrl2._total_cost_spent, 18.0)
            self.assertAlmostEqual(report["costs"]["total_cost"], 18.0)
            self.assertLessEqual(ctrl2._total_cost_spent, 25.0 + 1e-9)

    def test_holdout_interrupted_after_paid_repeat_records_charged_cost_not_zero(self) -> None:
        # eval_cost_bound = 6.0. Candidate A1 beats baseline, so holdout reserves 2 * 6.0 = 12.0.
        holdout_calls: list[tuple[str, int]] = []

        def crashing_holdout_harness(req: dict) -> dict:
            if req["stage"] == "holdout":
                if req["seed"] == 1:
                    holdout_calls.append((req["config"]["A"], req["seed"]))
                    return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 2.0}
                raise _SimulatedCrash("process killed after paid holdout seed 1")
            score = 100.0 if req["config"]["A"] == "A0" else 110.0
            return {"primary": score, "guardrails": {"error_rate": 0.01}, "cost": 1.0}

        def should_not_be_called_on_holdout(req: dict) -> dict:
            if req["stage"] == "holdout":
                raise AssertionError("Holdout must never be re-dispatched on resume")
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_holdout_crash"
            decl = load_declaration(_make_decl(cost_ceiling=50.0))

            ctrl1 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl1.harness._callable = crashing_holdout_harness  # type: ignore[attr-defined]
            with self.assertRaises(_SimulatedCrash):
                ctrl1.run()

            self.assertEqual(len(holdout_calls), 1)
            events_after_crash = read_events(run_dir / "events.jsonl")
            self.assertTrue(
                any(
                    e["type"] == "stage_reservation" and e["stage"] == "holdout"
                    for e in events_after_crash
                )
            )
            self.assertFalse(any(e["type"] == "validation" for e in events_after_crash))

            # Resume: interrupted validation record must carry the charged bound (12.0), not 0.0.
            ctrl2 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl2.harness._callable = should_not_be_called_on_holdout  # type: ignore[attr-defined]
            report = ctrl2.run()

            events = read_events(run_dir / "events.jsonl")
            val_ev = next(e for e in events if e["type"] == "validation")
            self.assertEqual(val_ev["reason"], "interrupted validation")
            self.assertAlmostEqual(val_ev["cost"], 12.0)
            self.assertAlmostEqual(report["costs"]["holdout_validation_cost"], 12.0)
            self.assertLessEqual(ctrl2._total_cost_spent, 50.0 + 1e-9)

            # A second resume of the finished run must not double-count the cost.
            ctrl3 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl3.harness._callable = should_not_be_called_on_holdout  # type: ignore[attr-defined]
            report3 = ctrl3.run()
            self.assertAlmostEqual(ctrl3._total_cost_spent, ctrl2._total_cost_spent)
            self.assertAlmostEqual(report3["costs"]["total_cost"], report["costs"]["total_cost"])


if __name__ == "__main__":
    unittest.main()
