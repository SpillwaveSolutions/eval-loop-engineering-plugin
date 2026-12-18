"""Tests for SPEC §6 row 5: max_total_trials, cost ceiling, exhaustion, resume, Council unavailable."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import EventStore, read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _base_decl(**overrides) -> dict:
    d = {
        "experiment_id": "bounds-recovery",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0", "B": "B0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Lever A",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1"],
                "hypothesis": "Lever B",
            },
        ],
        "shortlist_k": 3,
        "loop_cap": 10,
        "combination_cap": 10,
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


class TestBoundsAndRecovery(unittest.TestCase):
    """Verify global cap, cost ceiling, exhaustion, interrupted reservation resume, and unavailable Council."""

    def test_max_total_trials_stops_across_loops(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_max_total"
            decl = load_declaration(_base_decl(max_total_trials=2))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            reservations = [e for e in events if e["type"] == "reservation"]
            self.assertEqual(len(reservations), 2)
            b_stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:B")
            self.assertEqual(b_stop["stop_reason"], "skipped_max_total_trials")
            self.assertEqual(report["limits"]["total_trials_used"], 2)

    def test_cost_ceiling_stops_before_unaffordable_dispatch(self) -> None:
        # Each eval = 3 seeds * 2.0 = 6.0.
        # Baseline (6.0) + reserved validation (2 * 6.0 = 12.0) = 18.0.
        # With cost_ceiling = 25.0, only 1 tuning trial (6.0) fits (18 + 6 = 24 <= 25),
        # and a 2nd tuning trial (30 > 25) must NOT be dispatched!
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cost"
            decl = load_declaration(_base_decl(cost_ceiling=25.0))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            reservations = [e for e in events if e["type"] == "reservation"]
            self.assertEqual(len(reservations), 1)
            a_stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:A")
            self.assertEqual(a_stop["stop_reason"], "cost_ceiling")
            self.assertLessEqual(report["costs"]["total_cost"], 25.0)

    def test_cost_ceiling_incomplete_validation_when_unfundable(self) -> None:
        # Baseline costs 6.0; validation needs 6.0 (if baseline retained) -> ceiling 8.0 cannot fund validation.
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_cost_inc"
            decl = load_declaration(_base_decl(cost_ceiling=8.0))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "incomplete")

    def test_short_candidate_list_exhausts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_exhaust"
            decl = load_declaration(_base_decl())
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            a_stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:A")
            b_stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:B")
            self.assertEqual(a_stop["stop_reason"], "exhausted")
            self.assertEqual(b_stop["stop_reason"], "exhausted")

    def test_interrupted_reservation_resumes_without_duplicate_or_refund(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_resume"
            decl = load_declaration(_base_decl(loop_cap=2, combination_cap=2))

            # First, run baseline + plan by running a controller up to reservation manually:
            # Simpler: do a full run in tmp1, take events up through reservation 1 (drop its result),
            # write them into run_dir/events.jsonl, then resume!
            seed_dir = Path(tmp) / "seed_run"
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                EvalLoopController(decl, Advisor(mode="unavailable"), seed_dir).run()

            seed_events = read_events(seed_dir / "events.jsonl")
            # Keep everything up to and including the first reservation (for A1), drop its result and everything after.
            cut_idx = next(
                i for i, e in enumerate(seed_events) if e["type"] == "reservation" and e["global_ordinal"] == 1
            )
            partial_events = seed_events[: cut_idx + 1]

            run_dir.mkdir(parents=True, exist_ok=True)
            import json
            with (run_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in partial_events:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            # Now resume in run_dir and inspect oracle CALL_LOG.
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json") as call_log:
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()
                called_tuning_configs = [
                    c["config"] for c in call_log if c["stage"] == "tuning"
                ]

            events = read_events(run_dir / "events.jsonl")
            # Interrupted reservation 1 must be reconciled as an error with reason "interrupted"
            err_events = [e for e in events if e["type"] == "error" and e["global_ordinal"] == 1]
            self.assertEqual(len(err_events), 1)
            self.assertEqual(err_events[0]["reason"], "interrupted")

            # A1 (the interrupted trial) must NOT have been re-executed during resume!
            self.assertNotIn({"A": "A1", "B": "B0"}, called_tuning_configs)

            # Slot 1 was consumed and NOT refunded: lever:A had loop_cap=2, so only 1 more trial (A2, ordinal 2) ran.
            a_reservations = [
                e for e in events if e["type"] == "reservation" and e["loop_id"] == "lever:A"
            ]
            self.assertEqual(len(a_reservations), 2)
            self.assertEqual([e["trial_ordinal"] for e in a_reservations], [1, 2])
            self.assertEqual(a_reservations[1]["candidate_value"], "A2")

    def test_council_unavailable_recorded_and_finishes_within_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_unavail"
            decl = load_declaration(_base_decl())
            advisor = Advisor(mode="unavailable", unavailable_reason="Offline network disabled")
            with oracle_harness.use_scenario(SCENARIOS_DIR / "bounds_recovery.json"):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            plan_ev = next(e for e in events if e["type"] == "plan")
            self.assertEqual(plan_ev["council_mode"], "unavailable")
            self.assertEqual(plan_ev["unavailable_reason"], "Offline network disabled")
            self.assertLessEqual(
                report["limits"]["total_trials_used"],
                report["limits"]["max_total_trials"],
            )
            self.assertEqual(report["decision"], "recommend_candidate")


if __name__ == "__main__":
    unittest.main()
