"""Tests for SPEC §6 row 4: budget, misses at 6-8, advice replanning, stop precedence, combination counters."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor, ReplanScopeError, validate_combination_replan, validate_lever_replan
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"
ADVICE_DIR = PLUGIN_ROOT / "fixtures" / "advice"


class TestBudgetAndAdvice(unittest.TestCase):
    """Verify miss threshold, recorded advice replanning, stop precedence, and both loop counters."""

    def test_misses_6_7_8_replan_and_resume_trials_9_10(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_678"
            decl = load_declaration(
                {
                    "experiment_id": "budget-678",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": [
                                "A1", "A2", "A3", "A4", "A5",
                                "A6", "A7", "A8", "A9", "A10", "A11",
                            ],
                            "hypothesis": "Trials 1-5 promote; 6-8 miss; pause and replan for 9-10.",
                        }
                    ],
                    "shortlist_k": 3,
                    "loop_cap": 10,
                    "combination_cap": 10,
                    "miss_threshold": 3,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            advisor = Advisor.from_file(ADVICE_DIR / "recorded_default.json")
            with oracle_harness.use_scenario(SCENARIOS_DIR / "budget_advice.json"):
                EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            lever_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "lever:A"
            ]
            # Exactly 10 trials in lever:A (cap=10)
            self.assertEqual(len(lever_results), 10)
            self.assertEqual([e["trial_ordinal"] for e in lever_results], list(range(1, 11)))

            # Trials 6, 7, 8 are misses (streak 1, 2, 3)
            self.assertEqual(lever_results[5]["miss_streak"], 1)
            self.assertEqual(lever_results[6]["miss_streak"], 2)
            self.assertEqual(lever_results[7]["miss_streak"], 3)

            # Pause and replan recorded after trial 8
            pauses = [e for e in events if e["type"] == "pause" and e["loop_id"] == "lever:A"]
            replans = [e for e in events if e["type"] == "replan" and e["affected_loop"] == "lever:A"]
            self.assertEqual(len(pauses), 1)
            self.assertEqual(pauses[0]["remaining_loop_budget"], 2)
            self.assertEqual(len(replans), 1)
            self.assertEqual(len(replans[0]["adopted"]), 1)
            self.assertEqual(len(replans[0]["declined"]), 1)
            self.assertTrue(replans[0]["adopted"][0]["reason"])
            self.assertTrue(replans[0]["declined"][0]["reason"])

            # Trial 9 uses the revised proposal A9_revised with same incumbent (lever:A:t5)
            self.assertEqual(lever_results[8]["candidate_value"], "A9_revised")
            self.assertEqual(lever_results[8]["incumbent_id"], "lever:A:t5")
            self.assertEqual(lever_results[8]["plan_revision"], 2)
            self.assertTrue(lever_results[8]["promoted"])
            # Trial 10 is A10, no trial 11
            self.assertEqual(lever_results[9]["candidate_value"], "A10")

    def test_third_miss_at_trial_10_gives_no_pause_and_no_trial_11(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0"}': {"primary": 100.0},
                '{"A":"A1"}': {"primary": 103.0},
                '{"A":"A2"}': {"primary": 106.0},
                '{"A":"A3"}': {"primary": 109.0},
                '{"A":"A4"}': {"primary": 112.0},
                '{"A":"A5"}': {"primary": 115.0},
                '{"A":"A6"}': {"primary": 118.0},
                '{"A":"A7"}': {"primary": 121.0},
                '{"A":"A8"}': {"primary": 110.0},  # miss 1
                '{"A":"A9"}': {"primary": 110.0},  # miss 2
                '{"A":"A10"}': {"primary": 110.0},  # miss 3 on last slot!
                '{"A":"A11"}': {"primary": 130.0},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_miss10"
            decl = load_declaration(
                {
                    "experiment_id": "miss-at-10",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": [f"A{i}" for i in range(1, 12)],
                            "hypothesis": "Third miss on slot 10 must stop without replan or slot 11.",
                        }
                    ],
                    "loop_cap": 10,
                    "combination_cap": 10,
                    "miss_threshold": 3,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            lever_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "lever:A"
            ]
            self.assertEqual(len(lever_results), 10)
            pauses = [e for e in events if e["type"] == "pause" and e["loop_id"] == "lever:A"]
            self.assertEqual(len(pauses), 0)
            stop = next(e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:A")
            self.assertEqual(stop["stop_reason"], "loop_cap")

    def test_smaller_cap_and_threshold_across_lever_and_combination_loops(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0"}': {"primary": 110.0},  # promotes
                '{"A":"A2","B":"B0"}': {"primary": 105.0},  # miss 1 (eligible)
                '{"A":"A3","B":"B0"}': {"primary": 104.0},  # miss 2 -> pause (threshold=2)
                '{"A":"A4","B":"B0"}': {"primary": 103.0},  # slot 4 (cap=4)
                '{"A":"A0","B":"B1"}': {"primary": 109.0},
                '{"A":"A0","B":"B2"}': {"primary": 106.0},
                # Combination tuples: (A1,B1) promotes to 115, then (A1,B2)=102 miss 1, (A2,B1)=102 miss 2 -> pause!
                '{"A":"A1","B":"B1"}': {"primary": 115.0},
                '{"A":"A1","B":"B2"}': {"primary": 102.0},
                '{"A":"A2","B":"B1"}': {"primary": 102.0},
                '{"A":"A2","B":"B2"}': {"primary": 120.0},
                '{"A":"A3","B":"B1"}': {"primary": 101.0},
            },
        }
        advice = Advisor(
            mode="recorded",
            advice_data={
                "initial_plan": {"critiques": [], "consolidation": "ok", "dispositions": []},
                "pauses": {
                    "lever:A": {
                        "1": {
                            "adopted": [{"suggestion": "keep A4", "reason": "untried"}],
                            "declined": [],
                            "candidates": ["A4"],
                        }
                    },
                    "combination": {
                        "1": {
                            "adopted": [{"suggestion": "try (A2,B2) next", "reason": "high interaction"}],
                            "declined": [{"suggestion": "raise combination_cap", "reason": "out of scope"}],
                            "candidates": [{"A": "A2", "B": "B2"}],
                        }
                    },
                },
            },
        )
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_small"
            decl = load_declaration(
                {
                    "experiment_id": "small-cap-threshold",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0", "B": "B0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A1", "A2", "A3", "A4", "A5"],
                            "hypothesis": "Test smaller cap=4 and threshold=2",
                        },
                        {
                            "name": "B",
                            "baseline": "B0",
                            "candidates": ["B1", "B2"],
                            "hypothesis": "Two eligible B values",
                        },
                    ],
                    "shortlist_k": 3,
                    "loop_cap": 4,
                    "combination_cap": 4,
                    "miss_threshold": 2,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advice, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            a_res = [e for e in events if e["type"] == "result" and e["loop_id"] == "lever:A"]
            c_res = [e for e in events if e["type"] == "result" and e["loop_id"] == "combination"]
            self.assertEqual(len(a_res), 4)
            self.assertEqual(len(c_res), 4)

            pauses_a = [e for e in events if e["type"] == "pause" and e["loop_id"] == "lever:A"]
            pauses_c = [e for e in events if e["type"] == "pause" and e["loop_id"] == "combination"]
            self.assertEqual(len(pauses_a), 1)
            self.assertEqual(len(pauses_c), 1)

            # Combination trial 4 picked (A2, B2) from advice and promoted it!
            self.assertEqual(c_res[3]["config"], {"A": "A2", "B": "B2"})
            self.assertTrue(c_res[3]["promoted"])
            self.assertEqual(report["freeze"]["config"], {"A": "A2", "B": "B2"})

    def test_replan_scope_rejects_out_of_scope_changes(self) -> None:
        with self.assertRaises(ReplanScopeError):
            validate_lever_replan(
                proposed_candidates=["A1"],
                current_queue=["A2"],
                tried_values={'"A1"'},
            )
        with self.assertRaises(ReplanScopeError):
            validate_lever_replan(
                proposed_candidates=["A2"],
                current_queue=["A2"],
                tried_values=set(),
                extra_fields={"loop_cap": 20},
            )
        with self.assertRaises(ReplanScopeError):
            validate_combination_replan(
                proposed_candidates=[{"A": "A99", "B": "B99"}],
                current_queue_keys=['{"A":"A1","B":"B1"}'],
                allowed_shortlisted_keys={'{"A":"A1","B":"B1"}'},
                tried_config_keys=set(),
                baseline_key='{"A":"A0","B":"B0"}',
            )


if __name__ == "__main__":
    unittest.main()
