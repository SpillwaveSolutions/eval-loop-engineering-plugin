"""Tests for SPEC §6 row 1: baseline, incumbent, threshold, noise rule, minimize mirror, guardrails."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events
from eval_loop.rules import (
    check_guardrails_all_repeats,
    compute_gain_and_spread,
    evaluate_comparison,
    paired_deltas,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


class TestRulesPure(unittest.TestCase):
    """Pure function tests covering SPEC §1 and §6 row 1."""

    def test_maximize_eligible_vs_baseline_and_incumbent_promotion(self) -> None:
        seeds = [1, 2, 3]
        baseline = {1: 100.0, 2: 100.0, 3: 100.0}
        incumbent = {1: 105.0, 2: 105.0, 3: 105.0}
        cand_102 = {1: 102.0, 2: 102.0, 3: 102.0}
        cand_107 = {1: 107.0, 2: 107.0, 3: 107.0}

        # 102 is eligible vs baseline (gain=2 >= 2, spread=0 < 2)
        vs_base = evaluate_comparison(cand_102, baseline, seeds, "maximize", 2.0, True)
        self.assertTrue(vs_base.meaningful)
        self.assertEqual(vs_base.gain, 2.0)
        self.assertEqual(vs_base.spread, 0.0)

        # 102 does NOT promote vs incumbent 105
        vs_inc = evaluate_comparison(cand_102, incumbent, seeds, "maximize", 2.0, True)
        self.assertFalse(vs_inc.meaningful)
        self.assertEqual(vs_inc.reason, "flat")

        # 107 with zero spread promotes from 105
        vs_inc_107 = evaluate_comparison(cand_107, incumbent, seeds, "maximize", 2.0, True)
        self.assertTrue(vs_inc_107.meaningful)
        self.assertEqual(vs_inc_107.gain, 2.0)
        self.assertEqual(vs_inc_107.spread, 0.0)

    def test_noise_rule_paired_deltas_0_2_4(self) -> None:
        seeds = [1, 2, 3]
        baseline = {1: 100.0, 2: 100.0, 3: 100.0}
        cand = {1: 100.0, 2: 102.0, 3: 104.0}
        deltas = paired_deltas(cand, baseline, seeds, "maximize")
        self.assertEqual(deltas, [0.0, 2.0, 4.0])
        gain, spread = compute_gain_and_spread(deltas)
        self.assertEqual(gain, 2.0)
        self.assertEqual(spread, 4.0)

        res = evaluate_comparison(cand, baseline, seeds, "maximize", 2.0, True)
        self.assertFalse(res.meaningful)
        self.assertEqual(res.reason, "noisy")

    def test_equality_at_spread_fails(self) -> None:
        seeds = [1, 2, 3]
        baseline = {1: 100.0, 2: 100.0, 3: 100.0}
        # deltas = [1, 2, 3] -> gain = 2.0, spread = 2.0 -> gain > spread is False
        cand = {1: 101.0, 2: 102.0, 3: 103.0}
        res = evaluate_comparison(cand, baseline, seeds, "maximize", 2.0, True)
        self.assertFalse(res.meaningful)
        self.assertEqual(res.reason, "noisy")

    def test_minimize_mirror(self) -> None:
        seeds = [1, 2, 3]
        baseline = {1: 100.0, 2: 100.0, 3: 100.0}
        incumbent = {1: 95.0, 2: 95.0, 3: 95.0}
        cand_98 = {1: 98.0, 2: 98.0, 3: 98.0}
        cand_93 = {1: 93.0, 2: 93.0, 3: 93.0}
        cand_noisy = {1: 100.0, 2: 98.0, 3: 96.0}

        self.assertTrue(evaluate_comparison(cand_98, baseline, seeds, "minimize", 2.0, True).meaningful)
        self.assertFalse(evaluate_comparison(cand_98, incumbent, seeds, "minimize", 2.0, True).meaningful)
        self.assertTrue(evaluate_comparison(cand_93, incumbent, seeds, "minimize", 2.0, True).meaningful)

        noisy_res = evaluate_comparison(cand_noisy, baseline, seeds, "minimize", 2.0, True)
        self.assertEqual(noisy_res.deltas, [0.0, 2.0, 4.0])
        self.assertFalse(noisy_res.meaningful)
        self.assertEqual(noisy_res.reason, "noisy")

    def test_single_seed_guardrail_failure_makes_setting_ineligible(self) -> None:
        seeds = [1, 2, 3]
        bounds = {"error_rate": {"min": 0.0, "max": 0.05}}
        gr_by_seed = {
            1: {"error_rate": 0.01},
            2: {"error_rate": 0.08},  # fails on seed 2 only
            3: {"error_rate": 0.01},
        }
        passed, failures = check_guardrails_all_repeats(gr_by_seed, seeds, bounds)
        self.assertFalse(passed)
        self.assertEqual(failures, {2: ["error_rate"]})

        res = evaluate_comparison(
            {1: 120.0, 2: 120.0, 3: 120.0},
            {1: 100.0, 2: 100.0, 3: 100.0},
            seeds,
            "maximize",
            2.0,
            passed,
        )
        self.assertFalse(res.meaningful)
        self.assertEqual(res.reason, "guardrail failure")


class TestRulesEndToEnd(unittest.TestCase):
    """Controller-level verification of SPEC §6 row 1 using rules.json scenario."""

    def test_rules_scenario_in_controller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            decl = load_declaration(
                {
                    "experiment_id": "rules-e2e",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "secondary_metrics": ["latency_ms"],
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A_inc", "A_102", "A_noisy", "A_bad_gr", "A_107"],
                            "hypothesis": "Verify eligibility vs promotion and noise/guardrail gates.",
                        }
                    ],
                    "shortlist_k": 3,
                    "loop_cap": 10,
                    "combination_cap": 10,
                    "miss_threshold": 5,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            with oracle_harness.use_scenario(SCENARIOS_DIR / "rules.json"):
                ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
                ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            lever_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "lever:A"
            ]
            by_val = {e["candidate_value"]: e for e in lever_results}

            # A_inc (105): promotes from 100, streak=0
            self.assertTrue(by_val["A_inc"]["eligible"])
            self.assertTrue(by_val["A_inc"]["promoted"])
            self.assertEqual(by_val["A_inc"]["miss_streak"], 0)

            # A_102 (102): eligible vs baseline, does NOT promote vs 105, increments streak to 1
            self.assertTrue(by_val["A_102"]["eligible"])
            self.assertFalse(by_val["A_102"]["promoted"])
            self.assertEqual(by_val["A_102"]["miss_streak"], 1)
            self.assertEqual(by_val["A_102"]["incumbent_id"], "lever:A:t1")

            # A_noisy ([100,102,104]): not eligible, not promoted, streak=2
            self.assertFalse(by_val["A_noisy"]["eligible"])
            self.assertFalse(by_val["A_noisy"]["promoted"])
            self.assertEqual(by_val["A_noisy"]["miss_streak"], 2)

            # A_bad_gr (120 but seed 2 guardrail fails): ineligible, streak=3
            self.assertFalse(by_val["A_bad_gr"]["guardrails_passed"])
            self.assertFalse(by_val["A_bad_gr"]["eligible"])
            self.assertFalse(by_val["A_bad_gr"]["promoted"])
            self.assertEqual(by_val["A_bad_gr"]["miss_streak"], 3)

            # A_107 (107): promotes from 105, resets streak to 0
            self.assertTrue(by_val["A_107"]["eligible"])
            self.assertTrue(by_val["A_107"]["promoted"])
            self.assertEqual(by_val["A_107"]["miss_streak"], 0)


if __name__ == "__main__":
    unittest.main()
