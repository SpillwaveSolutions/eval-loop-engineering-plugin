"""Tests for F1: combination loop scales without materializing the full Cartesian product."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


class TestCombinationScale(unittest.TestCase):
    """Verify 15 levers x shortlist 3 (3^15 = 14,348,907) runs fast under combination_cap=10."""

    def test_f1_fifteen_levers_shortlists_of_three_under_ten_seconds(self) -> None:
        num_levers = 15
        lever_names = [f"L{i:02d}" for i in range(num_levers)]
        baseline_config = {name: f"{name}_0" for name in lever_names}
        levers = [
            {
                "name": name,
                "baseline": f"{name}_0",
                "candidates": [f"{name}_1", f"{name}_2", f"{name}_3"],
                "hypothesis": f"Tune {name}",
            }
            for name in lever_names
        ]

        # Oracle-style Python harness: every candidate beats baseline meaningfully,
        # so every lever produces a full shortlist of 3 non-baseline values.
        def oracle_fn(req: dict) -> dict:
            cfg = req["config"]
            score = 100.0
            for name in lever_names:
                val = cfg[name]
                if val.endswith("_1"):
                    score += 10.0
                elif val.endswith("_2"):
                    score += 8.0
                elif val.endswith("_3"):
                    score += 6.0
            return {
                "primary": score,
                "guardrails": {"error_rate": 0.01},
                "cost": 0.1,
            }

        decl = load_declaration(
            {
                "experiment_id": "combo-scale-15",
                "primary_metric": {"name": "score", "direction": "maximize"},
                "min_gain": 2.0,
                "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                "seeds": [1, 2],
                "baseline_config": baseline_config,
                "levers": levers,
                "shortlist_k": 3,
                "loop_cap": 3,
                "combination_cap": 10,
                "miss_threshold": 5,
                "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                "harness": {"python": "fixtures.oracle_harness:evaluate"},
                "scorer_revision": "scorer-v1",
                "harness_revision": "oracle-v1",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_scale"
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = oracle_fn  # type: ignore[attr-defined]

            t0 = time.monotonic()
            report = ctrl.run()
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 10.0, msg=f"Took too long: {elapsed:.2f}s")

            events = read_events(run_dir / "events.jsonl")
            combo_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            self.assertLessEqual(len(combo_results), 10)
            self.assertEqual(len(combo_results), 10)

            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["search_space_size"], 3**15)
            self.assertEqual(combo_stop["stop_reason"], "loop_cap")
            self.assertEqual(report["combination_coverage"]["search_space_size"], 3**15)

            # Verify rank-sum then lexicographic order on the first 10 tuples.
            self.assertEqual(combo_results[0]["rank_tuple"], [1] * 15)
            self.assertEqual(combo_results[0]["rank_sum"], 15)
            for idx in range(1, 10):
                self.assertEqual(combo_results[idx]["rank_sum"], 16)
                self.assertGreater(
                    combo_results[idx]["rank_tuple"],
                    combo_results[idx - 1]["rank_tuple"],
                )

    def test_f1_replan_validation_on_large_space_checks_lever_shortlists(self) -> None:
        num_levers = 15
        lever_names = [f"L{i:02d}" for i in range(num_levers)]
        baseline_config = {name: f"{name}_0" for name in lever_names}
        levers = [
            {
                "name": name,
                "baseline": f"{name}_0",
                "candidates": [f"{name}_1", f"{name}_2", f"{name}_3"],
                "hypothesis": f"Tune {name}",
            }
            for name in lever_names
        ]

        # Valid replanned shortlisted tuple far down the Cartesian product.
        replanned_cfg = {name: f"{name}_3" for name in lever_names}

        def oracle_fn(req: dict) -> dict:
            cfg = req["config"]
            if cfg == replanned_cfg:
                return {"primary": 300.0, "guardrails": {"error_rate": 0.01}, "cost": 0.1}
            non_base = [k for k in lever_names if cfg[k] != f"{k}_0"]
            if len(non_base) == 1:
                val = cfg[non_base[0]]
                bonus = {"1": 10.0, "2": 8.0, "3": 6.0}[val.rsplit("_", 1)[1]]
                return {"primary": 100.0 + bonus, "guardrails": {"error_rate": 0.01}, "cost": 0.1}
            if len(non_base) > 1:
                # Combinations miss so combination loop pauses after miss_threshold=2.
                return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 0.1}
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 0.1}

        advisor = Advisor(
            mode="recorded",
            advice_data={
                "initial_plan": {"critiques": [], "consolidation": "ok", "dispositions": []},
                "pauses": {
                    "combination": {
                        "1": {
                            "adopted": [{"suggestion": "try all-rank-3 tuple", "reason": "shortlisted"}],
                            "declined": [],
                            "candidates": [replanned_cfg],
                        }
                    }
                },
            },
        )
        decl = load_declaration(
            {
                "experiment_id": "combo-scale-replan",
                "primary_metric": {"name": "score", "direction": "maximize"},
                "min_gain": 2.0,
                "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                "seeds": [1, 2],
                "baseline_config": baseline_config,
                "levers": levers,
                "shortlist_k": 3,
                "loop_cap": 3,
                "combination_cap": 5,
                "miss_threshold": 2,
                "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                "harness": {"python": "fixtures.oracle_harness:evaluate"},
                "scorer_revision": "scorer-v1",
                "harness_revision": "oracle-v1",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_replan_scale"
            ctrl = EvalLoopController(decl, advisor, run_dir)
            ctrl.harness._callable = oracle_fn  # type: ignore[attr-defined]
            t0 = time.monotonic()
            report = ctrl.run()
            elapsed = time.monotonic() - t0

            self.assertLess(elapsed, 10.0)
            self.assertEqual(report["freeze"]["config"], replanned_cfg)
            self.assertEqual(report["decision"], "recommend_candidate")


if __name__ == "__main__":
    unittest.main()
