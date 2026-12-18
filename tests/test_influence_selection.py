"""Tests for influence-based combination search and gain-sum ordering."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import DeclarationError, EvalLoopController
from eval_loop.record import format_normalized_jsonl, read_events
from eval_loop.rules import ShortlistEntry, generate_combination_tuples
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


def _base_decl(**overrides) -> dict:
    decl = {
        "experiment_id": "influence-selection-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0", "B": "B0", "C": "C0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Strong lever A",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1", "B2"],
                "hypothesis": "Weak lever B (20% of A)",
            },
            {
                "name": "C",
                "baseline": "C0",
                "candidates": ["C1", "C2"],
                "hypothesis": "Boundary lever C (25% of A)",
            },
        ],
        "shortlist_k": 2,
        "loop_cap": 4,
        "combination_cap": 10,
        "miss_threshold": 5,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    decl.update(overrides)
    return decl


class TestInfluenceSelection(unittest.TestCase):
    """Verify lever influence screening, gain-sum ordering, scale, replan scope, and validation."""

    def test_weak_lever_dropped_at_20_percent_and_kept_at_25_percent_boundary(self) -> None:
        # Baseline = 100.0
        # Lever A: A1 = 120.0 (+20.0), A2 = 115.0 (+15.0) -> influence = 20.0 (share 1.0, included)
        # Lever B: B1 = 104.0 (+4.0),  B2 = 103.0 (+3.0)  -> influence = 4.0  (share 0.2, dropped)
        # Lever C: C1 = 105.0 (+5.0),  C2 = 103.0 (+3.0)  -> influence = 5.0  (share 0.25, included)
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
                '{"A":"A2","B":"B0","C":"C0"}': {"primary": 115.0},
                '{"A":"A0","B":"B1","C":"C0"}': {"primary": 104.0},
                '{"A":"A0","B":"B2","C":"C0"}': {"primary": 103.0},
                '{"A":"A0","B":"B0","C":"C1"}': {"primary": 105.0},
                '{"A":"A0","B":"B0","C":"C2"}': {"primary": 103.0},
                '{"A":"A1","B":"B0","C":"C1"}': {"primary": 128.0},
                '{"A":"A1","B":"B0","C":"C2"}': {"primary": 124.0},
                '{"A":"A2","B":"B0","C":"C1"}': {"primary": 121.0},
                '{"A":"A2","B":"B0","C":"C2"}': {"primary": 119.0},
            },
        }
        decl = load_declaration(_base_decl())  # default combination_min_influence_share = 0.25

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_boundary"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_start = next(
                e for e in events if e["type"] == "loop_start" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_start["strategy"], "gain_sum_then_rank_sum")
            self.assertEqual(combo_start["max_influence"], 20.0)
            self.assertEqual(combo_start["included_levers"], ["A", "C"])
            self.assertEqual(combo_start["search_space_size"], 4)

            by_lever = {d["lever_name"]: d for d in combo_start["lever_influences"]}
            self.assertEqual(by_lever["A"], {"lever_name": "A", "influence": 20.0, "share": 1.0, "included": True})
            self.assertEqual(by_lever["B"], {"lever_name": "B", "influence": 4.0, "share": 0.2, "included": False})
            self.assertEqual(by_lever["C"], {"lever_name": "C", "influence": 5.0, "share": 0.25, "included": True})

            combo_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            self.assertEqual(len(combo_results), 4)
            for res in combo_results:
                # Weak lever B must remain fixed at baseline B0 throughout combination search.
                self.assertEqual(res["config"]["B"], "B0")

            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["strategy"], "gain_sum_then_rank_sum")
            self.assertEqual(combo_stop["search_space_size"], 4)
            self.assertEqual(report["freeze"]["config"], {"A": "A1", "B": "B0", "C": "C1"})

    def test_zero_min_influence_share_keeps_every_lever_with_eligible_setting(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
                '{"A":"A2","B":"B0","C":"C0"}': {"primary": 115.0},
                '{"A":"A0","B":"B1","C":"C0"}': {"primary": 102.5},  # 12.5% of max, eligible
                '{"A":"A0","B":"B2","C":"C0"}': {"primary": 102.0},  # eligible
                '{"A":"A0","B":"B0","C":"C1"}': {"primary": 105.0},
                '{"A":"A0","B":"B0","C":"C2"}': {"primary": 103.0},
            },
        }
        decl = load_declaration(_base_decl(combination_min_influence_share=0))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_zero_share"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_start = next(
                e for e in events if e["type"] == "loop_start" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_start["included_levers"], ["A", "B", "C"])
            self.assertEqual(combo_start["search_space_size"], 8)
            by_lever = {d["lever_name"]: d for d in combo_start["lever_influences"]}
            self.assertTrue(by_lever["A"]["included"])
            self.assertTrue(by_lever["B"]["included"])
            self.assertTrue(by_lever["C"]["included"])
            self.assertEqual(by_lever["B"]["share"], 0.125)

    def test_gain_sum_order_differs_from_rank_sum_and_breaks_ties_by_rank_sum_then_rank_tuple(
        self,
    ) -> None:
        # Build 3 levers where rank-sum order and gain-sum order differ, plus exact gain-sum ties:
        # Lever A: A1 gain=10 (rank 1), A2 gain=9 (rank 2), A3 gain=4 (rank 3)
        # Lever B: B1 gain=10 (rank 1), B2 gain=4 (rank 2), B0 gain=0 (rank 3, baseline)
        # Lever C: C1 gain=10 (rank 1), C2 gain=9 (rank 2), C3 gain=5 (rank 3)
        #
        # Look at key tuples:
        # - (A1, B1, C1): gain_sum=30, rank_sum=3, rank_tuple=(1,1,1)
        # - (A1, B1, C2): gain_sum=29, rank_sum=4, rank_tuple=(1,1,2)
        # - (A2, B1, C1): gain_sum=29, rank_sum=4, rank_tuple=(2,1,1)  <- tie with (1,1,2) broken by rank_tuple
        # - (A2, B1, C2): gain_sum=28, rank_sum=5, rank_tuple=(2,1,2)  <- higher gain than rank_sum=4 tuple (1,2,1)!
        # - (A1, B1, C3): gain_sum=25, rank_sum=5, rank_tuple=(1,1,3)
        # - (A1, B2, C1): gain_sum=24, rank_sum=4, rank_tuple=(1,2,1)  <- rank_sum=4, rank_tuple=(1,2,1)
        # - (A3, B1, C1): gain_sum=24, rank_sum=5, rank_tuple=(3,1,1)  <- gain_sum=24 tie with (1,2,1), broken by rank_sum (4 < 5)!
        # - (A2, B1, C3): gain_sum=24, rank_sum=6, rank_tuple=(2,1,3)  <- gain_sum=24 tie, rank_sum=6 comes after 5!
        def _entry(rank: int, val: str, gain: float, is_base: bool = False) -> ShortlistEntry:
            return ShortlistEntry(
                rank=rank,
                value=val,
                mean_primary=100.0 + gain,
                oriented_mean_primary=100.0 + gain,
                trial_ordinal=0 if is_base else rank,
                source_id="baseline" if is_base else f"src:{val}",
                is_baseline=is_base,
                scores_by_seed={1: 100.0 + gain},
                guardrails_by_seed={1: {}},
                gain_vs_baseline=0.0 if is_base else gain,
            )

        shortlists = {
            "A": [_entry(1, "A1", 10.0), _entry(2, "A2", 9.0), _entry(3, "A3", 4.0)],
            "B": [_entry(1, "B1", 10.0), _entry(2, "B2", 4.0), _entry(3, "B0", 0.0, is_base=True)],
            "C": [_entry(1, "C1", 10.0), _entry(2, "C2", 9.0), _entry(3, "C3", 5.0)],
        }
        baseline = {"A": "A0", "B": "B0", "C": "C0"}
        ordered = generate_combination_tuples(shortlists, ["A", "B", "C"], baseline)

        # Verify first 8 tuples follow gain_sum descending, then rank_sum ascending, then rank_tuple.
        top8 = [(c.gain_sum, c.rank_sum, c.rank_tuple) for c in ordered[:8]]
        expected_top8 = [
            (30.0, 3, (1, 1, 1)),
            (29.0, 4, (1, 1, 2)),
            (29.0, 4, (2, 1, 1)),
            (28.0, 5, (2, 1, 2)),  # beats rank_sum=4 tuple (1, 2, 1) because gain_sum 28 > 24
            (25.0, 5, (1, 1, 3)),
            (24.0, 4, (1, 2, 1)),  # gain_sum=24, rank_sum=4
            (24.0, 5, (3, 1, 1)),  # gain_sum=24, rank_sum=5
            (24.0, 6, (2, 1, 3)),  # gain_sum=24, rank_sum=6
        ]
        self.assertEqual(top8, expected_top8)

        # Verify global monotonicity over all 27 tuples.
        keys = [(-c.gain_sum, c.rank_sum, c.rank_tuple) for c in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(ordered), 27)

    def test_fifteen_lever_scale_passes_through_controller_with_gain_sum_strategy(self) -> None:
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
            return {"primary": score, "guardrails": {"error_rate": 0.01}, "cost": 0.1}

        decl = load_declaration(
            {
                "experiment_id": "influence-scale-15",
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
            self.assertEqual(len(combo_results), 10)
            self.assertEqual(combo_results[0]["gain_sum"], 150.0)
            self.assertEqual(combo_results[0]["rank_tuple"], [1] * 15)
            for idx in range(1, 10):
                self.assertEqual(combo_results[idx]["gain_sum"], 148.0)
                self.assertEqual(combo_results[idx]["rank_sum"], 16)
                self.assertGreater(
                    combo_results[idx]["rank_tuple"],
                    combo_results[idx - 1]["rank_tuple"],
                )

            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["strategy"], "gain_sum_then_rank_sum")
            self.assertEqual(combo_stop["search_space_size"], 3**15)
            self.assertEqual(report["combination_coverage"]["search_space_size"], 3**15)

    def test_declaration_rejects_invalid_combination_min_influence_share(self) -> None:
        invalid_values = [-0.01, -1, 1, 1.0, 1.5, float("nan"), float("inf"), True, False, "0.25"]
        for bad in invalid_values:
            with self.subTest(bad=bad):
                with self.assertRaises(DeclarationError):
                    load_declaration(_base_decl(combination_min_influence_share=bad))

    def test_combination_replan_rejects_non_baseline_value_for_dropped_lever(self) -> None:
        # Lever B is dropped (20% of A). During combination pause, advisor proposes a config
        # using B's shortlisted value B1. Controller must reject it and keep the original queue.
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
                '{"A":"A2","B":"B0","C":"C0"}': {"primary": 115.0},
                '{"A":"A0","B":"B1","C":"C0"}': {"primary": 104.0},  # 20% of 20 -> dropped
                '{"A":"A0","B":"B0","C":"C1"}': {"primary": 106.0},  # 30% of 20 -> included
                '{"A":"A0","B":"B0","C":"C2"}': {"primary": 104.0},
                # First two combinations miss (threshold=2) to trigger pause.
                '{"A":"A1","B":"B0","C":"C1"}': {"primary": 100.0},
                '{"A":"A1","B":"B0","C":"C2"}': {"primary": 100.0},
                '{"A":"A2","B":"B0","C":"C1"}': {"primary": 125.0},
                '{"A":"A2","B":"B0","C":"C2"}': {"primary": 100.0},
            },
        }
        advisor = Advisor(
            mode="recorded",
            advice_data={
                "initial_plan": {"critiques": [], "consolidation": "ok", "dispositions": []},
                "pauses": {
                    "combination": {
                        "1": {
                            "adopted": [{"suggestion": "reintroduce B1", "reason": "bad"}],
                            "declined": [],
                            "candidates": [{"A": "A2", "B": "B1", "C": "C1"}],
                        }
                    }
                },
            },
        )
        decl = load_declaration(_base_decl(miss_threshold=2))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_replan_dropped"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            replan = next(
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "combination"
            )
            self.assertEqual(replan["adopted"], [])
            self.assertTrue(replan["declined"])
            self.assertEqual(
                replan["candidates"],
                [{"A": "A2", "B": "B0", "C": "C1"}, {"A": "A2", "B": "B0", "C": "C2"}],
            )
            self.assertEqual(report["freeze"]["config"], {"A": "A2", "B": "B0", "C": "C1"})

            # Resuming produces identical events without duplicating loop_start.
            norm_before = format_normalized_jsonl(events, run_dir=run_dir)
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advisor, run_dir).run()
            events_after = read_events(run_dir / "events.jsonl")
            self.assertEqual(norm_before, format_normalized_jsonl(events_after, run_dir=run_dir))


if __name__ == "__main__":
    unittest.main()
