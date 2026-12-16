"""Tests for SPEC §6 row 3: ranking ties, distinct settings, k=2/3, fallbacks, guardrail exclusion, all-flat."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import read_events
from eval_loop.rules import ShortlistCandidate, rank_shortlist
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _cand(val: str, mean: float, ordinal: int, passed: bool = True) -> ShortlistCandidate:
    return ShortlistCandidate(
        value=val,
        mean_primary=mean,
        oriented_mean_primary=mean,
        trial_ordinal=ordinal,
        source_id="baseline" if ordinal == 0 else f"lever:A:t{ordinal}",
        scores_by_seed={1: mean, 2: mean, 3: mean},
        guardrails_by_seed={1: {"g": 0.0}, 2: {"g": 0.0}, 3: {"g": 0.0}},
        guardrails_passed=passed,
    )


class TestRankingAndFallback(unittest.TestCase):
    """Verify shortlist ranking, tie-breaking, distinctness, k=2/3, fallback, and all-flat."""

    def test_tie_order_distinct_and_k_values(self) -> None:
        base = _cand("A0", 100.0, 0)
        eligible = [
            _cand("A_tie1", 108.0, 1),
            _cand("A_tie2", 108.0, 2),
            _cand("A_tie1", 108.0, 3),  # duplicate value should be deduplicated
            _cand("A_mid", 105.0, 4),
            _cand("A_gr_fail", 130.0, 5, passed=False),  # must never enter shortlist
        ]

        sl3 = rank_shortlist(eligible, base, k=3)
        self.assertEqual([e.value for e in sl3], ["A_tie1", "A_tie2", "A_mid"])
        self.assertEqual([e.rank for e in sl3], [1, 2, 3])
        self.assertEqual(sl3[0].trial_ordinal, 1)  # earliest tie wins

        sl2 = rank_shortlist(eligible, base, k=2)
        self.assertEqual([e.value for e in sl2], ["A_tie1", "A_tie2"])
        self.assertEqual([e.rank for e in sl2], [1, 2])

    def test_zero_and_one_eligible_fallback_appends_baseline_once(self) -> None:
        base = _cand("A0", 100.0, 0)

        # Zero eligible -> baseline only
        sl_zero = rank_shortlist([], base, k=3)
        self.assertEqual([e.value for e in sl_zero], ["A0"])
        self.assertTrue(sl_zero[0].is_baseline)
        self.assertEqual(sl_zero[0].source_id, "baseline")

        # One eligible -> that setting plus baseline (no padding to 3)
        sl_one = rank_shortlist([_cand("A1", 106.0, 1)], base, k=3)
        self.assertEqual([e.value for e in sl_one], ["A1", "A0"])
        self.assertFalse(sl_one[0].is_baseline)
        self.assertTrue(sl_one[1].is_baseline)

    def test_guardrail_failure_excluded_in_controller(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_rank"
            decl = load_declaration(
                {
                    "experiment_id": "ranking-gr",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A_gr_fail", "A_tie1", "A_tie2", "A_mid"],
                            "hypothesis": "Check tie order and guardrail exclusion",
                        }
                    ],
                    "shortlist_k": 3,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            with oracle_harness.use_scenario(SCENARIOS_DIR / "ranking.json"):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            sl_ev = next(e for e in events if e["type"] == "shortlist")
            vals = [e["value"] for e in sl_ev["entries"]]
            self.assertNotIn("A_gr_fail", vals)
            self.assertEqual(vals, ["A_tie1", "A_tie2", "A_mid"])

    def test_all_flat_run_retains_baseline_and_nothing_to_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_flat"
            decl = load_declaration(
                {
                    "experiment_id": "all-flat",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A_flat"],
                            "hypothesis": "Flat candidate should not qualify",
                        }
                    ],
                    "shortlist_k": 3,
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {"python": "fixtures.oracle_harness:evaluate"},
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )
            with oracle_harness.use_scenario(SCENARIOS_DIR / "ranking.json"):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertEqual(report["freeze"]["config"], {"A": "A0"})
            self.assertEqual(report["freeze"]["source_trial_id"], "baseline")
            self.assertEqual(report["combination_coverage"]["coverage_text"], "nothing to search")
            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "flat")


if __name__ == "__main__":
    unittest.main()
