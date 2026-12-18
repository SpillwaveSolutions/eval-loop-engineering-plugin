"""Tests for H1: out-of-scope replan advice is declined in controller, queue stays unchanged."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController
from eval_loop.record import format_normalized_jsonl, read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


class TestReplanScopeController(unittest.TestCase):
    """Verify controller catches ReplanScopeError, declines advice, keeps queue, and resumes cleanly."""

    def test_out_of_scope_advice_declined_in_lever_and_combination_and_resume_matches(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0"}': {"primary": 110.0},  # promotes
                '{"A":"A2","B":"B0"}': {"primary": 105.0},  # miss 1 (eligible)
                '{"A":"A3","B":"B0"}': {"primary": 104.0},  # miss 2 -> lever:A pause (threshold=2)
                '{"A":"A4","B":"B0"}': {"primary": 103.0},  # next in unchanged queue
                '{"A":"A0","B":"B1"}': {"primary": 109.0},
                '{"A":"A0","B":"B2"}': {"primary": 106.0},
                '{"A":"A1","B":"B1"}': {"primary": 115.0},  # combo promotes
                '{"A":"A1","B":"B2"}': {"primary": 102.0},  # combo miss 1
                '{"A":"A2","B":"B1"}': {"primary": 102.0},  # combo miss 2 -> combo pause
                '{"A":"A2","B":"B2"}': {"primary": 120.0},  # next in unchanged combo queue
            },
        }
        advice = Advisor(
            mode="recorded",
            advice_data={
                "initial_plan": {"critiques": [], "consolidation": "ok", "dispositions": []},
                "pauses": {
                    "lever:A": {
                        "1": {
                            "critiques": [{"reviewer": "r1", "comment": "Raise cap and retry A1."}],
                            "consolidation": "Out-of-scope proposal.",
                            "adopted": [{"suggestion": "raise loop_cap", "reason": "bad"}],
                            "declined": [],
                            "candidates": ["A1", "A4"],
                            "loop_cap": 99,
                        }
                    },
                    "combination": {
                        "1": {
                            "critiques": [{"reviewer": "r1", "comment": "Try non-shortlisted config."}],
                            "consolidation": "Out-of-scope combo proposal.",
                            "adopted": [{"suggestion": "try A99", "reason": "bad"}],
                            "declined": [],
                            "candidates": [{"A": "A99", "B": "B99"}],
                        }
                    },
                },
            },
        )
        decl = load_declaration(
            {
                "experiment_id": "replan-scope-ctrl",
                "primary_metric": {"name": "score", "direction": "maximize"},
                "min_gain": 2.0,
                "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                "seeds": [1, 2, 3],
                "baseline_config": {"A": "A0", "B": "B0"},
                "levers": [
                    {
                        "name": "A",
                        "baseline": "A0",
                        "candidates": ["A1", "A2", "A3", "A4"],
                        "hypothesis": "Lever A",
                    },
                    {
                        "name": "B",
                        "baseline": "B0",
                        "candidates": ["B1", "B2"],
                        "hypothesis": "Lever B",
                    },
                ],
                "shortlist_k": 2,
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

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advice, run_dir).run()

            self.assertEqual(report["decision"], "recommend_candidate")
            events = read_events(run_dir / "events.jsonl")

            # Lever A replan must decline the out-of-scope advice and keep queue ["A4"].
            lever_replan = next(
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "lever:A"
            )
            self.assertEqual(lever_replan["candidates"], ["A4"])
            self.assertEqual(lever_replan["adopted"], [])
            self.assertTrue(lever_replan["declined"])
            self.assertIn("reason", lever_replan["declined"][-1])
            self.assertTrue(lever_replan["declined"][-1]["reason"])

            # Trial 4 of lever A ran A4 from the unchanged queue.
            a_results = [e for e in events if e["type"] == "result" and e["loop_id"] == "lever:A"]
            self.assertEqual([r["candidate_value"] for r in a_results], ["A1", "A2", "A3", "A4"])

            # Combination replan must decline the out-of-scope advice and keep queue unchanged.
            combo_replan = next(
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "combination"
            )
            self.assertEqual(combo_replan["candidates"], [{"A": "A2", "B": "B2"}])
            self.assertEqual(combo_replan["adopted"], [])
            self.assertTrue(combo_replan["declined"])
            self.assertIn("reason", combo_replan["declined"][-1])

            # Resuming the completed run directory reproduces the exact same events.
            norm_before = format_normalized_jsonl(events, run_dir=run_dir)
            with oracle_harness.use_scenario(scenario):
                report_resumed = EvalLoopController(decl, advice, run_dir).run()
            events_after = read_events(run_dir / "events.jsonl")
            norm_after = format_normalized_jsonl(events_after, run_dir=run_dir)
            self.assertEqual(norm_before, norm_after)
            self.assertEqual(report_resumed["decision"], report["decision"])


if __name__ == "__main__":
    unittest.main()
