"""Tests for the shipped demo experiment and portable launcher."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval_loop.record import read_events

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = PLUGIN_ROOT / "scripts" / "eval_loop.py"


class TestShippedDemo(unittest.TestCase):
    """Verify the shipped demo matches expected-normalized.jsonl across dirs and satisfies all record invariants."""

    def test_demo_match_across_two_parents_and_working_dirs_and_record_facts(self) -> None:
        with (
            tempfile.TemporaryDirectory() as parent_a,
            tempfile.TemporaryDirectory() as parent_b,
            tempfile.TemporaryDirectory() as cwd_a,
            tempfile.TemporaryDirectory() as cwd_b,
        ):
            run_a = Path(parent_a) / "run"
            run_b = Path(parent_b) / "run"

            proc_a = subprocess.run(
                [sys.executable, str(LAUNCHER), "demo", "--run-dir", str(run_a)],
                cwd=cwd_a,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_a.returncode, 0, msg=proc_a.stderr + proc_a.stdout)
            self.assertEqual(proc_a.stdout.strip(), "DEMO MATCH")

            proc_b = subprocess.run(
                [sys.executable, str(LAUNCHER), "demo", "--run-dir", str(run_b)],
                cwd=cwd_b,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_b.returncode, 0, msg=proc_b.stderr + proc_b.stdout)
            self.assertEqual(proc_b.stdout.strip(), "DEMO MATCH")

            # Holdout history should live in each caller's run-dir parent.
            self.assertTrue((Path(parent_a) / "holdout-history.jsonl").exists())
            self.assertTrue((Path(parent_b) / "holdout-history.jsonl").exists())

            # Verify all Deliverable 1 record facts from run_a.
            events = read_events(run_a / "events.jsonl")
            by_type: dict[str, list[dict]] = {}
            for ev in events:
                by_type.setdefault(ev["type"], []).append(ev)

            # Baseline present and passing.
            self.assertEqual(len(by_type["baseline"]), 1)
            self.assertTrue(by_type["baseline"][0]["guardrails_passed"])
            self.assertEqual(by_type["baseline"][0]["mean_primary"], 100.0)

            # Trial counts per loop and independent lever isolation.
            results = by_type["result"]
            lever_a_results = [r for r in results if r["loop_id"] == "lever:A"]
            lever_b_results = [r for r in results if r["loop_id"] == "lever:B"]
            combo_results = [r for r in results if r["loop_id"] == "combination"]

            self.assertEqual(len(lever_a_results), 10)
            self.assertEqual(len(lever_b_results), 2)
            self.assertEqual(len(combo_results), 4)

            for r in lever_a_results:
                self.assertEqual(r["config"]["B"], "B0")
            for r in lever_b_results:
                self.assertEqual(r["config"]["A"], "A0")

            # Misses at trials 6, 7, 8 of lever:A followed by pause and replan.
            t6 = lever_a_results[5]
            t7 = lever_a_results[6]
            t8 = lever_a_results[7]
            self.assertEqual(t6["trial_ordinal"], 6)
            self.assertEqual(t6["miss_streak"], 1)
            self.assertEqual(t7["trial_ordinal"], 7)
            self.assertEqual(t7["miss_streak"], 2)
            self.assertEqual(t8["trial_ordinal"], 8)
            self.assertEqual(t8["miss_streak"], 3)

            self.assertEqual(len(by_type["pause"]), 1)
            pause = by_type["pause"][0]
            self.assertEqual(pause["loop_id"], "lever:A")
            self.assertEqual(pause["miss_streak"], 3)
            self.assertEqual(pause["remaining_loop_budget"], 2)

            self.assertEqual(len(by_type["replan"]), 1)
            replan = by_type["replan"][0]
            self.assertEqual(replan["affected_loop"], "lever:A")
            self.assertEqual(replan["council_mode"], "recorded")
            self.assertTrue(replan["adopted"])
            self.assertTrue(replan["declined"])
            self.assertEqual(replan["candidates"][0], "A9_revised")

            # Exactly trials 9 and 10 after replan, no trial 11.
            t9 = lever_a_results[8]
            t10 = lever_a_results[9]
            self.assertEqual(t9["trial_ordinal"], 9)
            self.assertEqual(t9["config"]["A"], "A9_revised")
            self.assertEqual(t10["trial_ordinal"], 10)
            self.assertEqual(t10["config"]["A"], "A10")
            self.assertTrue(all(r["trial_ordinal"] <= 10 for r in lever_a_results))

            stops_by_loop = {s["loop_id"]: s for s in by_type["loop_stop"]}
            self.assertEqual(stops_by_loop["lever:A"]["stop_reason"], "loop_cap")
            self.assertEqual(stops_by_loop["lever:A"]["trials_used"], 10)

            # Shortlist per lever.
            shortlists = {s["loop_id"]: s for s in by_type["shortlist"]}
            self.assertIn("lever:A", shortlists)
            self.assertIn("lever:B", shortlists)

            # Interaction: joint rank-one tuple (A9_revised, B1) is not the winner; (A5, B1) wins.
            self.assertEqual(combo_results[0]["rank_tuple"], [1, 1])
            self.assertEqual(combo_results[0]["config"], {"A": "A9_revised", "B": "B1"})
            self.assertFalse(combo_results[0]["promoted"])

            freeze = by_type["freeze"][0]
            holdout_open = by_type["holdout_open"][0]
            validation = by_type["validation"][0]

            self.assertEqual(freeze["config"], {"A": "A5", "B": "B1"})
            self.assertLess(freeze["seq"], holdout_open["seq"])
            self.assertEqual(holdout_open["prior_use_status"], "fresh")
            self.assertEqual(validation["decision"], "recommend_candidate")

            report = json.loads((run_a / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["decision"], "recommend_candidate")


if __name__ == "__main__":
    unittest.main()
