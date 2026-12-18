"""Tests for SPEC §6 row 6: holdout integrity, overlap checks, freeze-before-open, prior-use, post-open refusal."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import (
    EvalLoopController,
    HoldoutAlreadyOpenedError,
    PreflightError,
)
from eval_loop.record import read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _holdout_decl(
    candidates: list[str],
    holdout_file: str = "holdout.json",
    history_path: str | None = None,
) -> dict:
    d = {
        "experiment_id": "holdout-integrity",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": candidates,
                "hypothesis": "Verify holdout validation integrity",
            }
        ],
        "shortlist_k": 3,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / holdout_file),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    if history_path is not None:
        d["holdout_history_path"] = history_path
    return d


class TestHoldoutIntegrity(unittest.TestCase):
    """Verify overlap rejection, freeze-before-holdout, pins, holdout failure, fresh vs previously seen, post-open refusal."""

    def test_duplicate_id_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            decl = load_declaration(_holdout_decl(["A_good"], holdout_file="holdout_dup_id.json"))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), Path(tmp) / "r1")
            with self.assertRaises(PreflightError):
                ctrl.run()

    def test_renamed_duplicate_content_hash_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            decl = load_declaration(_holdout_decl(["A_good"], holdout_file="holdout_dup_hash.json"))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), Path(tmp) / "r1")
            with self.assertRaises(PreflightError):
                ctrl.run()

    def test_freeze_precedes_first_holdout_read_and_same_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_fresh"
            history = str(Path(tmp) / "history.jsonl")
            decl = load_declaration(_holdout_decl(["A_good"], history_path=history))

            # Track exact event count at the moment the harness first receives stage == "holdout".
            freeze_seq_at_first_holdout: list[int | None] = []
            orig_eval = oracle_harness.evaluate

            def spy_eval(req: dict) -> dict:
                if req.get("stage") == "holdout" and not freeze_seq_at_first_holdout:
                    evs = read_events(run_dir / "events.jsonl")
                    f_evs = [e for e in evs if e["type"] == "freeze"]
                    freeze_seq_at_first_holdout.append(f_evs[0]["seq"] if f_evs else None)
                return orig_eval(req)

            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json") as call_log:
                ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
                ctrl.harness._callable = spy_eval  # type: ignore[attr-defined]
                report = ctrl.run()

                # Verify harness saw holdout calls only with identical dataset digest for baseline & candidate.
                ho_calls = [c for c in call_log if c["stage"] == "holdout"]
                self.assertEqual(len(ho_calls), 6)  # 3 seeds baseline + 3 seeds candidate
                self.assertEqual(len({c["dataset"]["digest"] for c in ho_calls}), 1)

            # Freeze event was already persisted on disk BEFORE the very first holdout call!
            self.assertEqual(len(freeze_seq_at_first_holdout), 1)
            self.assertIsNotNone(freeze_seq_at_first_holdout[0])

            events = read_events(run_dir / "events.jsonl")
            freeze_ev = next(e for e in events if e["type"] == "freeze")
            open_ev = next(e for e in events if e["type"] == "holdout_open")
            val_ev = next(e for e in events if e["type"] == "validation")
            self.assertLess(freeze_ev["seq"], open_ev["seq"])
            self.assertLess(open_ev["seq"], val_ev["seq"])
            self.assertEqual(val_ev["scorer_revision"], "scorer-v1")
            self.assertEqual(val_ev["harness_revision"], "oracle-v1")
            self.assertEqual(val_ev["dataset_digest"], open_ev["dataset_digest"])

            # Fresh holdout confirms the gain.
            self.assertEqual(report["decision"], "recommend_candidate")
            self.assertEqual(report["holdout_validation"]["prior_use_status"], "fresh")

            # Tuning request after holdout opening raises HoldoutAlreadyOpenedError.
            with self.assertRaises(HoldoutAlreadyOpenedError):
                ctrl.dispatch_tuning_trial({"A": "A_good"})

    def test_tuning_winner_fails_on_holdout_baseline_retained_winner_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_overfit"
            history = str(Path(tmp) / "history.jsonl")
            decl = load_declaration(_holdout_decl(["A_overfit"], history_path=history))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "flat")
            # Tuning winner remains visible in report despite failing holdout!
            tw = report["holdout_validation"]["tuning_winner"]
            self.assertEqual(tw["config"], {"A": "A_overfit"})
            self.assertEqual(tw["mean_primary"], 115.0)

    def test_second_round_same_holdout_digest_marked_previously_seen(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            history = str(Path(tmp) / "shared-history.jsonl")
            decl1 = load_declaration(_holdout_decl(["A_good"], history_path=history))
            decl2 = load_declaration(_holdout_decl(["A_good"], history_path=history))

            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                rep1 = EvalLoopController(decl1, Advisor(mode="unavailable"), Path(tmp) / "round1").run()
                rep2 = EvalLoopController(decl2, Advisor(mode="unavailable"), Path(tmp) / "round2").run()

            self.assertEqual(rep1["decision"], "recommend_candidate")
            self.assertEqual(rep1["holdout_validation"]["prior_use_status"], "fresh")

            self.assertEqual(rep2["decision"], "retain_baseline")
            self.assertEqual(rep2["reason"], "previously seen")
            self.assertEqual(rep2["holdout_validation"]["prior_use_status"], "previously_seen")
            self.assertTrue(rep2["holdout_validation"]["exploratory"])


if __name__ == "__main__":
    unittest.main()
