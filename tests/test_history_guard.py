"""Tests for holdout history hard-link guard and line-boundary/schema checks."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor, DeclarationError
from tests.legacy import load_declaration
from eval_loop.controller import (
    EvalLoopController,
    HoldoutIntegrityError,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _make_decl(
    tuning_path: Path,
    holdout_path: Path,
    history_path: Path,
) -> dict:
    return {
        "experiment_id": "history-guard-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A_good"],
                "hypothesis": "Verify holdout history file guards",
            }
        ],
        "shortlist_k": 3,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(tuning_path),
        "holdout_dataset": str(holdout_path),
        "holdout_history_path": str(history_path),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }


class TestHistoryGuard(unittest.TestCase):
    """Verify hard-link refusal, trailing-newline repair, and required row keys."""

    def test_hard_link_to_holdout_manifest_is_refused_and_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tuning_copy = tmp_path / "tuning.json"
            holdout_copy = tmp_path / "holdout.json"
            shutil.copyfile(DATASETS_DIR / "tuning.json", tuning_copy)
            shutil.copyfile(DATASETS_DIR / "holdout.json", holdout_copy)
            original_bytes = holdout_copy.read_bytes()

            linked_history = tmp_path / "linked-history.jsonl"
            os.link(holdout_copy, linked_history)

            decl = load_declaration(_make_decl(tuning_copy, holdout_copy, linked_history))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                ctrl = EvalLoopController(
                    decl, Advisor(mode="unavailable"), tmp_path / "run_link"
                )
                with self.assertRaises(DeclarationError) as ctx:
                    ctrl.run()

            self.assertIn("holdout history file is the same file as holdout_dataset", str(ctx.exception))
            self.assertEqual(holdout_copy.read_bytes(), original_bytes)

    def test_hard_link_to_tuning_or_events_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tuning_copy = tmp_path / "tuning.json"
            holdout_copy = tmp_path / "holdout.json"
            shutil.copyfile(DATASETS_DIR / "tuning.json", tuning_copy)
            shutil.copyfile(DATASETS_DIR / "holdout.json", holdout_copy)
            tuning_bytes = tuning_copy.read_bytes()

            linked_tuning = tmp_path / "linked-tuning.jsonl"
            os.link(tuning_copy, linked_tuning)
            decl = load_declaration(_make_decl(tuning_copy, holdout_copy, linked_tuning))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                ctrl = EvalLoopController(
                    decl, Advisor(mode="unavailable"), tmp_path / "run_tuning_link"
                )
                with self.assertRaises(DeclarationError) as ctx:
                    ctrl.run()
            self.assertIn("holdout history file is the same file as tuning_dataset", str(ctx.exception))
            self.assertEqual(tuning_copy.read_bytes(), tuning_bytes)

            run_events_dir = tmp_path / "run_events_link"
            run_events_dir.mkdir(parents=True, exist_ok=True)
            events_file = run_events_dir / "events.jsonl"
            events_file.write_text("", encoding="utf-8")
            linked_events = tmp_path / "linked-events.jsonl"
            os.link(events_file, linked_events)
            decl_ev = load_declaration(_make_decl(tuning_copy, holdout_copy, linked_events))
            ctrl_ev = EvalLoopController(decl_ev, Advisor(mode="unavailable"), run_events_dir)
            with self.assertRaises(DeclarationError) as ctx_ev:
                ctrl_ev._check_and_record_holdout_history("d" * 64, "c" * 64)
            self.assertIn("holdout history file is the same file as events.jsonl", str(ctx_ev.exception))

    def test_missing_trailing_newline_gets_new_entry_on_own_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tuning_copy = tmp_path / "tuning.json"
            holdout_copy = tmp_path / "holdout.json"
            shutil.copyfile(DATASETS_DIR / "tuning.json", tuning_copy)
            shutil.copyfile(DATASETS_DIR / "holdout.json", holdout_copy)

            history_path = tmp_path / "history.jsonl"
            prior_row = {
                "holdout_digest": "0" * 64,
                "run_id": "prior-run-1",
                "time": "2026-01-01T00:00:00.000000Z",
                "frozen_config_digest": "1" * 64,
            }
            # Deliberately omit trailing newline.
            history_path.write_text(json.dumps(prior_row, sort_keys=True), encoding="utf-8")

            decl = load_declaration(_make_decl(tuning_copy, holdout_copy, history_path))
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                report = EvalLoopController(
                    decl, Advisor(mode="unavailable"), tmp_path / "run_nl"
                ).run()

            self.assertEqual(report["decision"], "recommend_candidate")
            raw_lines = history_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["run_id"], "prior-run-1")
            self.assertEqual(parsed[0]["holdout_digest"], "0" * 64)
            self.assertIn("holdout_digest", parsed[1])
            self.assertIn("run_id", parsed[1])
            self.assertNotEqual(parsed[1]["run_id"], "prior-run-1")

    def test_row_missing_holdout_digest_or_run_id_raises_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tuning_copy = tmp_path / "tuning.json"
            holdout_copy = tmp_path / "holdout.json"
            shutil.copyfile(DATASETS_DIR / "tuning.json", tuning_copy)
            shutil.copyfile(DATASETS_DIR / "holdout.json", holdout_copy)

            hist_no_digest = tmp_path / "missing-digest.jsonl"
            hist_no_digest.write_text(
                json.dumps({"run_id": "other-run", "time": "2026-01-01T00:00:00Z"}) + "\n",
                encoding="utf-8",
            )
            decl_no_digest = load_declaration(
                _make_decl(tuning_copy, holdout_copy, hist_no_digest)
            )
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                with self.assertRaises(HoldoutIntegrityError):
                    EvalLoopController(
                        decl_no_digest,
                        Advisor(mode="unavailable"),
                        tmp_path / "run_no_digest",
                    ).run()

            hist_no_run_id = tmp_path / "missing-run-id.jsonl"
            hist_no_run_id.write_text(
                json.dumps({"holdout_digest": "a" * 64, "time": "2026-01-01T00:00:00Z"}) + "\n",
                encoding="utf-8",
            )
            decl_no_run_id = load_declaration(
                _make_decl(tuning_copy, holdout_copy, hist_no_run_id)
            )
            with oracle_harness.use_scenario(SCENARIOS_DIR / "holdout_integrity.json"):
                with self.assertRaises(HoldoutIntegrityError):
                    EvalLoopController(
                        decl_no_run_id,
                        Advisor(mode="unavailable"),
                        tmp_path / "run_no_run_id",
                    ).run()


if __name__ == "__main__":
    unittest.main()
