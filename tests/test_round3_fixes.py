"""Tests for Tech Council Round 3 findings (B1, F2, F3, F4, F5, F6, F7, F8, F10, F11)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from eval_loop import controller as controller_mod
from eval_loop.advisor import Advisor, DeclarationError
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController, load_declaration_file
from eval_loop.harness import HarnessError, validate_repeat_output
from eval_loop.record import read_events
from eval_loop.rules import (
    ShortlistEntry,
    generate_combination_tuples,
    iter_planned_combination_tuples,
    select_influential_levers,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
DEMO_DIR = PLUGIN_ROOT / "fixtures" / "demo"


def _simple_decl(**overrides) -> dict:
    d = {
        "experiment_id": "round3-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2", "A3", "A4"],
                "hypothesis": "Improve A",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 5,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


class TestRound3Fixes(unittest.TestCase):
    """Verify Round 3 review fixes B1 and F2 through F11."""

    def test_b1_missing_cost_raises_unknown_and_ceiling_stops_run(self) -> None:
        # validate_repeat_output must treat omitted cost as unknown (charged_cost=None).
        with self.assertRaises(HarnessError) as ctx:
            validate_repeat_output(
                {"primary": 105.0, "guardrails": {"error_rate": 0.01}},
                seed=1,
                declared_guardrails=["error_rate"],
                declared_secondary=[],
                max_cost_per_repeat=2.0,
            )
        self.assertIsNone(ctx.exception.charged_cost)

        # Bounded harness omitting cost is charged the declared bound and stopped by cost_ceiling.
        # Eval bound = 3 seeds * 2.0 = 6.0. Reserved validation = 2 * 6.0 = 12.0.
        # Ceiling = 24.0. Baseline costs 3.0 -> remaining before validation = 9.0.
        # Trial 1 omits cost on seed 1 -> charged repeat_cost_bound (2.0), total spent = 5.0.
        # Next check: 5.0 + 6.0 + 12.0 = 23.0 <= 24.0 -> Trial 2 runs, omits cost -> charged 2.0,
        # total spent = 7.0. Next check: 7.0 + 6.0 + 12.0 = 25.0 > 24.0 -> stops with cost_ceiling.
        def omit_cost_harness(req: dict) -> dict:
            if req["config"]["A"] == "A0":
                return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}
            return {"primary": 115.0, "guardrails": {"error_rate": 0.01}}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_b1"
            decl = load_declaration(
                _simple_decl(
                    cost_ceiling=24.0,
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_repeat": 2.0,
                    },
                )
            )
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = omit_cost_harness  # type: ignore[attr-defined]
            report = ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            err_events = [e for e in events if e["type"] == "error"]
            self.assertEqual(len(err_events), 2)
            for err in err_events:
                self.assertAlmostEqual(err["cost"], 2.0)
            a_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "lever:A"
            )
            self.assertEqual(a_stop["stop_reason"], "cost_ceiling")
            self.assertLessEqual(report["costs"]["total_cost"], 24.0 + 1e-9)

    def test_b1_cost_ceiling_without_bound_refused_at_declaration_load(self) -> None:
        with self.assertRaises(DeclarationError):
            load_declaration(_simple_decl(cost_ceiling=10.0))

    def test_f2_unused_history_helpers_removed_and_demo_resumes_cleanly(self) -> None:
        self.assertFalse(hasattr(EvalLoopController, "_check_holdout_history"))
        self.assertFalse(hasattr(EvalLoopController, "_record_holdout_history"))

        decl = load_declaration_file(DEMO_DIR / "experiment.json")
        advisor = Advisor.from_file(DEMO_DIR / "advice.json")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "demo_run"
            rep1 = EvalLoopController(decl, advisor, run_dir).run()
            rep2 = EvalLoopController(decl, advisor, run_dir).run()
            self.assertEqual(rep1["decision"], "recommend_candidate")
            self.assertEqual(rep2["decision"], "recommend_candidate")

    def test_f3_negative_cost_bound_cli_exits_2_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp_path = Path(tmp) / "bad_bound.json"
            exp = _simple_decl(
                harness={
                    "python": "fixtures.oracle_harness:evaluate",
                    "cost_bound_per_eval": -1,
                }
            )
            exp_path.write_text(json.dumps(exp), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--run-dir",
                    str(Path(tmp) / "run"),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertNotIn("Traceback", proc.stderr)
            self.assertIn("Error:", proc.stderr)

    def test_f4_resume_after_cutoff_last_line_and_bad_earlier_line_raises(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0"}': {"primary": 100.0},
                '{"A":"A1"}': {"primary": 110.0},
                '{"A":"A2"}': {"primary": 105.0},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_f4"
            decl = load_declaration(
                _simple_decl(
                    levers=[
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A1", "A2"],
                            "hypothesis": "Improve A",
                        }
                    ]
                )
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            events_path = run_dir / "events.jsonl"
            full_lines = events_path.read_text(encoding="utf-8").splitlines(keepends=True)
            # Keep first 4 complete events and append a cut-off partial line with no trailing newline.
            partial = full_lines[4][: max(1, len(full_lines[4]) // 2)].rstrip("\n")
            events_path.write_text("".join(full_lines[:4]) + partial, encoding="utf-8")

            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertEqual(report["decision"], "recommend_candidate")
            resumed_events = read_events(events_path)
            self.assertEqual(resumed_events[-1]["type"], "report")

            # A bad line WITH a trailing newline must still raise ValueError.
            bad_newline_file = Path(tmp) / "bad_nl.jsonl"
            bad_newline_file.write_text('{"seq": 1}\n{not valid json\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_events(bad_newline_file)

            # A bad line in the middle must still raise ValueError.
            bad_mid_file = Path(tmp) / "bad_mid.jsonl"
            bad_mid_file.write_text(
                '{"seq": 1}\n{not valid json\n{"seq": 3}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_events(bad_mid_file)

    def test_f5_combination_buffer_capped_and_skipped_when_stopped(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0"}': {"primary": 110.0},
                '{"A":"A2","B":"B0"}': {"primary": 108.0},
                '{"A":"A0","B":"B1"}': {"primary": 109.0},
                '{"A":"A0","B":"B2"}': {"primary": 107.0},
                '{"A":"A1","B":"B1"}': {"primary": 118.0},
                '{"A":"A1","B":"B2"}': {"primary": 115.0},
                '{"A":"A2","B":"B1"}': {"primary": 114.0},
                '{"A":"A2","B":"B2"}': {"primary": 112.0},
            },
        }
        base_kwargs = dict(
            baseline_config={"A": "A0", "B": "B0"},
            levers=[
                {"name": "A", "baseline": "A0", "candidates": ["A1", "A2"], "hypothesis": "A"},
                {"name": "B", "baseline": "B0", "candidates": ["B1", "B2"], "hypothesis": "B"},
            ],
            shortlist_k=2,
            loop_cap=5,
            combination_cap=100,
        )

        # Case 1: max_total_trials already exhausted after lever loops -> 0 tuples pulled.
        yielded_stopped = 0

        def counting_iter_stopped(*args, **kwargs):
            nonlocal yielded_stopped
            for cand in iter_planned_combination_tuples(*args, **kwargs):
                yielded_stopped += 1
                yield cand

        with tempfile.TemporaryDirectory() as tmp:
            decl = load_declaration(_simple_decl(**base_kwargs, max_total_trials=4))
            with (
                oracle_harness.use_scenario(scenario),
                mock.patch.object(
                    controller_mod,
                    "iter_planned_combination_tuples",
                    side_effect=counting_iter_stopped,
                ),
            ):
                EvalLoopController(decl, Advisor(mode="unavailable"), Path(tmp) / "run1").run()
            self.assertEqual(yielded_stopped, 0)

        # Case 2: combination_cap=100, max_total_trials=6 (4 lever + 2 combo remaining) -> at most 2 pulled.
        yielded_capped = 0

        def counting_iter_capped(*args, **kwargs):
            nonlocal yielded_capped
            for cand in iter_planned_combination_tuples(*args, **kwargs):
                yielded_capped += 1
                yield cand

        with tempfile.TemporaryDirectory() as tmp:
            decl = load_declaration(_simple_decl(**base_kwargs, max_total_trials=6))
            with (
                oracle_harness.use_scenario(scenario),
                mock.patch.object(
                    controller_mod,
                    "iter_planned_combination_tuples",
                    side_effect=counting_iter_capped,
                ),
            ):
                EvalLoopController(decl, Advisor(mode="unavailable"), Path(tmp) / "run2").run()
            self.assertEqual(yielded_capped, 2)

    def test_f6_declaration_records_resolved_history_path_and_resume_uses_it(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {'{"A":"A0"}': {"primary": 100.0}, '{"A":"A1"}': {"primary": 110.0}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            run_a = Path(tmp) / "dir_a" / "run"
            decl = load_declaration(
                _simple_decl(
                    levers=[
                        {
                            "name": "A",
                            "baseline": "A0",
                            "candidates": ["A1"],
                            "hypothesis": "Improve A",
                        }
                    ]
                )
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_a).run()

            events_a = read_events(run_a / "events.jsonl")
            decl_ev = events_a[0]
            expected_hist = str((run_a.resolve().parent / "holdout-history.jsonl").resolve())
            self.assertEqual(decl_ev["holdout_history_path"], expected_hist)

            # Copy partial events (before holdout_open) to another directory and resume with
            # holdout_history_path=None; resume must use the recorded history path.
            freeze_idx = next(i for i, e in enumerate(events_a) if e["type"] == "freeze")
            run_b = Path(tmp) / "dir_b" / "run"
            run_b.mkdir(parents=True, exist_ok=True)
            with (run_b / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in events_a[: freeze_idx + 1]:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_b).run()

            events_b = read_events(run_b / "events.jsonl")
            ho_b = next(e for e in events_b if e["type"] == "holdout_open")
            self.assertEqual(str(Path(ho_b["history_path"]).resolve()), expected_hist)
            self.assertFalse((run_b.parent / "holdout-history.jsonl").exists())

    def test_f7_reject_holdout_history_path_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "my_run"
            tuning_path = str(DATASETS_DIR / "tuning.json")
            holdout_path = str(DATASETS_DIR / "holdout.json")

            # Collides with tuning_dataset.
            with self.assertRaises(DeclarationError):
                load_declaration(_simple_decl(holdout_history_path=tuning_path))

            # Collides with holdout_dataset.
            with self.assertRaises(DeclarationError):
                load_declaration(_simple_decl(holdout_history_path=holdout_path))

            # Inside run_dir via load_declaration(..., run_dir=...).
            inside_run = str(run_dir / "nested" / "holdout-history.jsonl")
            with self.assertRaises(DeclarationError):
                load_declaration(_simple_decl(holdout_history_path=inside_run), run_dir=run_dir)

            # Inside run_dir via EvalLoopController even if load_declaration had no run_dir.
            decl = load_declaration(_simple_decl(holdout_history_path=inside_run))
            with self.assertRaises(DeclarationError):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)

    def test_f8_advisor_rejects_leading_zero_and_superscript_pause_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for bad_key in ("01", "\u00b2", "0", "-1", "1a"):
                p = Path(tmp) / f"adv_{repr(bad_key)}.json"
                payload = {
                    "mode": "recorded",
                    "pauses": {
                        "lever:A": {
                            bad_key: {"candidates": ["A2"]},
                        }
                    },
                }
                p.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(DeclarationError, msg=f"Should reject pause key {bad_key!r}"):
                    Advisor.from_file(p)

            # Valid positive integer string keys are accepted.
            good_p = Path(tmp) / "adv_good.json"
            good_p.write_text(
                json.dumps(
                    {
                        "mode": "recorded",
                        "pauses": {"lever:A": {"1": {"candidates": ["A2"]}, "12": {"candidates": ["A3"]}}},
                    }
                ),
                encoding="utf-8",
            )
            adv = Advisor.from_file(good_p)
            self.assertEqual(adv.mode, "recorded")

    def test_f10_combination_heap_uses_exact_fsum_not_round_12(self) -> None:
        def _entry(rank: int, val: str, gain: float) -> ShortlistEntry:
            return ShortlistEntry(
                rank=rank,
                value=val,
                mean_primary=100.0 + gain,
                oriented_mean_primary=100.0 + gain,
                trial_ordinal=rank,
                source_id=f"t{rank}",
                is_baseline=False,
                scores_by_seed={1: 100.0 + gain},
                guardrails_by_seed={1: {"error_rate": 0.01}},
                gain_vs_baseline=gain,
            )

        # Both tuples have gain_sum that rounds to 10.0 at 12 decimal places,
        # but tuple (A1, B2) has slightly higher exact fsum than (A2, B1) while having
        # a worse rank_tuple ([1, 2] vs [2, 1], same rank_sum=3, or make rank_sum worse).
        shortlists = {
            "A": [_entry(1, "A1", 5.0), _entry(2, "A2", 5.0 - 2e-13)],
            "B": [_entry(1, "B1", 5.0), _entry(2, "B2", 5.0 - 1e-13)],
        }
        # Rank tuples and exact gains:
        # (A1, B1): gain = 10.0, rank_tuple = (1, 1)
        # (A1, B2): gain = 10.0 - 1e-13, rank_tuple = (1, 2)
        # (A2, B1): gain = 10.0 - 2e-13, rank_tuple = (2, 1)
        # Flip ranks so the slightly higher gain has worse rank_sum if rounded to 12 decimals:
        shortlists_flipped = {
            "A": [_entry(1, "A1", 6.0), _entry(2, "A2", 5.0 + 3e-13)],
            "B": [_entry(1, "B1", 5.0), _entry(2, "B2", 6.0)],
        }
        # (A1, B2): 12.0
        # (A1, B1): 11.0, rank_sum = 2
        # (A2, B2): 11.0 + 3e-13, rank_sum = 4 -> exact fsum puts (A2, B2) BEFORE (A1, B1),
        # whereas round(..., 12) would round both to 11.0 and put (A1, B1) first!
        cands = generate_combination_tuples(
            shortlists_flipped,
            ["A", "B"],
            {"A": "A0", "B": "B0"},
        )
        ordered_pairs = [(c.config["A"], c.config["B"]) for c in cands]
        self.assertEqual(ordered_pairs[0], ("A1", "B2"))
        self.assertEqual(ordered_pairs[1], ("A2", "B2"))
        self.assertEqual(ordered_pairs[2], ("A1", "B1"))
        self.assertGreater(cands[1].gain_sum, cands[2].gain_sum)
        # Also sanity check first shortlists ordering.
        cands2 = generate_combination_tuples(shortlists, ["A", "B"], {"A": "A0", "B": "B0"})
        self.assertEqual([(c.config["A"], c.config["B"]) for c in cands2[:3]], [
            ("A1", "B1"),
            ("A1", "B2"),
            ("A2", "B1"),
        ])

    def test_f11_select_influential_levers_uses_1e_12_tolerance(self) -> None:
        # max_influence = 1.0, min_influence_share = 0.25 -> threshold = 0.25.
        # B has influence 0.25 - 5e-13 (within 1e-12 tolerance) -> included.
        # C has influence 0.25 - 1e-6 (below tolerance) -> excluded.
        max_infl, decisions, included = select_influential_levers(
            ["A", "B", "C"],
            {"A": 1.0, "B": 0.25 - 5e-13, "C": 0.25 - 1e-6},
            min_influence_share=0.25,
        )
        self.assertAlmostEqual(max_infl, 1.0)
        self.assertEqual(included, ["A", "B"])
        by_name = {d.lever_name: d for d in decisions}
        self.assertTrue(by_name["B"].included)
        self.assertFalse(by_name["C"].included)


if __name__ == "__main__":
    unittest.main()
