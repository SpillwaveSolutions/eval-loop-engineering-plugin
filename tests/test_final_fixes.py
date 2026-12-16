"""Tests for final Tech Council findings (B1, B2, F3-F11)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import eval_loop.controller as controller_mod
import eval_loop.filelock as filelock_mod
from eval_loop.__main__ import main as cli_main
from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import (
    DeclarationError,
    EvalLoopController,
    HoldoutIntegrityError,
)
from eval_loop.record import EventStore, read_events
from eval_loop.rules import (
    ShortlistEntry,
    count_excluded_combination_tuples,
    is_finite_number,
    select_influential_levers,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PLUGIN_ROOT / "fixtures" / "demo"
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


def _base_decl(tmp_path: Path, **overrides) -> dict:
    decl = {
        "experiment_id": "final-fixes-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0", "B": "B0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Tune A",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1", "B2"],
                "hypothesis": "Tune B",
            },
        ],
        "shortlist_k": 2,
        "loop_cap": 4,
        "combination_cap": 10,
        "miss_threshold": 5,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "holdout_history_path": str(tmp_path / "holdout-history.jsonl"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    decl.update(overrides)
    return decl


def _two_lever_scenario() -> dict:
    return {
        "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
        "table": {
            '{"A":"A0","B":"B0"}': {"primary": 100.0},
            '{"A":"A1","B":"B0"}': {"primary": 112.0},
            '{"A":"A2","B":"B0"}': {"primary": 108.0},
            '{"A":"A0","B":"B1"}': {"primary": 110.0},
            '{"A":"A0","B":"B2"}': {"primary": 106.0},
            '{"A":"A1","B":"B1"}': {"primary": 125.0},
            '{"A":"A1","B":"B2"}': {"primary": 118.0},
            '{"A":"A2","B":"B1"}': {"primary": 120.0},
            '{"A":"A2","B":"B2"}': {"primary": 114.0},
        },
    }


class TestFinalFixes(unittest.TestCase):
    """Verify all final Tech Council findings B1, B2, and F3 through F11."""

    def test_b1a_default_combo_interrupted_after_promotion_declines_new_plan(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl_ref = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(tmp_path / "hist_ref.jsonl"))
            )
            ref_dir = tmp_path / "run_ref"
            with oracle_harness.use_scenario(scenario):
                ref_report = EvalLoopController(decl_ref, Advisor(mode="unavailable"), ref_dir).run()

            ref_events = read_events(ref_dir / "events.jsonl")
            # Find first promoted combination result (A1+B1).
            promo_idx = next(
                idx
                for idx, ev in enumerate(ref_events)
                if ev["type"] == "result"
                and ev["loop_id"] == "combination"
                and ev.get("promoted")
            )
            promoted_cfg = ref_events[promo_idx]["config"]

            # Seed an interrupted run directory up to and including that promotion.
            resumed_dir = tmp_path / "run_resumed"
            resumed_dir.mkdir(parents=True, exist_ok=True)
            hist_resumed = tmp_path / "hist_resumed.jsonl"
            seed_events = []
            for ev in ref_events[: promo_idx + 1]:
                ev_copy = dict(ev)
                if ev_copy["type"] == "declaration":
                    ev_copy["holdout_history_path"] = str(hist_resumed.resolve())
                seed_events.append(ev_copy)
            (resumed_dir / "events.jsonl").write_text(
                "\n".join(json.dumps(e, sort_keys=True) for e in seed_events) + "\n",
                encoding="utf-8",
            )

            decl_resumed = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(hist_resumed))
            )
            late_advice = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude the already-promoted incumbent mid-search.",
                        "exclude": [promoted_cfg],
                    }
                },
            )
            with oracle_harness.use_scenario(scenario):
                resumed_report = EvalLoopController(decl_resumed, late_advice, resumed_dir).run()

            resumed_events = read_events(resumed_dir / "events.jsonl")
            plan_events = [e for e in resumed_events if e["type"] == "combination_plan"]
            self.assertEqual(len(plan_events), 1)
            declined = plan_events[0]["declined"]
            self.assertTrue(
                any(d["reason"] == "combination search already started" for d in declined),
                msg=f"Expected declined reason 'combination search already started', got {declined}",
            )

            # Final decision, frozen config, and combination results match uninterrupted default run.
            self.assertEqual(resumed_report["decision"], ref_report["decision"])
            self.assertEqual(resumed_report["freeze"]["config"], ref_report["freeze"]["config"])
            self.assertEqual(
                [
                    e["config"]
                    for e in resumed_events
                    if e["type"] == "result" and e["loop_id"] == "combination"
                ],
                [
                    e["config"]
                    for e in ref_events
                    if e["type"] == "result" and e["loop_id"] == "combination"
                ],
            )

    def test_b1b_recorded_plan_interrupted_after_reservation_keeps_plan_on_resume(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            orig_advice = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude A1+B1 and test A2+B2 then A1+B2 first.",
                        "exclude": [{"A": "A1", "B": "B1"}],
                        "order": [{"A": "A2", "B": "B2"}, {"A": "A1", "B": "B2"}],
                    }
                },
            )
            decl_ref = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(tmp_path / "hist_ref.jsonl"))
            )
            ref_dir = tmp_path / "run_ref"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl_ref, orig_advice, ref_dir).run()

            ref_events = read_events(ref_dir / "events.jsonl")
            # Interrupt right after the first combination reservation (with its result).
            first_res_idx = next(
                idx
                for idx, ev in enumerate(ref_events)
                if ev["type"] == "result" and ev["loop_id"] == "combination"
            )
            self.assertTrue(
                any(e["type"] == "combination_plan" for e in ref_events[: first_res_idx + 1])
            )

            resumed_dir = tmp_path / "run_resumed"
            resumed_dir.mkdir(parents=True, exist_ok=True)
            hist_resumed = tmp_path / "hist_resumed.jsonl"
            seed_events = []
            for ev in ref_events[: first_res_idx + 1]:
                ev_copy = dict(ev)
                if ev_copy["type"] == "declaration":
                    ev_copy["holdout_history_path"] = str(hist_resumed.resolve())
                seed_events.append(ev_copy)
            (resumed_dir / "events.jsonl").write_text(
                "\n".join(json.dumps(e, sort_keys=True) for e in seed_events) + "\n",
                encoding="utf-8",
            )

            decl_resumed = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(hist_resumed))
            )
            different_advice = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Different plan trying to un-exclude A1+B1 and reorder.",
                        "exclude": [{"A": "A2", "B": "B1"}],
                        "order": [{"A": "A1", "B": "B1"}],
                    }
                },
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl_resumed, different_advice, resumed_dir).run()

            resumed_events = read_events(resumed_dir / "events.jsonl")
            plan_events = [e for e in resumed_events if e["type"] == "combination_plan"]
            self.assertEqual(len(plan_events), 2)
            self.assertTrue(
                any(
                    d["reason"] == "combination search already started"
                    for d in plan_events[1]["declined"]
                )
            )

            combo_configs = [
                e["config"]
                for e in resumed_events
                if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            # Recorded order applied: A2+B2 first, A1+B2 second, A2+B1 third; A1+B1 stayed excluded.
            self.assertEqual(
                combo_configs,
                [
                    {"A": "A2", "B": "B2"},
                    {"A": "A1", "B": "B2"},
                    {"A": "A2", "B": "B1"},
                ],
            )
            self.assertNotIn({"A": "A1", "B": "B1"}, combo_configs)

    def test_b2_resumed_recorded_history_path_colliding_with_dataset_refused(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tuning_copy = tmp_path / "tuning.json"
            holdout_copy = tmp_path / "holdout.json"
            tuning_copy.write_text(
                (DATASETS_DIR / "tuning.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            holdout_original_bytes = (DATASETS_DIR / "holdout.json").read_bytes()
            holdout_copy.write_bytes(holdout_original_bytes)

            run_dir = tmp_path / "run_b2"
            decl_dict = _base_decl(
                tmp_path,
                tuning_dataset=str(tuning_copy),
                holdout_dataset=str(holdout_copy),
            )
            decl_dict.pop("holdout_history_path")
            decl = load_declaration(decl_dict, run_dir=run_dir)

            # Stop at checkpoint so holdout has not opened yet.
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run(
                    stop_at="combination-plan"
                )

            # Simulate recorded holdout_history_path now equaling the holdout dataset path.
            events_path = run_dir / "events.jsonl"
            events = read_events(events_path)
            events[0]["holdout_history_path"] = str(holdout_copy.resolve())
            events_path.write_text(
                "\n".join(json.dumps(e, sort_keys=True) for e in events) + "\n",
                encoding="utf-8",
            )

            with oracle_harness.use_scenario(scenario):
                with self.assertRaises(DeclarationError):
                    EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            # Dataset file must remain completely unchanged.
            self.assertEqual(holdout_copy.read_bytes(), holdout_original_bytes)

    def test_f3_read_events_readonly_and_eventstore_repairs_tail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Part 1: read_events, report, and normalize never modify a file with a partial tail.
            ro_dir = tmp_path / "ro_run"
            ro_dir.mkdir()
            events_path = ro_dir / "events.jsonl"
            valid_ev = {
                "schema_version": "1.0",
                "run_id": "r1",
                "seq": 1,
                "type": "declaration",
                "time": "2026-01-01T00:00:00.000000Z",
                "experiment_id": "ro-test",
            }
            raw_with_partial = (json.dumps(valid_ev, sort_keys=True) + "\n{\"seq\": 2, \"type\": \"base").encode(
                "utf-8"
            )
            events_path.write_bytes(raw_with_partial)

            evs = read_events(events_path)
            self.assertEqual(len(evs), 1)
            self.assertEqual(events_path.read_bytes(), raw_with_partial)

            rc_rep = cli_main(["report", "--run-dir", str(ro_dir)])
            self.assertEqual(rc_rep, 0)
            self.assertEqual(events_path.read_bytes(), raw_with_partial)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_norm = cli_main(["normalize", "--run-dir", str(ro_dir)])
            self.assertEqual(rc_norm, 0)
            self.assertEqual(len(buf.getvalue().strip().splitlines()), 1)
            self.assertEqual(events_path.read_bytes(), raw_with_partial)

            # Part 2: EventStore.__init__ defers tail repair until repair_tail() is called.
            store1 = EventStore(ro_dir)
            self.assertEqual(len(store1.events), 1)
            self.assertEqual(events_path.read_bytes(), raw_with_partial)
            store1.repair_tail()
            repaired_bytes = events_path.read_bytes()
            self.assertTrue(repaired_bytes.endswith(b"\n"))
            self.assertEqual(len(repaired_bytes.splitlines()), 1)

            # Part 3: EventStore.append() adds a missing trailing newline after a complete object.
            no_nl_dir = tmp_path / "no_nl_run"
            no_nl_dir.mkdir()
            no_nl_path = no_nl_dir / "events.jsonl"
            no_nl_bytes = json.dumps(valid_ev, sort_keys=True).encode("utf-8")
            no_nl_path.write_bytes(no_nl_bytes)

            # read_events does not modify the file without trailing newline.
            self.assertEqual(len(read_events(no_nl_path)), 1)
            self.assertEqual(no_nl_path.read_bytes(), no_nl_bytes)

            store2 = EventStore(no_nl_dir)
            self.assertEqual(no_nl_path.read_bytes(), no_nl_bytes)
            store2.append("report", {"decision": "retain_baseline", "reason": "test"})
            self.assertTrue(no_nl_path.read_bytes().endswith(b"\n"))
            all_events = read_events(no_nl_path)
            self.assertEqual(len(all_events), 2)
            self.assertEqual(all_events[1]["seq"], 2)

    def test_f4_unknown_cost_with_both_bounds_capped_at_max_accumulated_or_eval_bound(self) -> None:
        # 3 seeds, repeat bound = 2.0, eval bound = 3.0.
        # Seed 1 succeeds with cost 2.0; seed 2 crashes with unknown cost.
        # accumulated_cost + repeat_cost_bound = 4.0, but must be capped at max(2.0, 3.0) = 3.0.
        def harness_fn(req: dict) -> dict:
            cfg = req["config"]
            seed = req["seed"]
            if cfg["A"] == "A1":
                if seed == 1:
                    return {"primary": 105.0, "guardrails": {"error_rate": 0.01}, "cost": 2.0}
                raise RuntimeError("seed 2 crashed with unknown cost")
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(
                _base_decl(
                    tmp_path,
                    levers=[{"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "A"}],
                    baseline_config={"A": "A0", "B": "B0"},
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_repeat": 2.0,
                        "cost_bound_per_eval": 3.0,
                    },
                )
            )
            run_dir = tmp_path / "run_f4"
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = harness_fn  # type: ignore[attr-defined]
            ctrl.run()

            events = read_events(run_dir / "events.jsonl")
            err_ev = next(e for e in events if e["type"] == "error")
            self.assertAlmostEqual(err_ev["cost"], 3.0)

    def test_f5_exclude_cap_64_and_bounded_inclusion_exclusion_fast(self) -> None:
        # > 64 patterns raises DeclarationError at advice load.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            too_many = {
                "combination_plan": {
                    "reason": "Too many exclude patterns",
                    "exclude": [{"A": f"A{i}"} for i in range(65)],
                }
            }
            p = tmp_path / "bad_advice.json"
            p.write_text(json.dumps(too_many), encoding="utf-8")
            with self.assertRaises(DeclarationError):
                Advisor.from_file(p)

        # 64 independent patterns across 64 levers finishes fast and returns None.
        lever_names = [f"L{i}" for i in range(64)]
        baseline_cfg = {name: "0" for name in lever_names}
        shortlists = {
            name: [
                ShortlistEntry(
                    rank=1,
                    value="1",
                    mean_primary=110.0,
                    oriented_mean_primary=110.0,
                    trial_ordinal=1,
                    source_id=f"lever:{name}:t1",
                    is_baseline=False,
                    scores_by_seed={1: 110.0},
                    guardrails_by_seed={1: {}},
                    gain_vs_baseline=10.0,
                ),
                ShortlistEntry(
                    rank=2,
                    value="0",
                    mean_primary=100.0,
                    oriented_mean_primary=100.0,
                    trial_ordinal=0,
                    source_id="baseline",
                    is_baseline=True,
                    scores_by_seed={1: 100.0},
                    guardrails_by_seed={1: {}},
                    gain_vs_baseline=0.0,
                ),
            ]
            for name in lever_names
        }
        patterns_64 = [{name: "1"} for name in lever_names]

        t0 = time.monotonic()
        excluded = count_excluded_combination_tuples(shortlists, lever_names, baseline_cfg, patterns_64)
        elapsed = time.monotonic() - t0
        self.assertIsNone(excluded)
        self.assertLess(elapsed, 2.0)

        # Verify controller records search_space_excluded: null with a reason when count returns None.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude A1+B1",
                        "exclude": [{"A": "A1", "B": "B1"}],
                    }
                },
            )
            run_dir = tmp_path / "run_f5"
            with oracle_harness.use_scenario(_two_lever_scenario()):
                with mock.patch.object(
                    controller_mod, "count_excluded_combination_tuples", return_value=None
                ):
                    EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_plan = next(e for e in events if e["type"] == "combination_plan")
            self.assertIsNone(combo_plan["excluded_tuples"])
            self.assertIn("search_space_excluded", combo_plan)
            self.assertIsNone(combo_plan["search_space_excluded"])
            self.assertTrue(combo_plan.get("excluded_tuples_reason"))

    def test_f6_all_named_levers_declined_records_fallback_entry(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Name only unknown levers",
                        "levers": ["NO_SUCH_1", "NO_SUCH_2"],
                    }
                },
            )
            run_dir = tmp_path / "run_f6"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_plan = next(e for e in events if e["type"] == "combination_plan")
            self.assertEqual(combo_plan["levers"], ["A", "B"])
            fallback_entries = [
                d
                for d in combo_plan["declined"]
                if d["part"] == "levers" and "default lever set" in d["reason"].lower()
            ]
            self.assertEqual(len(fallback_entries), 1)
            self.assertEqual(fallback_entries[0]["item"], ["NO_SUCH_1", "NO_SUCH_2"])

    def test_f7_is_finite_number_overflow_and_cli_exit_2(self) -> None:
        self.assertFalse(is_finite_number(10**310))
        self.assertFalse(is_finite_number(-(10**310)))
        self.assertTrue(is_finite_number(1e100))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Derived eval bound overflow (1e308 * 3 -> inf).
            decl_overflow = load_declaration(
                _base_decl(
                    tmp_path,
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_repeat": 1e308,
                    },
                )
            )
            with self.assertRaises(DeclarationError):
                EvalLoopController(decl_overflow, Advisor(mode="unavailable"), tmp_path / "run_ovf")

            # CLI test with cost_bound_per_repeat = 10**310 exits 2.
            exp_path = tmp_path / "exp_big_bound.json"
            exp_data = _base_decl(
                tmp_path,
                harness={
                    "python": "fixtures.oracle_harness:evaluate",
                    "cost_bound_per_repeat": 10**310,
                },
            )
            exp_path.write_text(json.dumps(exp_data), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--run-dir",
                    str(tmp_path / "run_cli_f7"),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("Error:", proc.stderr)

    def test_f8_select_influential_levers_relative_check(self) -> None:
        # Small scale: max_influence = 1e-10; lever B at 1e-15 (ratio 1e-5) must NOT be included.
        _, _, included_small = select_influential_levers(
            ["A", "B", "C"],
            {"A": 1e-10, "B": 1e-15, "C": 0.25e-10},
            min_influence_share=0.25,
        )
        self.assertEqual(included_small, ["A", "C"])

        # Exact 25% boundary still passes.
        _, _, included_exact = select_influential_levers(
            ["A", "B"],
            {"A": 20.0, "B": 5.0},
            min_influence_share=0.25,
        )
        self.assertEqual(included_exact, ["A", "B"])

    def test_f9_corrupt_history_fails_closed_and_missing_lock_modules_fail_closed(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_hist = tmp_path / "corrupt-history.jsonl"
            bad_hist.write_text("{not valid json\n", encoding="utf-8")
            decl_bad = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(bad_hist))
            )
            with oracle_harness.use_scenario(scenario):
                with self.assertRaises(HoldoutIntegrityError):
                    EvalLoopController(
                        decl_bad, Advisor(mode="unavailable"), tmp_path / "run_bad_hist"
                    ).run()

            # Missing fcntl and msvcrt fails closed with DeclarationError.
            good_hist = tmp_path / "good-history.jsonl"
            decl_nolock = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(good_hist))
            )
            run_nolock = tmp_path / "run_nolock"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", None),
                ):
                    with self.assertRaises(DeclarationError):
                        EvalLoopController(decl_nolock, Advisor(mode="unavailable"), run_nolock).run()
            self.assertFalse(good_hist.exists())

    def test_f10_coverage_divides_by_search_space_minus_excluded(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude A1+B1 so 3 of 4 tuples remain.",
                        "exclude": [{"A": "A1", "B": "B1"}],
                    }
                },
            )
            run_dir = tmp_path / "run_f10"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["search_space_size"], 4)
            self.assertEqual(combo_stop["excluded_tuples"], 1)
            self.assertEqual(combo_stop["evaluated_tuples"], 3)
            self.assertAlmostEqual(combo_stop["coverage"], 1.0)
            self.assertAlmostEqual(report["combination_coverage"]["coverage_ratio"], 1.0)
            self.assertIn("3/3", report["combination_coverage"]["coverage_text"])

    def test_f11_cli_returns_2_on_value_error_and_holdout_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bad_run = tmp_path / "bad_events_run"
            bad_run.mkdir()
            # Invalid JSON with trailing newline -> ValueError from read_events.
            (bad_run / "events.jsonl").write_text("{corrupt\n", encoding="utf-8")

            exp_path = tmp_path / "exp.json"
            exp_path.write_text(json.dumps(_base_decl(tmp_path)), encoding="utf-8")

            for subcmd_args in (
                ["run", "--experiment", str(exp_path), "--run-dir", str(bad_run)],
                ["report", "--run-dir", str(bad_run)],
                ["normalize", "--run-dir", str(bad_run)],
            ):
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf):
                    rc = cli_main(subcmd_args)
                self.assertEqual(rc, 2, msg=f"Expected exit 2 for {subcmd_args}")
                self.assertTrue(
                    err_buf.getvalue().startswith("Error:"),
                    msg=f"Expected 'Error:' on stderr for {subcmd_args}, got {err_buf.getvalue()!r}",
                )

            # HoldoutIntegrityError via corrupt history file on CLI run.
            corrupt_hist = tmp_path / "corrupt_hist.jsonl"
            corrupt_hist.write_text("not-json\n", encoding="utf-8")
            exp_hist = tmp_path / "exp_hist.json"
            exp_hist.write_text(
                json.dumps(_base_decl(tmp_path, holdout_history_path=str(corrupt_hist))),
                encoding="utf-8",
            )
            err_buf2 = io.StringIO()
            with oracle_harness.use_scenario(_two_lever_scenario()):
                with contextlib.redirect_stderr(err_buf2):
                    rc_ho = cli_main(
                        [
                            "run",
                            "--experiment",
                            str(exp_hist),
                            "--run-dir",
                            str(tmp_path / "run_ho_err"),
                        ]
                    )
            self.assertEqual(rc_ho, 2)
            self.assertTrue(err_buf2.getvalue().startswith("Error:"))


if __name__ == "__main__":
    unittest.main()
