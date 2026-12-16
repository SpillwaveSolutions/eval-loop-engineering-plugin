"""Regression tests for the v0.1.1 review findings."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import eval_loop.controller as controller_mod
import eval_loop.filelock as filelock_mod
from eval_loop.__main__ import main as cli_main
from eval_loop.advisor import Advisor
from tests.legacy import load_declaration, with_design
from eval_loop.controller import (
    EvalLoopController,
    HoldoutIntegrityError,
    Measurement,
)
from eval_loop.record import EventStore, read_events
from eval_loop.report import generate_report_files
from eval_loop.rules import (
    ShortlistEntry,
    iter_planned_combination_tuples,
    within_cost_limit,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
SCENARIOS_DIR = PLUGIN_ROOT / "fixtures" / "scenarios"


def _base_decl(tmp_path: Path, **overrides) -> dict:
    d = {
        "experiment_id": "v011-fixes-test",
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
        "shortlist_k": 3,
        "loop_cap": 10,
        "combination_cap": 10,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "holdout_history_path": str(tmp_path / "holdout-history.jsonl"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


def _two_lever_scenario() -> dict:
    return {
        "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
        "table": {
            '{"A":"A0","B":"B0"}': {"primary": 100.0},
            '{"A":"A1","B":"B0"}': {"primary": 110.0},
            '{"A":"A2","B":"B0"}': {"primary": 106.0},
            '{"A":"A0","B":"B1"}': {"primary": 108.0},
            '{"A":"A0","B":"B2"}': {"primary": 104.0},
            '{"A":"A1","B":"B1"}': {"primary": 120.0},
            '{"A":"A1","B":"B2"}': {"primary": 115.0},
            '{"A":"A2","B":"B1"}': {"primary": 114.0},
            '{"A":"A2","B":"B2"}': {"primary": 112.0},
        },
    }


def _three_lever_scenario() -> dict:
    # A has influence 20 (share 1.0), B has influence 4 (share 0.2), C has influence 20 (share 1.0).
    return {
        "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
        "table": {
            '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
            '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
            '{"A":"A0","B":"B1","C":"C0"}': {"primary": 104.0},
            '{"A":"A0","B":"B0","C":"C1"}': {"primary": 120.0},
            '{"A":"A1","B":"B1","C":"C1"}': {"primary": 144.0},
            '{"A":"A1","B":"B0","C":"C1"}': {"primary": 140.0},
            '{"A":"A1","B":"B1","C":"C0"}': {"primary": 124.0},
            '{"A":"A0","B":"B1","C":"C1"}': {"primary": 124.0},
        },
    }


class TestItem1ResumeLeverSet(unittest.TestCase):
    """Item 1: resumed default combination search replays loop_start included_levers."""

    def test_resumed_default_combination_replays_recorded_included_levers(self) -> None:
        scenario = _three_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl_dict = _base_decl(
                tmp_path,
                baseline_config={"A": "A0", "B": "B0", "C": "C0"},
                levers=[
                    {"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "A"},
                    {"name": "B", "baseline": "B0", "candidates": ["B1"], "hypothesis": "B"},
                    {"name": "C", "baseline": "C0", "candidates": ["C1"], "hypothesis": "C"},
                ],
                shortlist_k=2,
                combination_cap=10,
                combination_min_influence_share=0.0,
            )
            run_dir = tmp_path / "run_item1"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(
                    load_declaration(decl_dict), Advisor(mode="unavailable"), run_dir
                ).run()

            events_path = run_dir / "events.jsonl"
            full_events = read_events(events_path)
            combo_start = next(
                e for e in full_events if e["type"] == "loop_start" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_start["included_levers"], ["A", "B", "C"])

            # Stop mid-combination-search right after the first combination result.
            first_combo_res_idx = next(
                i
                for i, e in enumerate(full_events)
                if e["type"] == "result" and e["loop_id"] == "combination"
            )
            truncated = full_events[: first_combo_res_idx + 1]
            # Change combination_min_influence_share to 0.5 so default_included_levers would drop B.
            truncated[0] = dict(truncated[0])
            truncated[0]["combination_min_influence_share"] = 0.5
            events_path.write_text(
                "\n".join(json.dumps(e, sort_keys=True) for e in truncated) + "\n",
                encoding="utf-8",
            )

            decl_resumed = load_declaration(
                dict(decl_dict, combination_min_influence_share=0.5)
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(
                    decl_resumed, Advisor(mode="unavailable"), run_dir
                ).run()

            resumed_events = read_events(events_path)
            combo_stop = next(
                e for e in resumed_events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            # 3 levers with 2 shortlist values each -> 2^3 - 1 = 7 tuples (not 2^2 - 1 = 3).
            self.assertEqual(combo_stop["search_space_size"], 7)
            # Subsequent combination trials must still vary B (using original ["A", "B", "C"]).
            later_combo_results = [
                e
                for e in resumed_events[first_combo_res_idx + 1 :]
                if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            self.assertTrue(any(e["config"]["B"] == "B1" for e in later_combo_results))


class TestItem2AllExcludedSearch(unittest.TestCase):
    """Item 2: all-excluded search skips walking the product and records fallback."""

    def _run_15_lever_all_excluded(
        self,
        tmp_path: Path,
        *,
        patch_count_none: bool = False,
    ) -> tuple[float, list[dict]]:
        n_levers = 15
        lever_names = [f"L{i}" for i in range(n_levers)]
        extra_lever = "L_EXTRA"
        all_names = lever_names + [extra_lever]
        baseline_cfg = {name: f"{name}_0" for name in all_names}
        levers = [
            {
                "name": name,
                "baseline": f"{name}_0",
                "candidates": [f"{name}_1", f"{name}_2"],
                "hypothesis": f"Tune {name}",
            }
            for name in all_names
        ]

        def harness_fn(req: dict) -> dict:
            cfg = req["config"]
            score = 100.0
            for name in lever_names:
                val = cfg[name]
                if val.endswith("_1"):
                    score += 10.0
                elif val.endswith("_2"):
                    score += 6.0
            return {
                "primary": score,
                "secondary": {},
                "guardrails": {"error_rate": 0.01},
                "cost": 1.0,
            }

        decl = load_declaration(
            _base_decl(
                tmp_path,
                baseline_config=baseline_cfg,
                levers=levers,
                shortlist_k=3,
                loop_cap=5,
                combination_cap=5,
                max_total_trials=100,
                harness={"python": "fixtures.oracle_harness:evaluate"},
            )
        )
        # L_EXTRA has influence 0 (stays at baseline L_EXTRA_0 in all tuples).
        # One exclude pattern {"L_EXTRA": "L_EXTRA_0"} matches every tuple in the 3^15 - 1 space.
        advisor = Advisor(
            mode="recorded",
            advice_data={
                "combination_plan": {
                    "reason": "Exclude all tuples via L_EXTRA baseline",
                    "levers": lever_names,
                    "exclude": [{extra_lever: f"{extra_lever}_0"}],
                }
            },
        )
        run_dir = tmp_path / ("run_none" if patch_count_none else "run_exact")
        t0 = time.monotonic()
        with mock.patch("fixtures.oracle_harness.evaluate", side_effect=harness_fn):
            if patch_count_none:
                with mock.patch.object(
                    controller_mod, "count_excluded_combination_tuples", return_value=None
                ):
                    EvalLoopController(decl, advisor, run_dir).run()
            else:
                EvalLoopController(decl, advisor, run_dir).run()
        elapsed = time.monotonic() - t0
        return elapsed, read_events(run_dir / "events.jsonl")

    def test_15_lever_all_excluded_exact_count_finishes_fast_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            elapsed, events = self._run_15_lever_all_excluded(Path(tmp), patch_count_none=False)
            self.assertLess(elapsed, 5.0)
            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["stop_reason"], "nothing_to_search")
            self.assertEqual(combo_stop["trials_used"], 0)
            self.assertEqual(combo_stop["excluded_tuples"], 3**15 - 1)
            self.assertTrue(combo_stop.get("fallback_reason"))

    def test_15_lever_all_excluded_unknown_count_stops_at_step_bound_with_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            elapsed, events = self._run_15_lever_all_excluded(Path(tmp), patch_count_none=True)
            self.assertLess(elapsed, 5.0)
            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["stop_reason"], "exclusion_work_limit")
            self.assertEqual(combo_stop["trials_used"], 0)
            self.assertIsNone(combo_stop["excluded_tuples"])
            self.assertTrue(combo_stop.get("fallback_reason"))


class TestItem3HistoryLockWithoutFcntl(unittest.TestCase):
    """Item 3: msvcrt fallback lock and fail-closed when no lock module exists."""

    def test_msvcrt_lock_used_and_recorded_when_fcntl_missing(self) -> None:
        scenario = _two_lever_scenario()
        calls: list[tuple[int, int, int]] = []

        class FakeMsvcrt:
            LK_LOCK = 1
            LK_UNLCK = 0

            @staticmethod
            def locking(fd: int, mode: int, nbytes: int) -> None:
                calls.append((fd, mode, nbytes))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            run_dir = tmp_path / "run_msvcrt"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", FakeMsvcrt, create=True),
                ):
                    EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertGreaterEqual(len(calls), 2)
            self.assertEqual(len(calls) % 2, 0)
            for idx in range(0, len(calls), 2):
                self.assertEqual(calls[idx][1], FakeMsvcrt.LK_LOCK)
                self.assertEqual(calls[idx][2], 1)
                self.assertEqual(calls[idx + 1][1], FakeMsvcrt.LK_UNLCK)
                self.assertEqual(calls[idx + 1][2], 1)
                self.assertEqual(calls[idx][0], calls[idx + 1][0])

            events = read_events(run_dir / "events.jsonl")
            ho = next(e for e in events if e["type"] == "holdout_open")
            self.assertIsInstance(ho["history_scope"], dict)
            self.assertEqual(ho["history_scope"]["lock"], "msvcrt")

    def test_no_lock_module_cli_exits_2_without_creating_history_file(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hist_path = tmp_path / "holdout-history.jsonl"
            exp_path = tmp_path / "exp.json"
            exp_path.write_text(
                json.dumps(with_design(_base_decl(tmp_path, holdout_history_path=str(hist_path)))),
                encoding="utf-8",
            )
            run_dir = tmp_path / "run_no_lock"
            err_buf = io.StringIO()
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", None, create=True),
                    mock.patch(
                        "fixtures.oracle_harness.evaluate", wraps=oracle_harness.evaluate
                    ) as m_eval,
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = cli_main(
                        ["run", "--experiment", str(exp_path), "--run-dir", str(run_dir)]
                    )

            self.assertEqual(rc, 2)
            self.assertIn("no file lock available for the holdout history file", err_buf.getvalue())
            self.assertFalse(hist_path.exists())
            self.assertEqual(m_eval.call_count, 0)


class TestItem4TailRepairOrder(unittest.TestCase):
    """Item 4: failed resume history path check leaves partial events.jsonl byte-identical."""

    def test_failed_resume_history_path_check_leaves_partial_events_untouched(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_tail"
            exp_path = tmp_path / "exp.json"
            decl_dict = _base_decl(tmp_path, holdout_history_path=None)
            exp_path.write_text(json.dumps(decl_dict), encoding="utf-8")

            with oracle_harness.use_scenario(scenario):
                EvalLoopController(
                    load_declaration(decl_dict, run_dir=run_dir),
                    Advisor(mode="unavailable"),
                    run_dir,
                ).run()

            events_path = run_dir / "events.jsonl"
            events = read_events(events_path)
            # Point recorded holdout_history_path at tuning dataset so _reconstruct_state fails.
            events[0] = dict(events[0])
            events[0]["holdout_history_path"] = str(DATASETS_DIR / "tuning.json")
            partial_bytes = (
                json.dumps(events[0], sort_keys=True).encode("utf-8")
                + b"\n"
                + b'{"type": "baseline", "trunc'
            )
            events_path.write_bytes(partial_bytes)

            err_buf = io.StringIO()
            with oracle_harness.use_scenario(scenario):
                with contextlib.redirect_stderr(err_buf):
                    rc = cli_main(
                        ["run", "--experiment", str(exp_path), "--run-dir", str(run_dir)]
                    )

            self.assertEqual(rc, 2)
            self.assertEqual(events_path.read_bytes(), partial_bytes)


class TestItem5CostTolerance(unittest.TestCase):
    """Item 5: relative cost tolerance at very small and very large ceilings."""

    def _run_with_costs(
        self,
        tmp_path: Path,
        name: str,
        *,
        cost_ceiling: float,
        eval_bound: float,
        repeat_cost: float,
    ) -> list[dict]:
        def harness_fn(req: dict) -> dict:
            return {
                "primary": 100.0,
                "secondary": {},
                "guardrails": {"error_rate": 0.01},
                "cost": repeat_cost,
            }

        decl = load_declaration(
            _base_decl(
                tmp_path,
                seeds=[1],
                deterministic=True,
                levers=[
                    {"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "A"}
                ],
                baseline_config={"A": "A0"},
                cost_ceiling=cost_ceiling,
                harness={
                    "python": "fixtures.oracle_harness:evaluate",
                    "cost_bound_per_eval": eval_bound,
                },
            )
        )
        run_dir = tmp_path / name
        with mock.patch("fixtures.oracle_harness.evaluate", side_effect=harness_fn):
            EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()
        return read_events(run_dir / "events.jsonl")

    def test_tiny_ceiling_refuses_double_cost(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            events = self._run_with_costs(
                Path(tmp),
                "tiny",
                cost_ceiling=1e-13,
                eval_bound=2e-13,
                repeat_cost=2e-13,
            )
            self.assertFalse(any(e["type"] == "baseline" for e in events))
            report = next(e for e in events if e["type"] == "report")
            self.assertEqual(report["reason"], "incomplete")

    def test_large_ceiling_allows_1e_12_relative_and_refuses_0_1_percent_over(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            allowed_events = self._run_with_costs(
                tmp_path,
                "large_ok",
                cost_ceiling=1e9,
                eval_bound=1e9 * (1.0 + 1e-12),
                repeat_cost=1e9 * (1.0 + 1e-12),
            )
            self.assertTrue(any(e["type"] == "baseline" for e in allowed_events))

            refused_events = self._run_with_costs(
                tmp_path,
                "large_refused",
                cost_ceiling=1e9,
                eval_bound=1e9 * 1.001,
                repeat_cost=1e9 * 1.001,
            )
            self.assertFalse(any(e["type"] == "baseline" for e in refused_events))
            report = next(e for e in refused_events if e["type"] == "report")
            self.assertEqual(report["reason"], "incomplete")


class TestItem6DeclinedPlanInCrashWindow(unittest.TestCase):
    """Item 6: different advice on resume after combination_plan before first reservation is declined."""

    def test_different_advice_after_recorded_plan_before_start_records_declined(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            run_dir = tmp_path / "run_crash_window"

            advisor_orig = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Original plan excludes A1+B1",
                        "exclude": [{"A": "A1", "B": "B1"}],
                    }
                },
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advisor_orig, run_dir).run()

            events_path = run_dir / "events.jsonl"
            full_events = read_events(events_path)
            plan_idx = next(
                i for i, e in enumerate(full_events) if e["type"] == "combination_plan"
            )
            # Simulate crash right after combination_plan, before loop_start or reservation.
            truncated = full_events[: plan_idx + 1]
            events_path.write_text(
                "\n".join(json.dumps(e, sort_keys=True) for e in truncated) + "\n",
                encoding="utf-8",
            )

            advisor_diff = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Different plan excludes A2+B2",
                        "exclude": [{"A": "A2", "B": "B2"}],
                    }
                },
            )
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advisor_diff, run_dir).run()

            resumed_events = read_events(events_path)
            plan_events = [e for e in resumed_events if e["type"] == "combination_plan"]
            self.assertEqual(len(plan_events), 2)
            declined = plan_events[1]["declined"]
            self.assertEqual(len(declined), 1)
            self.assertEqual(declined[0]["part"], "combination_plan")
            self.assertEqual(declined[0]["reason"], "combination plan already recorded")
            # Recorded plan exclude [{"A": "A1", "B": "B1"}] must still be kept.
            self.assertEqual(plan_events[1]["exclude"], [{"A": "A1", "B": "B1"}])
            combo_configs = [
                e["config"]
                for e in resumed_events
                if e["type"] == "reservation" and e["loop_id"] == "combination"
            ]
            self.assertNotIn({"A": "A1", "B": "B1"}, combo_configs)


class TestItem7TypelessEventLine(unittest.TestCase):
    """Item 7: complete JSON line without string 'type' exits 2 with message and no traceback."""

    def test_cli_resume_exits_2_on_typeless_event_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_typeless"
            run_dir.mkdir()
            exp_path = tmp_path / "exp.json"
            exp_path.write_text(
                json.dumps(
                    with_design(_base_decl(
                        tmp_path,
                        harness={
                            "command": [
                                "{python}",
                                str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                                str(SCENARIOS_DIR / "record.json"),
                            ]
                        },
                    ))
                ),
                encoding="utf-8",
            )
            # First run cleanly to produce a valid events.jsonl, then insert {"x": 1} on line 2.
            init_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--run-dir",
                    str(run_dir),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(init_proc.returncode, 0, msg=init_proc.stderr)

            events_path = run_dir / "events.jsonl"
            lines = events_path.read_text(encoding="utf-8").splitlines()
            lines.insert(1, json.dumps({"x": 1}))
            events_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "eval_loop",
                    "run",
                    "--experiment",
                    str(exp_path),
                    "--run-dir",
                    str(run_dir),
                ],
                cwd=str(PLUGIN_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2)
            self.assertIn("events.jsonl line 2: event has no type", proc.stderr)
            self.assertNotIn("Traceback", proc.stderr)


class TestReviewRound1(unittest.TestCase):
    """Review round 1 regression tests."""

    def _valid_declaration_event(self) -> dict:
        return {
            "schema_version": "1.0",
            "run_id": "r-review-1",
            "seq": 1,
            "type": "declaration",
            "time": "2026-01-01T00:00:00.000000Z",
            "experiment_id": "review-round-1",
        }

    def test_event_store_append_repairs_missing_trailing_newline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_no_nl"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            events_path.write_bytes(
                json.dumps(self._valid_declaration_event(), sort_keys=True).encode("utf-8")
            )

            store = EventStore(run_dir)
            store.append("report", {"decision": "retain_baseline", "reason": "test"})

            raw_lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["type"], "declaration")
            self.assertEqual(parsed[1]["type"], "report")
            self.assertEqual(parsed[1]["seq"], 2)

    def test_event_store_append_repairs_partial_last_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_partial"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            raw = (
                json.dumps(self._valid_declaration_event(), sort_keys=True)
                + '\n{"seq": 2, "type": "base'
            ).encode("utf-8")
            events_path.write_bytes(raw)

            store = EventStore(run_dir)
            store.append("report", {"decision": "retain_baseline", "reason": "test"})

            raw_lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["type"], "declaration")
            self.assertEqual(parsed[1]["type"], "report")
            self.assertEqual(parsed[1]["seq"], 2)

    def test_event_store_rejects_unterminated_typeless_json_final_line(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_typeless_final"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            raw = (
                json.dumps(self._valid_declaration_event(), sort_keys=True)
                + '\n{"x": 1}'
            ).encode("utf-8")
            events_path.write_bytes(raw)

            with self.assertRaisesRegex(ValueError, "events.jsonl line 2: event has no type"):
                EventStore(run_dir)
            self.assertEqual(events_path.read_bytes(), raw)

    def test_within_cost_limit_rejects_non_finite_and_pins_tolerance(self) -> None:
        self.assertFalse(within_cost_limit(float("inf"), 1e308))
        self.assertFalse(within_cost_limit(float("inf"), float("inf")))
        self.assertFalse(within_cost_limit(1.0, float("inf")))
        self.assertTrue(within_cost_limit(1.79e308, 1.79e308))
        self.assertFalse(within_cost_limit(float("nan"), 1.0))
        self.assertFalse(within_cost_limit(1.0, float("nan")))
        self.assertTrue(within_cost_limit(1e6 * (1.0 + 0.5e-9), 1e6))
        self.assertFalse(within_cost_limit(1e6 * (1.0 + 2e-9), 1e6))

    def test_iter_planned_combination_tuples_resets_and_stops_on_consecutive_excluded(
        self,
    ) -> None:
        def _entry(rank: int, val: str, gain: float, is_baseline: bool = False) -> ShortlistEntry:
            score = 100.0 + gain
            return ShortlistEntry(
                rank=rank,
                value=val,
                mean_primary=score,
                oriented_mean_primary=score,
                trial_ordinal=rank,
                source_id=f"s:{val}",
                is_baseline=is_baseline,
                scores_by_seed={1: score},
                guardrails_by_seed={1: {}},
                gain_vs_baseline=gain,
            )

        shortlists = {
            "A": [
                _entry(1, "A1", 10.0),
                _entry(2, "A2", 6.0),
                _entry(3, "A0", 0.0, is_baseline=True),
            ],
            "B": [
                _entry(1, "B1", 8.0),
                _entry(2, "B2", 4.0),
                _entry(3, "B0", 0.0, is_baseline=True),
            ],
        }
        baseline_cfg = {"A": "A0", "B": "B0"}
        # Default order:
        # 1. (A1, B1) excluded (1)
        # 2. (A1, B2) excluded (2)
        # 3. (A2, B1) allowed -> yielded, counter resets to 0
        # 4. (A1, B0) excluded (1)
        # 5. (A2, B2) excluded (2)
        # 6. (A0, B1) excluded (3) -> stops walk and sets exclusion_limit_hit
        # 7. (A2, B0) allowed -> not reached
        # 8. (A0, B2) allowed -> not reached
        exclude_patterns = [
            {"A": "A1"},
            {"A": "A2", "B": "B2"},
            {"A": "A0", "B": "B1"},
        ]
        walk_state: dict = {}
        yielded = list(
            iter_planned_combination_tuples(
                shortlists,
                ["A", "B"],
                baseline_cfg,
                exclude_patterns=exclude_patterns,
                max_consecutive_excluded=3,
                walk_state=walk_state,
            )
        )
        self.assertEqual([c.config for c in yielded], [{"A": "A2", "B": "B1"}])
        self.assertTrue(walk_state.get("exclusion_limit_hit"))
        self.assertEqual(walk_state.get("consecutive_excluded"), 3)

    def test_combination_loop_exclusion_work_limit_after_allowed_candidate(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path, combination_cap=10))
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude most tuples so walk hits limit after one allowed tuple",
                        "levers": ["A", "B"],
                        "exclude": [
                            {"A": "A1"},
                            {"A": "A2", "B": "B2"},
                            {"A": "A0", "B": "B1"},
                        ],
                    }
                },
            )
            run_dir = tmp_path / "run_work_limit_after_one"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["trials_used"], 1)
            self.assertEqual(combo_stop["stop_reason"], "exclusion_work_limit")
            self.assertTrue(combo_stop.get("fallback_reason"))

    def test_resolve_combination_plan_dispatches_to_matching_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path))
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), tmp_path / "run_dispatch")
            baseline = Measurement(
                source_id="baseline",
                config={"A": "A0", "B": "B0"},
                scores_by_seed={1: 100.0, 2: 100.0, 3: 100.0},
                secondary_by_seed={1: {}, 2: {}, 3: {}},
                guardrails_by_seed={1: {}, 2: {}, 3: {}},
                guardrails_passed=True,
                guardrail_failures={},
                mean_primary=100.0,
                oriented_mean_primary=100.0,
                cost=3.0,
            )
            shortlists: dict[str, list[ShortlistEntry]] = {
                "A": [
                    ShortlistEntry(
                        rank=1,
                        value="A1",
                        mean_primary=110.0,
                        oriented_mean_primary=110.0,
                        trial_ordinal=1,
                        source_id="lever:A:t1",
                        is_baseline=False,
                        scores_by_seed={1: 110.0, 2: 110.0, 3: 110.0},
                        guardrails_by_seed={1: {}, 2: {}, 3: {}},
                        gain_vs_baseline=10.0,
                    )
                ],
                "B": [
                    ShortlistEntry(
                        rank=1,
                        value="B1",
                        mean_primary=108.0,
                        oriented_mean_primary=108.0,
                        trial_ordinal=1,
                        source_id="lever:B:t1",
                        is_baseline=False,
                        scores_by_seed={1: 108.0, 2: 108.0, 3: 108.0},
                        guardrails_by_seed={1: {}, 2: {}, 3: {}},
                        gain_vs_baseline=8.0,
                    )
                ],
            }

            with (
                mock.patch.object(
                    ctrl, "_resolve_existing_combination_plan", return_value={"tag": "existing"}
                ) as m_existing,
                mock.patch.object(
                    ctrl,
                    "_resolve_started_default_combination_plan",
                    return_value={"tag": "started_default"},
                ) as m_started,
                mock.patch.object(
                    ctrl, "_resolve_fresh_combination_plan", return_value={"tag": "fresh"}
                ) as m_fresh,
            ):
                plan_ev = {"type": "combination_plan", "levers": ["A"]}
                res1 = ctrl._resolve_combination_plan(
                    shortlists,
                    baseline,
                    existing_plan=plan_ev,
                    has_checkpoint=False,
                    combo_started=False,
                )
                self.assertEqual(res1, {"tag": "existing"})
                self.assertEqual(m_existing.call_count, 1)
                self.assertEqual(m_started.call_count, 0)
                self.assertEqual(m_fresh.call_count, 0)

                m_existing.reset_mock()
                res2 = ctrl._resolve_combination_plan(
                    shortlists,
                    baseline,
                    existing_plan=None,
                    has_checkpoint=False,
                    combo_started=True,
                    recorded_included_levers=["A", "B"],
                )
                self.assertEqual(res2, {"tag": "started_default"})
                self.assertEqual(m_existing.call_count, 0)
                self.assertEqual(m_started.call_count, 1)
                self.assertEqual(
                    m_started.call_args.kwargs.get("recorded_included_levers"),
                    ["A", "B"],
                )
                self.assertEqual(m_fresh.call_count, 0)

                m_started.reset_mock()
                res3 = ctrl._resolve_combination_plan(
                    shortlists,
                    baseline,
                    existing_plan=None,
                    has_checkpoint=True,
                    combo_started=False,
                )
                self.assertEqual(res3, {"tag": "fresh"})
                self.assertEqual(m_existing.call_count, 0)
                self.assertEqual(m_started.call_count, 0)
                self.assertEqual(m_fresh.call_count, 1)

    def test_msvcrt_lock_contention_exits_2_and_preserves_history(self) -> None:
        scenario = _two_lever_scenario()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hist_path = tmp_path / "holdout-history.jsonl"
            initial_bytes = (
                json.dumps({"holdout_digest": "prior-digest", "run_id": "prior-run"}) + "\n"
            ).encode("utf-8")
            hist_path.write_bytes(initial_bytes)
            hist_stat = os.stat(hist_path)

            class FakeMsvcrt:
                LK_LOCK = 1
                LK_UNLCK = 0

                @staticmethod
                def locking(fd: int, mode: int, nbytes: int) -> None:
                    fd_stat = os.fstat(fd)
                    if (fd_stat.st_dev, fd_stat.st_ino) == (hist_stat.st_dev, hist_stat.st_ino):
                        raise OSError("Resource deadlock avoided")

            exp_path = tmp_path / "exp.json"
            exp_path.write_text(
                json.dumps(with_design(_base_decl(tmp_path, holdout_history_path=str(hist_path)))),
                encoding="utf-8",
            )
            run_dir = tmp_path / "run_msvcrt_busy"
            err_buf = io.StringIO()
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", FakeMsvcrt, create=True),
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = cli_main(
                        ["run", "--experiment", str(exp_path), "--run-dir", str(run_dir)]
                    )

            self.assertEqual(rc, 2)
            self.assertIn("could not lock the holdout history file:", err_buf.getvalue())
            self.assertEqual(hist_path.read_bytes(), initial_bytes)


class TestReviewRound2(unittest.TestCase):
    """Review round 2 regression tests."""

    def _valid_declaration_event(self) -> dict:
        return {
            "schema_version": "1.0",
            "run_id": "r-review-2",
            "seq": 1,
            "type": "declaration",
            "time": "2026-01-01T00:00:00.000000Z",
            "experiment_id": "review-round-2",
        }

    def test_stale_tail_repair_partial_line_refuses_and_preserves_concurrent_append(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_stale_partial"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            raw = (
                json.dumps(self._valid_declaration_event(), sort_keys=True)
                + '\n{"seq": 2, "type": "base'
            ).encode("utf-8")
            events_path.write_bytes(raw)

            store_a = EventStore(run_dir)
            store_b = EventStore(run_dir)

            store_a.append("report", {"decision": "retain_baseline", "reason": "from_a"})

            with self.assertRaisesRegex(
                ValueError, "events.jsonl changed since it was opened; reopen the run"
            ):
                store_b.append("report", {"decision": "retain_baseline", "reason": "from_b"})

            # Pending state must remain intact after a refused repair.
            with self.assertRaisesRegex(
                ValueError, "events.jsonl changed since it was opened; reopen the run"
            ):
                store_b.repair_tail()

            raw_lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["type"], "declaration")
            self.assertEqual(parsed[1]["type"], "report")
            self.assertEqual(parsed[1]["reason"], "from_a")

    def test_stale_tail_repair_missing_newline_refuses_and_preserves_concurrent_append(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_stale_no_nl"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            events_path.write_bytes(
                json.dumps(self._valid_declaration_event(), sort_keys=True).encode("utf-8")
            )

            store_a = EventStore(run_dir)
            store_b = EventStore(run_dir)

            store_a.append("report", {"decision": "retain_baseline", "reason": "from_a"})
            bytes_after_a = events_path.read_bytes()

            with self.assertRaisesRegex(
                ValueError, "events.jsonl changed since it was opened; reopen the run"
            ):
                store_b.append("report", {"decision": "retain_baseline", "reason": "from_b"})

            # Pending state must remain intact and no bytes written.
            self.assertEqual(events_path.read_bytes(), bytes_after_a)
            with self.assertRaisesRegex(
                ValueError, "events.jsonl changed since it was opened; reopen the run"
            ):
                store_b.repair_tail()

            raw_lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["type"], "declaration")
            self.assertEqual(parsed[1]["type"], "report")
            self.assertEqual(parsed[1]["reason"], "from_a")

    def test_exclusion_work_limit_survives_resume_after_replan(self) -> None:
        scenario = _two_lever_scenario()
        # Make (A1, B1) miss vs incumbent (A1, B0 at 110.0) so combination loop pauses after trial 1.
        scenario["table"]['{"A":"A1","B":"B1"}'] = {"primary": 100.0}
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl_dict = _base_decl(
                tmp_path,
                combination_cap=10,
                miss_threshold=1,
            )
            decl = load_declaration(decl_dict)
            # In default order:
            # 1. (A1, B1) allowed
            # 2. (A1, B2) allowed
            # 3. (A2, B1) excluded (1)
            # 4. (A1, B0) excluded (2)
            # 5. (A2, B2) excluded (3) -> hits MAX_EXCLUSION_COUNT_STEPS=3
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Hit work limit after two allowed candidates",
                        "levers": ["A", "B"],
                        "exclude": [
                            {"A": "A2", "B": "B1"},
                            {"A": "A1", "B": "B0"},
                            {"A": "A2", "B": "B2"},
                        ],
                    }
                },
            )
            run_dir_full = tmp_path / "run_full"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_full).run()

            full_events = read_events(run_dir_full / "events.jsonl")
            full_replan_idx = next(
                i
                for i, e in enumerate(full_events)
                if e["type"] == "replan" and e["affected_loop"] == "combination"
            )
            full_stop = next(
                e
                for e in full_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(full_stop["stop_reason"], "exclusion_work_limit")
            self.assertTrue(full_stop.get("fallback_reason"))

            # Resume from immediately after the combination replan event.
            run_dir_resumed = tmp_path / "run_resumed"
            run_dir_resumed.mkdir()
            (run_dir_resumed / "events.jsonl").write_text(
                "\n".join(
                    json.dumps(e, sort_keys=True) for e in full_events[: full_replan_idx + 1]
                )
                + "\n",
                encoding="utf-8",
            )
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_resumed).run()

            resumed_events = read_events(run_dir_resumed / "events.jsonl")
            resumed_stop = next(
                e
                for e in resumed_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(resumed_stop["stop_reason"], "exclusion_work_limit")
            self.assertEqual(resumed_stop.get("fallback_reason"), full_stop["fallback_reason"])

    def test_msvcrt_unlock_oserror_exits_2_without_traceback_and_keeps_in_flight_exc(self) -> None:
        scenario = _two_lever_scenario()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            hist_path = tmp_path / "holdout-history.jsonl"
            corrupt_hist = tmp_path / "corrupt-history.jsonl"

            class FakeMsvcrt:
                LK_LOCK = 1
                LK_UNLCK = 0

                @staticmethod
                def locking(fd: int, mode: int, nbytes: int) -> None:
                    if mode != FakeMsvcrt.LK_UNLCK:
                        return
                    fd_stat = os.fstat(fd)
                    for target in (hist_path, corrupt_hist):
                        if target.exists():
                            t_stat = os.stat(target)
                            if (fd_stat.st_dev, fd_stat.st_ino) == (t_stat.st_dev, t_stat.st_ino):
                                raise OSError("unlock failed")

            exp_path = tmp_path / "exp.json"
            exp_path.write_text(
                json.dumps(with_design(_base_decl(tmp_path, holdout_history_path=str(hist_path)))),
                encoding="utf-8",
            )
            run_dir = tmp_path / "run_msvcrt_unlock_err"
            err_buf = io.StringIO()
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", FakeMsvcrt, create=True),
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = cli_main(
                        ["run", "--experiment", str(exp_path), "--run-dir", str(run_dir)]
                    )

            self.assertEqual(rc, 2)
            self.assertIn("could not unlock the holdout history file: unlock failed", err_buf.getvalue())
            self.assertNotIn("Traceback", err_buf.getvalue())

            # When another exception is already in flight, unlock OSError must not replace it.
            corrupt_hist.write_text("{not json\n", encoding="utf-8")
            decl_corrupt = load_declaration(
                _base_decl(tmp_path, holdout_history_path=str(corrupt_hist))
            )
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(filelock_mod, "fcntl", None),
                    mock.patch.object(filelock_mod, "msvcrt", FakeMsvcrt, create=True),
                ):
                    with self.assertRaises(HoldoutIntegrityError):
                        EvalLoopController(
                            decl_corrupt,
                            Advisor(mode="unavailable"),
                            tmp_path / "run_msvcrt_unlock_inflight",
                        ).run()

    def test_report_includes_exclusion_work_limit_and_fallback_reason(self) -> None:
        scenario = _two_lever_scenario()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl = load_declaration(_base_decl(tmp_path, combination_cap=10))
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Exclude most tuples so walk hits limit after one allowed tuple",
                        "levers": ["A", "B"],
                        "exclude": [
                            {"A": "A1"},
                            {"A": "A2", "B": "B2"},
                            {"A": "A0", "B": "B1"},
                        ],
                    }
                },
            )
            run_dir = tmp_path / "run_report_work_limit"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            fallback_reason = combo_stop["fallback_reason"]
            report = generate_report_files(run_dir)
            limitations_text = "\n".join(report["limitations"])
            self.assertIn("exclusion_work_limit", limitations_text)
            self.assertIn(fallback_reason, limitations_text)
            md_text = (run_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn(fallback_reason, md_text)


class TestReviewRound3(unittest.TestCase):
    """Review round 3 regression tests."""

    def _valid_declaration_event(self) -> dict:
        return {
            "schema_version": "1.0",
            "run_id": "r-review-3",
            "seq": 1,
            "type": "declaration",
            "time": "2026-01-01T00:00:00.000000Z",
            "experiment_id": "review-round-3",
        }

    def test_case_a_same_size_partial_tail_refuses_and_preserves_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_case_a"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"

            payload_a = {"decision": "retain_baseline", "reason": "from_a", "pad": "x" * 64}
            sample_a = {
                "schema_version": "1.0",
                "run_id": "r-review-3",
                "seq": 2,
                "type": "report",
                "time": "2026-01-01T00:00:00.000000Z",
                **payload_a,
            }
            p = len((json.dumps(sample_a, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))
            partial_prefix = b'{"seq": 2, "type": "partial", "pad": "'
            self.assertGreater(p, len(partial_prefix))
            partial_tail = partial_prefix + b"z" * (p - len(partial_prefix))
            self.assertEqual(len(partial_tail), p)

            decl_bytes = (
                json.dumps(self._valid_declaration_event(), sort_keys=True, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            events_path.write_bytes(decl_bytes + partial_tail)
            original_size = events_path.stat().st_size

            store_a = EventStore(run_dir)
            store_b = EventStore(run_dir)

            store_a.append("report", payload_a)
            self.assertEqual(events_path.stat().st_size, original_size)

            with self.assertRaisesRegex(
                ValueError, "events.jsonl changed since it was opened; reopen the run"
            ):
                store_b.append("report", {"decision": "retain_baseline", "reason": "from_b"})

            raw_lines = events_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines), 2)
            parsed = [json.loads(line) for line in raw_lines]
            self.assertEqual(parsed[0]["type"], "declaration")
            self.assertEqual(parsed[1]["type"], "report")
            self.assertEqual(parsed[1]["reason"], "from_a")
            self.assertEqual(parsed[1]["pad"], "x" * 64)

    def test_case_b_lock_serializes_repair_and_concurrent_append(self) -> None:
        # Part 1: Another store attempting to append between B's size check and B's
        # truncate must be serialized by the exclusive lock rather than overwritten.
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_case_b1"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            decl_bytes = (
                json.dumps(self._valid_declaration_event(), sort_keys=True, ensure_ascii=False) + "\n"
            ).encode("utf-8")
            events_path.write_bytes(decl_bytes + b'{"seq": 2, "type": "base')

            store_a = EventStore(run_dir)
            store_b = EventStore(run_dir)

            a_error: list[BaseException] = []
            a_started = threading.Event()
            a_blocked = False
            a_thread: threading.Thread | None = None
            triggered = False

            def run_a() -> None:
                a_started.set()
                try:
                    store_a.append("report", {"decision": "retain_baseline", "reason": "from_a"})
                except BaseException as exc:
                    a_error.append(exc)

            real_stat = os.stat
            real_fstat = os.fstat
            main_tid = threading.get_ident()

            def trigger_a_after_check() -> None:
                nonlocal triggered, a_blocked, a_thread
                if triggered or threading.get_ident() != main_tid:
                    return
                triggered = True
                a_thread = threading.Thread(target=run_a)
                a_thread.start()
                a_started.wait(timeout=2.0)
                a_thread.join(timeout=0.1)
                a_blocked = a_thread.is_alive()

            stat_calls = 0

            def wrapped_stat(path, *args, **kwargs):
                nonlocal stat_calls
                res = real_stat(path, *args, **kwargs)
                if Path(path) == events_path and threading.get_ident() == main_tid:
                    stat_calls += 1
                    # First os.stat is Path.exists() in repair_tail; the size check uses os.fstat,
                    # and the second os.stat comes from events_path.exists() inside wrapped_fstat.
                    if stat_calls == 2:
                        trigger_a_after_check()
                return res

            def wrapped_fstat(fd, *args, **kwargs):
                res = real_fstat(fd, *args, **kwargs)
                if events_path.exists():
                    ev_st = real_stat(events_path)
                    if (res.st_dev, res.st_ino) == (ev_st.st_dev, ev_st.st_ino):
                        trigger_a_after_check()
                return res

            with (
                mock.patch("os.stat", side_effect=wrapped_stat),
                mock.patch("os.fstat", side_effect=wrapped_fstat),
            ):
                store_b.repair_tail()

            self.assertIsNotNone(a_thread)
            assert a_thread is not None
            a_thread.join(timeout=2.0)
            self.assertFalse(a_thread.is_alive())
            self.assertTrue(a_blocked, "store_a.append must wait for store_b's exclusive lock")
            self.assertEqual(len(a_error), 1)
            self.assertIsInstance(a_error[0], ValueError)

            # Part 2: While store_a holds the lock across repair + append, store_b.repair_tail
            # must wait until store_a finishes, then refuse and keep A's event intact.
            run_dir2 = Path(tmp) / "run_case_b2"
            run_dir2.mkdir()
            events_path2 = run_dir2 / "events.jsonl"
            events_path2.write_bytes(decl_bytes + b'{"seq": 2, "type": "base')

            store_a2 = EventStore(run_dir2)
            store_b2 = EventStore(run_dir2)

            b_error: list[BaseException] = []
            b_started = threading.Event()
            b_blocked = False
            b_thread: threading.Thread | None = None
            fsync_triggered = False
            real_fsync = os.fsync

            def run_b() -> None:
                b_started.set()
                try:
                    store_b2.repair_tail()
                except BaseException as exc:
                    b_error.append(exc)

            def wrapped_fsync(fd: int) -> None:
                nonlocal fsync_triggered, b_blocked, b_thread
                real_fsync(fd)
                if not fsync_triggered and threading.get_ident() == main_tid:
                    fsync_triggered = True
                    b_thread = threading.Thread(target=run_b)
                    b_thread.start()
                    b_started.wait(timeout=2.0)
                    b_thread.join(timeout=0.1)
                    b_blocked = b_thread.is_alive()

            with mock.patch("os.fsync", side_effect=wrapped_fsync):
                store_a2.append("report", {"decision": "retain_baseline", "reason": "from_a2"})

            self.assertIsNotNone(b_thread)
            assert b_thread is not None
            b_thread.join(timeout=2.0)
            self.assertFalse(b_thread.is_alive())
            self.assertTrue(b_blocked, "store_b.repair_tail must wait for store_a's exclusive lock")
            self.assertEqual(len(b_error), 1)
            self.assertIsInstance(b_error[0], ValueError)

            raw_lines2 = events_path2.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(raw_lines2), 2)
            parsed2 = [json.loads(line) for line in raw_lines2]
            self.assertEqual(parsed2[0]["type"], "declaration")
            self.assertEqual(parsed2[1]["type"], "report")
            self.assertEqual(parsed2[1]["reason"], "from_a2")

    def test_resume_keeps_exclusion_fallback_reason_when_budget_stop_already_true(self) -> None:
        scenario = _two_lever_scenario()
        # Make (A1, B1) miss vs incumbent (A1, B0 at 110.0) so combination loop pauses after trial 1.
        scenario["table"]['{"A":"A1","B":"B1"}'] = {"primary": 100.0}
        # Each tuning evaluation has 3 seeds * cost_per_seed (1.0) = 3.0.
        # Baseline (3.0) + 4 lever trials (12.0) + 2 combination trials (6.0) = 21.0.
        # With reserved_validation = 2 * 3.0 = 6.0, cost_ceiling = 27.0 funds trial 2
        # (18.0 + 3.0 + 6.0 <= 27.0) and exhausts the budget right after trial 2
        # (21.0 + 3.0 + 6.0 > 27.0) while one allowed candidate remains in the queue.
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl_dict = _base_decl(
                tmp_path,
                combination_cap=10,
                miss_threshold=1,
                cost_ceiling=27.0,
            )
            decl_dict["harness"]["cost_bound_per_eval"] = 3.0
            decl = load_declaration(decl_dict)
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Hit work limit after three allowed candidates",
                        "levers": ["A", "B"],
                        "exclude": [
                            {"A": "A1", "B": "B0"},
                            {"A": "A2", "B": "B2"},
                            {"A": "A0", "B": "B1"},
                        ],
                    }
                },
            )
            run_dir_full = tmp_path / "run_full"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_full).run()

            full_events = read_events(run_dir_full / "events.jsonl")
            full_stop = next(
                e
                for e in full_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(full_stop["stop_reason"], "cost_ceiling")
            self.assertTrue(full_stop.get("fallback_reason"))

            # Crash right after the post-replan combination result that exhausted cost_ceiling.
            last_combo_result_idx = max(
                i
                for i, e in enumerate(full_events)
                if e["type"] == "result" and e.get("loop_id") == "combination"
            )
            run_dir_resumed = tmp_path / "run_resumed"
            run_dir_resumed.mkdir()
            (run_dir_resumed / "events.jsonl").write_text(
                "\n".join(
                    json.dumps(e, sort_keys=True) for e in full_events[: last_combo_result_idx + 1]
                )
                + "\n",
                encoding="utf-8",
            )
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_resumed).run()

            resumed_events = read_events(run_dir_resumed / "events.jsonl")
            resumed_stop = next(
                e
                for e in resumed_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(resumed_stop["stop_reason"], "cost_ceiling")
            self.assertEqual(resumed_stop.get("fallback_reason"), full_stop["fallback_reason"])


class TestReviewRound4(unittest.TestCase):
    """Review round 4 regression tests."""

    def _valid_declaration_event(self) -> dict:
        return {
            "schema_version": "1.0",
            "run_id": "r-review-4",
            "seq": 1,
            "type": "declaration",
            "time": "2026-01-01T00:00:00.000000Z",
            "experiment_id": "review-round-4",
        }

    def test_event_store_msvcrt_locks_sidecar_not_events_file(self) -> None:
        calls: list[tuple[tuple[int, int], int, int]] = []

        class FakeMsvcrt:
            LK_LOCK = 1
            LK_UNLCK = 0

            @staticmethod
            def locking(fd: int, mode: int, nbytes: int) -> None:
                st = os.fstat(fd)
                calls.append(((st.st_dev, st.st_ino), mode, nbytes))

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_sidecar"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            decl_bytes = (
                json.dumps(self._valid_declaration_event(), sort_keys=True, ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
            events_path.write_bytes(decl_bytes)
            events_stat = os.stat(events_path)
            events_id = (events_stat.st_dev, events_stat.st_ino)

            store = EventStore(run_dir)
            with (
                mock.patch.object(filelock_mod, "fcntl", None),
                mock.patch.object(filelock_mod, "msvcrt", FakeMsvcrt, create=True),
            ):
                store.append("report", {"decision": "retain_baseline"})

            lock_path = run_dir / "events.jsonl.lock"
            self.assertTrue(lock_path.exists())
            lock_stat = os.stat(lock_path)
            lock_id = (lock_stat.st_dev, lock_stat.st_ino)
            self.assertNotEqual(lock_id, events_id)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0], (lock_id, FakeMsvcrt.LK_LOCK, 1))
            self.assertEqual(calls[1], (lock_id, FakeMsvcrt.LK_UNLCK, 1))
            self.assertEqual(len(read_events(events_path)), 2)

    def test_append_invalid_event_type_leaves_pending_repair_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_invalid_type"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            decl_bytes = (
                json.dumps(self._valid_declaration_event(), sort_keys=True, ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
            original_bytes = decl_bytes + b'{"seq": 2, "type": "partial'
            events_path.write_bytes(original_bytes)

            store = EventStore(run_dir)
            with self.assertRaisesRegex(ValueError, "Unknown event type"):
                store.append("not_a_valid_type", {"foo": "bar"})

            self.assertEqual(events_path.read_bytes(), original_bytes)
            self.assertEqual(store._next_seq, 2)
            self.assertEqual(len(store.events), 1)
            self.assertFalse((run_dir / "events.jsonl.lock").exists())

    def test_append_flush_oserror_releases_lock_no_write_after_unlock_and_keeps_seq(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_flush_fail"
            run_dir.mkdir()
            events_path = run_dir / "events.jsonl"
            decl_bytes = (
                json.dumps(self._valid_declaration_event(), sort_keys=True, ensure_ascii=False)
                + "\n"
            ).encode("utf-8")
            events_path.write_bytes(decl_bytes)

            store = EventStore(run_dir)
            unlocked = False
            bytes_at_unlock: bytes | None = None

            class FakeFcntl:
                LOCK_EX = 2
                LOCK_UN = 8

                @staticmethod
                def flock(fd: int, op: int) -> None:
                    nonlocal unlocked, bytes_at_unlock
                    if op == FakeFcntl.LOCK_UN:
                        unlocked = True
                        bytes_at_unlock = events_path.read_bytes()

            class FailingFlushProxy:
                def __init__(self, inner) -> None:
                    self._inner = inner

                def flush(self) -> None:
                    raise OSError("simulated flush failure")

                def __getattr__(self, name: str):
                    return getattr(self._inner, name)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

            real_path_open = Path.open

            def patched_open(path_self: Path, *args, **kwargs):
                f = real_path_open(path_self, *args, **kwargs)
                if path_self == events_path and args and "a" in str(args[0]):
                    return FailingFlushProxy(f)
                return f

            with (
                mock.patch.object(filelock_mod, "fcntl", FakeFcntl),
                mock.patch.object(Path, "open", patched_open),
            ):
                with self.assertRaisesRegex(OSError, "simulated flush failure"):
                    store.append("report", {"decision": "retain_baseline"})

            self.assertTrue(unlocked)
            final_bytes = events_path.read_bytes()
            self.assertEqual(final_bytes, bytes_at_unlock)
            self.assertTrue(final_bytes.endswith(b"\n"))
            for raw_line in final_bytes.decode("utf-8").splitlines():
                json.loads(raw_line)
            self.assertEqual(store._next_seq, 2)
            self.assertEqual(len(store.events), 1)

    def test_resume_without_replan_keeps_exclusion_fallback_reason(self) -> None:
        scenario = _two_lever_scenario()
        # Each tuning evaluation has 3 seeds * 1.0 = 3.0.
        # Baseline (3.0) + 4 lever trials (12.0) + 2 combination trials (6.0) = 21.0.
        # With reserved_validation = 6.0, cost_ceiling = 27.0 funds 2 combination trials
        # and exhausts budget right after trial 2, with no pause/replan (miss_threshold=10).
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            decl_dict = _base_decl(
                tmp_path,
                combination_cap=10,
                miss_threshold=10,
                cost_ceiling=27.0,
            )
            decl_dict["harness"]["cost_bound_per_eval"] = 3.0
            decl = load_declaration(decl_dict)
            advisor = Advisor(
                mode="recorded",
                advice_data={
                    "combination_plan": {
                        "reason": "Hit work limit after three allowed candidates without replan",
                        "levers": ["A", "B"],
                        "exclude": [
                            {"A": "A1", "B": "B0"},
                            {"A": "A2", "B": "B2"},
                            {"A": "A0", "B": "B1"},
                        ],
                    }
                },
            )
            run_dir_full = tmp_path / "run_full"
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_full).run()

            full_events = read_events(run_dir_full / "events.jsonl")
            self.assertFalse(any(e["type"] == "replan" for e in full_events))
            full_stop = next(
                e
                for e in full_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(full_stop["stop_reason"], "cost_ceiling")
            self.assertTrue(full_stop.get("fallback_reason"))

            last_combo_result_idx = max(
                i
                for i, e in enumerate(full_events)
                if e["type"] == "result" and e.get("loop_id") == "combination"
            )
            run_dir_resumed = tmp_path / "run_resumed"
            run_dir_resumed.mkdir()
            (run_dir_resumed / "events.jsonl").write_text(
                "\n".join(
                    json.dumps(e, sort_keys=True) for e in full_events[: last_combo_result_idx + 1]
                )
                + "\n",
                encoding="utf-8",
            )
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(
                        controller_mod, "count_excluded_combination_tuples", return_value=None
                    ),
                    mock.patch.object(controller_mod, "MAX_EXCLUSION_COUNT_STEPS", 3),
                ):
                    EvalLoopController(decl, advisor, run_dir_resumed).run()

            resumed_events = read_events(run_dir_resumed / "events.jsonl")
            resumed_stop = next(
                e
                for e in resumed_events
                if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(resumed_stop["stop_reason"], full_stop["stop_reason"])
            self.assertEqual(resumed_stop.get("fallback_reason"), full_stop.get("fallback_reason"))


if __name__ == "__main__":
    unittest.main()
