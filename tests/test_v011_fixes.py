"""Regression tests for the seven v0.1.1 review findings."""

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
from eval_loop.__main__ import main as cli_main
from eval_loop.advisor import Advisor
from eval_loop.controller import EvalLoopController, load_declaration
from eval_loop.record import read_events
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
            self.assertEqual(combo_stop["stop_reason"], "nothing_to_search")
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
                    mock.patch.object(controller_mod, "fcntl", None),
                    mock.patch.object(controller_mod, "msvcrt", FakeMsvcrt, create=True),
                ):
                    EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()

            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0][1], FakeMsvcrt.LK_LOCK)
            self.assertEqual(calls[0][2], 1)
            self.assertEqual(calls[1][1], FakeMsvcrt.LK_UNLCK)
            self.assertEqual(calls[1][2], 1)
            self.assertEqual(calls[0][0], calls[1][0])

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
                json.dumps(_base_decl(tmp_path, holdout_history_path=str(hist_path))),
                encoding="utf-8",
            )
            run_dir = tmp_path / "run_no_lock"
            err_buf = io.StringIO()
            with oracle_harness.use_scenario(scenario):
                with (
                    mock.patch.object(controller_mod, "fcntl", None),
                    mock.patch.object(controller_mod, "msvcrt", None, create=True),
                    contextlib.redirect_stderr(err_buf),
                ):
                    rc = cli_main(
                        ["run", "--experiment", str(exp_path), "--run-dir", str(run_dir)]
                    )

            self.assertEqual(rc, 2)
            self.assertIn("no file lock available for the holdout history file", err_buf.getvalue())
            self.assertFalse(hist_path.exists())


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
                    _base_decl(
                        tmp_path,
                        harness={
                            "command": [
                                "{python}",
                                str(PLUGIN_ROOT / "fixtures" / "oracle_harness.py"),
                                str(SCENARIOS_DIR / "record.json"),
                            ]
                        },
                    )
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


if __name__ == "__main__":
    unittest.main()
