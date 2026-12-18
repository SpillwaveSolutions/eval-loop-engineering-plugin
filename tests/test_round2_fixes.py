"""Tests for Round 2 review fixes F3, F4, F5, F6, F7, F9, F10, and F11."""

from __future__ import annotations

import json
import math
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor, DeclarationError
from tests.legacy import load_declaration
from eval_loop.controller import EvalLoopController, load_declaration_file
from eval_loop.harness import HarnessError, validate_repeat_output
from eval_loop.record import read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"
DEMO_DIR = PLUGIN_ROOT / "fixtures" / "demo"


def _simple_decl(**overrides) -> dict:
    d = {
        "experiment_id": "round2-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Improve A",
            }
        ],
        "shortlist_k": 2,
        "loop_cap": 5,
        "combination_cap": 5,
        "miss_threshold": 3,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    d.update(overrides)
    return d


def _concurrent_holdout_worker(args: tuple[str, str, str]) -> str:
    run_dir_str, history_path_str, scenario_json = args
    scenario = json.loads(scenario_json)
    decl = load_declaration(_simple_decl(holdout_history_path=history_path_str))
    with oracle_harness.use_scenario(scenario):
        EvalLoopController(decl, Advisor(mode="unavailable"), run_dir_str).run()
    events = read_events(Path(run_dir_str) / "events.jsonl")
    ho = next(e for e in events if e["type"] == "holdout_open")
    return str(ho["prior_use_status"])


class TestRound2Fixes(unittest.TestCase):
    """Verify F3, F4, F5, F6, F7, F9, F10, and F11."""

    def test_f3_pause_resume_lever_loop_uses_recorded_pause_index(self) -> None:
        # Run demo to completion in seed_dir, truncate right after lever:A pause (before replan),
        # resume in resume_dir, and assert replan uses pause_index=1 advice (A9_revised).
        decl = load_declaration_file(DEMO_DIR / "experiment.json")
        advisor = Advisor.from_file(DEMO_DIR / "advice.json")

        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed" / "run"
            EvalLoopController(decl, advisor, seed_dir).run()
            seed_events = read_events(seed_dir / "events.jsonl")

            pause_idx = next(
                i
                for i, e in enumerate(seed_events)
                if e["type"] == "pause" and e["loop_id"] == "lever:A"
            )
            truncated = seed_events[: pause_idx + 1]

            resume_dir = Path(tmp) / "resumed" / "run"
            resume_dir.mkdir(parents=True, exist_ok=True)
            with (resume_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in truncated:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            EvalLoopController(decl, advisor, resume_dir).run()
            events = read_events(resume_dir / "events.jsonl")

            pauses = [e for e in events if e["type"] == "pause" and e["loop_id"] == "lever:A"]
            replans = [
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "lever:A"
            ]
            self.assertEqual(len(pauses), 1)
            self.assertEqual(len(replans), 1)
            self.assertEqual(replans[0]["pause_index"], 1)
            self.assertEqual(replans[0]["candidates"][0], "A9_revised")

            t9 = next(
                e
                for e in events
                if e["type"] == "result"
                and e["loop_id"] == "lever:A"
                and e["trial_ordinal"] == 9
            )
            self.assertEqual(t9["candidate_value"], "A9_revised")

    def test_f3_pause_resume_combination_loop_uses_recorded_pause_index(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0"}': {"primary": 110.0},
                '{"A":"A2","B":"B0"}': {"primary": 105.0},
                '{"A":"A0","B":"B1"}': {"primary": 109.0},
                '{"A":"A0","B":"B2"}': {"primary": 106.0},
                '{"A":"A1","B":"B1"}': {"primary": 115.0},
                '{"A":"A1","B":"B2"}': {"primary": 102.0},
                '{"A":"A2","B":"B1"}': {"primary": 102.0},
                '{"A":"A2","B":"B2"}': {"primary": 122.0},
            },
        }
        advice = Advisor(
            mode="recorded",
            advice_data={
                "initial_plan": {"critiques": [], "consolidation": "ok", "dispositions": []},
                "pauses": {
                    "combination": {
                        "1": {
                            "adopted": [{"suggestion": "try A2+B2", "reason": "interaction"}],
                            "declined": [],
                            "candidates": [{"A": "A2", "B": "B2"}],
                        }
                    }
                },
            },
        )
        decl = load_declaration(
            _simple_decl(
                baseline_config={"A": "A0", "B": "B0"},
                levers=[
                    {"name": "A", "baseline": "A0", "candidates": ["A1", "A2"], "hypothesis": "A"},
                    {"name": "B", "baseline": "B0", "candidates": ["B1", "B2"], "hypothesis": "B"},
                ],
                shortlist_k=2,
                loop_cap=4,
                combination_cap=4,
                miss_threshold=2,
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed" / "run"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advice, seed_dir).run()
            seed_events = read_events(seed_dir / "events.jsonl")

            pause_idx = next(
                i
                for i, e in enumerate(seed_events)
                if e["type"] == "pause" and e["loop_id"] == "combination"
            )
            truncated = seed_events[: pause_idx + 1]

            resume_dir = Path(tmp) / "resumed" / "run"
            resume_dir.mkdir(parents=True, exist_ok=True)
            with (resume_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in truncated:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advice, resume_dir).run()

            events = read_events(resume_dir / "events.jsonl")
            combo_pauses = [
                e for e in events if e["type"] == "pause" and e["loop_id"] == "combination"
            ]
            combo_replans = [
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "combination"
            ]
            self.assertEqual(len(combo_pauses), 1)
            self.assertEqual(len(combo_replans), 1)
            self.assertEqual(combo_replans[0]["pause_index"], 1)
            self.assertEqual(combo_replans[0]["candidates"], [{"A": "A2", "B": "B2"}])
            self.assertEqual(report["freeze"]["config"], {"A": "A2", "B": "B2"})

    def test_f4_advisor_from_file_validates_shape(self) -> None:
        bad_payloads = [
            # List where initial_plan dict belongs.
            {"mode": "recorded", "initial_plan": ["not", "a", "dict"]},
            # List where pauses dict belongs.
            {"mode": "recorded", "pauses": [{"lever:A": {}}]},
            # List where per-loop pause dict belongs.
            {"mode": "recorded", "pauses": {"lever:A": [{"candidates": ["A2"]}]}},
            # String entry where pause entry dict belongs.
            {"mode": "recorded", "pauses": {"lever:A": {"1": "bad string entry"}}},
            # Non-string mode inside pause entry.
            {"mode": "recorded", "pauses": {"lever:A": {"1": {"mode": 123}}}},
            # Non-list critiques inside initial_plan.
            {"mode": "recorded", "initial_plan": {"critiques": "not a list"}},
            # Non-list candidates inside pause entry.
            {"mode": "recorded", "pauses": {"lever:A": {"1": {"candidates": "A2"}}}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, payload in enumerate(bad_payloads):
                p = Path(tmp) / f"bad_{idx}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                with self.assertRaises(DeclarationError, msg=f"Failed to reject payload {idx}"):
                    Advisor.from_file(p)

    def test_f5_own_history_entry_ignored_on_resume_before_holdout_open(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0"}': {"primary": 100.0},
                '{"A":"A1"}': {"primary": 110.0},
                '{"A":"A2"}': {"primary": 101.0},
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            seed_dir = Path(tmp) / "seed"
            history_path = Path(tmp) / "holdout-history.jsonl"
            decl = load_declaration(_simple_decl(holdout_history_path=str(history_path)))

            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, Advisor(mode="unavailable"), seed_dir).run()

            # Simulate crash AFTER writing history_path (with this run's run_id) and BEFORE holdout_open.
            seed_events = read_events(seed_dir / "events.jsonl")
            freeze_idx = next(i for i, e in enumerate(seed_events) if e["type"] == "freeze")
            truncated = seed_events[: freeze_idx + 1]

            with (seed_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in truncated:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            # History file still contains ONLY this run's entry.
            hist_entries = [
                json.loads(line)
                for line in history_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertEqual(len(hist_entries), 1)
            self.assertEqual(hist_entries[0]["run_id"], seed_events[0]["run_id"])

            # Resume must ignore its own history entry and record prior_use_status == "fresh".
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, Advisor(mode="unavailable"), seed_dir).run()

            events = read_events(seed_dir / "events.jsonl")
            ho = next(e for e in events if e["type"] == "holdout_open")
            self.assertEqual(ho["prior_use_status"], "fresh")
            self.assertEqual(report["decision"], "recommend_candidate")

    def test_f6_resume_with_different_holdout_history_path_raises_declaration_error(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {'{"A":"A0"}': {"primary": 100.0}, '{"A":"A1"}': {"primary": 110.0}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            hist_a = Path(tmp) / "history_a.jsonl"
            hist_b = Path(tmp) / "history_b.jsonl"
            decl_a = load_declaration(_simple_decl(holdout_history_path=str(hist_a)))
            decl_b = load_declaration(_simple_decl(holdout_history_path=str(hist_b)))

            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl_a, Advisor(mode="unavailable"), run_dir).run()

            with self.assertRaises(DeclarationError) as ctx:
                EvalLoopController(decl_b, Advisor(mode="unavailable"), run_dir).run()
            self.assertIn("holdout_history_path", str(ctx.exception))

    def test_f7_cost_bound_per_eval_enforced_on_total_not_per_repeat(self) -> None:
        # 1) Costs 3, 1, 2 under cost_bound_per_eval=6 must pass.
        costs_pass = {1: 3.0, 2: 1.0, 3: 2.0}

        def harness_pass(req: dict) -> dict:
            score = 100.0 if req["config"]["A"] == "A0" else 110.0
            return {
                "primary": score,
                "guardrails": {"error_rate": 0.01},
                "cost": costs_pass[req["seed"]],
            }

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_pass"
            decl = load_declaration(
                _simple_decl(
                    cost_ceiling=50.0,
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_eval": 6.0,
                    },
                )
            )
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = harness_pass  # type: ignore[attr-defined]
            report = ctrl.run()

            self.assertEqual(report["decision"], "recommend_candidate")
            events = read_events(run_dir / "events.jsonl")
            base_ev = next(e for e in events if e["type"] == "baseline")
            self.assertAlmostEqual(base_ev["cost"], 6.0)

        # 2) Costs 4, 2, 1 under cost_bound_per_eval=6 must fail at seed 3, charged 7.0.
        costs_fail = {1: 4.0, 2: 2.0, 3: 1.0}
        seen_seeds_for_a1: list[int] = []

        def harness_fail(req: dict) -> dict:
            if req["config"]["A"] == "A1" and req["stage"] == "tuning":
                seen_seeds_for_a1.append(req["seed"])
                return {
                    "primary": 110.0,
                    "guardrails": {"error_rate": 0.01},
                    "cost": costs_fail[req["seed"]],
                }
            return {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0}

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_fail"
            decl = load_declaration(
                _simple_decl(
                    cost_ceiling=50.0,
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_eval": 6.0,
                    },
                )
            )
            ctrl = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl.harness._callable = harness_fail  # type: ignore[attr-defined]
            ctrl.run()

            self.assertEqual(seen_seeds_for_a1, [1, 2, 3])
            events = read_events(run_dir / "events.jsonl")
            err_ev = next(e for e in events if e["type"] == "error")
            self.assertAlmostEqual(err_ev["cost"], 7.0)
            self.assertIn("cost_bound_per_eval", err_ev["reason"])

    def test_f9_low_cost_ceiling_baseline_report_not_duplicated_on_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_low_ceil"
            decl = load_declaration(
                _simple_decl(
                    cost_ceiling=3.0,
                    harness={
                        "python": "fixtures.oracle_harness:evaluate",
                        "cost_bound_per_repeat": 2.0,
                    },
                )
            )
            rep1 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()
            self.assertEqual(rep1["decision"], "retain_baseline")
            self.assertEqual(rep1["reason"], "incomplete")
            events_1 = read_events(run_dir / "events.jsonl")
            reports_1 = [e for e in events_1 if e["type"] == "report"]
            self.assertEqual(len(reports_1), 1)

            # Second resume must add no new report event.
            rep2 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir).run()
            self.assertEqual(rep2["decision"], "retain_baseline")
            events_2 = read_events(run_dir / "events.jsonl")
            reports_2 = [e for e in events_2 if e["type"] == "report"]
            self.assertEqual(len(reports_2), 1)
            self.assertEqual(len(events_1), len(events_2))

    def test_f10_validate_repeat_output_carries_valid_cost_when_later_field_invalid(self) -> None:
        # Missing primary with valid cost.
        with self.assertRaises(HarnessError) as ctx1:
            validate_repeat_output(
                {"guardrails": {"error_rate": 0.01}, "cost": 2.5},
                seed=1,
                declared_guardrails=["error_rate"],
                declared_secondary=[],
            )
        self.assertAlmostEqual(ctx1.exception.charged_cost, 2.5)

        # NaN primary with valid cost.
        with self.assertRaises(HarnessError) as ctx2:
            validate_repeat_output(
                {"primary": math.nan, "guardrails": {"error_rate": 0.01}, "cost": 3.25},
                seed=1,
                declared_guardrails=["error_rate"],
                declared_secondary=[],
            )
        self.assertAlmostEqual(ctx2.exception.charged_cost, 3.25)

        # Missing declared guardrail with valid cost.
        with self.assertRaises(HarnessError) as ctx3:
            validate_repeat_output(
                {"primary": 100.0, "guardrails": {}, "cost": 1.75},
                seed=1,
                declared_guardrails=["error_rate"],
                declared_secondary=[],
            )
        self.assertAlmostEqual(ctx3.exception.charged_cost, 1.75)

    def test_f11_concurrent_runs_cannot_both_claim_fresh_holdout(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {'{"A":"A0"}': {"primary": 100.0}, '{"A":"A1"}': {"primary": 110.0}},
        }
        scenario_json = json.dumps(scenario)
        with tempfile.TemporaryDirectory() as tmp:
            history_path = str(Path(tmp) / "shared-history.jsonl")
            run_a = str(Path(tmp) / "run_a")
            run_b = str(Path(tmp) / "run_b")
            ctx = multiprocessing.get_context("spawn")
            with ctx.Pool(processes=2) as pool:
                statuses = pool.map(
                    _concurrent_holdout_worker,
                    [
                        (run_a, history_path, scenario_json),
                        (run_b, history_path, scenario_json),
                    ],
                )
            self.assertEqual(sorted(statuses), ["fresh", "previously_seen"])


if __name__ == "__main__":
    unittest.main()
