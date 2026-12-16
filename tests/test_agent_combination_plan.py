"""Tests for agent-authored combination plans and --stop-at combination-plan checkpoints."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from eval_loop.__main__ import main as cli_main
from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import DeclarationError, EvalLoopController
from eval_loop.record import format_normalized_jsonl, read_events
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PLUGIN_ROOT / "fixtures" / "demo"
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


def _three_lever_decl(**overrides) -> dict:
    decl = {
        "experiment_id": "agent-combo-plan-test",
        "primary_metric": {"name": "score", "direction": "maximize"},
        "min_gain": 2.0,
        "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
        "seeds": [1, 2, 3],
        "baseline_config": {"A": "A0", "B": "B0", "C": "C0"},
        "levers": [
            {
                "name": "A",
                "baseline": "A0",
                "candidates": ["A1", "A2"],
                "hypothesis": "Strong lever A",
            },
            {
                "name": "B",
                "baseline": "B0",
                "candidates": ["B1", "B2"],
                "hypothesis": "Weak lever B (20% of A)",
            },
            {
                "name": "C",
                "baseline": "C0",
                "candidates": ["C1", "C2"],
                "hypothesis": "Boundary lever C (25% of A)",
            },
        ],
        "shortlist_k": 2,
        "loop_cap": 4,
        "combination_cap": 10,
        "miss_threshold": 5,
        "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
        "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
        "harness": {"python": "fixtures.oracle_harness:evaluate"},
        "scorer_revision": "scorer-v1",
        "harness_revision": "oracle-v1",
    }
    decl.update(overrides)
    return decl


def _three_lever_scenario() -> dict:
    # Baseline = 100.0
    # Lever A: A1 = 120.0 (+20.0), A2 = 115.0 (+15.0) -> influence = 20.0 (share 1.0, default included)
    # Lever B: B1 = 104.0 (+4.0),  B2 = 103.0 (+3.0)  -> influence = 4.0  (share 0.2, default dropped)
    # Lever C: C1 = 105.0 (+5.0),  C2 = 103.0 (+3.0)  -> influence = 5.0  (share 0.25, default included)
    return {
        "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
        "table": {
            '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
            '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
            '{"A":"A2","B":"B0","C":"C0"}': {"primary": 115.0},
            '{"A":"A0","B":"B1","C":"C0"}': {"primary": 104.0},
            '{"A":"A0","B":"B2","C":"C0"}': {"primary": 103.0},
            '{"A":"A0","B":"B0","C":"C1"}': {"primary": 105.0},
            '{"A":"A0","B":"B0","C":"C2"}': {"primary": 103.0},
            '{"A":"A1","B":"B1","C":"C1"}': {"primary": 135.0},
            '{"A":"A1","B":"B0","C":"C1"}': {"primary": 128.0},
            '{"A":"A1","B":"B0","C":"C2"}': {"primary": 124.0},
            '{"A":"A2","B":"B0","C":"C1"}': {"primary": 121.0},
            '{"A":"A2","B":"B0","C":"C2"}': {"primary": 119.0},
            '{"A":"A2","B":"B1","C":"C1"}': {"primary": 126.0},
            '{"A":"A2","B":"B2","C":"C2"}': {"primary": 122.0},
        },
    }


class TestAgentCombinationPlan(unittest.TestCase):
    """Verify checkpointing, agent combination plans, exclusions, ordering, validation, and defaults."""

    def test_checkpoint_stop_and_resume_with_agent_plan(self) -> None:
        demo_exp = DEMO_DIR / "experiment.json"
        demo_advice = json.loads((DEMO_DIR / "advice.json").read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            run_dir = tmp_path / "run_ckpt"
            initial_advice_path = tmp_path / "advice_initial.json"
            initial_advice_path.write_text(json.dumps(demo_advice), encoding="utf-8")

            rc1 = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(initial_advice_path),
                    "--run-dir",
                    str(run_dir),
                    "--stop-at",
                    "combination-plan",
                ]
            )
            self.assertEqual(rc1, 0)

            events_ckpt = read_events(run_dir / "events.jsonl")
            ckpts = [e for e in events_ckpt if e["type"] == "combination_checkpoint"]
            self.assertEqual(len(ckpts), 1)
            ckpt = ckpts[0]

            # Verify checkpoint contents per lever and default plan.
            by_lever = {lev["name"]: lev for lev in ckpt["levers"]}
            self.assertEqual(set(by_lever.keys()), {"A", "B"})
            self.assertEqual(by_lever["A"]["baseline"], "A0")
            self.assertEqual(by_lever["B"]["baseline"], "B0")
            self.assertTrue(by_lever["A"]["default_included"])
            self.assertTrue(by_lever["B"]["default_included"])
            for lev_info in ckpt["levers"]:
                self.assertIn("influence", lev_info)
                self.assertIn("share", lev_info)
                self.assertTrue(lev_info["shortlist"])
                for entry in lev_info["shortlist"]:
                    self.assertIn("value", entry)
                    self.assertIn("rank", entry)
                    self.assertIn("mean_primary", entry)
                    self.assertIn("gain_vs_baseline", entry)

            default_plan = ckpt["default_plan"]
            self.assertEqual(default_plan["included_levers"], ["A", "B"])
            self.assertEqual(default_plan["strategy"], "gain_sum_then_rank_sum")
            self.assertGreater(len(default_plan["first_tuples"]), 0)
            self.assertLessEqual(len(default_plan["first_tuples"]), 10)
            for tup in default_plan["first_tuples"]:
                self.assertIn("config", tup)
                self.assertIn("gain_sum", tup)

            # Report status must be awaiting_combination_plan, and combination must not have started.
            report_ckpt = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report_ckpt["status"], "awaiting_combination_plan")
            self.assertFalse(
                any(e["type"] == "loop_start" and e["loop_id"] == "combination" for e in events_ckpt)
            )

            # Calling --stop-at combination-plan a second time must not duplicate the checkpoint.
            rc1_again = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(initial_advice_path),
                    "--run-dir",
                    str(run_dir),
                    "--stop-at",
                    "combination-plan",
                ]
            )
            self.assertEqual(rc1_again, 0)
            events_ckpt2 = read_events(run_dir / "events.jsonl")
            self.assertEqual(
                len([e for e in events_ckpt2 if e["type"] == "combination_checkpoint"]),
                1,
            )

            # Resume without --stop-at using a new advice file that adds combination_plan.
            resume_advice = dict(demo_advice)
            resume_advice["combination_plan"] = {
                "reason": "Prefer testing A5 with B2 first to inspect secondary interaction.",
                "order": [{"A": "A5", "B": "B2"}],
            }
            resume_advice_path = tmp_path / "advice_resume.json"
            resume_advice_path.write_text(json.dumps(resume_advice), encoding="utf-8")

            rc2 = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(resume_advice_path),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc2, 0)

            events_final = read_events(run_dir / "events.jsonl")
            self.assertEqual(
                len([e for e in events_final if e["type"] == "combination_checkpoint"]),
                1,
            )
            plans = [e for e in events_final if e["type"] == "combination_plan"]
            self.assertEqual(len(plans), 1)
            self.assertEqual(plans[0]["source"], "agent")
            self.assertEqual(plans[0]["reason"], resume_advice["combination_plan"]["reason"])

            report_final = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report_final["status"], "completed")
            self.assertEqual(report_final["decision"], "recommend_candidate")

    def test_exclude_on_demo_skips_tuple_and_changes_frozen_winner(self) -> None:
        demo_exp = DEMO_DIR / "experiment.json"
        demo_advice = json.loads((DEMO_DIR / "advice.json").read_text(encoding="utf-8"))
        demo_advice["combination_plan"] = {
            "reason": "A5 and B1 are incompatible in production deployment.",
            "exclude": [{"A": "A5", "B": "B1"}],
        }

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            advice_path = tmp_path / "advice_exclude.json"
            advice_path.write_text(json.dumps(demo_advice), encoding="utf-8")
            run_dir = tmp_path / "run_demo_exclude"

            rc = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(advice_path),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)

            events = read_events(run_dir / "events.jsonl")
            combo_plan = next(e for e in events if e["type"] == "combination_plan")
            self.assertEqual(combo_plan["source"], "agent")
            self.assertEqual(combo_plan["exclude"], [{"A": "A5", "B": "B1"}])
            self.assertEqual(combo_plan["search_space_size"], 4)
            self.assertEqual(combo_plan["excluded_tuples"], 1)

            combo_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            self.assertEqual(len(combo_results), 3)
            self.assertFalse(
                any(r["config"] == {"A": "A5", "B": "B1"} for r in combo_results)
            )
            self.assertFalse(
                any(
                    e["type"] == "reservation"
                    and e["loop_id"] == "combination"
                    and e["config"] == {"A": "A5", "B": "B1"}
                    for e in events
                )
            )

            freeze_ev = next(e for e in events if e["type"] == "freeze")
            self.assertNotEqual(freeze_ev["config"], {"A": "A5", "B": "B1"})

            combo_stop = next(
                e for e in events if e["type"] == "loop_stop" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_stop["search_space_size"], 4)
            self.assertEqual(combo_stop["excluded_tuples"], 1)
            self.assertEqual(combo_stop["evaluated_tuples"], 3)

    def test_agent_reincludes_lever_dropped_by_default_25_percent_rule(self) -> None:
        scenario = _three_lever_scenario()
        decl = load_declaration(_three_lever_decl())
        advisor = Advisor(
            mode="recorded",
            advice_data={
                "combination_plan": {
                    "reason": "Lever B interacts synergistically with A1 and C1 despite 20% standalone share.",
                    "levers": ["A", "B", "C"],
                }
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_reinclude"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_plan = next(e for e in events if e["type"] == "combination_plan")
            self.assertEqual(combo_plan["source"], "agent")
            self.assertEqual(combo_plan["levers"], ["A", "B", "C"])
            self.assertEqual(combo_plan["default_plan"]["included_levers"], ["A", "C"])
            self.assertEqual(combo_plan["search_space_size"], 8)

            combo_start = next(
                e for e in events if e["type"] == "loop_start" and e["loop_id"] == "combination"
            )
            self.assertEqual(combo_start["included_levers"], ["A", "B", "C"])
            self.assertEqual(report["freeze"]["config"], {"A": "A1", "B": "B1", "C": "C1"})

    def test_combination_replan_may_use_agent_reincluded_lever(self) -> None:
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0","B":"B0","C":"C0"}': {"primary": 100.0},
                '{"A":"A1","B":"B0","C":"C0"}': {"primary": 120.0},
                '{"A":"A2","B":"B0","C":"C0"}': {"primary": 115.0},
                '{"A":"A0","B":"B1","C":"C0"}': {"primary": 104.0},
                '{"A":"A0","B":"B2","C":"C0"}': {"primary": 103.0},
                '{"A":"A0","B":"B0","C":"C1"}': {"primary": 105.0},
                '{"A":"A0","B":"B0","C":"C2"}': {"primary": 103.0},
                # First two combinations miss (threshold=2) to trigger pause.
                '{"A":"A1","B":"B1","C":"C1"}': {"primary": 100.0},
                '{"A":"A1","B":"B2","C":"C1"}': {"primary": 100.0},
                '{"A":"A2","B":"B1","C":"C2"}': {"primary": 130.0},
            },
        }
        decl = load_declaration(_three_lever_decl(miss_threshold=2))
        advisor = Advisor(
            mode="recorded",
            advice_data={
                "combination_plan": {
                    "reason": "Include B in combination search.",
                    "levers": ["A", "B", "C"],
                },
                "pauses": {
                    "combination": {
                        "1": {
                            "adopted": [{"suggestion": "Try A2+B1+C2 next", "reason": "In plan lever set"}],
                            "declined": [],
                            "candidates": [{"A": "A2", "B": "B1", "C": "C2"}],
                        }
                    }
                },
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_replan_reincluded"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            replan = next(
                e for e in events if e["type"] == "replan" and e["affected_loop"] == "combination"
            )
            self.assertEqual(replan["declined"], [])
            self.assertEqual(replan["candidates"], [{"A": "A2", "B": "B1", "C": "C2"}])
            self.assertEqual(report["freeze"]["config"], {"A": "A2", "B": "B1", "C": "C2"})

    def test_explicit_order_runs_first_in_order_without_duplicates(self) -> None:
        scenario = _three_lever_scenario()
        decl = load_declaration(_three_lever_decl())
        # Default included levers are A and C (4 tuples: A1C1, A1C2, A2C1, A2C2).
        # Force A2C2 then A2C1 first; remaining A1C1, A1C2 follow in default order.
        advisor = Advisor(
            mode="recorded",
            advice_data={
                "combination_plan": {
                    "reason": "Probe lower-cost A2 combinations before A1.",
                    "order": [
                        {"A": "A2", "C": "C2"},
                        {"A": "A2", "C": "C1"},
                    ],
                }
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_order"
            with oracle_harness.use_scenario(scenario):
                EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            actual_configs = [r["config"] for r in combo_results]
            self.assertEqual(
                actual_configs,
                [
                    {"A": "A2", "B": "B0", "C": "C2"},
                    {"A": "A2", "B": "B0", "C": "C1"},
                    {"A": "A1", "B": "B0", "C": "C1"},
                    {"A": "A1", "B": "B0", "C": "C2"},
                ],
            )

    def test_invalid_lever_and_non_shortlisted_value_declined_while_valid_parts_apply(self) -> None:
        scenario = _three_lever_scenario()
        # Add a 4th lever D with no eligible setting so we also verify declining no-eligible levers.
        scenario["table"]['{"A":"A0","B":"B0","C":"C0","D":"D0"}'] = {"primary": 100.0}
        scenario["table"]['{"A":"A1","B":"B0","C":"C0","D":"D0"}'] = {"primary": 120.0}
        scenario["table"]['{"A":"A2","B":"B0","C":"C0","D":"D0"}'] = {"primary": 115.0}
        scenario["table"]['{"A":"A0","B":"B1","C":"C0","D":"D0"}'] = {"primary": 104.0}
        scenario["table"]['{"A":"A0","B":"B2","C":"C0","D":"D0"}'] = {"primary": 103.0}
        scenario["table"]['{"A":"A0","B":"B0","C":"C1","D":"D0"}'] = {"primary": 105.0}
        scenario["table"]['{"A":"A0","B":"B0","C":"C2","D":"D0"}'] = {"primary": 103.0}
        scenario["table"]['{"A":"A0","B":"B0","C":"C0","D":"D1"}'] = {"primary": 100.0}  # flat -> not eligible
        scenario["table"]['{"A":"A1","B":"B0","C":"C1","D":"D0"}'] = {"primary": 128.0}
        scenario["table"]['{"A":"A1","B":"B0","C":"C2","D":"D0"}'] = {"primary": 124.0}
        scenario["table"]['{"A":"A2","B":"B0","C":"C1","D":"D0"}'] = {"primary": 121.0}
        scenario["table"]['{"A":"A2","B":"B0","C":"C2","D":"D0"}'] = {"primary": 119.0}

        decl_dict = _three_lever_decl()
        decl_dict["baseline_config"]["D"] = "D0"
        decl_dict["levers"].append(
            {
                "name": "D",
                "baseline": "D0",
                "candidates": ["D1"],
                "hypothesis": "Flat lever D",
            }
        )
        decl = load_declaration(decl_dict)

        advisor = Advisor(
            mode="recorded",
            advice_data={
                "combination_plan": {
                    "reason": "Test partial validation with unknown lever and non-shortlisted value.",
                    "levers": ["A", "C", "UNKNOWN_LEVER", "D"],
                    "exclude": [
                        {"A": "A1", "C": "C1"},  # valid
                        {"A": "A999", "C": "C1"},  # invalid: A999 not in shortlist
                    ],
                    "order": [
                        {"A": "A2", "C": "C2"},  # valid
                        {"A": "A2", "C": "C999"},  # invalid: C999 not in shortlist
                    ],
                }
            },
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_declined"
            with oracle_harness.use_scenario(scenario):
                report = EvalLoopController(decl, advisor, run_dir).run()

            events = read_events(run_dir / "events.jsonl")
            combo_plan = next(e for e in events if e["type"] == "combination_plan")
            self.assertEqual(combo_plan["source"], "agent")
            self.assertEqual(combo_plan["levers"], ["A", "C"])
            self.assertEqual(combo_plan["exclude"], [{"A": "A1", "C": "C1"}])
            self.assertEqual(combo_plan["order"], [{"A": "A2", "B": "B0", "C": "C2", "D": "D0"}])

            declined = combo_plan["declined"]
            self.assertEqual(len(declined), 4)
            declined_by_part = {(d["part"], json.dumps(d["item"], sort_keys=True)): d["reason"] for d in declined}
            self.assertIn(("levers", '"UNKNOWN_LEVER"'), declined_by_part)
            self.assertIn(("levers", '"D"'), declined_by_part)
            self.assertIn(("exclude", '{"A": "A999", "C": "C1"}'), declined_by_part)
            self.assertIn(("order", '{"A": "A2", "C": "C999"}'), declined_by_part)
            for reason_text in declined_by_part.values():
                self.assertTrue(isinstance(reason_text, str) and reason_text.strip())

            # Valid parts applied: A2+C2 ran first, A1+C1 was skipped, run completed.
            combo_results = [
                e for e in events if e["type"] == "result" and e["loop_id"] == "combination"
            ]
            self.assertEqual(len(combo_results), 3)
            self.assertEqual(combo_results[0]["config"], {"A": "A2", "B": "B0", "C": "C2", "D": "D0"})
            self.assertFalse(
                any(r["config"] == {"A": "A1", "B": "B0", "C": "C1", "D": "D0"} for r in combo_results)
            )
            self.assertEqual(report["status"], "completed")

    def test_missing_or_empty_reason_is_declaration_error(self) -> None:
        bad_payloads = [
            {"combination_plan": {}},
            {"combination_plan": {"reason": ""}},
            {"combination_plan": {"reason": "   "}},
            {"combination_plan": {"reason": 123}},
            {"combination_plan": "not-an-object"},
            {"combination_plan": {"reason": "ok", "levers": "A"}},
            {"combination_plan": {"reason": "ok", "exclude": [{}]}},
            {"combination_plan": {"reason": "ok", "order": ["bad"]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, payload in enumerate(bad_payloads):
                p = Path(tmp) / f"bad_advice_{idx}.json"
                p.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=payload):
                    with self.assertRaises(DeclarationError):
                        Advisor.from_file(p)

    def test_no_plan_matches_default_behavior_and_demo_record(self) -> None:
        demo_exp = DEMO_DIR / "experiment.json"
        demo_advice = DEMO_DIR / "advice.json"
        expected = (DEMO_DIR / "expected-normalized.jsonl").read_text(encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_default_demo"
            rc = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(demo_advice),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc, 0)
            events = read_events(run_dir / "events.jsonl")
            self.assertFalse(any(e["type"] == "combination_plan" for e in events))
            self.assertFalse(any(e["type"] == "combination_checkpoint" for e in events))
            actual = format_normalized_jsonl(events, run_dir=run_dir)
            self.assertEqual(actual, expected)

    def test_resume_from_checkpoint_without_agent_plan_emits_default_combination_plan(self) -> None:
        demo_exp = DEMO_DIR / "experiment.json"
        demo_advice = DEMO_DIR / "advice.json"

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_ckpt_default"
            rc1 = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(demo_advice),
                    "--run-dir",
                    str(run_dir),
                    "--stop-at",
                    "combination-plan",
                ]
            )
            self.assertEqual(rc1, 0)

            rc2 = cli_main(
                [
                    "run",
                    "--experiment",
                    str(demo_exp),
                    "--advice",
                    str(demo_advice),
                    "--run-dir",
                    str(run_dir),
                ]
            )
            self.assertEqual(rc2, 0)

            events = read_events(run_dir / "events.jsonl")
            self.assertEqual(len([e for e in events if e["type"] == "combination_checkpoint"]), 1)
            plans = [e for e in events if e["type"] == "combination_plan"]
            self.assertEqual(len(plans), 1)
            self.assertEqual(plans[0]["source"], "default")
            self.assertEqual(plans[0]["levers"], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
