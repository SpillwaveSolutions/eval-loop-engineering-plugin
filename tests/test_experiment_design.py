"""Experiment design comes first: hypothesis, assignment, primary metric, sample size, results."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from eval_loop.advisor import Advisor
from eval_loop.controller import (
    DeclarationError,
    EvalLoopController,
    PreflightError,
    load_declaration,
)
from eval_loop.design import (
    DesignError,
    assign_arm,
    load_design,
    read_results,
    required_sample_size,
    sample_ratio_check,
)

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = PLUGIN_ROOT / "fixtures" / "demo"


def _demo() -> dict:
    return json.loads((DEMO_DIR / "experiment.json").read_text(encoding="utf-8"))


def _design(**over) -> dict:
    d = copy.deepcopy(_demo()["experiment_design"])
    for path, value in over.items():
        section, key = path.split("__")
        if value is None:
            d[section].pop(key, None)
        else:
            d[section][key] = value
    return d


def _load(design: dict, **kw) -> object:
    args = {
        "primary_metric_name": "accuracy_score",
        "primary_direction": "maximize",
        "min_gain": 2.0,
        "secondary_metrics": ["latency_ms"],
    }
    args.update(kw)
    return load_design(design, **args)


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PLUGIN_ROOT / "scripts" / "eval_loop.py"), *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestHypothesisIsRequired(unittest.TestCase):
    def test_missing_design_is_refused_by_loader_and_cli(self) -> None:
        decl = _demo()
        del decl["experiment_design"]
        with self.assertRaisesRegex(DeclarationError, "experiment_design is required"):
            load_declaration(decl, base_dir=DEMO_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp.json"
            for key in ("tuning_dataset", "holdout_dataset"):
                decl[key] = str(DEMO_DIR / decl[key])
            exp.write_text(json.dumps(decl), encoding="utf-8")
            proc = _run_cli("run", "--experiment", str(exp), "--run-dir", str(Path(tmp) / "r"))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("experiment_design is required", proc.stderr)
            self.assertFalse((Path(tmp) / "r" / "events.jsonl").exists())

    def test_statement_must_name_primary_and_constrained_metrics(self) -> None:
        with self.assertRaisesRegex(DesignError, "must name the primary metric"):
            _load(_design(hypothesis__statement="The new prompt is better."))
        with self.assertRaisesRegex(DesignError, "constrained secondary metric 'latency_ms'"):
            _load(
                _design(
                    hypothesis__statement="Will increase accuracy_score by 2 without raising cost."
                )
            )

    def test_direction_must_match_primary_metric(self) -> None:
        with self.assertRaisesRegex(DesignError, "must agree"):
            _load(_design(hypothesis__expected_direction="decrease"))

    def test_treatment_and_control_must_differ(self) -> None:
        with self.assertRaisesRegex(DesignError, "must differ"):
            _load(_design(hypothesis__treatment="same", hypothesis__control="same"))

    def test_secondary_constraints_required_and_known(self) -> None:
        with self.assertRaisesRegex(DesignError, "non-empty list"):
            _load(_design(hypothesis__secondary_constraints=[]))
        bad = [{"metric": "tokens", "better": "lower", "max_relative_degradation": 0.1}]
        with self.assertRaisesRegex(DesignError, "listed in secondary_metrics"):
            _load(_design(hypothesis__secondary_constraints=bad))
        no_limit = [{"metric": "cost", "better": "lower"}]
        with self.assertRaisesRegex(DesignError, "needs max_relative_degradation"):
            _load(_design(hypothesis__secondary_constraints=no_limit))


class TestAssignment(unittest.TestCase):
    def _user_unit_experiment(self, tmp: str, unit_ids: list[str]) -> Path:
        decl = _demo()
        decl["experiment_design"]["assignment"]["unit"] = "user"
        holdout = json.loads((DEMO_DIR / "holdout.json").read_text(encoding="utf-8"))
        for case, uid in zip(holdout["cases"], unit_ids):
            case["unit_id"] = uid
        (Path(tmp) / "holdout.json").write_text(json.dumps(holdout), encoding="utf-8")
        decl["tuning_dataset"] = str(DEMO_DIR / decl["tuning_dataset"])
        decl["holdout_dataset"] = str(Path(tmp) / "holdout.json")
        exp = Path(tmp) / "exp.json"
        exp.write_text(json.dumps(decl), encoding="utf-8")
        return exp

    def test_user_unit_counts_distinct_users_not_cases(self) -> None:
        # Review finding on #464: four cases from one user are one user, not four units.
        with tempfile.TemporaryDirectory() as tmp:
            exp = self._user_unit_experiment(tmp, ["user-1"] * 4)
            proc = _run_cli("design", "--experiment", str(exp))
            self.assertEqual(proc.returncode, 2)
            out = json.loads(proc.stdout)
            self.assertEqual(out["holdout_case_count"], 4)
            self.assertEqual(out["holdout_unit_count"], 1)
            self.assertFalse(out["powered"])
            run = _run_cli("run", "--experiment", str(exp), "--run-dir", str(Path(tmp) / "r"))
            self.assertEqual(run.returncode, 2)
            self.assertIn("1 distinct users (4 cases)", run.stderr)

    def test_user_unit_needs_unit_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp = self._user_unit_experiment(tmp, [])
            proc = _run_cli("design", "--experiment", str(exp))
            self.assertEqual(proc.returncode, 2)
            self.assertIn("needs a unit_id", proc.stderr)

    def test_user_unit_with_four_users_runs_and_tests_per_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp = self._user_unit_experiment(tmp, ["u1", "u2", "u3", "u4"])
            run = _run_cli("run", "--experiment", str(exp), "--run-dir", str(Path(tmp) / "r"))
            self.assertEqual(run.returncode, 0, run.stderr)
            report = json.loads((Path(tmp) / "r" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["results_check"]["n_units"], 4)
            self.assertEqual(report["decision"], "recommend_candidate")

    def test_hash_assignment_must_be_per_user_or_session(self) -> None:
        with self.assertRaisesRegex(DesignError, "unit 'user' or 'session'"):
            _load(_design(assignment__unit="case", assignment__method="hash", assignment__salt="s"))

    def test_hash_assignment_needs_salt(self) -> None:
        with self.assertRaisesRegex(DesignError, "salt must be"):
            _load(_design(assignment__unit="user", assignment__method="hash"))

    def test_hash_design_sizes_by_smaller_arm_and_run_refuses_it(self) -> None:
        d = _design(
            assignment__unit="user",
            assignment__method="hash",
            assignment__salt="exp-1",
            assignment__treatment_share=0.2,
        )
        design = _load(d)
        n_arm = design.sample_size.required_n_per_arm
        self.assertEqual(design.sample_size.required_units, -(-n_arm * 5 // 1))
        decl = _demo()
        decl["experiment_design"] = d
        loaded = load_declaration(decl, base_dir=DEMO_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            ctl = EvalLoopController(loaded, Advisor.from_file(None), Path(tmp) / "run")
            with self.assertRaisesRegex(PreflightError, "offline paired comparisons"):
                ctl.run()

    def test_assign_arm_is_consistent_and_balanced(self) -> None:
        first = [assign_arm(f"user-{i}", "salt-a") for i in range(2000)]
        again = [assign_arm(f"user-{i}", "salt-a") for i in range(2000)]
        self.assertEqual(first, again)
        share = first.count("treatment") / len(first)
        self.assertGreater(share, 0.45)
        self.assertLess(share, 0.55)
        reshuffled = [assign_arm(f"user-{i}", "salt-b") for i in range(2000)]
        self.assertNotEqual(first, reshuffled)
        skewed = [assign_arm(f"user-{i}", "salt-a", 0.1) for i in range(2000)]
        self.assertLess(skewed.count("treatment") / 2000, 0.15)

    def test_sample_ratio_mismatch_is_flagged(self) -> None:
        self.assertFalse(sample_ratio_check(5010, 4990, 0.5)["mismatch"])
        self.assertTrue(sample_ratio_check(5600, 4400, 0.5)["mismatch"])

    def test_assign_cli_prints_arms(self) -> None:
        proc = _run_cli("assign", "--salt", "s", "--unit-id", "u1", "--unit-id", "u1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(len(out["assignments"]), 1)
        self.assertEqual(out["assignments"][0]["arm"], assign_arm("u1", "s"))


class TestSampleSize(unittest.TestCase):
    def test_continuous_formula(self) -> None:
        n = required_sample_size(
            metric_type="continuous",
            baseline_value=0.0,
            baseline_std=1.0,
            minimum_detectable_effect=0.5,
            confidence=0.95,
            power=0.8,
            llm_variance_factor=1.0,
            expected_direction="increase",
        )
        self.assertAlmostEqual(n, 62.79, places=1)

    def test_proportion_formula(self) -> None:
        n = required_sample_size(
            metric_type="proportion",
            baseline_value=0.5,
            baseline_std=None,
            minimum_detectable_effect=0.05,
            confidence=0.95,
            power=0.8,
            llm_variance_factor=1.0,
            expected_direction="increase",
        )
        self.assertEqual(int(n) + 1, 1565)

    def test_llm_variance_factor_inflates_and_defaults(self) -> None:
        base = _design(
            sample_size__metric_type="proportion",
            sample_size__baseline_value=0.5,
            sample_size__baseline_std=None,
            sample_size__minimum_detectable_effect=0.05,
            sample_size__llm_variance_factor=1.0,
        )
        plain = _load(base).sample_size.required_n_per_arm
        base["sample_size"].pop("llm_variance_factor")
        inflated = _load(base).sample_size
        self.assertEqual(inflated.llm_variance_factor, 1.5)
        self.assertGreater(inflated.required_n_per_arm, plain)
        with self.assertRaisesRegex(DesignError, "llm_variance_factor"):
            _load(_design(sample_size__llm_variance_factor=0.9))

    def test_mde_larger_than_min_gain_is_refused(self) -> None:
        with self.assertRaisesRegex(DesignError, "too small to detect"):
            _load(_design(sample_size__minimum_detectable_effect=3.0))

    def test_underpowered_holdout_is_refused_before_any_trial(self) -> None:
        decl = _demo()
        decl["experiment_design"]["sample_size"]["minimum_detectable_effect"] = 0.5
        loaded = load_declaration(decl, base_dir=DEMO_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            ctl = EvalLoopController(loaded, Advisor.from_file(None), run_dir)
            with self.assertRaisesRegex(PreflightError, "Underpowered experiment"):
                ctl.run()
            events = run_dir / "events.jsonl"
            self.assertTrue(not events.exists() or events.read_text().strip() == "")

    def test_design_cli_reports_ready(self) -> None:
        proc = _run_cli("design", "--experiment", str(DEMO_DIR / "experiment.json"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertTrue(out["ready_to_run"])
        self.assertEqual(out["experiment_design"]["sample_size"]["required_units"], 4)


class TestReadingResults(unittest.TestCase):
    SEC = {"latency_ms": 50.0, "cost": 3.0}

    def _payload(self, **ss) -> dict:
        p = _load(_design()).to_payload()
        p["sample_size"].update(ss)
        return p

    def test_sam_discordant_pairs_are_not_significant(self) -> None:
        # Review finding on #464: 100 discordant pairs, 60 treatment wins and 40 control wins.
        # The exact two-sided paired (McNemar) p value is 0.0569, so this is not a win at 95%.
        deltas = [1.0] * 60 + [-1.0] * 40 + [0.0] * 300
        rc = read_results(
            self._payload(metric_type="proportion", required_units=4),
            per_case_deltas=deltas,
            gain=0.05,
            min_gain=0.02,
            baseline_secondary=self.SEC,
            candidate_secondary=self.SEC,
        )
        self.assertEqual(rc["test"], "exact_sign_test")
        self.assertAlmostEqual(rc["p_value"], 0.05689, places=4)
        self.assertFalse(rc["statistically_significant"])
        self.assertEqual(rc["failed_check"], "not statistically significant")

    def test_sign_test_passes_a_clear_win(self) -> None:
        deltas = [1.0] * 75 + [-1.0] * 25
        rc = read_results(
            self._payload(metric_type="proportion", required_units=4),
            per_case_deltas=deltas,
            gain=0.5,
            min_gain=0.02,
            baseline_secondary=self.SEC,
            candidate_secondary=self.SEC,
        )
        self.assertTrue(rc["statistically_significant"])
        self.assertTrue(rc["hypothesis_supported"])

    def test_paired_t_uses_observed_variance(self) -> None:
        # Mean 2.5 but noisy differences: the planned baseline_std (0.8) would call this a win.
        deltas = [12.0, -7.0, 10.0, -5.0]
        rc = read_results(
            self._payload(required_units=4),
            per_case_deltas=deltas,
            gain=2.5,
            min_gain=2.0,
            baseline_secondary=self.SEC,
            candidate_secondary=self.SEC,
        )
        self.assertEqual(rc["test"], "paired_t_test")
        self.assertGreater(rc["p_value"], 0.5)
        self.assertEqual(rc["failed_check"], "not statistically significant")

    def test_t_distribution_matches_known_values(self) -> None:
        from eval_loop.design import t_critical, t_two_sided_p

        self.assertAlmostEqual(t_critical(0.95, 3), 3.182446, places=4)
        self.assertAlmostEqual(t_critical(0.95, 30), 2.042272, places=4)
        self.assertAlmostEqual(t_two_sided_p(2.0, 10), 0.073388, places=4)

    def test_significant_but_too_small_to_matter(self) -> None:
        rc = read_results(
            self._payload(required_units=4),
            per_case_deltas=[1.5 + 0.01 * (i % 3) for i in range(400)],
            gain=1.5,
            min_gain=2.0,
            baseline_secondary=self.SEC,
            candidate_secondary=self.SEC,
        )
        self.assertTrue(rc["statistically_significant"])
        self.assertFalse(rc["practically_significant"])
        self.assertEqual(rc["failed_check"], "not practically significant")

    def test_missing_per_case_scores_block_a_win(self) -> None:
        rc = read_results(
            self._payload(),
            per_case_deltas=None,
            per_case_problem="control seed 1 has no per_case scores",
            gain=10.0,
            min_gain=2.0,
            baseline_secondary=self.SEC,
            candidate_secondary=self.SEC,
        )
        self.assertFalse(rc["hypothesis_supported"])
        self.assertIn("per-case scores not reported", rc["failed_check"])

    def test_secondary_degradation_and_missing_metric_block_a_win(self) -> None:
        deltas = [10.0, 10.5, 9.5, 10.0]
        rc = read_results(
            self._payload(),
            per_case_deltas=deltas,
            gain=10.0,
            min_gain=2.0,
            baseline_secondary={"latency_ms": 50.0, "cost": 3.0},
            candidate_secondary={"latency_ms": 50.0, "cost": 3.9},
        )
        self.assertEqual(rc["failed_check"], "secondary metric degraded: cost")
        rc = read_results(
            self._payload(),
            per_case_deltas=deltas,
            gain=10.0,
            min_gain=2.0,
            baseline_secondary={"latency_ms": None, "cost": 3.0},
            candidate_secondary={"latency_ms": 40.0, "cost": 3.0},
        )
        self.assertEqual(rc["failed_check"], "secondary metric not measured: latency_ms")

    def test_controller_retains_baseline_when_secondary_metric_degrades(self) -> None:
        decl = _demo()
        # Demo candidate latency is 44 vs 50. Declaring higher-is-better makes that a 12% loss.
        decl["experiment_design"]["hypothesis"]["secondary_constraints"][0]["better"] = "higher"
        loaded = load_declaration(decl, base_dir=DEMO_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            ctl = EvalLoopController(
                loaded, Advisor.from_file(str(DEMO_DIR / "advice.json")), Path(tmp) / "run"
            )
            report = ctl.run()
            self.assertEqual(report["decision"], "retain_baseline")
            self.assertEqual(report["reason"], "secondary metric degraded: latency_ms")
            rc = report["results_check"]
            self.assertTrue(rc["statistically_significant"])
            self.assertTrue(rc["practically_significant"])
            md = (Path(tmp) / "run" / "report.md").read_text(encoding="utf-8")
            self.assertIn("## Experiment Design (declared before running)", md)
            self.assertIn("Secondary `latency_ms`: degraded", md)

    def test_changing_the_design_on_resume_is_refused(self) -> None:
        decl = _demo()
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            first = load_declaration(decl, base_dir=DEMO_DIR)
            EvalLoopController(first, Advisor.from_file(None), run_dir).run(
                stop_at="combination-plan"
            )
            decl["experiment_design"]["hypothesis"]["treatment"] = "something else"
            changed = load_declaration(decl, base_dir=DEMO_DIR)
            with self.assertRaisesRegex(DeclarationError, "experiment_design"):
                EvalLoopController(changed, Advisor.from_file(None), run_dir).run()



class TestReviewRoundTwo(unittest.TestCase):
    """Open items from grok-bot/rd-architect's review of cc94307 on #464."""

    def test_valid_hash_design_is_ready_for_live_collection(self) -> None:
        decl = _demo()
        decl["experiment_design"]["assignment"] = {
            "unit": "user",
            "method": "hash",
            "salt": "exp-1",
        }
        for key in ("tuning_dataset", "holdout_dataset"):
            decl[key] = str(DEMO_DIR / decl[key])
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp) / "exp.json"
            exp.write_text(json.dumps(decl), encoding="utf-8")
            proc = _run_cli("design", "--experiment", str(exp))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        out = json.loads(proc.stdout)
        self.assertEqual(out["mode"], "live")
        self.assertTrue(out["ready_to_run"])
        self.assertIsNone(out["powered"])
        self.assertEqual(out["required_units"], 8)
        self.assertIn("assign", out["next_step"])

    def test_offline_design_reports_mode(self) -> None:
        proc = _run_cli("design", "--experiment", str(DEMO_DIR / "experiment.json"))
        self.assertEqual(json.loads(proc.stdout)["mode"], "offline")

    def test_proportion_records_no_interval_that_could_contradict_the_sign_test(self) -> None:
        payload = _load(_design()).to_payload()
        payload["sample_size"].update({"metric_type": "proportion", "required_units": 4})
        rc = read_results(
            payload,
            per_case_deltas=[1.0] * 60 + [-1.0] * 40 + [0.0] * 300,
            gain=0.05,
            min_gain=0.02,
            baseline_secondary={"latency_ms": 50.0, "cost": 3.0},
            candidate_secondary={"latency_ms": 50.0, "cost": 3.0},
        )
        self.assertIsNone(rc["confidence_interval"])
        self.assertIsNone(rc["confidence_interval_method"])
        self.assertEqual((rc["wins"], rc["losses"]), (60, 40))

    def test_t_critical_handles_extreme_confidence(self) -> None:
        from eval_loop.design import t_critical

        self.assertAlmostEqual(t_critical(0.9999, 1), 6366.197671, delta=0.01)

    def test_unit_id_with_surrounding_whitespace_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            exp = TestAssignment()._user_unit_experiment(tmp, ["u1", "u1 ", "u2", "u3"])
            proc = _run_cli("design", "--experiment", str(exp))
        self.assertEqual(proc.returncode, 2)
        self.assertIn("whitespace", proc.stderr)

    def test_records_use_schema_version_2(self) -> None:
        first = (DEMO_DIR / "expected-normalized.jsonl").read_text(encoding="utf-8").splitlines()[0]
        self.assertEqual(json.loads(first)["schema_version"], "2.0")


if __name__ == "__main__":
    unittest.main()
