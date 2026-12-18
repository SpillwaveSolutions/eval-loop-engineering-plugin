"""Tests for M1, M2, M3, L1, L2, L3, and L4 review fixes."""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import eval_loop
from eval_loop.advisor import Advisor
from tests.legacy import load_declaration
from eval_loop.controller import (
    DeclarationError,
    EvalLoopController,
    _load_dataset_manifest,
)
from eval_loop.harness import HarnessAdapter, HarnessError
from eval_loop.record import normalize_events, read_events
from eval_loop.rules import (
    ShortlistEntry,
    canonical_json,
    generate_combination_tuples,
)
from fixtures import oracle_harness

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PLUGIN_ROOT / "fixtures" / "datasets"


class TestReviewFixes(unittest.TestCase):
    """Verify M1-M3 and L1-L4 fixes."""

    def test_m1_resume_after_baseline_error_reproduces_report_without_keyerror(self) -> None:
        def failing_baseline(req: dict) -> dict:
            raise RuntimeError("baseline crashed")

        decl = load_declaration(
            {
                "experiment_id": "baseline-err-resume",
                "primary_metric": {"name": "score", "direction": "maximize"},
                "min_gain": 2.0,
                "guardrails": {"error_rate": {"min": 0.0, "max": 0.05}},
                "seeds": [1, 2, 3],
                "baseline_config": {"A": "A0"},
                "levers": [
                    {"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "h"}
                ],
                "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                "harness": {
                    "python": "fixtures.oracle_harness:evaluate",
                    "cost_bound_per_repeat": 1.5,
                },
                "scorer_revision": "scorer-v1",
                "harness_revision": "oracle-v1",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_base_err"
            ctrl1 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl1.harness._callable = failing_baseline  # type: ignore[attr-defined]
            rep1 = ctrl1.run()
            self.assertEqual(rep1["decision"], "stopped_baseline_failure")
            self.assertEqual(rep1["reason"], "baseline harness error")
            events_before = read_events(run_dir / "events.jsonl")

            # Rerun on the finished run directory must not raise KeyError and must reproduce report.
            ctrl2 = EvalLoopController(decl, Advisor(mode="unavailable"), run_dir)
            ctrl2.harness._callable = failing_baseline  # type: ignore[attr-defined]
            rep2 = ctrl2.run()
            self.assertEqual(rep2["decision"], "stopped_baseline_failure")
            self.assertEqual(rep2["reason"], "baseline harness error")
            events_after = read_events(run_dir / "events.jsonl")
            self.assertEqual(len(events_before), len(events_after))

    def test_m2_manifest_inline_content_always_hashes_and_checks_supplied_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_manifest = Path(tmp) / "bad_manifest.json"
            bad_manifest.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "id": "c1",
                                "content": "actual inline content",
                                "sha256": "0" * 64,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(DeclarationError):
                _load_dataset_manifest(str(bad_manifest))

            # Matching sha256 with inline content succeeds.
            from eval_loop.record import sha256_text

            good_manifest = Path(tmp) / "good_manifest.json"
            good_manifest.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "id": "c1",
                                "content": "actual inline content",
                                "sha256": sha256_text("actual inline content"),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            entries, _ = _load_dataset_manifest(str(good_manifest))
            self.assertEqual(entries[0][1], sha256_text("actual inline content"))

    def test_m3_lazy_combination_tuples_15_levers_fast_and_matches_bruteforce(self) -> None:
        # 1. Verify exact match against brute-force order on a small 3-lever case.
        small_levers = ["A", "B", "C"]
        small_baseline = {"A": "A0", "B": "B0", "C": "C0"}
        small_shortlists: dict[str, list[ShortlistEntry]] = {}
        for name in small_levers:
            small_shortlists[name] = [
                ShortlistEntry(
                    rank=r,
                    value=f"{name}{r}" if r < 3 else f"{name}0",
                    mean_primary=110.0 - r,
                    oriented_mean_primary=110.0 - r,
                    trial_ordinal=r,
                    source_id=f"lever:{name}:t{r}" if r < 3 else "baseline",
                    is_baseline=(r == 3),
                    scores_by_seed={1: 110.0 - r},
                    guardrails_by_seed={1: {}},
                )
                for r in (1, 2, 3)
            ]

        # Brute-force reference
        lists_in_order = [small_shortlists[n] for n in small_levers]
        bf = []
        for combo in itertools.product(*lists_in_order):
            cfg = dict(small_baseline)
            rt = tuple(e.rank for e in combo)
            for n, e in zip(small_levers, combo):
                cfg[n] = e.value
            bf.append((sum(rt), rt, cfg))
        bf.sort(key=lambda x: (x[0], x[1]))
        bf_filtered = []
        seen = {canonical_json(small_baseline)}
        for rsum, rt, cfg in bf:
            k = canonical_json(cfg)
            if k not in seen:
                seen.add(k)
                bf_filtered.append((rsum, rt, cfg))

        lazy_all = generate_combination_tuples(small_shortlists, small_levers, small_baseline)
        self.assertEqual(
            [(c.rank_sum, c.rank_tuple, c.config) for c in lazy_all],
            bf_filtered,
        )
        lazy_top10 = generate_combination_tuples(
            small_shortlists, small_levers, small_baseline, limit=10
        )
        self.assertEqual(
            [(c.rank_sum, c.rank_tuple, c.config) for c in lazy_top10],
            bf_filtered[:10],
        )

        # 2. 15 levers with shortlists of 3 (3^15 = 14,348,907) and limit=10 returns quickly.
        big_levers = [f"L{i}" for i in range(15)]
        big_baseline = {name: f"{name}_0" for name in big_levers}
        big_shortlists = {
            name: [
                ShortlistEntry(
                    rank=r,
                    value=f"{name}_{r}",
                    mean_primary=100.0 + (4 - r),
                    oriented_mean_primary=100.0 + (4 - r),
                    trial_ordinal=r,
                    source_id=f"lever:{name}:t{r}",
                    is_baseline=False,
                    scores_by_seed={1: 100.0},
                    guardrails_by_seed={1: {}},
                )
                for r in (1, 2, 3)
            ]
            for name in big_levers
        }
        t0 = time.monotonic()
        top10 = generate_combination_tuples(big_shortlists, big_levers, big_baseline, limit=10)
        elapsed = time.monotonic() - t0
        self.assertEqual(len(top10), 10)
        self.assertLess(elapsed, 1.0)
        self.assertEqual(top10[0].rank_tuple, (1,) * 15)
        self.assertEqual(top10[0].rank_sum, 15)
        # Next 9 tuples have rank_sum 16 in lexicographic order: (1,...,1,2), (1,...,2,1), ...
        for idx in range(1, 10):
            self.assertEqual(top10[idx].rank_sum, 16)
            self.assertGreater(top10[idx].rank_tuple, top10[idx - 1].rank_tuple)

    def test_l1_normalize_strips_volatile_keys_only_at_top_level(self) -> None:
        raw_events = [
            {
                "schema_version": "1.0",
                "run_id": "abc-123",
                "seq": 1,
                "type": "result",
                "time": "2026-12-09T00:00:00Z",
                "host": "dev-box",
                "hostname": "dev-box.local",
                "host_info": {"os": "linux"},
                "config": {
                    "host": "us-east-1",
                    "time": 30,
                    "run_id": "nested-run-param",
                    "hostname": "api.example.com",
                    "host_info": "keep-me",
                },
            }
        ]
        norm = normalize_events(raw_events)
        ev = norm[0]
        for k in ("run_id", "time", "host", "hostname", "host_info"):
            self.assertNotIn(k, ev)
        self.assertEqual(
            ev["config"],
            {
                "host": "us-east-1",
                "time": 30,
                "run_id": "nested-run-param",
                "hostname": "api.example.com",
                "host_info": "keep-me",
            },
        )

    def test_l2_resume_winner_matches_fresh_winner_at_freeze(self) -> None:
        # Baseline A0=100, min_gain=2.
        # A1=105 promotes (incumbent=A1, eligible).
        # A2=106 is eligible vs baseline 100 (gain=6 >= 2) so it ranks #1 on the shortlist,
        # but does NOT promote vs incumbent A1=105 (gain=1 < 2), so loop_stop incumbent is A1!
        # Combination loop stops via max_total_trials=2 without promoting, so freeze uses best_lever_winner.
        scenario = {
            "default": {"primary": 100.0, "guardrails": {"error_rate": 0.01}, "cost": 1.0},
            "table": {
                '{"A":"A0"}': {"primary": 100.0},
                '{"A":"A1"}': {"primary": 105.0},
                '{"A":"A2"}': {"primary": 106.0},
            },
        }
        decl = load_declaration(
            {
                "experiment_id": "l2-resume-winner",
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
                        "hypothesis": "A1 promotes, A2 is higher-scoring non-promoted runner-up.",
                    }
                ],
                "shortlist_k": 2,
                "loop_cap": 2,
                "combination_cap": 2,
                "max_total_trials": 2,
                "miss_threshold": 3,
                "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                "harness": {"python": "fixtures.oracle_harness:evaluate"},
                "scorer_revision": "scorer-v1",
                "harness_revision": "oracle-v1",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            fresh_dir = Path(tmp) / "fresh"
            with oracle_harness.use_scenario(scenario):
                fresh_report = EvalLoopController(decl, Advisor(mode="unavailable"), fresh_dir).run()

            fresh_events = read_events(fresh_dir / "events.jsonl")
            # Confirm shortlist rank 1 is A2 while fresh tuning_winner is promoted incumbent A1.
            sl = next(e for e in fresh_events if e["type"] == "shortlist")
            self.assertEqual(sl["entries"][0]["value"], "A2")
            self.assertEqual(fresh_report["freeze"]["tuning_winner"]["config"], {"A": "A1"})
            self.assertEqual(fresh_report["freeze"]["tuning_winner"]["source_trial_id"], "lever:A:t1")

            # Simulate resume right after lever:A loop_stop (before combination/freeze).
            stop_idx = next(
                i
                for i, e in enumerate(fresh_events)
                if e["type"] == "loop_stop" and e["loop_id"] == "lever:A"
            )
            resume_dir = Path(tmp) / "resumed"
            resume_dir.mkdir(parents=True, exist_ok=True)
            with (resume_dir / "events.jsonl").open("w", encoding="utf-8") as f:
                for ev in fresh_events[: stop_idx + 1]:
                    f.write(json.dumps(ev, sort_keys=True) + "\n")

            with oracle_harness.use_scenario(scenario):
                resumed_report = EvalLoopController(
                    decl, Advisor(mode="unavailable"), resume_dir
                ).run()

            self.assertEqual(
                resumed_report["freeze"]["tuning_winner"],
                fresh_report["freeze"]["tuning_winner"],
            )

    def test_l3_harness_timeout_seconds_validation_and_timeout_error(self) -> None:
        # Invalid timeout_seconds rejected by load_declaration.
        with self.assertRaises(DeclarationError):
            load_declaration(
                {
                    "experiment_id": "bad-timeout",
                    "primary_metric": {"name": "score", "direction": "maximize"},
                    "min_gain": 2.0,
                    "seeds": [1, 2, 3],
                    "baseline_config": {"A": "A0"},
                    "levers": [
                        {"name": "A", "baseline": "A0", "candidates": ["A1"], "hypothesis": "h"}
                    ],
                    "tuning_dataset": str(DATASETS_DIR / "tuning.json"),
                    "holdout_dataset": str(DATASETS_DIR / "holdout.json"),
                    "harness": {
                        "command": ["{python}", "-c", "print('{}')"],
                        "timeout_seconds": 0,
                    },
                    "scorer_revision": "scorer-v1",
                    "harness_revision": "oracle-v1",
                }
            )

        # Slow command harness raises HarnessError when timeout_seconds expires.
        adapter = HarnessAdapter(
            {
                "command": [sys.executable, "-c", "import time; time.sleep(5)"],
                "timeout_seconds": 0.1,
            },
            declared_guardrails=[],
            declared_secondary=[],
        )
        with self.assertRaises(HarnessError) as ctx:
            adapter.invoke_repeat(
                config={"A": "A0"},
                dataset_path="tuning.json",
                dataset_digest="abc",
                seed=1,
                stage="tuning",
            )
        self.assertIn("timed out", str(ctx.exception).lower())

    def test_l4_package_version_matches_manifests(self) -> None:
        self.assertEqual(eval_loop.__version__, "0.2.0")


if __name__ == "__main__":
    unittest.main()
