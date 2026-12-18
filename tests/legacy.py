"""Loader for the pre-0.2.0 mechanics tests.

These tests exercise lever loops, budgets, resume, and holdout integrity on tiny
synthetic datasets that predate the required ``experiment_design`` block. They load
declarations with ``_require_design_test_only=False``. The CLI, the demo, and every production
path always require the design; ``tests/test_experiment_design.py`` covers that.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eval_loop.controller import ExperimentDeclaration
from eval_loop.controller import load_declaration as _load_declaration


def load_declaration(
    data: dict[str, Any],
    base_dir: Path | None = None,
    run_dir: str | Path | None = None,
) -> ExperimentDeclaration:
    return _load_declaration(data, base_dir=base_dir, run_dir=run_dir, _require_design_test_only=False)


def with_design(decl: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a legacy declaration with a minimal valid experiment design.

    Used by the CLI tests, which always require the design. The design is powered for
    two holdout cases and constrains only cost, so it does not change their outcomes.
    """
    out = dict(decl)
    pm = out["primary_metric"]
    out["experiment_design"] = {
        "hypothesis": {
            "statement": (
                f"The candidate will {'increase' if pm['direction'] == 'maximize' else 'decrease'} "
                f"{pm['name']} by at least min_gain without raising cost more than 1000x."
            ),
            "treatment": "frozen candidate",
            "control": "baseline_config",
            "expected_direction": "increase" if pm["direction"] == "maximize" else "decrease",
            "secondary_constraints": [
                {"metric": "cost", "better": "lower", "max_relative_degradation": 1000.0}
            ],
        },
        "assignment": {"unit": "case", "method": "paired"},
        "sample_size": {
            "metric_type": "continuous",
            "baseline_value": 0.0,
            "baseline_std": 0.01,
            "minimum_detectable_effect": float(out["min_gain"]),
            "confidence": 0.95,
            "power": 0.8,
        },
    }
    return out
