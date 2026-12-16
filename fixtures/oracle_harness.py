"""Deterministic synthetic oracle harness for offline evaluation loop testing.

Usable both as:
  1. Command: python fixtures/oracle_harness.py <scenario.json>  (stdin JSON -> stdout JSON)
  2. Python function: fixtures.oracle_harness:evaluate
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

_ACTIVE_SCENARIO: dict[str, Any] | None = None
CALL_LOG: list[dict[str, Any]] = []


def canonical_config_key(config: dict[str, Any]) -> str:
    """Return canonical compact JSON string for a config dict."""
    return json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def load_scenario(path_or_dict: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Load scenario data from a JSON file path or return a copy of a dict."""
    if isinstance(path_or_dict, dict):
        return copy.deepcopy(path_or_dict)
    p = Path(path_or_dict)
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_scenario(path_or_dict: str | Path | dict[str, Any] | None) -> None:
    """Set the active scenario for in-process Python calls."""
    global _ACTIVE_SCENARIO
    _ACTIVE_SCENARIO = None if path_or_dict is None else load_scenario(path_or_dict)


def clear_call_log() -> None:
    """Clear the recorded in-process call log."""
    CALL_LOG.clear()


@contextlib.contextmanager
def use_scenario(path_or_dict: str | Path | dict[str, Any]) -> Iterator[list[dict[str, Any]]]:
    """Context manager that activates a scenario and resets CALL_LOG."""
    global _ACTIVE_SCENARIO
    prev = _ACTIVE_SCENARIO
    _ACTIVE_SCENARIO = load_scenario(path_or_dict)
    CALL_LOG.clear()
    try:
        yield CALL_LOG
    finally:
        _ACTIVE_SCENARIO = prev


def _merge_entry(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key in ("primary", "cost", "error"):
        if key in override:
            out[key] = override[key]
    for dict_key in ("secondary", "guardrails"):
        if dict_key in override:
            merged = dict(out.get(dict_key, {}))
            merged.update(override[dict_key])
            out[dict_key] = merged
    return out


def evaluate_with_scenario(request: dict[str, Any], scenario: dict[str, Any]) -> dict[str, Any]:
    """Deterministically evaluate a request dict against a loaded scenario."""
    config = request["config"]
    seed = int(request["seed"])
    stage = str(request.get("stage", "tuning"))
    cfg_key = canonical_config_key(config)

    # Check top-level injected errors list.
    for err in scenario.get("errors", []):
        err_stage = err.get("stage")
        err_cfg = err.get("config")
        err_seed = err.get("seed")
        if err_stage is not None and err_stage != stage:
            continue
        if err_cfg is not None:
            expected_key = (
                canonical_config_key(err_cfg) if isinstance(err_cfg, dict) else str(err_cfg)
            )
            if expected_key != cfg_key:
                continue
        if err_seed is not None and int(err_seed) != seed:
            continue
        raise RuntimeError(str(err.get("message", "Injected oracle harness error")))

    # Resolve defaults and table (with optional stage-specific override).
    result: dict[str, Any] = {
        "primary": 0.0,
        "secondary": {},
        "guardrails": {},
        "cost": 1.0,
    }
    if "default" in scenario:
        result = _merge_entry(result, scenario["default"])

    stages = scenario.get("stages", {})
    stage_block = stages.get(stage, {}) if isinstance(stages, dict) else {}
    if "default" in stage_block:
        result = _merge_entry(result, stage_block["default"])

    # Top-level table lookup, then stage-specific table lookup.
    for tbl in (scenario.get("table", {}), stage_block.get("table", {})):
        if not isinstance(tbl, dict):
            continue
        entry = tbl.get(cfg_key)
        if entry is None:
            # Also allow non-compact keys by canonicalizing table keys lazily.
            for raw_k, raw_v in tbl.items():
                try:
                    parsed = json.loads(raw_k)
                    if isinstance(parsed, dict) and canonical_config_key(parsed) == cfg_key:
                        entry = raw_v
                        break
                except (json.JSONDecodeError, TypeError):
                    continue
        if entry is not None:
            result = _merge_entry(result, entry)
            per_seed = entry.get("per_seed", {})
            if isinstance(per_seed, dict) and str(seed) in per_seed:
                result = _merge_entry(result, per_seed[str(seed)])

    if "error" in result and result["error"]:
        raise RuntimeError(str(result["error"]))

    output = {
        "primary": result["primary"],
        "secondary": result.get("secondary", {}),
        "guardrails": result.get("guardrails", {}),
        "cost": result.get("cost", 0.0),
    }
    if scenario.get("emit_per_case"):
        output["per_case"] = _synthetic_per_case(request, float(result["primary"]))
    return output


def _synthetic_per_case(request: dict[str, Any], primary: float) -> dict[str, float]:
    """Spread the primary score over the dataset's cases with fixed offsets that sum to zero.

    The offsets depend only on case order, so paired per-case differences equal the
    difference in primary scores. That keeps the demo deterministic across hosts.
    """
    path = Path(request["dataset"]["path"])
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = raw["cases"] if isinstance(raw, dict) else raw
    ids = [c["id"] for c in cases]
    mid = (len(ids) - 1) / 2.0
    return {cid: primary + 0.25 * (i - mid) for i, cid in enumerate(ids)}


def evaluate(request: dict[str, Any]) -> dict[str, Any]:
    """In-process Python adapter entry point: fixtures.oracle_harness:evaluate."""
    CALL_LOG.append(copy.deepcopy(request))
    scenario = _ACTIVE_SCENARIO
    if scenario is None:
        env_path = os.environ.get("EVAL_LOOP_ORACLE_SCENARIO")
        if env_path:
            scenario = load_scenario(env_path)
        else:
            raise RuntimeError(
                "No oracle scenario configured. Call set_scenario/use_scenario or set "
                "EVAL_LOOP_ORACLE_SCENARIO."
            )
    return evaluate_with_scenario(request, scenario)


_DEMO_SCENARIO_CACHE: dict[str, Any] | None = None


def evaluate_demo(request: dict[str, Any]) -> dict[str, Any]:
    """In-process Python adapter entry point for the shipped demo: fixtures.oracle_harness:evaluate_demo."""
    global _DEMO_SCENARIO_CACHE
    if _DEMO_SCENARIO_CACHE is None:
        demo_oracle = Path(__file__).resolve().parent / "demo" / "oracle.json"
        _DEMO_SCENARIO_CACHE = load_scenario(demo_oracle)
    return evaluate_with_scenario(request, _DEMO_SCENARIO_CACHE)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: python fixtures/oracle_harness.py <scenario.json>."""
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print("Usage: python fixtures/oracle_harness.py <scenario.json>", file=sys.stderr)
        return 2
    scenario = load_scenario(args[0])
    raw_in = sys.stdin.read()
    request = json.loads(raw_in)
    try:
        output = evaluate_with_scenario(request, scenario)
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    sys.stdout.write(json.dumps(output, sort_keys=True, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
