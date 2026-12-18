"""Shared evaluation loop controller (SPEC §§1–5).

The controller alone invokes the harness, validates results, computes decisions,
maintains counters, enforces budgets and holdout integrity, and appends to the record.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .advisor import (
    Advisor,
    DeclarationError,
    ReplanScopeError,
    validate_combination_replan,
    validate_lever_replan,
)
from .design import DesignError, ExperimentDesign, load_design, mean_secondary, read_results
from .filelock import lock_kind, locked_file
from .harness import HarnessAdapter, HarnessError, RepeatResult
from .record import EventStore, sha256_canonical, sha256_text, utc_now_iso
from .report import generate_report_files
from .rules import (
    MAX_EXCLUSION_COUNT_STEPS,
    CombinationCandidate,
    ShortlistCandidate,
    ShortlistEntry,
    build_combination_candidate,
    canonical_json,
    check_guardrails_all_repeats,
    compute_gain_and_spread,
    compute_lever_influence,
    count_combination_search_space,
    count_excluded_combination_tuples,
    evaluate_comparison,
    generate_combination_tuples,
    is_excluded_config,
    is_finite_number,
    iter_planned_combination_tuples,
    oriented_delta,
    oriented_mean,
    paired_deltas,
    rank_shortlist,
    select_influential_levers,
    within_cost_limit,
)

CONTROLLER_VERSION = "1.0.0"

_DECLARATION_DIGEST_KEYS = (
    "experiment_id",
    "scorer_revision",
    "harness_revision",
    "primary_metric",
    "min_gain",
    "guardrails",
    "secondary_metrics",
    "seeds",
    "repeat_count",
    "deterministic",
    "baseline_config",
    "levers",
    "shortlist_k",
    "loop_cap",
    "combination_cap",
    "combination_min_influence_share",
    "miss_threshold",
    "max_total_trials",
    "cost_ceiling",
    "eval_cost_bound",
    "tuning_digest",
    "holdout_digest",
    "holdout_history_path",
    "harness",
    "experiment_design",
)


class PreflightError(Exception):
    """Raised when dataset preflight checks fail (CLI exit code 2)."""


class HoldoutAlreadyOpenedError(Exception):
    """Raised if any tuning call is attempted after the holdout has been opened."""


class HoldoutIntegrityError(Exception):
    """Raised when the holdout dataset digest does not match the pinned preflight digest."""


@dataclass(frozen=True)
class LeverSpec:
    name: str
    baseline: Any
    candidates: list[Any]
    hypothesis: str


@dataclass(frozen=True)
class ExperimentDeclaration:
    experiment_id: str
    primary_metric_name: str
    direction: str
    min_gain: float
    guardrails: dict[str, dict[str, float | None]]
    secondary_metrics: list[str]
    seeds: list[int]
    deterministic: bool
    baseline_config: dict[str, Any]
    levers: list[LeverSpec]
    shortlist_k: int
    loop_cap: int
    combination_cap: int
    miss_threshold: int
    max_total_trials: int
    cost_ceiling: float | None
    tuning_dataset_path: str
    holdout_dataset_path: str
    holdout_history_path: str | None
    harness_spec: dict[str, Any]
    scorer_revision: str
    harness_revision: str
    combination_min_influence_share: float = 0.25
    design: ExperimentDesign | None = None


@dataclass
class Measurement:
    source_id: str
    config: dict[str, Any]
    scores_by_seed: dict[int, float]
    secondary_by_seed: dict[int, dict[str, float]]
    guardrails_by_seed: dict[int, dict[str, float]]
    guardrails_passed: bool
    guardrail_failures: dict[int, list[str]]
    mean_primary: float
    oriented_mean_primary: float
    cost: float
    trial_ordinal: int = 0
    per_case_by_seed: dict[int, dict[str, float] | None] = field(default_factory=dict)


def _resolve_path(raw: str, base_dir: Path | None) -> str:
    p = Path(raw)
    if p.is_absolute() or base_dir is None:
        return str(p)
    return str((base_dir / p).resolve())


def _validate_holdout_history_path(
    history_path: str | Path,
    tuning_path: str | Path,
    holdout_path: str | Path,
    run_dir: str | Path | None = None,
) -> None:
    """Reject a holdout history path that collides with datasets or run_dir."""
    resolved_hist = Path(history_path).resolve()
    if resolved_hist == Path(tuning_path).resolve():
        raise DeclarationError("holdout_history_path cannot resolve to tuning_dataset")
    if resolved_hist == Path(holdout_path).resolve():
        raise DeclarationError("holdout_history_path cannot resolve to holdout_dataset")
    if run_dir is not None:
        resolved_rd = Path(run_dir).resolve()
        if resolved_hist == resolved_rd or resolved_rd in resolved_hist.parents:
            raise DeclarationError("holdout_history_path cannot resolve inside run_dir")


def load_declaration(
    data: dict[str, Any],
    base_dir: Path | None = None,
    run_dir: str | Path | None = None,
    *,
    _require_design_test_only: bool = True,
) -> ExperimentDeclaration:
    """Validate and parse an experiment declaration dict.

    ``experiment_design`` (hypothesis, assignment, sample size) is required. The private
    ``_require_design_test_only=False`` exists only for the pre-0.2.0 mechanics tests in
    ``tests/legacy.py``; the CLI, the demo and ``load_declaration_file`` never pass it.
    """
    if not isinstance(data, dict):
        raise DeclarationError("Experiment declaration must be a JSON object")

    pm = data.get("primary_metric")
    if not isinstance(pm, dict):
        raise DeclarationError("primary_metric must be an object with 'name' and 'direction'")
    pm_name = pm.get("name")
    direction = pm.get("direction")
    if not isinstance(pm_name, str) or not pm_name.strip():
        raise DeclarationError("primary_metric.name must be a non-empty string")
    if direction not in ("maximize", "minimize"):
        raise DeclarationError("primary_metric.direction must be 'maximize' or 'minimize'")

    min_gain = data.get("min_gain")
    if not is_finite_number(min_gain) or float(min_gain) <= 0:
        raise DeclarationError("min_gain must be a positive finite number")
    min_gain_f = float(min_gain)

    guardrails_raw = data.get("guardrails", {})
    if not isinstance(guardrails_raw, dict):
        raise DeclarationError("guardrails must be an object mapping name -> {min, max}")
    guardrails: dict[str, dict[str, float | None]] = {}
    for g_name, bounds in guardrails_raw.items():
        if not isinstance(g_name, str) or not g_name.strip():
            raise DeclarationError("guardrail names must be non-empty strings")
        if not isinstance(bounds, dict):
            raise DeclarationError(f"guardrail {g_name!r} bounds must be an object")
        lo = bounds.get("min")
        hi = bounds.get("max")
        if lo is not None and not is_finite_number(lo):
            raise DeclarationError(f"guardrail {g_name!r} min must be a finite number")
        if hi is not None and not is_finite_number(hi):
            raise DeclarationError(f"guardrail {g_name!r} max must be a finite number")
        if lo is not None and hi is not None and float(lo) > float(hi):
            raise DeclarationError(f"guardrail {g_name!r} min cannot exceed max")
        guardrails[g_name] = {
            "min": float(lo) if lo is not None else None,
            "max": float(hi) if hi is not None else None,
        }

    secondary_raw = data.get("secondary_metrics", [])
    if not isinstance(secondary_raw, list) or not all(isinstance(x, str) for x in secondary_raw):
        raise DeclarationError("secondary_metrics must be a list of strings")

    deterministic = bool(data.get("deterministic", False))
    seeds_raw = data.get("seeds", [1, 2, 3])
    if (
        not isinstance(seeds_raw, list)
        or not seeds_raw
        or not all(isinstance(s, int) and not isinstance(s, bool) for s in seeds_raw)
    ):
        raise DeclarationError("seeds must be a non-empty list of integers")
    if len(set(seeds_raw)) != len(seeds_raw):
        raise DeclarationError("seeds must be distinct integers")
    if len(seeds_raw) == 1 and not deterministic:
        raise DeclarationError(
            "Single-seed runs are only allowed when 'deterministic': true is declared"
        )

    baseline_config = data.get("baseline_config")
    if not isinstance(baseline_config, dict):
        raise DeclarationError("baseline_config must be an object")

    levers_raw = data.get("levers")
    if not isinstance(levers_raw, list) or not levers_raw:
        raise DeclarationError("levers must be a non-empty list")
    levers: list[LeverSpec] = []
    seen_lever_names: set[str] = set()
    for lev in levers_raw:
        if not isinstance(lev, dict):
            raise DeclarationError("Each lever entry must be an object")
        name = lev.get("name")
        if not isinstance(name, str) or not name.strip():
            raise DeclarationError("Lever name must be a non-empty string")
        if name in seen_lever_names:
            raise DeclarationError(f"Duplicate lever name: {name!r}")
        seen_lever_names.add(name)
        if "baseline" not in lev:
            raise DeclarationError(f"Lever {name!r} missing 'baseline'")
        if name not in baseline_config:
            raise DeclarationError(f"Lever {name!r} missing from baseline_config")
        if canonical_json(baseline_config[name]) != canonical_json(lev["baseline"]):
            raise DeclarationError(
                f"Lever {name!r} baseline value disagrees with baseline_config"
            )
        cands = lev.get("candidates")
        if not isinstance(cands, list):
            raise DeclarationError(f"Lever {name!r} candidates must be a list")
        cand_keys = [canonical_json(c) for c in cands]
        if len(set(cand_keys)) != len(cand_keys):
            raise DeclarationError(f"Lever {name!r} candidates must be distinct")
        hyp = lev.get("hypothesis", "")
        if not isinstance(hyp, str):
            raise DeclarationError(f"Lever {name!r} hypothesis must be a string")
        levers.append(
            LeverSpec(name=name, baseline=lev["baseline"], candidates=list(cands), hypothesis=hyp)
        )

    shortlist_k = data.get("shortlist_k", 3)
    if shortlist_k not in (2, 3) or isinstance(shortlist_k, bool):
        raise DeclarationError("shortlist_k must be 2 or 3")

    def _pos_int(field: str, default: int) -> int:
        val = data.get(field, default)
        if isinstance(val, bool) or not isinstance(val, int) or val <= 0:
            raise DeclarationError(f"{field} must be a positive integer")
        return val

    loop_cap = _pos_int("loop_cap", 10)
    combination_cap = _pos_int("combination_cap", 10)
    raw_min_share = data.get("combination_min_influence_share", 0.25)
    if raw_min_share is None:
        raw_min_share = 0.25
    if (
        not is_finite_number(raw_min_share)
        or float(raw_min_share) < 0.0
        or float(raw_min_share) >= 1.0
    ):
        raise DeclarationError(
            "combination_min_influence_share must be a finite number with 0 <= x < 1"
        )
    combination_min_influence_share = float(raw_min_share)
    miss_threshold = _pos_int("miss_threshold", 3)
    default_total = loop_cap * len(levers) + combination_cap
    if "max_total_trials" in data and data["max_total_trials"] is not None:
        max_total_trials = _pos_int("max_total_trials", default_total)
    else:
        max_total_trials = default_total

    cost_ceiling: float | None = None
    if "cost_ceiling" in data and data["cost_ceiling"] is not None:
        cc = data["cost_ceiling"]
        if not is_finite_number(cc) or float(cc) <= 0:
            raise DeclarationError("cost_ceiling must be a positive finite number")
        cost_ceiling = float(cc)

    for req_str in ("tuning_dataset", "holdout_dataset", "scorer_revision", "harness_revision"):
        val = data.get(req_str)
        if not isinstance(val, str) or not val.strip():
            raise DeclarationError(f"{req_str} must be a non-empty string")

    harness_spec = data.get("harness")
    if not isinstance(harness_spec, dict):
        raise DeclarationError("harness must be an object")
    if "timeout_seconds" in harness_spec and harness_spec["timeout_seconds"] is not None:
        ts = harness_spec["timeout_seconds"]
        if not is_finite_number(ts) or float(ts) <= 0:
            raise DeclarationError("harness.timeout_seconds must be a positive finite number")
    if cost_ceiling is not None and (
        harness_spec.get("cost_bound_per_eval") is None
        and harness_spec.get("cost_bound_per_repeat") is None
    ):
        raise DeclarationError(
            "cost_ceiling requires harness 'cost_bound_per_repeat' or 'cost_bound_per_eval'"
        )

    tuning_path = _resolve_path(data["tuning_dataset"], base_dir)
    holdout_path = _resolve_path(data["holdout_dataset"], base_dir)
    history_raw = data.get("holdout_history_path")
    if history_raw is not None:
        if not isinstance(history_raw, str) or not history_raw.strip():
            raise DeclarationError("holdout_history_path must be a non-empty string")
        history_path: str | None = _resolve_path(history_raw, base_dir)
        _validate_holdout_history_path(
            history_path,
            tuning_path,
            holdout_path,
            run_dir=run_dir,
        )
    else:
        history_path = None

    design: ExperimentDesign | None = None
    if _require_design_test_only or data.get("experiment_design") is not None:
        try:
            design = load_design(
                data.get("experiment_design"),
                primary_metric_name=pm_name,
                primary_direction=direction,
                min_gain=min_gain_f,
                secondary_metrics=list(secondary_raw),
            )
        except DesignError as exc:
            raise DeclarationError(str(exc)) from exc

    return ExperimentDeclaration(
        experiment_id=str(data.get("experiment_id", "eval-loop-experiment")),
        primary_metric_name=pm_name,
        direction=direction,
        min_gain=min_gain_f,
        guardrails=guardrails,
        secondary_metrics=list(secondary_raw),
        seeds=list(seeds_raw),
        deterministic=deterministic,
        baseline_config=dict(baseline_config),
        levers=levers,
        shortlist_k=shortlist_k,
        loop_cap=loop_cap,
        combination_cap=combination_cap,
        combination_min_influence_share=combination_min_influence_share,
        miss_threshold=miss_threshold,
        max_total_trials=max_total_trials,
        cost_ceiling=cost_ceiling,
        tuning_dataset_path=tuning_path,
        holdout_dataset_path=holdout_path,
        holdout_history_path=history_path,
        harness_spec=dict(harness_spec),
        scorer_revision=data["scorer_revision"],
        harness_revision=data["harness_revision"],
        design=design,
    )


def load_declaration_file(
    path: str | Path,
    run_dir: str | Path | None = None,
) -> ExperimentDeclaration:
    """Read and validate an experiment declaration JSON file."""
    p = Path(path)
    if not p.exists():
        raise DeclarationError(f"Experiment file not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise DeclarationError(f"Invalid JSON in experiment file {p}: {exc}") from exc
    return load_declaration(raw, base_dir=p.parent, run_dir=run_dir)


def _load_dataset_manifest(path: str) -> tuple[list[tuple[str, str]], str]:
    """Load a dataset manifest and return ([(case_id, content_hash), ...], dataset_digest)."""
    p = Path(path)
    if not p.exists():
        raise PreflightError(f"Dataset manifest not found: {p}")
    try:
        with p.open("r", encoding="utf-8") as f:
            raw = json.load(f)
    except json.JSONDecodeError as exc:
        raise PreflightError(f"Invalid JSON in dataset manifest {p}: {exc}") from exc

    if isinstance(raw, dict) and "cases" in raw:
        cases = raw["cases"]
    elif isinstance(raw, list):
        cases = raw
    else:
        raise PreflightError(f"Dataset manifest {p} must be a list or contain a 'cases' list")

    if not isinstance(cases, list) or not cases:
        raise PreflightError(f"Dataset manifest {p} must contain at least one case")

    entries: list[tuple[str, str]] = []
    unit_ids: dict[str, str] = {}
    seen_ids: set[str] = set()
    for idx, case in enumerate(cases):
        if not isinstance(case, dict):
            raise PreflightError(f"Manifest {p} case {idx} must be an object")
        cid = case.get("id")
        if not isinstance(cid, str) or not cid.strip():
            raise PreflightError(f"Manifest {p} case {idx} missing valid 'id'")
        if cid in seen_ids:
            raise PreflightError(f"Manifest {p} contains duplicate internal case ID {cid!r}")
        seen_ids.add(cid)

        has_content = "content" in case
        has_sha = "sha256" in case and case["sha256"] is not None
        if has_content:
            content = case["content"]
            computed_hash = (
                sha256_text(content) if isinstance(content, str) else sha256_canonical(content)
            )
            if has_sha:
                supplied_hash = str(case["sha256"]).strip().lower()
                if not supplied_hash:
                    raise DeclarationError(f"Manifest {p} case {cid!r} has empty sha256")
                if supplied_hash != computed_hash:
                    raise DeclarationError(
                        f"Manifest {p} case {cid!r} sha256 mismatch: "
                        f"supplied={supplied_hash}, computed={computed_hash}"
                    )
            chash = computed_hash
        elif has_sha:
            chash = str(case["sha256"]).strip().lower()
            if not chash:
                raise PreflightError(f"Manifest {p} case {cid!r} has empty sha256")
        else:
            raise PreflightError(
                f"Manifest {p} case {cid!r} must provide either 'content' or 'sha256'"
            )
        if "unit_id" in case and (
            not isinstance(case["unit_id"], str) or not case["unit_id"].strip()
        ):
            raise PreflightError(f"Manifest {p} case {cid!r} unit_id must be a non-empty string")
        if isinstance(case.get("unit_id"), str):
            unit_ids[cid] = case["unit_id"]
        entries.append((cid, chash))

    # A case's unit_id (user or session) joins the digest only when present, so manifests
    # without unit IDs keep their 0.1.x digests.
    canonical_cases = [
        {"id": cid, "sha256": chash, **({"unit_id": unit_ids[cid]} if cid in unit_ids else {})}
        for cid, chash in sorted(entries)
    ]
    digest = sha256_canonical(canonical_cases)
    return entries, digest


def load_case_units(path: str, unit: str) -> dict[str, str]:
    """Map each case ID to its experimental unit.

    For unit 'case' every case is its own unit. For 'user' or 'session' every case must
    carry a ``unit_id``, and cases with the same ``unit_id`` form one unit: four cases from
    one user are one user, not four.
    """
    entries, _ = _load_dataset_manifest(path)
    if unit == "case":
        return {cid: cid for cid, _ in entries}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cases = raw["cases"] if isinstance(raw, dict) else raw
    mapping: dict[str, str] = {}
    for case in cases:
        uid = case.get("unit_id")
        if isinstance(uid, str) and uid != uid.strip():
            raise PreflightError(
                f"Manifest {path} case {case.get('id')!r} unit_id {uid!r} has leading or "
                "trailing whitespace; it would count as a different unit"
            )
        if not isinstance(uid, str) or not uid.strip():
            raise PreflightError(
                f"Manifest {path} case {case.get('id')!r} needs a unit_id (the {unit} it belongs "
                f"to) because the design counts {unit}s, not cases"
            )
        mapping[case["id"]] = uid
    return mapping


def run_preflight(decl: ExperimentDeclaration) -> dict[str, Any]:
    """Verify tuning and holdout manifests are disjoint by case ID and canonical content hash."""
    tuning_entries, tuning_digest = _load_dataset_manifest(decl.tuning_dataset_path)
    holdout_entries, holdout_digest = _load_dataset_manifest(decl.holdout_dataset_path)

    tuning_ids = {cid for cid, _ in tuning_entries}
    holdout_ids = {cid for cid, _ in holdout_entries}
    id_overlap = sorted(tuning_ids.intersection(holdout_ids))
    if id_overlap:
        raise PreflightError(
            f"Tuning/holdout overlap detected by case ID: {id_overlap}"
        )

    tuning_hashes = {chash for _, chash in tuning_entries}
    holdout_hashes = {chash for _, chash in holdout_entries}
    hash_overlap = sorted(tuning_hashes.intersection(holdout_hashes))
    if hash_overlap:
        raise PreflightError(
            f"Tuning/holdout overlap detected by canonical content hash: {hash_overlap}"
        )

    design = decl.design
    if design is not None:
        if design.assignment_method != "paired":
            raise PreflightError(
                "The controller runs offline paired comparisons: every holdout case is scored "
                "under both treatment and control with identical seeds. Use assignment.method "
                "'paired' here, and the 'assign' command to route users or sessions in a live "
                "hash-assigned experiment"
            )
        needed = design.sample_size.required_units
        units = load_case_units(decl.holdout_dataset_path, design.assignment_unit)
        n_units = len(set(units.values()))
        if n_units < needed:
            raise PreflightError(
                f"Underpowered experiment: the holdout has {n_units} distinct "
                f"{design.assignment_unit}s ({len(holdout_entries)} cases) but the "
                f"design needs at least {needed} to detect a "
                f"{design.sample_size.minimum_detectable_effect} change at "
                f"{design.sample_size.confidence:.0%} confidence and {design.sample_size.power:.0%} "
                f"power (LLM variance factor {design.sample_size.llm_variance_factor}). Add "
                "holdout cases or widen the minimum detectable effect up to min_gain"
            )

    return {
        "tuning_digest": tuning_digest,
        "tuning_case_count": len(tuning_entries),
        "holdout_digest": holdout_digest,
        "holdout_case_count": len(holdout_entries),
    }


def _measurement_from_event(ev: dict[str, Any], direction: str) -> Measurement:
    scores = {int(k): float(v) for k, v in ev["scores_by_seed"].items()}
    seeds = sorted(scores.keys())
    sec = {
        int(k): {sk: float(sv) for sk, sv in v.items()}
        for k, v in ev.get("secondary_by_seed", {}).items()
    }
    gr = {
        int(k): {gk: float(gv) for gk, gv in v.items()}
        for k, v in ev.get("guardrails_by_seed", {}).items()
    }
    return Measurement(
        source_id=str(ev.get("source_id", "baseline")),
        config=dict(ev["config"]),
        scores_by_seed=scores,
        secondary_by_seed=sec,
        guardrails_by_seed=gr,
        guardrails_passed=bool(ev["guardrails_passed"]),
        guardrail_failures={int(k): list(v) for k, v in ev.get("guardrail_failures", {}).items()},
        mean_primary=float(ev["mean_primary"]),
        oriented_mean_primary=oriented_mean(scores, seeds, direction),
        cost=float(ev.get("cost", 0.0)),
        trial_ordinal=int(ev.get("trial_ordinal", 0)),
    )


class EvalLoopController:
    """Orchestrates the full evaluation loop lifecycle and owns the append-only record."""

    def __init__(
        self,
        decl: ExperimentDeclaration,
        advisor: Advisor,
        run_dir: str | Path,
    ) -> None:
        self.decl = decl
        self.advisor = advisor
        self.run_dir = Path(run_dir)
        self._recorded_history_path: str | None = None

        _validate_holdout_history_path(
            self._history_path(),
            decl.tuning_dataset_path,
            decl.holdout_dataset_path,
            run_dir=self.run_dir,
        )

        self.store = EventStore(self.run_dir)

        try:
            self.harness = HarnessAdapter(
                decl.harness_spec,
                declared_guardrails=list(decl.guardrails.keys()),
                declared_secondary=list(decl.secondary_metrics),
            )
            self.eval_cost_bound = self.harness.eval_cost_bound(len(decl.seeds))
            self.repeat_cost_bound = self.harness.repeat_cost_bound(len(decl.seeds))
        except (ValueError, TypeError, ImportError, AttributeError) as exc:
            raise DeclarationError(f"Invalid harness specification: {exc}") from exc

        if decl.cost_ceiling is not None and self.eval_cost_bound is None:
            raise DeclarationError(
                "cost_ceiling requires harness 'cost_bound_per_repeat' or 'cost_bound_per_eval'"
            )

        self._holdout_opened = False
        self._total_trials_used = 0
        self._total_cost_spent = 0.0
        self._plan_revision = 0
        self._tuning_digest = ""
        self._holdout_digest = ""
        self._holdout_case_count = 0

    @property
    def holdout_opened(self) -> bool:
        return self._holdout_opened

    def _history_path(self) -> Path:
        if self.decl.holdout_history_path:
            return Path(self.decl.holdout_history_path)
        if self._recorded_history_path is not None:
            return Path(self._recorded_history_path)
        return self.run_dir.resolve().parent / "holdout-history.jsonl"

    def _resolved_history_path(self) -> str:
        return str(self._history_path().resolve())

    def _scan_holdout_history_file(
        self,
        f: Any,
        holdout_digest: str,
    ) -> tuple[bool, bool]:
        """Return (seen_by_other_run, seen_by_this_run) for holdout_digest."""
        seen_by_other = False
        seen_by_self = False
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError as exc:
                raise HoldoutIntegrityError(
                    f"Corrupt holdout history entry on line {line_no}: {exc}"
                ) from exc
            if not isinstance(rec, dict):
                raise HoldoutIntegrityError(
                    f"Corrupt holdout history entry on line {line_no}: expected JSON object"
                )
            if (
                not isinstance(rec.get("holdout_digest"), str)
                or not rec["holdout_digest"]
                or not isinstance(rec.get("run_id"), str)
                or not rec["run_id"]
            ):
                raise HoldoutIntegrityError(
                    f"Corrupt holdout history entry on line {line_no}: "
                    "missing 'holdout_digest' or 'run_id'"
                )
            if rec["holdout_digest"] != holdout_digest:
                continue
            if rec["run_id"] == self.store.run_id:
                seen_by_self = True
            else:
                seen_by_other = True
        return seen_by_other, seen_by_self

    def _check_and_record_holdout_history(
        self,
        holdout_digest: str,
        frozen_config_digest: str,
    ) -> tuple[bool, Path, str]:
        """Atomically check prior use (ignoring this run) and record this run under a file lock."""
        hpath = self._history_path()
        _validate_holdout_history_path(
            hpath,
            self.decl.tuning_dataset_path,
            self.decl.holdout_dataset_path,
            run_dir=self.run_dir,
        )
        kind = lock_kind("holdout history file")

        hpath.parent.mkdir(parents=True, exist_ok=True)
        with locked_file(hpath, "holdout history file") as f:
            fd = f.fileno()
            hist_stat = os.fstat(fd)
            hist_id = (hist_stat.st_dev, hist_stat.st_ino)
            for protected_name, protected_path in (
                ("tuning_dataset", self.decl.tuning_dataset_path),
                ("holdout_dataset", self.decl.holdout_dataset_path),
                ("events.jsonl", self.store.events_path),
            ):
                try:
                    p_stat = os.stat(protected_path)
                except FileNotFoundError:
                    continue
                if (p_stat.st_dev, p_stat.st_ino) == hist_id:
                    raise DeclarationError(
                        f"holdout history file is the same file as {protected_name}"
                    )
            f.seek(0)
            seen_by_other, seen_by_self = self._scan_holdout_history_file(f, holdout_digest)
            if not seen_by_self:
                entry = {
                    "holdout_digest": holdout_digest,
                    "run_id": self.store.run_id,
                    "time": utc_now_iso(),
                    "frozen_config_digest": frozen_config_digest,
                }
                f.seek(0, os.SEEK_END)
                size = os.fstat(fd).st_size
                if size > 0:
                    f.seek(size - 1)
                    last_byte = f.read(1)
                    f.seek(0, os.SEEK_END)
                    if last_byte != b"\n":
                        f.write(b"\n")
                f.write(
                    (json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
                )
                f.flush()
                os.fsync(fd)
        return seen_by_other, hpath, kind

    def _ensure_holdout_history_recorded(
        self,
        holdout_digest: str,
        frozen_config_digest: str,
    ) -> Path:
        """Ensure this run's holdout digest is recorded in history without duplicating it."""
        _, hpath, _ = self._check_and_record_holdout_history(holdout_digest, frozen_config_digest)
        return hpath

    def _can_fund_tuning_trial(self) -> bool:
        if self.decl.cost_ceiling is None:
            return True
        assert self.eval_cost_bound is not None
        reserved_validation = 2.0 * self.eval_cost_bound
        needed = self._total_cost_spent + self.eval_cost_bound + reserved_validation
        return within_cost_limit(needed, self.decl.cost_ceiling)

    def _can_fund_validation(self, identical_configs: bool) -> bool:
        if self.decl.cost_ceiling is None:
            return True
        assert self.eval_cost_bound is not None
        evals_needed = 1.0 if identical_configs else 2.0
        needed = self._total_cost_spent + evals_needed * self.eval_cost_bound
        return within_cost_limit(needed, self.decl.cost_ceiling)

    def _measure_config(
        self,
        config: dict[str, Any],
        *,
        stage: str,
        dataset_path: str,
        dataset_digest: str,
        source_id: str,
        trial_ordinal: int = 0,
    ) -> Measurement:
        """Invoke the harness across all seeds for a single config."""
        if stage == "tuning" and self._holdout_opened:
            raise HoldoutAlreadyOpenedError(
                "Tuning evaluation refused: holdout has already been opened for this run"
            )

        repeats: list[RepeatResult] = []
        accumulated_cost = 0.0
        for seed in self.decl.seeds:
            try:
                res = self.harness.invoke_repeat(
                    config=config,
                    dataset_path=dataset_path,
                    dataset_digest=dataset_digest,
                    seed=seed,
                    stage=stage,
                    max_cost_per_repeat=self.repeat_cost_bound,
                )
            except HarnessError as exc:
                if exc.charged_cost is not None:
                    total_charged = accumulated_cost + exc.charged_cost
                elif self.repeat_cost_bound is not None:
                    total_charged = accumulated_cost + self.repeat_cost_bound
                    if self.eval_cost_bound is not None:
                        total_charged = min(
                            total_charged,
                            max(accumulated_cost, self.eval_cost_bound),
                        )
                elif self.eval_cost_bound is not None:
                    total_charged = max(accumulated_cost, self.eval_cost_bound)
                else:
                    total_charged = accumulated_cost
                raise HarnessError(
                    str(exc),
                    charged_cost=total_charged,
                ) from exc
            accumulated_cost += res.cost
            if (
                self.eval_cost_bound is not None
                and not within_cost_limit(accumulated_cost, self.eval_cost_bound)
            ):
                raise HarnessError(
                    f"Evaluation cost ({accumulated_cost}) exceeds declared "
                    f"cost_bound_per_eval ({self.eval_cost_bound})",
                    charged_cost=accumulated_cost,
                )
            repeats.append(res)

        scores_by_seed = {r.seed: r.primary for r in repeats}
        secondary_by_seed = {r.seed: r.secondary for r in repeats}
        guardrails_by_seed = {r.seed: r.guardrails for r in repeats}
        total_cost = sum(r.cost for r in repeats)

        gr_passed, gr_failures = check_guardrails_all_repeats(
            guardrails_by_seed, self.decl.seeds, self.decl.guardrails
        )
        mean_primary = sum(scores_by_seed[s] for s in self.decl.seeds) / len(self.decl.seeds)
        o_mean = oriented_mean(scores_by_seed, self.decl.seeds, self.decl.direction)

        return Measurement(
            source_id=source_id,
            config=dict(config),
            scores_by_seed=scores_by_seed,
            secondary_by_seed=secondary_by_seed,
            guardrails_by_seed=guardrails_by_seed,
            guardrails_passed=gr_passed,
            guardrail_failures=gr_failures,
            mean_primary=mean_primary,
            oriented_mean_primary=o_mean,
            cost=total_cost,
            trial_ordinal=trial_ordinal,
            per_case_by_seed={r.seed: r.per_case for r in repeats},
        )

    def dispatch_tuning_trial(self, config: dict[str, Any]) -> Measurement:
        """Public guard entry point for dispatching a tuning evaluation; refuses after holdout open."""
        if self._holdout_opened:
            raise HoldoutAlreadyOpenedError(
                "Tuning evaluation refused: holdout has already been opened for this run"
            )
        return self._measure_config(
            config,
            stage="tuning",
            dataset_path=self.decl.tuning_dataset_path,
            dataset_digest=self._tuning_digest,
            source_id="adhoc",
        )

    def _current_declaration_fields(
        self,
        *,
        tuning_digest: str | None = None,
        holdout_digest: str | None = None,
    ) -> dict[str, Any]:
        """Compute canonical declaration fields (including dataset digests) for resume checks."""
        if tuning_digest is None or holdout_digest is None:
            try:
                if tuning_digest is None:
                    _, tuning_digest = _load_dataset_manifest(self.decl.tuning_dataset_path)
                if holdout_digest is None:
                    _, holdout_digest = _load_dataset_manifest(self.decl.holdout_dataset_path)
            except PreflightError as exc:
                raise DeclarationError(
                    f"Cannot verify resume declaration datasets: {exc}"
                ) from exc

        return {
            "experiment_id": self.decl.experiment_id,
            "scorer_revision": self.decl.scorer_revision,
            "harness_revision": self.decl.harness_revision,
            "primary_metric": {
                "name": self.decl.primary_metric_name,
                "direction": self.decl.direction,
            },
            "min_gain": self.decl.min_gain,
            "guardrails": self.decl.guardrails,
            "secondary_metrics": self.decl.secondary_metrics,
            "seeds": self.decl.seeds,
            "repeat_count": len(self.decl.seeds),
            "deterministic": self.decl.deterministic,
            "baseline_config": self.decl.baseline_config,
            "levers": [
                {
                    "name": lev.name,
                    "baseline": lev.baseline,
                    "candidates": lev.candidates,
                    "hypothesis": lev.hypothesis,
                }
                for lev in self.decl.levers
            ],
            "shortlist_k": self.decl.shortlist_k,
            "loop_cap": self.decl.loop_cap,
            "combination_cap": self.decl.combination_cap,
            "combination_min_influence_share": self.decl.combination_min_influence_share,
            "miss_threshold": self.decl.miss_threshold,
            "max_total_trials": self.decl.max_total_trials,
            "cost_ceiling": self.decl.cost_ceiling,
            "eval_cost_bound": self.eval_cost_bound,
            "tuning_digest": tuning_digest,
            "holdout_digest": holdout_digest,
            "holdout_history_path": self._resolved_history_path(),
            "harness": self.decl.harness_spec,
            "experiment_design": (
                self.decl.design.to_payload() if self.decl.design is not None else None
            ),
        }

    def _reconstruct_state(self) -> dict[str, Any]:
        """Reconstruct persisted state from existing events.jsonl for resume."""
        events = self.store.events
        state: dict[str, Any] = {
            "has_declaration": False,
            "baseline": None,
            "baseline_error": None,
            "has_initial_plan": False,
            "shortlists": {},  # lever_name -> list[ShortlistEntry]
            "combination_checkpoint": None,
            "combination_plan": None,
            "completed_loops": set(),
            "loop_stop_incumbent_ids": {},  # loop_id -> incumbent_id
            "results_by_source_id": {},  # source_id -> Measurement
            "loop_states": {},  # loop_id -> dict
            "freeze": None,
            "holdout_open": None,
            "validation": None,
            "report": None,
            "unfinished_reservations": [],
            "unfinished_holdout_cost": 0.0,
        }

        reservations: dict[int, dict[str, Any]] = {}
        finished_globals: set[int] = set()
        pending_baseline_reservations: list[dict[str, Any]] = []
        pending_holdout_reservations: list[dict[str, Any]] = []

        for ev in events:
            et = ev["type"]
            if et == "declaration":
                if self.decl.holdout_history_path is None and ev.get("holdout_history_path"):
                    self._recorded_history_path = str(ev["holdout_history_path"])
                    _validate_holdout_history_path(
                        self._history_path(),
                        self.decl.tuning_dataset_path,
                        self.decl.holdout_dataset_path,
                        run_dir=self.run_dir,
                    )
                current_fields = self._current_declaration_fields()
                recorded_fields = {k: ev.get(k) for k in _DECLARATION_DIGEST_KEYS}
                if "holdout_history_path" not in ev:
                    recorded_fields["holdout_history_path"] = str(
                        (self.run_dir.resolve().parent / "holdout-history.jsonl").resolve()
                    )
                if "combination_min_influence_share" not in ev:
                    recorded_fields["combination_min_influence_share"] = 0.25
                if sha256_canonical(current_fields) != sha256_canonical(recorded_fields):
                    differing = [
                        k
                        for k in _DECLARATION_DIGEST_KEYS
                        if canonical_json(current_fields.get(k))
                        != canonical_json(recorded_fields.get(k))
                    ]
                    raise DeclarationError(
                        "Resume declaration mismatch with recorded declaration event "
                        f"(differing fields: {', '.join(differing)})"
                    )
                state["has_declaration"] = True
                self._tuning_digest = ev["tuning_digest"]
                self._holdout_digest = ev["holdout_digest"]
                self._holdout_case_count = int(ev.get("holdout_case_count", 0))
            elif et == "stage_reservation":
                stage = ev.get("stage")
                if stage == "baseline":
                    pending_baseline_reservations.append(ev)
                elif stage == "holdout":
                    pending_holdout_reservations.append(ev)
            elif et == "baseline":
                if pending_baseline_reservations:
                    pending_baseline_reservations.pop()
                self._total_cost_spent += float(ev.get("cost", 0.0))
                if "scores_by_seed" in ev:
                    state["baseline"] = _measurement_from_event(ev, self.decl.direction)
                else:
                    state["baseline_error"] = ev
            elif et == "plan":
                state["has_initial_plan"] = True
                self._plan_revision = max(self._plan_revision, int(ev["revision"]))
            elif et == "replan":
                self._plan_revision = max(self._plan_revision, int(ev["revision"]))
                lid = ev["affected_loop"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                ls["queue_override"] = ev.get("candidates")
                ls["exclusion_fallback_reason"] = ev.get("exclusion_fallback_reason")
                ls["miss_streak"] = 0
                ls["pending_pause"] = None
            elif et == "pause":
                lid = ev["loop_id"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                ls["pause_index"] = max(ls["pause_index"], int(ev["pause_index"]))
                ls["pending_pause"] = ev
            elif et == "reservation":
                g_ord = int(ev["global_ordinal"])
                reservations[g_ord] = ev
                self._total_trials_used = max(self._total_trials_used, g_ord)
                lid = ev["loop_id"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                ls["has_reservation"] = True
                ls["trials_used"] = max(ls["trials_used"], int(ev["trial_ordinal"]))
                if "candidate_value" in ev:
                    ls["tried_keys"].add(canonical_json(ev["candidate_value"]))
                ls["tried_config_keys"].add(canonical_json(ev["config"]))
            elif et == "result":
                g_ord = int(ev["global_ordinal"])
                finished_globals.add(g_ord)
                self._total_cost_spent += float(ev.get("cost", 0.0))
                lid = ev["loop_id"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                meas = _measurement_from_event(ev, self.decl.direction)
                if "source_id" in ev:
                    state["results_by_source_id"][str(ev["source_id"])] = meas
                ls["miss_streak"] = int(ev["miss_streak"])
                ls["measured_count"] += 1
                if ev.get("eligible"):
                    ls["eligible"].append(meas)
                if ev.get("promoted"):
                    ls["incumbent"] = meas
            elif et == "error":
                g_ord = int(ev["global_ordinal"])
                finished_globals.add(g_ord)
                self._total_cost_spent += float(ev.get("cost", 0.0))
                lid = ev["loop_id"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                ls["miss_streak"] = int(ev["miss_streak"])
            elif et == "shortlist":
                lname = ev["lever_name"]
                base_meas = state["baseline"]
                entries = []
                for e in ev["entries"]:
                    is_base = bool(e["is_baseline"])
                    scores = {int(k): float(v) for k, v in e["scores_by_seed"].items()}
                    if "gain_vs_baseline" in e:
                        gain_vs_base = float(e["gain_vs_baseline"])
                    elif is_base or base_meas is None:
                        gain_vs_base = 0.0
                    else:
                        deltas = paired_deltas(
                            scores,
                            base_meas.scores_by_seed,
                            self.decl.seeds,
                            self.decl.direction,
                        )
                        gain_vs_base, _ = compute_gain_and_spread(deltas)
                    entries.append(
                        ShortlistEntry(
                            rank=int(e["rank"]),
                            value=e["value"],
                            mean_primary=float(e["mean_primary"]),
                            oriented_mean_primary=float(e["oriented_mean_primary"]),
                            trial_ordinal=int(e["trial_ordinal"]),
                            source_id=str(e["source_id"]),
                            is_baseline=is_base,
                            scores_by_seed=scores,
                            guardrails_by_seed={
                                int(k): {gk: float(gv) for gk, gv in v.items()}
                                for k, v in e["guardrails_by_seed"].items()
                            },
                            gain_vs_baseline=gain_vs_base,
                        )
                    )
                state["shortlists"][lname] = entries
            elif et == "combination_checkpoint":
                state["combination_checkpoint"] = ev
            elif et == "combination_plan":
                if state["combination_plan"] is None:
                    state["combination_plan"] = ev
            elif et == "loop_start":
                lid = ev["loop_id"]
                ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
                ls["started"] = True
                if isinstance(ev.get("included_levers"), list):
                    ls["included_levers"] = [str(x) for x in ev["included_levers"]]
                if ev.get("exclusion_fallback_reason") is not None:
                    ls["exclusion_fallback_reason"] = ev.get("exclusion_fallback_reason")
            elif et == "loop_stop":
                state["completed_loops"].add(ev["loop_id"])
                state["loop_stop_incumbent_ids"][ev["loop_id"]] = ev.get("incumbent_id")
            elif et == "freeze":
                state["freeze"] = ev
            elif et == "holdout_open":
                state["holdout_open"] = ev
                self._holdout_opened = True
            elif et == "validation":
                if pending_holdout_reservations:
                    pending_holdout_reservations.pop()
                state["validation"] = ev
                self._total_cost_spent += float(ev.get("cost", 0.0))
            elif et == "report":
                state["report"] = ev

        for g_ord in sorted(reservations.keys()):
            if g_ord not in finished_globals:
                state["unfinished_reservations"].append(reservations[g_ord])

        for res in pending_baseline_reservations:
            bound = res.get("cost_bound")
            if bound is None:
                bound = self.eval_cost_bound if self.eval_cost_bound is not None else 0.0
            self._total_cost_spent += float(bound)

        unfinished_holdout_cost = 0.0
        for res in pending_holdout_reservations:
            bound = res.get("cost_bound")
            if bound is None:
                bound = self.eval_cost_bound if self.eval_cost_bound is not None else 0.0
            unfinished_holdout_cost += float(bound)
        self._total_cost_spent += unfinished_holdout_cost
        state["unfinished_holdout_cost"] = unfinished_holdout_cost

        return state

    @staticmethod
    def _empty_loop_state() -> dict[str, Any]:
        return {
            "trials_used": 0,
            "miss_streak": 0,
            "incumbent": None,
            "eligible": [],
            "tried_keys": set(),
            "tried_config_keys": set(),
            "pause_index": 0,
            "pending_pause": None,
            "queue_override": None,
            "exclusion_fallback_reason": None,
            "measured_count": 0,
            "started": False,
            "has_reservation": False,
            "included_levers": None,
        }

    def run(self, *, stop_at: str | None = None) -> dict[str, Any]:
        """Execute (or resume) the full evaluation loop and return the generated report dict."""
        if stop_at is not None and stop_at != "combination-plan":
            raise DeclarationError(f"Unsupported stop_at target: {stop_at!r}")
        lock_kind("holdout history file")
        state = self._reconstruct_state()
        self.store.repair_tail()

        # Reconcile any unfinished reservations before proceeding.
        for res in state["unfinished_reservations"]:
            lid = res["loop_id"]
            ls = state["loop_states"].setdefault(lid, self._empty_loop_state())
            ls["miss_streak"] += 1
            rem_loop = max(
                0,
                (self.decl.combination_cap if res["loop_kind"] == "combination" else self.decl.loop_cap)
                - int(res["trial_ordinal"]),
            )
            rem_total = max(0, self.decl.max_total_trials - int(res["global_ordinal"]))
            interrupted_cost = res.get("cost_bound")
            if interrupted_cost is None:
                interrupted_cost = self.eval_cost_bound if self.eval_cost_bound is not None else 0.0
            interrupted_cost_f = float(interrupted_cost)
            self._total_cost_spent += interrupted_cost_f
            self.store.append(
                "error",
                {
                    "loop_id": lid,
                    "loop_kind": res["loop_kind"],
                    "trial_ordinal": int(res["trial_ordinal"]),
                    "global_ordinal": int(res["global_ordinal"]),
                    "plan_revision": int(res["plan_revision"]),
                    "config": res["config"],
                    "reference_id": res["reference_id"],
                    "incumbent_id": res["incumbent_id"],
                    "reason": "interrupted",
                    "miss_streak": ls["miss_streak"],
                    "remaining_loop_budget": rem_loop,
                    "remaining_total_budget": rem_total,
                    "cost": interrupted_cost_f,
                },
            )

        # 1. Preflight & Declaration
        if not state["has_declaration"]:
            preflight = run_preflight(self.decl)
            self._tuning_digest = preflight["tuning_digest"]
            self._holdout_digest = preflight["holdout_digest"]
            self._holdout_case_count = preflight["holdout_case_count"]
            decl_payload = self._current_declaration_fields(
                tuning_digest=self._tuning_digest,
                holdout_digest=self._holdout_digest,
            )
            decl_payload.update(
                {
                    "controller_version": CONTROLLER_VERSION,
                    "tuning_dataset": self.decl.tuning_dataset_path,
                    "tuning_case_count": preflight["tuning_case_count"],
                    "holdout_dataset": self.decl.holdout_dataset_path,
                    "holdout_case_count": self._holdout_case_count,
                }
            )
            self.store.append("declaration", decl_payload)

        # 2. Baseline measurement
        if state["baseline_error"] is not None:
            if state["report"] is None:
                self.store.append(
                    "report",
                    {
                        "decision": "stopped_baseline_failure",
                        "reason": "baseline harness error",
                    },
                )
            return generate_report_files(self.run_dir)

        baseline: Measurement | None = state["baseline"]
        if baseline is None:
            if self.decl.cost_ceiling is not None:
                assert self.eval_cost_bound is not None
                if not within_cost_limit(
                    self._total_cost_spent + self.eval_cost_bound, self.decl.cost_ceiling
                ):
                    if state["report"] is None:
                        self.store.append(
                            "report",
                            {
                                "decision": "retain_baseline",
                                "reason": "incomplete",
                                "detail": "Cost ceiling too low to fund baseline measurement",
                            },
                        )
                    return generate_report_files(self.run_dir)
            if self.eval_cost_bound is not None:
                self.store.append(
                    "stage_reservation",
                    {
                        "stage": "baseline",
                        "config": self.decl.baseline_config,
                        "cost_bound": self.eval_cost_bound,
                    },
                )
            try:
                baseline = self._measure_config(
                    self.decl.baseline_config,
                    stage="tuning",
                    dataset_path=self.decl.tuning_dataset_path,
                    dataset_digest=self._tuning_digest,
                    source_id="baseline",
                )
            except HarnessError as exc:
                err_cost = exc.charged_cost if exc.charged_cost is not None else 0.0
                self._total_cost_spent += err_cost
                self.store.append(
                    "baseline",
                    {
                        "source_id": "baseline",
                        "config": self.decl.baseline_config,
                        "guardrails_passed": False,
                        "error": str(exc),
                        "cost": err_cost,
                    },
                )
                self.store.append(
                    "report",
                    {
                        "decision": "stopped_baseline_failure",
                        "reason": "baseline harness error",
                    },
                )
                return generate_report_files(self.run_dir)

            self._total_cost_spent += baseline.cost
            self.store.append(
                "baseline",
                {
                    "source_id": "baseline",
                    "config": baseline.config,
                    "scores_by_seed": {str(k): v for k, v in baseline.scores_by_seed.items()},
                    "secondary_by_seed": {
                        str(k): v for k, v in baseline.secondary_by_seed.items()
                    },
                    "guardrails_by_seed": {
                        str(k): v for k, v in baseline.guardrails_by_seed.items()
                    },
                    "guardrails_passed": baseline.guardrails_passed,
                    "guardrail_failures": {
                        str(k): v for k, v in baseline.guardrail_failures.items()
                    },
                    "mean_primary": baseline.mean_primary,
                    "cost": baseline.cost,
                },
            )

        if not baseline.guardrails_passed:
            if state["report"] is None:
                self.store.append(
                    "report",
                    {
                        "decision": "stopped_baseline_failure",
                        "reason": "baseline guardrail failure",
                    },
                )
            return generate_report_files(self.run_dir)

        # 3. Initial plan with Council mode
        if not state["has_initial_plan"]:
            init_adv = self.advisor.get_initial_advice()
            self._plan_revision = 1
            self.store.append(
                "plan",
                {
                    "revision": 1,
                    "parent_revision": None,
                    "affected_loop": "all",
                    "max_total_trials": self.decl.max_total_trials,
                    "levers": [
                        {
                            "name": lev.name,
                            "baseline": lev.baseline,
                            "candidates": lev.candidates,
                            "hypothesis": lev.hypothesis,
                        }
                        for lev in self.decl.levers
                    ],
                    "council_mode": init_adv.council_mode,
                    "critiques": init_adv.critiques,
                    "consolidation": init_adv.consolidation,
                    "dispositions": init_adv.dispositions,
                    "unavailable_reason": init_adv.unavailable_reason,
                },
            )

        # 4. Lever loops in declared order
        shortlists: dict[str, list[ShortlistEntry]] = dict(state["shortlists"])
        best_lever_winner: Measurement | None = None

        for lev in self.decl.levers:
            loop_id = f"lever:{lev.name}"
            if loop_id in state["completed_loops"]:
                # Take best_lever_winner from the promoted incumbent recorded at loop_stop,
                # matching the fresh path.
                ls = state["loop_states"].get(loop_id, self._empty_loop_state())
                inc_id = state["loop_stop_incumbent_ids"].get(loop_id)
                if inc_id is None and ls["incumbent"] is not None:
                    inc_id = ls["incumbent"].source_id
                if inc_id and inc_id != "baseline":
                    lever_inc = state["results_by_source_id"].get(inc_id) or ls["incumbent"]
                    if lever_inc is not None and (
                        best_lever_winner is None
                        or lever_inc.oriented_mean_primary
                        > best_lever_winner.oriented_mean_primary
                    ):
                        best_lever_winner = lever_inc
                continue

            ls = state["loop_states"].get(loop_id, self._empty_loop_state())
            entries, lever_inc = self._run_lever_loop(lev, baseline, ls)
            shortlists[lev.name] = entries
            if lever_inc.source_id != "baseline":
                if (
                    best_lever_winner is None
                    or lever_inc.oriented_mean_primary > best_lever_winner.oriented_mean_primary
                ):
                    best_lever_winner = lever_inc

        # 4b. Optional checkpoint before combination search
        if stop_at == "combination-plan":
            combo_ls = state["loop_states"].get("combination", {})
            combo_started = (
                bool(combo_ls.get("started"))
                or bool(combo_ls.get("has_reservation"))
                or combo_ls.get("trials_used", 0) > 0
            )
            if (
                "combination" not in state["completed_loops"]
                and not combo_started
                and state["combination_checkpoint"] is None
            ):
                self._emit_combination_checkpoint(shortlists, baseline)
            return generate_report_files(self.run_dir)

        # 5. Combination loop
        combo_incumbent: Measurement = baseline
        if "combination" not in state["completed_loops"]:
            ls = state["loop_states"].get("combination", self._empty_loop_state())
            combo_incumbent = self._run_combination_loop(
                shortlists,
                baseline,
                ls,
                existing_plan=state["combination_plan"],
                has_checkpoint=state["combination_checkpoint"] is not None,
            )
        else:
            ls = state["loop_states"].get("combination", self._empty_loop_state())
            if ls["incumbent"] is not None:
                combo_incumbent = ls["incumbent"]

        # 6. Freeze
        freeze_ev = state["freeze"]
        if freeze_ev is None:
            # Only a promoted combination may replace the full baseline at freeze.
            if combo_incumbent.source_id != "baseline":
                frozen_cfg = dict(combo_incumbent.config)
                source_trial_id = combo_incumbent.source_id
                tuning_winner = {
                    "config": dict(combo_incumbent.config),
                    "mean_primary": combo_incumbent.mean_primary,
                    "source_trial_id": combo_incumbent.source_id,
                }
            else:
                frozen_cfg = dict(self.decl.baseline_config)
                source_trial_id = "baseline"
                if best_lever_winner is not None:
                    tuning_winner = {
                        "config": dict(best_lever_winner.config),
                        "mean_primary": best_lever_winner.mean_primary,
                        "source_trial_id": best_lever_winner.source_id,
                    }
                else:
                    tuning_winner = {
                        "config": dict(self.decl.baseline_config),
                        "mean_primary": baseline.mean_primary,
                        "source_trial_id": "baseline",
                    }

            frozen_digest = sha256_canonical(frozen_cfg)
            freeze_ev = self.store.append(
                "freeze",
                {
                    "config": frozen_cfg,
                    "config_digest": frozen_digest,
                    "source_trial_id": source_trial_id,
                    "tuning_winner": tuning_winner,
                },
            )

        # 7. Holdout open & validation
        frozen_cfg = dict(freeze_ev["config"])
        frozen_digest = str(freeze_ev["config_digest"])
        tuning_winner = freeze_ev.get("tuning_winner")

        holdout_open_ev = state["holdout_open"]
        validation_ev = state["validation"]
        identical_configs = canonical_json(frozen_cfg) == canonical_json(
            self.decl.baseline_config
        )

        if validation_ev is None:
            if holdout_open_ev is None:
                if not self._can_fund_validation(identical_configs):
                    validation_ev = self.store.append(
                        "validation",
                        {
                            "status": "incomplete",
                            "dataset_digest": self._holdout_digest,
                            "scorer_revision": self.decl.scorer_revision,
                            "harness_revision": self.decl.harness_revision,
                            "seeds": self.decl.seeds,
                            "prior_use_status": None,
                            "exploratory": False,
                            "decision": "retain_baseline",
                            "reason": "incomplete",
                            "tuning_winner": tuning_winner,
                            "cost": 0.0,
                        },
                    )
                else:
                    # Verify holdout manifest digest matches pinned preflight digest before opening.
                    _, actual_holdout_digest = _load_dataset_manifest(
                        self.decl.holdout_dataset_path
                    )
                    if actual_holdout_digest != self._holdout_digest:
                        raise HoldoutIntegrityError(
                            f"Holdout digest mismatch on open: pinned={self._holdout_digest}, "
                            f"actual={actual_holdout_digest}"
                        )

                    previously_seen, hpath, history_lock_kind = (
                        self._check_and_record_holdout_history(
                            self._holdout_digest,
                            frozen_digest,
                        )
                    )
                    prior_use_status = "previously_seen" if previously_seen else "fresh"

                    self._holdout_opened = True
                    history_scope: dict[str, str] = {
                        "scope": f"shared history file ({hpath.name})",
                        "lock": history_lock_kind,
                    }
                    holdout_open_ev = self.store.append(
                        "holdout_open",
                        {
                            "dataset_path": self.decl.holdout_dataset_path,
                            "dataset_digest": self._holdout_digest,
                            "case_count": self._holdout_case_count,
                            "prior_use_status": prior_use_status,
                            "history_path": str(hpath),
                            "history_scope": history_scope,
                            "scorer_revision": self.decl.scorer_revision,
                            "harness_revision": self.decl.harness_revision,
                            "seeds": self.decl.seeds,
                        },
                    )
                    validation_ev = self._run_holdout_validation(
                        frozen_cfg=frozen_cfg,
                        identical_configs=identical_configs,
                        previously_seen=previously_seen,
                        prior_use_status=prior_use_status,
                        tuning_winner=tuning_winner,
                    )
            else:
                # Resume after holdout_open without validation: never re-score holdout.
                self._ensure_holdout_history_recorded(self._holdout_digest, frozen_digest)
                previously_seen = holdout_open_ev["prior_use_status"] == "previously_seen"
                validation_ev = self.store.append(
                    "validation",
                    {
                        "status": "incomplete",
                        "dataset_digest": self._holdout_digest,
                        "scorer_revision": self.decl.scorer_revision,
                        "harness_revision": self.decl.harness_revision,
                        "seeds": self.decl.seeds,
                        "prior_use_status": holdout_open_ev["prior_use_status"],
                        "exploratory": previously_seen,
                        "decision": "retain_baseline",
                        "reason": "interrupted validation",
                        "tuning_winner": tuning_winner,
                        "cost": float(state["unfinished_holdout_cost"]),
                    },
                )

        # 8. Report
        if state["report"] is None:
            prior_status = (
                holdout_open_ev["prior_use_status"] if holdout_open_ev is not None else None
            )
            self.store.append(
                "report",
                {
                    "decision": validation_ev["decision"],
                    "reason": validation_ev["reason"],
                    "frozen_config_digest": frozen_digest,
                    "holdout_digest": self._holdout_digest,
                    "prior_use_status": prior_status,
                },
            )

        return generate_report_files(self.run_dir)

    def _run_lever_loop(
        self,
        lev: LeverSpec,
        baseline: Measurement,
        ls: dict[str, Any],
    ) -> tuple[list[ShortlistEntry], Measurement]:
        loop_id = f"lever:{lev.name}"
        trials_used: int = ls["trials_used"]
        miss_streak: int = ls["miss_streak"]
        incumbent: Measurement = ls["incumbent"] or baseline
        eligible: list[Measurement] = list(ls["eligible"])
        tried_keys: set[str] = set(ls["tried_keys"])
        pause_index: int = ls["pause_index"]

        raw_queue = list(ls["queue_override"]) if ls["queue_override"] is not None else list(lev.candidates)
        queue: list[Any] = [v for v in raw_queue if canonical_json(v) not in tried_keys]

        stop_reason = "exhausted"

        if trials_used == 0 and self._total_trials_used >= self.decl.max_total_trials:
            stop_reason = "skipped_max_total_trials"
            queue = []
        elif trials_used == 0 and not self._can_fund_tuning_trial():
            stop_reason = "skipped_cost_ceiling"
            queue = []

        # Handle resume after an unfinished pause event, or after an interrupted trial
        # that hit miss_threshold while budget and candidates still remain.
        pending_pause = ls.get("pending_pause")
        if pending_pause is not None:
            pending_idx = int(pending_pause["pause_index"])
            queue = self._handle_lever_pause(
                loop_id=loop_id,
                pause_index=pending_idx,
                miss_streak=miss_streak,
                queue=queue,
                tried_keys=tried_keys,
                trials_used=trials_used,
                emit_pause=False,
            )
            miss_streak = 0
        elif (
            queue
            and trials_used < self.decl.loop_cap
            and self._total_trials_used < self.decl.max_total_trials
            and self._can_fund_tuning_trial()
            and miss_streak >= self.decl.miss_threshold
        ):
            pause_index += 1
            queue = self._handle_lever_pause(
                loop_id=loop_id,
                pause_index=pause_index,
                miss_streak=miss_streak,
                queue=queue,
                tried_keys=tried_keys,
                trials_used=trials_used,
                emit_pause=True,
            )
            miss_streak = 0

        while queue:
            if trials_used >= self.decl.loop_cap:
                stop_reason = "loop_cap"
                break
            if self._total_trials_used >= self.decl.max_total_trials:
                stop_reason = "max_total_trials"
                break
            if not self._can_fund_tuning_trial():
                stop_reason = "cost_ceiling"
                break

            cand_val = queue.pop(0)
            val_key = canonical_json(cand_val)
            if val_key in tried_keys:
                continue
            tried_keys.add(val_key)

            # Every single-lever trial starts from the ORIGINAL baseline and changes only this lever.
            cfg = dict(self.decl.baseline_config)
            cfg[lev.name] = cand_val

            trials_used += 1
            self._total_trials_used += 1
            trial_id = f"{loop_id}:t{trials_used}"
            rem_loop = self.decl.loop_cap - trials_used
            rem_total = self.decl.max_total_trials - self._total_trials_used

            # Reserve slot BEFORE calling the harness.
            self.store.append(
                "reservation",
                {
                    "loop_id": loop_id,
                    "loop_kind": "lever",
                    "lever_name": lev.name,
                    "candidate_value": cand_val,
                    "trial_ordinal": trials_used,
                    "global_ordinal": self._total_trials_used,
                    "plan_revision": self._plan_revision,
                    "config": cfg,
                    "reference_id": "baseline",
                    "incumbent_id": incumbent.source_id,
                    "remaining_loop_budget": rem_loop,
                    "remaining_total_budget": rem_total,
                    "cost_bound": self.eval_cost_bound,
                },
            )

            try:
                meas = self._measure_config(
                    cfg,
                    stage="tuning",
                    dataset_path=self.decl.tuning_dataset_path,
                    dataset_digest=self._tuning_digest,
                    source_id=trial_id,
                    trial_ordinal=trials_used,
                )
            except HarnessError as exc:
                miss_streak += 1
                err_cost = exc.charged_cost if exc.charged_cost is not None else 0.0
                self._total_cost_spent += err_cost
                self.store.append(
                    "error",
                    {
                        "loop_id": loop_id,
                        "loop_kind": "lever",
                        "lever_name": lev.name,
                        "candidate_value": cand_val,
                        "trial_ordinal": trials_used,
                        "global_ordinal": self._total_trials_used,
                        "plan_revision": self._plan_revision,
                        "config": cfg,
                        "reference_id": "baseline",
                        "incumbent_id": incumbent.source_id,
                        "reason": str(exc),
                        "miss_streak": miss_streak,
                        "remaining_loop_budget": rem_loop,
                        "remaining_total_budget": rem_total,
                        "cost": err_cost,
                    },
                )
            else:
                self._total_cost_spent += meas.cost
                vs_base = evaluate_comparison(
                    meas.scores_by_seed,
                    baseline.scores_by_seed,
                    self.decl.seeds,
                    self.decl.direction,
                    self.decl.min_gain,
                    meas.guardrails_passed,
                )
                vs_inc = evaluate_comparison(
                    meas.scores_by_seed,
                    incumbent.scores_by_seed,
                    self.decl.seeds,
                    self.decl.direction,
                    self.decl.min_gain,
                    meas.guardrails_passed,
                )
                is_eligible = vs_base.meaningful
                is_promoted = vs_inc.meaningful
                prev_inc_id = incumbent.source_id
                if is_eligible:
                    eligible.append(meas)
                if is_promoted:
                    incumbent = meas
                    miss_streak = 0
                else:
                    miss_streak += 1

                self.store.append(
                    "result",
                    {
                        "source_id": trial_id,
                        "loop_id": loop_id,
                        "loop_kind": "lever",
                        "lever_name": lev.name,
                        "candidate_value": cand_val,
                        "trial_ordinal": trials_used,
                        "global_ordinal": self._total_trials_used,
                        "plan_revision": self._plan_revision,
                        "config": cfg,
                        "reference_id": "baseline",
                        "incumbent_id": prev_inc_id,
                        "scores_by_seed": {str(k): v for k, v in meas.scores_by_seed.items()},
                        "secondary_by_seed": {
                            str(k): v for k, v in meas.secondary_by_seed.items()
                        },
                        "guardrails_by_seed": {
                            str(k): v for k, v in meas.guardrails_by_seed.items()
                        },
                        "guardrails_passed": meas.guardrails_passed,
                        "guardrail_failures": {
                            str(k): v for k, v in meas.guardrail_failures.items()
                        },
                        "mean_primary": meas.mean_primary,
                        "gain_vs_baseline": vs_base.gain,
                        "spread_vs_baseline": vs_base.spread,
                        "gain_vs_incumbent": vs_inc.gain,
                        "spread_vs_incumbent": vs_inc.spread,
                        "eligible": is_eligible,
                        "promoted": is_promoted,
                        "miss_streak": miss_streak,
                        "remaining_loop_budget": rem_loop,
                        "remaining_total_budget": rem_total,
                        "cost": meas.cost,
                    },
                )

            # Stop precedence: enforce cap, global cap, exhaustion, or cost BEFORE replanning.
            if trials_used >= self.decl.loop_cap:
                stop_reason = "loop_cap"
                break
            if self._total_trials_used >= self.decl.max_total_trials:
                stop_reason = "max_total_trials"
                break
            if not queue:
                stop_reason = "exhausted"
                break
            if not self._can_fund_tuning_trial():
                stop_reason = "cost_ceiling"
                break

            # Miss threshold check
            if miss_streak >= self.decl.miss_threshold:
                pause_index += 1
                queue = self._handle_lever_pause(
                    loop_id=loop_id,
                    pause_index=pause_index,
                    miss_streak=miss_streak,
                    queue=queue,
                    tried_keys=tried_keys,
                    trials_used=trials_used,
                )
                miss_streak = 0
                if not queue:
                    stop_reason = "exhausted"
                    break

        # Compute shortlist
        base_cand = ShortlistCandidate(
            value=lev.baseline,
            mean_primary=baseline.mean_primary,
            oriented_mean_primary=baseline.oriented_mean_primary,
            trial_ordinal=0,
            source_id="baseline",
            scores_by_seed=baseline.scores_by_seed,
            guardrails_by_seed=baseline.guardrails_by_seed,
            guardrails_passed=baseline.guardrails_passed,
            gain_vs_baseline=0.0,
        )
        elig_cands = []
        for m in eligible:
            deltas = paired_deltas(
                m.scores_by_seed,
                baseline.scores_by_seed,
                self.decl.seeds,
                self.decl.direction,
            )
            gain_vs_base, _ = compute_gain_and_spread(deltas)
            elig_cands.append(
                ShortlistCandidate(
                    value=m.config[lev.name],
                    mean_primary=m.mean_primary,
                    oriented_mean_primary=m.oriented_mean_primary,
                    trial_ordinal=m.trial_ordinal,
                    source_id=m.source_id,
                    scores_by_seed=m.scores_by_seed,
                    guardrails_by_seed=m.guardrails_by_seed,
                    guardrails_passed=m.guardrails_passed,
                    gain_vs_baseline=gain_vs_base,
                )
            )
        entries = rank_shortlist(elig_cands, base_cand, k=self.decl.shortlist_k)
        lever_influence = compute_lever_influence(
            entries,
            baseline.scores_by_seed,
            self.decl.seeds,
            self.decl.direction,
        )

        self.store.append(
            "shortlist",
            {
                "loop_id": loop_id,
                "lever_name": lev.name,
                "k": self.decl.shortlist_k,
                "influence": lever_influence,
                "entries": [
                    {
                        "rank": e.rank,
                        "value": e.value,
                        "mean_primary": e.mean_primary,
                        "oriented_mean_primary": e.oriented_mean_primary,
                        "gain_vs_baseline": e.gain_vs_baseline,
                        "trial_ordinal": e.trial_ordinal,
                        "source_id": e.source_id,
                        "is_baseline": e.is_baseline,
                        "scores_by_seed": {str(k): v for k, v in e.scores_by_seed.items()},
                        "guardrails_by_seed": {
                            str(k): v for k, v in e.guardrails_by_seed.items()
                        },
                    }
                    for e in entries
                ],
            },
        )
        self.store.append(
            "loop_stop",
            {
                "loop_id": loop_id,
                "loop_kind": "lever",
                "stop_reason": stop_reason,
                "trials_used": trials_used,
                "miss_streak": miss_streak,
                "incumbent_id": incumbent.source_id,
                "shortlist_size": len(entries),
            },
        )
        return entries, incumbent

    def _handle_lever_pause(
        self,
        *,
        loop_id: str,
        pause_index: int,
        miss_streak: int,
        queue: list[Any],
        tried_keys: set[str],
        trials_used: int,
        emit_pause: bool = True,
    ) -> list[Any]:
        rem_loop = self.decl.loop_cap - trials_used
        rem_total = self.decl.max_total_trials - self._total_trials_used
        if emit_pause:
            self.store.append(
                "pause",
                {
                    "loop_id": loop_id,
                    "loop_kind": "lever",
                    "pause_index": pause_index,
                    "miss_streak": miss_streak,
                    "remaining_candidates": list(queue),
                    "remaining_loop_budget": rem_loop,
                    "remaining_total_budget": rem_total,
                },
            )
        adv = self.advisor.get_pause_advice(loop_id, pause_index)
        adopted = list(adv.adopted)
        declined = list(adv.declined)
        try:
            new_queue = validate_lever_replan(
                proposed_candidates=adv.proposed_candidates,
                current_queue=queue,
                tried_values=tried_keys,
                extra_fields=adv.raw_extra_fields,
            )
        except ReplanScopeError as exc:
            new_queue = list(queue)
            adopted = []
            rejected_suggestion: dict[str, Any] = {}
            if adv.proposed_candidates is not None:
                rejected_suggestion["candidates"] = adv.proposed_candidates
            if adv.raw_extra_fields:
                rejected_suggestion.update(adv.raw_extra_fields)
            declined.append(
                {
                    "suggestion": rejected_suggestion,
                    "reason": str(exc),
                }
            )
        parent_rev = self._plan_revision
        self._plan_revision += 1
        self.store.append(
            "replan",
            {
                "revision": self._plan_revision,
                "parent_revision": parent_rev,
                "affected_loop": loop_id,
                "pause_index": pause_index,
                "candidates": list(new_queue),
                "council_mode": adv.council_mode,
                "critiques": adv.critiques,
                "consolidation": adv.consolidation,
                "adopted": adopted,
                "declined": declined,
                "unavailable_reason": adv.unavailable_reason,
            },
        )
        return new_queue

    def _compute_default_combination_summary(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        baseline: Measurement,
    ) -> dict[str, Any]:
        """Compute per-lever influence screening and the default combination plan suggestion."""
        all_lever_names = [lev.name for lev in self.decl.levers]
        influences = {
            name: compute_lever_influence(
                shortlists.get(name, []),
                baseline.scores_by_seed,
                self.decl.seeds,
                self.decl.direction,
            )
            for name in all_lever_names
        }
        max_influence, influence_decisions, default_included_levers = select_influential_levers(
            all_lever_names,
            influences,
            self.decl.combination_min_influence_share,
        )
        default_search_space_size = count_combination_search_space(
            shortlists, default_included_levers, self.decl.baseline_config
        )
        first_10 = generate_combination_tuples(
            shortlists,
            default_included_levers,
            self.decl.baseline_config,
            limit=10,
        )
        default_plan = {
            "included_levers": list(default_included_levers),
            "strategy": "gain_sum_then_rank_sum",
            "search_space_size": default_search_space_size,
            "first_tuples": [
                {
                    "config": dict(c.config),
                    "gain_sum": c.gain_sum,
                    "rank_sum": c.rank_sum,
                    "rank_tuple": list(c.rank_tuple),
                }
                for c in first_10
            ],
        }
        return {
            "all_lever_names": all_lever_names,
            "influences": influences,
            "max_influence": max_influence,
            "influence_decisions": influence_decisions,
            "default_included_levers": default_included_levers,
            "default_search_space_size": default_search_space_size,
            "default_plan": default_plan,
        }

    def _emit_combination_checkpoint(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        baseline: Measurement,
    ) -> dict[str, Any]:
        """Append the combination_checkpoint event summarizing lever shortlists and default plan."""
        summary = self._compute_default_combination_summary(shortlists, baseline)
        lev_by_name = {lev.name: lev for lev in self.decl.levers}
        checkpoint_levers = [
            {
                "name": d.lever_name,
                "baseline": lev_by_name[d.lever_name].baseline,
                "shortlist": [
                    {
                        "value": e.value,
                        "rank": e.rank,
                        "mean_primary": e.mean_primary,
                        "gain_vs_baseline": e.gain_vs_baseline,
                        "is_baseline": e.is_baseline,
                    }
                    for e in shortlists.get(d.lever_name, [])
                ],
                "influence": d.influence,
                "share": d.share,
                "default_included": d.included,
            }
            for d in summary["influence_decisions"]
        ]
        return self.store.append(
            "combination_checkpoint",
            {
                "levers": checkpoint_levers,
                "max_influence": summary["max_influence"],
                "combination_min_influence_share": self.decl.combination_min_influence_share,
                "default_plan": summary["default_plan"],
            },
        )

    _EXCLUDED_TOO_EXPENSIVE_REASON = "exact exclusion count exceeded work bound"

    @staticmethod
    def _advice_plan_payload(plan_adv: Any) -> dict[str, Any]:
        return {
            "reason": plan_adv.reason,
            "levers": plan_adv.levers,
            "exclude": plan_adv.exclude,
            "order": plan_adv.order,
        }

    @staticmethod
    def _excluded_tuple_fields(
        excluded_count: int | None,
        excluded_reason: str | None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {"excluded_tuples": excluded_count}
        if excluded_count is None:
            fields["search_space_excluded"] = None
            fields["excluded_tuples_reason"] = excluded_reason
        return fields

    @classmethod
    def _combination_plan_payload(
        cls,
        *,
        source: str,
        reason: str | None,
        levers: list[str],
        exclude: list[dict[str, Any]],
        order: list[dict[str, Any]],
        declined: list[dict[str, Any]],
        search_space_size: int,
        excluded_count: int | None,
        excluded_reason: str | None,
        default_plan: dict[str, Any],
        plan_digest: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "source": source,
            "reason": reason,
            "levers": list(levers),
            "exclude": exclude,
            "order": order,
            "declined": declined,
            "search_space_size": search_space_size,
            "default_plan": default_plan,
        }
        payload.update(cls._excluded_tuple_fields(excluded_count, excluded_reason))
        if plan_digest is not None:
            payload["plan_digest"] = plan_digest
        return payload

    def _resolve_existing_combination_plan(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        summary: dict[str, Any],
        *,
        existing_plan: dict[str, Any],
        combo_started: bool,
    ) -> dict[str, Any]:
        default_included_levers: list[str] = summary["default_included_levers"]
        default_plan: dict[str, Any] = summary["default_plan"]
        chosen_levers = list(existing_plan.get("levers", default_included_levers))
        applied_excludes = [dict(p) for p in existing_plan.get("exclude", [])]
        explicit_order_cands: list[CombinationCandidate] = []
        for cfg in existing_plan.get("order", []):
            if not isinstance(cfg, dict):
                continue
            cand = build_combination_candidate(
                cfg, shortlists, chosen_levers, self.decl.baseline_config
            )
            if cand is not None:
                explicit_order_cands.append(cand)
        search_space_size = count_combination_search_space(
            shortlists, chosen_levers, self.decl.baseline_config
        )
        excluded_count: int | None = (
            count_excluded_combination_tuples(
                shortlists, chosen_levers, self.decl.baseline_config, applied_excludes
            )
            if applied_excludes
            else 0
        )
        excluded_reason: str | None = (
            self._EXCLUDED_TOO_EXPENSIVE_REASON if excluded_count is None else None
        )

        plan_adv = self.advisor.get_combination_plan()
        if plan_adv is not None:
            adv_payload = self._advice_plan_payload(plan_adv)
            adv_digest = sha256_canonical(adv_payload)
            same_as_existing = (
                existing_plan.get("source") == "agent"
                and existing_plan.get("plan_digest") == adv_digest
            )
            if not same_as_existing:
                decline_reason = (
                    "combination search already started"
                    if combo_started
                    else "combination plan already recorded"
                )
                declined_payload = self._combination_plan_payload(
                    source=existing_plan.get("source", "default"),
                    reason=existing_plan.get("reason"),
                    levers=chosen_levers,
                    exclude=applied_excludes,
                    order=[dict(c.config) for c in explicit_order_cands],
                    declined=[
                        {
                            "part": "combination_plan",
                            "item": adv_payload,
                            "reason": decline_reason,
                        }
                    ],
                    search_space_size=search_space_size,
                    excluded_count=excluded_count,
                    excluded_reason=excluded_reason,
                    default_plan=default_plan,
                    plan_digest=existing_plan.get("plan_digest"),
                )
                self.store.append("combination_plan", declined_payload)

        return {
            "summary": summary,
            "lever_names": chosen_levers,
            "applied_excludes": applied_excludes,
            "explicit_order_cands": explicit_order_cands,
            "search_space_size": search_space_size,
            "excluded_count": excluded_count,
            "excluded_reason": excluded_reason,
            "plan_active": True,
        }

    def _resolve_started_default_combination_plan(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        summary: dict[str, Any],
        *,
        recorded_included_levers: list[str] | None,
    ) -> dict[str, Any]:
        default_included_levers: list[str] = summary["default_included_levers"]
        default_plan: dict[str, Any] = summary["default_plan"]
        chosen_levers = (
            list(recorded_included_levers)
            if recorded_included_levers is not None
            else list(default_included_levers)
        )
        search_space_size = count_combination_search_space(
            shortlists, chosen_levers, self.decl.baseline_config
        )
        plan_adv = self.advisor.get_combination_plan()
        if plan_adv is not None:
            self.store.append(
                "combination_plan",
                self._combination_plan_payload(
                    source="default",
                    reason=None,
                    levers=chosen_levers,
                    exclude=[],
                    order=[],
                    declined=[
                        {
                            "part": "combination_plan",
                            "item": self._advice_plan_payload(plan_adv),
                            "reason": "combination search already started",
                        }
                    ],
                    search_space_size=search_space_size,
                    excluded_count=0,
                    excluded_reason=None,
                    default_plan=default_plan,
                ),
            )
        return {
            "summary": summary,
            "lever_names": chosen_levers,
            "applied_excludes": [],
            "explicit_order_cands": [],
            "search_space_size": search_space_size,
            "excluded_count": 0,
            "excluded_reason": None,
            "plan_active": False,
        }

    def _resolve_fresh_combination_plan(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        summary: dict[str, Any],
        *,
        has_checkpoint: bool,
    ) -> dict[str, Any]:
        all_lever_names: list[str] = summary["all_lever_names"]
        default_included_levers: list[str] = summary["default_included_levers"]
        default_plan: dict[str, Any] = summary["default_plan"]
        baseline_key = canonical_json(self.decl.baseline_config)

        plan_adv = self.advisor.get_combination_plan()
        plan_digest: str | None = None
        if plan_adv is None:
            chosen_levers = list(default_included_levers)
            applied_excludes: list[dict[str, Any]] = []
            explicit_order_cands: list[CombinationCandidate] = []
            declined_parts: list[dict[str, Any]] = []
            source = "default"
            plan_reason: str | None = None
            emit_plan = has_checkpoint
        else:
            source = "agent"
            plan_reason = plan_adv.reason
            plan_digest = sha256_canonical(self._advice_plan_payload(plan_adv))
            emit_plan = True
            declined_parts = []
            all_lever_set = set(all_lever_names)
            shortlist_keys_by_lever = {
                name: {canonical_json(e.value) for e in shortlists.get(name, [])}
                for name in all_lever_names
            }
            has_eligible = {
                name: any(not e.is_baseline for e in shortlists.get(name, []))
                for name in all_lever_names
            }

            if plan_adv.levers is None:
                chosen_levers = list(default_included_levers)
            elif len(plan_adv.levers) == 0:
                chosen_levers = []
            else:
                valid_levers: list[str] = []
                seen_levers: set[str] = set()
                for lname in plan_adv.levers:
                    if lname not in all_lever_set:
                        declined_parts.append(
                            {
                                "part": "levers",
                                "item": lname,
                                "reason": f"Unknown lever {lname!r}",
                            }
                        )
                        continue
                    if not has_eligible[lname]:
                        declined_parts.append(
                            {
                                "part": "levers",
                                "item": lname,
                                "reason": f"Lever {lname!r} has no eligible setting",
                            }
                        )
                        continue
                    if lname not in seen_levers:
                        seen_levers.add(lname)
                        valid_levers.append(lname)
                if valid_levers:
                    chosen_levers = valid_levers
                else:
                    chosen_levers = list(default_included_levers)
                    declined_parts.append(
                        {
                            "part": "levers",
                            "item": list(plan_adv.levers),
                            "reason": (
                                "All named levers in combination_plan were declined; "
                                f"falling back to default lever set {default_included_levers}"
                            ),
                        }
                    )

            applied_excludes = []
            for pat in plan_adv.exclude or []:
                bad_reason: str | None = None
                for k, v in pat.items():
                    if k not in all_lever_set:
                        bad_reason = f"Unknown lever {k!r} in exclude pattern"
                        break
                    if canonical_json(v) not in shortlist_keys_by_lever[k]:
                        bad_reason = f"Value {v!r} is not in lever {k!r} shortlist"
                        break
                if bad_reason is not None:
                    declined_parts.append(
                        {
                            "part": "exclude",
                            "item": dict(pat),
                            "reason": bad_reason,
                        }
                    )
                else:
                    applied_excludes.append(dict(pat))

            explicit_order_cands = []
            seen_order_keys: set[str] = set()
            chosen_lever_set = set(chosen_levers)
            for entry in plan_adv.order or []:
                bad_reason = None
                for k, v in entry.items():
                    if k not in all_lever_set:
                        bad_reason = f"Unknown lever {k!r} in order entry"
                        break
                    if k not in chosen_lever_set:
                        if canonical_json(v) != canonical_json(self.decl.baseline_config[k]):
                            bad_reason = (
                                f"Lever {k!r} is not in the combination plan lever set"
                            )
                            break
                    elif canonical_json(v) not in shortlist_keys_by_lever[k]:
                        bad_reason = f"Value {v!r} is not in lever {k!r} shortlist"
                        break
                if bad_reason is not None:
                    declined_parts.append(
                        {
                            "part": "order",
                            "item": dict(entry),
                            "reason": bad_reason,
                        }
                    )
                    continue

                full_cfg = dict(self.decl.baseline_config)
                full_cfg.update(entry)
                if canonical_json(full_cfg) == baseline_key:
                    declined_parts.append(
                        {
                            "part": "order",
                            "item": dict(entry),
                            "reason": "Order entry cannot be the full baseline configuration",
                        }
                    )
                    continue

                cand = build_combination_candidate(
                    full_cfg, shortlists, chosen_levers, self.decl.baseline_config
                )
                if cand is None:
                    declined_parts.append(
                        {
                            "part": "order",
                            "item": dict(entry),
                            "reason": "Order entry is not a valid shortlisted combination tuple",
                        }
                    )
                    continue

                if applied_excludes and is_excluded_config(cand.config, applied_excludes):
                    declined_parts.append(
                        {
                            "part": "order",
                            "item": dict(entry),
                            "reason": "Order entry matches an exclude pattern",
                        }
                    )
                    continue

                cfg_key = canonical_json(cand.config)
                if cfg_key not in seen_order_keys:
                    seen_order_keys.add(cfg_key)
                    explicit_order_cands.append(cand)

        search_space_size = count_combination_search_space(
            shortlists, chosen_levers, self.decl.baseline_config
        )
        excluded_count: int | None = (
            count_excluded_combination_tuples(
                shortlists, chosen_levers, self.decl.baseline_config, applied_excludes
            )
            if applied_excludes
            else 0
        )
        excluded_reason: str | None = (
            self._EXCLUDED_TOO_EXPENSIVE_REASON if excluded_count is None else None
        )

        if emit_plan:
            plan_payload = self._combination_plan_payload(
                source=source,
                reason=plan_reason,
                levers=chosen_levers,
                exclude=applied_excludes,
                order=[dict(c.config) for c in explicit_order_cands],
                declined=declined_parts,
                search_space_size=search_space_size,
                excluded_count=excluded_count,
                excluded_reason=excluded_reason,
                default_plan=default_plan,
                plan_digest=plan_digest,
            )
            self.store.append("combination_plan", plan_payload)

        return {
            "summary": summary,
            "lever_names": chosen_levers,
            "applied_excludes": applied_excludes,
            "explicit_order_cands": explicit_order_cands,
            "search_space_size": search_space_size,
            "excluded_count": excluded_count,
            "excluded_reason": excluded_reason,
            "plan_active": emit_plan,
        }

    def _resolve_combination_plan(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        baseline: Measurement,
        *,
        existing_plan: dict[str, Any] | None,
        has_checkpoint: bool,
        combo_started: bool = False,
        recorded_included_levers: list[str] | None = None,
    ) -> dict[str, Any]:
        """Resolve the active combination plan (agent or default) and emit combination_plan if needed."""
        summary = self._compute_default_combination_summary(shortlists, baseline)
        if existing_plan is not None:
            return self._resolve_existing_combination_plan(
                shortlists,
                summary,
                existing_plan=existing_plan,
                combo_started=combo_started,
            )
        if combo_started:
            return self._resolve_started_default_combination_plan(
                shortlists,
                summary,
                recorded_included_levers=recorded_included_levers,
            )
        return self._resolve_fresh_combination_plan(
            shortlists,
            summary,
            has_checkpoint=has_checkpoint,
        )

    def _run_combination_loop(
        self,
        shortlists: dict[str, list[ShortlistEntry]],
        baseline: Measurement,
        ls: dict[str, Any],
        *,
        existing_plan: dict[str, Any] | None = None,
        has_checkpoint: bool = False,
    ) -> Measurement:
        loop_id = "combination"
        combo_started = (
            bool(ls.get("started"))
            or bool(ls.get("has_reservation"))
            or ls.get("trials_used", 0) > 0
        )
        resolved = self._resolve_combination_plan(
            shortlists,
            baseline,
            existing_plan=existing_plan,
            has_checkpoint=has_checkpoint,
            combo_started=combo_started,
            recorded_included_levers=ls.get("included_levers"),
        )
        summary = resolved["summary"]
        max_influence = summary["max_influence"]
        influence_decisions = summary["influence_decisions"]
        lever_names: list[str] = resolved["lever_names"]
        applied_excludes: list[dict[str, Any]] = resolved["applied_excludes"]
        explicit_order_cands: list[CombinationCandidate] = resolved["explicit_order_cands"]
        search_space_size: int = resolved["search_space_size"]
        excluded_count: int | None = resolved["excluded_count"]
        excluded_reason: str | None = resolved["excluded_reason"]
        plan_active: bool = resolved["plan_active"]
        baseline_key = canonical_json(self.decl.baseline_config)

        trials_used: int = ls["trials_used"]
        miss_streak: int = ls["miss_streak"]
        incumbent: Measurement = ls["incumbent"] or baseline
        tried_config_keys: set[str] = set(ls["tried_config_keys"])
        pause_index: int = ls["pause_index"]
        measured_count: int = ls["measured_count"]

        all_excluded = (
            search_space_size > 0
            and excluded_count is not None
            and excluded_count >= search_space_size
        )

        exclusion_fallback_reason: str | None = ls.get("exclusion_fallback_reason")
        stop_reason = (
            "exclusion_work_limit" if exclusion_fallback_reason is not None else "exhausted"
        )
        already_stopped = False
        if trials_used >= self.decl.combination_cap:
            stop_reason = "loop_cap"
            already_stopped = True
        elif self._total_trials_used >= self.decl.max_total_trials:
            stop_reason = "skipped_max_total_trials" if trials_used == 0 else "max_total_trials"
            already_stopped = True
        elif not self._can_fund_tuning_trial():
            stop_reason = "skipped_cost_ceiling" if trials_used == 0 else "cost_ceiling"
            already_stopped = True

        remaining_cap = max(0, self.decl.combination_cap - trials_used)
        remaining_total = max(0, self.decl.max_total_trials - self._total_trials_used)
        buffer_limit = min(remaining_cap, remaining_total)

        queue_cands: list[CombinationCandidate] = []
        if not (search_space_size == 0 or all_excluded) and not already_stopped and buffer_limit > 0:
            if ls["queue_override"] is not None:
                for item in ls["queue_override"]:
                    if not isinstance(item, dict):
                        continue
                    cand = build_combination_candidate(
                        item, shortlists, lever_names, self.decl.baseline_config
                    )
                    if cand is None:
                        continue
                    if applied_excludes and is_excluded_config(cand.config, applied_excludes):
                        continue
                    cfg_key = canonical_json(cand.config)
                    if cfg_key not in tried_config_keys and cfg_key != baseline_key:
                        queue_cands.append(cand)
            else:
                walk_state: dict[str, Any] = {}
                for cand in iter_planned_combination_tuples(
                    shortlists,
                    lever_names,
                    self.decl.baseline_config,
                    explicit_order=explicit_order_cands,
                    exclude_patterns=applied_excludes,
                    max_consecutive_excluded=(
                        MAX_EXCLUSION_COUNT_STEPS if excluded_count is None else None
                    ),
                    walk_state=walk_state,
                ):
                    cfg_key = canonical_json(cand.config)
                    if cfg_key in tried_config_keys:
                        continue
                    queue_cands.append(cand)
                    if len(queue_cands) >= buffer_limit:
                        break
                if walk_state.get("exclusion_limit_hit"):
                    exclusion_fallback_reason = (
                        f"stopped after {MAX_EXCLUSION_COUNT_STEPS} consecutive excluded candidates"
                    )
                    stop_reason = "exclusion_work_limit"

        if not ls.get("started"):
            start_payload: dict[str, Any] = {
                "loop_id": loop_id,
                "loop_kind": "combination",
                "strategy": "gain_sum_then_rank_sum",
                "combination_min_influence_share": self.decl.combination_min_influence_share,
                "max_influence": max_influence,
                "lever_influences": [
                    {
                        "lever_name": d.lever_name,
                        "influence": d.influence,
                        "share": d.share,
                        "included": d.included,
                    }
                    for d in influence_decisions
                ],
                "included_levers": lever_names,
                "search_space_size": search_space_size,
            }
            if plan_active:
                start_payload.update(
                    self._excluded_tuple_fields(excluded_count, excluded_reason)
                )
            if exclusion_fallback_reason is not None:
                start_payload["exclusion_fallback_reason"] = exclusion_fallback_reason
            self.store.append("loop_start", start_payload)

        if search_space_size == 0 or all_excluded:
            stop_payload: dict[str, Any] = {
                "loop_id": loop_id,
                "loop_kind": "combination",
                "strategy": "gain_sum_then_rank_sum",
                "stop_reason": "nothing_to_search" if trials_used == 0 else "exhausted",
                "trials_used": trials_used,
                "evaluated_tuples": measured_count,
                "search_space_size": search_space_size,
                "coverage": None,
                "miss_streak": miss_streak,
                "incumbent_id": incumbent.source_id,
            }
            if all_excluded:
                stop_payload["fallback_reason"] = "all combination tuples excluded"
            if plan_active:
                stop_payload.update(
                    self._excluded_tuple_fields(excluded_count, excluded_reason)
                )
            self.store.append("loop_stop", stop_payload)
            return incumbent

        pending_pause = ls.get("pending_pause")
        if pending_pause is not None:
            pending_idx = int(pending_pause["pause_index"])
            queue_cands = self._handle_combination_pause(
                pause_index=pending_idx,
                miss_streak=miss_streak,
                queue_cands=queue_cands,
                shortlists=shortlists,
                lever_names=lever_names,
                tried_config_keys=tried_config_keys,
                baseline_key=baseline_key,
                trials_used=trials_used,
                exclude_patterns=applied_excludes,
                exclusion_fallback_reason=exclusion_fallback_reason,
                emit_pause=False,
            )
            miss_streak = 0
        elif (
            queue_cands
            and trials_used < self.decl.combination_cap
            and self._total_trials_used < self.decl.max_total_trials
            and self._can_fund_tuning_trial()
            and miss_streak >= self.decl.miss_threshold
        ):
            pause_index += 1
            queue_cands = self._handle_combination_pause(
                pause_index=pause_index,
                miss_streak=miss_streak,
                queue_cands=queue_cands,
                shortlists=shortlists,
                lever_names=lever_names,
                tried_config_keys=tried_config_keys,
                baseline_key=baseline_key,
                trials_used=trials_used,
                exclude_patterns=applied_excludes,
                exclusion_fallback_reason=exclusion_fallback_reason,
                emit_pause=True,
            )
            miss_streak = 0

        while queue_cands:
            if trials_used >= self.decl.combination_cap:
                stop_reason = "loop_cap"
                break
            if self._total_trials_used >= self.decl.max_total_trials:
                stop_reason = "max_total_trials"
                break
            if not self._can_fund_tuning_trial():
                stop_reason = "cost_ceiling"
                break

            cand = queue_cands.pop(0)
            cfg_key = canonical_json(cand.config)
            if cfg_key in tried_config_keys or cfg_key == baseline_key:
                continue
            tried_config_keys.add(cfg_key)
            cfg = dict(cand.config)

            trials_used += 1
            self._total_trials_used += 1
            trial_id = f"combination:t{trials_used}"
            rem_loop = self.decl.combination_cap - trials_used
            rem_total = self.decl.max_total_trials - self._total_trials_used

            self.store.append(
                "reservation",
                {
                    "loop_id": loop_id,
                    "loop_kind": "combination",
                    "rank_tuple": list(cand.rank_tuple),
                    "rank_sum": cand.rank_sum,
                    "gain_sum": cand.gain_sum,
                    "source_ids": cand.source_ids,
                    "trial_ordinal": trials_used,
                    "global_ordinal": self._total_trials_used,
                    "plan_revision": self._plan_revision,
                    "config": cfg,
                    "reference_id": "baseline",
                    "incumbent_id": incumbent.source_id,
                    "remaining_loop_budget": rem_loop,
                    "remaining_total_budget": rem_total,
                    "cost_bound": self.eval_cost_bound,
                },
            )

            try:
                meas = self._measure_config(
                    cfg,
                    stage="tuning",
                    dataset_path=self.decl.tuning_dataset_path,
                    dataset_digest=self._tuning_digest,
                    source_id=trial_id,
                    trial_ordinal=trials_used,
                )
            except HarnessError as exc:
                miss_streak += 1
                err_cost = exc.charged_cost if exc.charged_cost is not None else 0.0
                self._total_cost_spent += err_cost
                self.store.append(
                    "error",
                    {
                        "loop_id": loop_id,
                        "loop_kind": "combination",
                        "rank_tuple": list(cand.rank_tuple),
                        "trial_ordinal": trials_used,
                        "global_ordinal": self._total_trials_used,
                        "plan_revision": self._plan_revision,
                        "config": cfg,
                        "reference_id": "baseline",
                        "incumbent_id": incumbent.source_id,
                        "reason": str(exc),
                        "miss_streak": miss_streak,
                        "remaining_loop_budget": rem_loop,
                        "remaining_total_budget": rem_total,
                        "cost": err_cost,
                    },
                )
            else:
                self._total_cost_spent += meas.cost
                measured_count += 1
                vs_base = evaluate_comparison(
                    meas.scores_by_seed,
                    baseline.scores_by_seed,
                    self.decl.seeds,
                    self.decl.direction,
                    self.decl.min_gain,
                    meas.guardrails_passed,
                )
                vs_inc = evaluate_comparison(
                    meas.scores_by_seed,
                    incumbent.scores_by_seed,
                    self.decl.seeds,
                    self.decl.direction,
                    self.decl.min_gain,
                    meas.guardrails_passed,
                )
                is_promoted = vs_inc.meaningful
                prev_inc_id = incumbent.source_id
                if is_promoted:
                    incumbent = meas
                    miss_streak = 0
                else:
                    miss_streak += 1

                self.store.append(
                    "result",
                    {
                        "source_id": trial_id,
                        "loop_id": loop_id,
                        "loop_kind": "combination",
                        "rank_tuple": list(cand.rank_tuple),
                        "rank_sum": cand.rank_sum,
                        "gain_sum": cand.gain_sum,
                        "trial_ordinal": trials_used,
                        "global_ordinal": self._total_trials_used,
                        "plan_revision": self._plan_revision,
                        "config": cfg,
                        "reference_id": "baseline",
                        "incumbent_id": prev_inc_id,
                        "scores_by_seed": {str(k): v for k, v in meas.scores_by_seed.items()},
                        "secondary_by_seed": {
                            str(k): v for k, v in meas.secondary_by_seed.items()
                        },
                        "guardrails_by_seed": {
                            str(k): v for k, v in meas.guardrails_by_seed.items()
                        },
                        "guardrails_passed": meas.guardrails_passed,
                        "guardrail_failures": {
                            str(k): v for k, v in meas.guardrail_failures.items()
                        },
                        "mean_primary": meas.mean_primary,
                        "gain_vs_baseline": vs_base.gain,
                        "spread_vs_baseline": vs_base.spread,
                        "gain_vs_incumbent": vs_inc.gain,
                        "spread_vs_incumbent": vs_inc.spread,
                        "eligible": vs_base.meaningful,
                        "promoted": is_promoted,
                        "miss_streak": miss_streak,
                        "remaining_loop_budget": rem_loop,
                        "remaining_total_budget": rem_total,
                        "cost": meas.cost,
                    },
                )

            # Stop precedence: enforce cap, global cap, exhaustion, or cost BEFORE replanning.
            if trials_used >= self.decl.combination_cap:
                stop_reason = "loop_cap"
                break
            if self._total_trials_used >= self.decl.max_total_trials:
                stop_reason = "max_total_trials"
                break
            if not queue_cands:
                stop_reason = (
                    "exclusion_work_limit"
                    if exclusion_fallback_reason is not None
                    else "exhausted"
                )
                break
            if not self._can_fund_tuning_trial():
                stop_reason = "cost_ceiling"
                break

            if miss_streak >= self.decl.miss_threshold:
                pause_index += 1
                queue_cands = self._handle_combination_pause(
                    pause_index=pause_index,
                    miss_streak=miss_streak,
                    queue_cands=queue_cands,
                    shortlists=shortlists,
                    lever_names=lever_names,
                    tried_config_keys=tried_config_keys,
                    baseline_key=baseline_key,
                    trials_used=trials_used,
                    exclude_patterns=applied_excludes,
                    exclusion_fallback_reason=exclusion_fallback_reason,
                    emit_pause=True,
                )
                miss_streak = 0
                if not queue_cands:
                    stop_reason = (
                        "exclusion_work_limit"
                        if exclusion_fallback_reason is not None
                        else "exhausted"
                    )
                    break

        effective_search_space = (
            search_space_size - excluded_count
            if excluded_count is not None
            else search_space_size
        )
        coverage = (
            measured_count / effective_search_space if effective_search_space > 0 else None
        )
        final_stop_payload: dict[str, Any] = {
            "loop_id": loop_id,
            "loop_kind": "combination",
            "strategy": "gain_sum_then_rank_sum",
            "stop_reason": stop_reason,
            "trials_used": trials_used,
            "evaluated_tuples": measured_count,
            "search_space_size": search_space_size,
            "coverage": coverage,
            "miss_streak": miss_streak,
            "incumbent_id": incumbent.source_id,
        }
        if plan_active:
            final_stop_payload.update(
                self._excluded_tuple_fields(excluded_count, excluded_reason)
            )
        if exclusion_fallback_reason is not None:
            final_stop_payload["fallback_reason"] = exclusion_fallback_reason
        self.store.append("loop_stop", final_stop_payload)
        return incumbent

    def _handle_combination_pause(
        self,
        *,
        pause_index: int,
        miss_streak: int,
        queue_cands: list[CombinationCandidate],
        shortlists: dict[str, list[ShortlistEntry]],
        lever_names: list[str],
        tried_config_keys: set[str],
        baseline_key: str,
        trials_used: int,
        exclude_patterns: list[dict[str, Any]] | None = None,
        exclusion_fallback_reason: str | None = None,
        emit_pause: bool = True,
    ) -> list[CombinationCandidate]:
        loop_id = "combination"
        rem_loop = self.decl.combination_cap - trials_used
        rem_total = self.decl.max_total_trials - self._total_trials_used
        queue_keys = [canonical_json(c.config) for c in queue_cands]
        if emit_pause:
            self.store.append(
                "pause",
                {
                    "loop_id": loop_id,
                    "loop_kind": "combination",
                    "pause_index": pause_index,
                    "miss_streak": miss_streak,
                    "remaining_candidates": [c.config for c in queue_cands],
                    "remaining_loop_budget": rem_loop,
                    "remaining_total_budget": rem_total,
                },
            )
        adv = self.advisor.get_pause_advice(loop_id, pause_index)
        adopted = list(adv.adopted)
        declined = list(adv.declined)
        built_by_key: dict[str, CombinationCandidate] = {
            canonical_json(c.config): c for c in queue_cands
        }

        def _is_allowed(cfg: dict[str, Any]) -> bool:
            cand = build_combination_candidate(
                cfg, shortlists, lever_names, self.decl.baseline_config
            )
            if cand is None:
                return False
            if exclude_patterns and is_excluded_config(cand.config, exclude_patterns):
                return False
            built_by_key[canonical_json(cand.config)] = cand
            return True

        try:
            new_keys = validate_combination_replan(
                proposed_candidates=adv.proposed_candidates,
                current_queue_keys=queue_keys,
                is_allowed_config=_is_allowed,
                tried_config_keys=tried_config_keys,
                baseline_key=baseline_key,
                extra_fields=adv.raw_extra_fields,
            )
            new_cands = [built_by_key[k] for k in new_keys]
        except ReplanScopeError as exc:
            new_cands = list(queue_cands)
            adopted = []
            rejected_suggestion: dict[str, Any] = {}
            if adv.proposed_candidates is not None:
                rejected_suggestion["candidates"] = adv.proposed_candidates
            if adv.raw_extra_fields:
                rejected_suggestion.update(adv.raw_extra_fields)
            declined.append(
                {
                    "suggestion": rejected_suggestion,
                    "reason": str(exc),
                }
            )
        parent_rev = self._plan_revision
        self._plan_revision += 1
        replan_payload: dict[str, Any] = {
            "revision": self._plan_revision,
            "parent_revision": parent_rev,
            "affected_loop": loop_id,
            "pause_index": pause_index,
            "candidates": [c.config for c in new_cands],
            "council_mode": adv.council_mode,
            "critiques": adv.critiques,
            "consolidation": adv.consolidation,
            "adopted": adopted,
            "declined": declined,
            "unavailable_reason": adv.unavailable_reason,
        }
        if exclusion_fallback_reason is not None:
            replan_payload["exclusion_fallback_reason"] = exclusion_fallback_reason
        self.store.append("replan", replan_payload)
        return new_cands

    def _holdout_per_case_deltas(
        self, base_ho: Measurement, cand_ho: Measurement
    ) -> tuple[list[float] | None, str | None]:
        """Oriented treatment-minus-control difference per experimental unit.

        Each case's difference is averaged over seeds, then cases are averaged within their
        unit (the case itself, or its user or session).
        """
        assert self.decl.design is not None
        try:
            units = load_case_units(
                self.decl.holdout_dataset_path, self.decl.design.assignment_unit
            )
        except PreflightError as exc:
            return None, str(exc)
        case_ids = sorted(units)
        expected = set(case_ids)
        for label, meas in (("control", base_ho), ("treatment", cand_ho)):
            for seed in self.decl.seeds:
                per_case = meas.per_case_by_seed.get(seed)
                if per_case is None:
                    return None, f"{label} seed {seed} has no per_case scores"
                if set(per_case) != expected:
                    return None, (
                        f"{label} seed {seed} per_case IDs do not match the holdout case IDs"
                    )
        by_unit: dict[str, list[float]] = {}
        for cid in case_ids:
            per_seed = [
                oriented_delta(
                    cand_ho.per_case_by_seed[s][cid],
                    base_ho.per_case_by_seed[s][cid],
                    self.decl.direction,
                )
                for s in self.decl.seeds
            ]
            by_unit.setdefault(units[cid], []).append(sum(per_seed) / len(per_seed))
        # One observation per experimental unit: cases from the same user or session are
        # averaged so they are not counted as independent evidence.
        deltas = [sum(v) / len(v) for _, v in sorted(by_unit.items())]
        return deltas, None

    def _run_holdout_validation(
        self,
        *,
        frozen_cfg: dict[str, Any],
        identical_configs: bool,
        previously_seen: bool,
        prior_use_status: str,
        tuning_winner: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if self.eval_cost_bound is not None:
            evals_needed = 1.0 if identical_configs else 2.0
            self.store.append(
                "stage_reservation",
                {
                    "stage": "holdout",
                    "config": frozen_cfg,
                    "identical_configs": identical_configs,
                    "cost_bound": evals_needed * self.eval_cost_bound,
                },
            )
        spent_so_far = 0.0
        try:
            base_ho = self._measure_config(
                self.decl.baseline_config,
                stage="holdout",
                dataset_path=self.decl.holdout_dataset_path,
                dataset_digest=self._holdout_digest,
                source_id="holdout_baseline",
            )
            spent_so_far += base_ho.cost
            if identical_configs:
                cand_ho = base_ho
                total_cost = base_ho.cost
            else:
                cand_ho = self._measure_config(
                    frozen_cfg,
                    stage="holdout",
                    dataset_path=self.decl.holdout_dataset_path,
                    dataset_digest=self._holdout_digest,
                    source_id="holdout_candidate",
                )
                total_cost = base_ho.cost + cand_ho.cost
        except HarnessError as exc:
            err_cost = spent_so_far + (
                exc.charged_cost if exc.charged_cost is not None else 0.0
            )
            self._total_cost_spent += err_cost
            return self.store.append(
                "validation",
                {
                    "status": "incomplete",
                    "dataset_digest": self._holdout_digest,
                    "scorer_revision": self.decl.scorer_revision,
                    "harness_revision": self.decl.harness_revision,
                    "seeds": self.decl.seeds,
                    "prior_use_status": prior_use_status,
                    "exploratory": previously_seen,
                    "decision": "retain_baseline",
                    "reason": "incomplete",
                    "error": str(exc),
                    "tuning_winner": tuning_winner,
                    "cost": err_cost,
                },
            )

        self._total_cost_spent += total_cost
        comp = evaluate_comparison(
            cand_ho.scores_by_seed,
            base_ho.scores_by_seed,
            self.decl.seeds,
            self.decl.direction,
            self.decl.min_gain,
            cand_ho.guardrails_passed,
        )

        if identical_configs:
            decision = "retain_baseline"
            reason = "flat"
        elif not comp.guardrails_passed:
            decision = "retain_baseline"
            reason = "guardrail failure"
        elif not comp.meaningful:
            decision = "retain_baseline"
            reason = comp.reason  # "flat" or "noisy"
        elif previously_seen:
            decision = "retain_baseline"
            reason = "previously seen"
        else:
            decision = "recommend_candidate"
            reason = "meaningful_improvement"

        results_check: dict[str, Any] | None = None
        if self.decl.design is not None and not identical_configs:
            metrics = [c.metric for c in self.decl.design.secondary_constraints]
            per_case_deltas, per_case_problem = self._holdout_per_case_deltas(base_ho, cand_ho)
            results_check = read_results(
                self.decl.design.to_payload(),
                per_case_deltas=per_case_deltas,
                per_case_problem=per_case_problem,
                gain=comp.gain,
                min_gain=self.decl.min_gain,
                baseline_secondary=mean_secondary(
                    base_ho.secondary_by_seed, self.decl.seeds, base_ho.cost, metrics
                ),
                candidate_secondary=mean_secondary(
                    cand_ho.secondary_by_seed, self.decl.seeds, cand_ho.cost, metrics
                ),
            )
            if decision == "recommend_candidate" and not results_check["hypothesis_supported"]:
                decision = "retain_baseline"
                reason = str(results_check["failed_check"])

        return self.store.append(
            "validation",
            {
                "status": "completed",
                "dataset_digest": self._holdout_digest,
                "case_count": self._holdout_case_count,
                "scorer_revision": self.decl.scorer_revision,
                "harness_revision": self.decl.harness_revision,
                "seeds": self.decl.seeds,
                "reused_baseline_result": identical_configs,
                "prior_use_status": prior_use_status,
                "exploratory": previously_seen,
                "baseline_config": self.decl.baseline_config,
                "baseline_mean_primary": base_ho.mean_primary,
                "baseline_scores_by_seed": {str(k): v for k, v in base_ho.scores_by_seed.items()},
                "baseline_guardrails_by_seed": {
                    str(k): v for k, v in base_ho.guardrails_by_seed.items()
                },
                "baseline_guardrails_passed": base_ho.guardrails_passed,
                "candidate_config": frozen_cfg,
                "candidate_mean_primary": cand_ho.mean_primary,
                "candidate_scores_by_seed": {str(k): v for k, v in cand_ho.scores_by_seed.items()},
                "candidate_guardrails_by_seed": {
                    str(k): v for k, v in cand_ho.guardrails_by_seed.items()
                },
                "candidate_guardrails_passed": cand_ho.guardrails_passed,
                "deltas": comp.deltas,
                "gain": comp.gain,
                "spread": comp.spread,
                "meaningful": comp.meaningful,
                "results_check": results_check,
                "decision": decision,
                "reason": reason,
                "tuning_winner": tuning_winner,
                "cost": total_cost,
            },
        )
