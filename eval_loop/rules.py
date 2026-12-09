"""Pure decision, scoring, ranking, and combination-order rules (SPEC §1–§2)."""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass
from typing import Any


def canonical_json(obj: Any) -> str:
    """Return a deterministic compact JSON string for hashing and keys."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def is_finite_number(value: Any) -> bool:
    """Return True if value is an int or float (excluding bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def check_guardrails(
    guardrail_values: dict[str, float],
    bounds: dict[str, dict[str, float | None]],
) -> tuple[bool, list[str]]:
    """Check one repeat's guardrail values against inclusive [min, max] bounds.

    Returns (passed, failed_names).
    """
    failed: list[str] = []
    for name, bound in bounds.items():
        if name not in guardrail_values:
            failed.append(name)
            continue
        val = guardrail_values[name]
        if not is_finite_number(val):
            failed.append(name)
            continue
        lo = bound.get("min")
        hi = bound.get("max")
        if lo is not None and val < lo:
            failed.append(name)
        elif hi is not None and val > hi:
            failed.append(name)
    return (len(failed) == 0, failed)


def check_guardrails_all_repeats(
    guardrails_by_seed: dict[int, dict[str, float]],
    seeds: list[int],
    bounds: dict[str, dict[str, float | None]],
) -> tuple[bool, dict[int, list[str]]]:
    """Check guardrails on every repeat. Every seed must pass all guardrails."""
    failures_by_seed: dict[int, list[str]] = {}
    all_passed = True
    for seed in seeds:
        vals = guardrails_by_seed.get(seed, {})
        ok, failed = check_guardrails(vals, bounds)
        if not ok:
            all_passed = False
            failures_by_seed[seed] = failed
    return all_passed, failures_by_seed


def oriented_delta(candidate: float, reference: float, direction: str) -> float:
    """Compute oriented delta: candidate - reference for maximize, reverse for minimize."""
    if direction == "maximize":
        return float(candidate) - float(reference)
    if direction == "minimize":
        return float(reference) - float(candidate)
    raise ValueError(f"Unsupported direction: {direction!r}")


def paired_deltas(
    candidate_by_seed: dict[int, float],
    reference_by_seed: dict[int, float],
    seeds: list[int],
    direction: str,
) -> list[float]:
    """Pair primary scores by seed and return oriented deltas in seed order."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    deltas: list[float] = []
    for seed in seeds:
        if seed not in candidate_by_seed:
            raise KeyError(f"Missing candidate score for seed {seed}")
        if seed not in reference_by_seed:
            raise KeyError(f"Missing reference score for seed {seed}")
        deltas.append(
            oriented_delta(candidate_by_seed[seed], reference_by_seed[seed], direction)
        )
    return deltas


def compute_gain_and_spread(deltas: list[float]) -> tuple[float, float]:
    """Return (gain, spread) where gain is mean and spread is max - min (0 for 1 repeat)."""
    if not deltas:
        raise ValueError("deltas must be non-empty")
    gain = sum(deltas) / len(deltas)
    spread = (max(deltas) - min(deltas)) if len(deltas) > 1 else 0.0
    return gain, spread


@dataclass(frozen=True)
class ComparisonOutcome:
    """Result of comparing a candidate measurement against a reference."""

    deltas: list[float]
    gain: float
    spread: float
    guardrails_passed: bool
    meaningful: bool
    reason: str


def evaluate_comparison(
    candidate_by_seed: dict[int, float],
    reference_by_seed: dict[int, float],
    seeds: list[int],
    direction: str,
    min_gain: float,
    guardrails_passed: bool,
) -> ComparisonOutcome:
    """Apply SPEC §1 decision rule: guardrails pass AND gain >= min_gain AND gain > spread."""
    deltas = paired_deltas(candidate_by_seed, reference_by_seed, seeds, direction)
    gain, spread = compute_gain_and_spread(deltas)

    if not guardrails_passed:
        return ComparisonOutcome(
            deltas=deltas,
            gain=gain,
            spread=spread,
            guardrails_passed=False,
            meaningful=False,
            reason="guardrail failure",
        )
    if gain < min_gain:
        return ComparisonOutcome(
            deltas=deltas,
            gain=gain,
            spread=spread,
            guardrails_passed=True,
            meaningful=False,
            reason="flat",
        )
    if not (gain > spread):
        return ComparisonOutcome(
            deltas=deltas,
            gain=gain,
            spread=spread,
            guardrails_passed=True,
            meaningful=False,
            reason="noisy",
        )
    return ComparisonOutcome(
        deltas=deltas,
        gain=gain,
        spread=spread,
        guardrails_passed=True,
        meaningful=True,
        reason="meaningful",
    )


def oriented_mean(scores_by_seed: dict[int, float], seeds: list[int], direction: str) -> float:
    """Return mean primary score oriented so higher is always better."""
    mean_val = sum(scores_by_seed[s] for s in seeds) / len(seeds)
    if direction == "maximize":
        return mean_val
    if direction == "minimize":
        return -mean_val
    raise ValueError(f"Unsupported direction: {direction!r}")


@dataclass(frozen=True)
class ShortlistCandidate:
    """Input entry for shortlist ranking."""

    value: Any
    mean_primary: float
    oriented_mean_primary: float
    trial_ordinal: int
    source_id: str
    scores_by_seed: dict[int, float]
    guardrails_by_seed: dict[int, dict[str, float]]
    guardrails_passed: bool


@dataclass(frozen=True)
class ShortlistEntry:
    """Ranked shortlist entry."""

    rank: int
    value: Any
    mean_primary: float
    oriented_mean_primary: float
    trial_ordinal: int
    source_id: str
    is_baseline: bool
    scores_by_seed: dict[int, float]
    guardrails_by_seed: dict[int, dict[str, float]]


def rank_shortlist(
    eligible: list[ShortlistCandidate],
    baseline: ShortlistCandidate,
    k: int = 3,
) -> list[ShortlistEntry]:
    """Rank distinct eligible settings by oriented mean primary, ties by earliest trial.

    Keep at most k (2 or 3). If fewer than k qualify, append baseline once.
    Never pad with failed or unmeasured settings.
    """
    if k not in (2, 3):
        raise ValueError(f"shortlist_k must be 2 or 3, got {k}")

    # Filter strictly to guardrail-passing candidates and deduplicate by canonical value.
    # For duplicate values, keep the earliest trial (lowest trial_ordinal).
    by_val: dict[str, ShortlistCandidate] = {}
    for cand in sorted(eligible, key=lambda c: c.trial_ordinal):
        if not cand.guardrails_passed:
            continue
        key = canonical_json(cand.value)
        if key not in by_val:
            by_val[key] = cand

    ranked = sorted(
        by_val.values(),
        key=lambda c: (-c.oriented_mean_primary, c.trial_ordinal),
    )
    kept = ranked[:k]

    entries: list[ShortlistEntry] = []
    baseline_key = canonical_json(baseline.value)
    kept_keys: set[str] = set()
    for idx, cand in enumerate(kept, start=1):
        val_key = canonical_json(cand.value)
        kept_keys.add(val_key)
        entries.append(
            ShortlistEntry(
                rank=idx,
                value=cand.value,
                mean_primary=cand.mean_primary,
                oriented_mean_primary=cand.oriented_mean_primary,
                trial_ordinal=cand.trial_ordinal,
                source_id=cand.source_id,
                is_baseline=(val_key == baseline_key and cand.source_id == "baseline"),
                scores_by_seed=cand.scores_by_seed,
                guardrails_by_seed=cand.guardrails_by_seed,
            )
        )

    if len(entries) < k and baseline_key not in kept_keys:
        entries.append(
            ShortlistEntry(
                rank=len(entries) + 1,
                value=baseline.value,
                mean_primary=baseline.mean_primary,
                oriented_mean_primary=baseline.oriented_mean_primary,
                trial_ordinal=baseline.trial_ordinal,
                source_id=baseline.source_id,
                is_baseline=True,
                scores_by_seed=baseline.scores_by_seed,
                guardrails_by_seed=baseline.guardrails_by_seed,
            )
        )

    return entries


@dataclass(frozen=True)
class CombinationCandidate:
    """One shortlisted combination tuple in search order."""

    rank_tuple: tuple[int, ...]
    rank_sum: int
    config: dict[str, Any]
    source_ids: dict[str, str]


def generate_combination_tuples(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
) -> list[CombinationCandidate]:
    """Generate ordered distinct non-baseline combination tuples from lever shortlists.

    Order by increasing sum of 1-based shortlist ranks, then lexicographically by rank tuple.
    Skip duplicates and the full baseline configuration.
    """
    if not lever_names:
        return []

    lists_in_order = [shortlists[name] for name in lever_names]
    baseline_key = canonical_json(baseline_config)

    raw_candidates: list[CombinationCandidate] = []
    for combo in itertools.product(*lists_in_order):
        cfg = dict(baseline_config)
        rank_tuple = tuple(entry.rank for entry in combo)
        source_ids: dict[str, str] = {}
        for name, entry in zip(lever_names, combo):
            cfg[name] = entry.value
            source_ids[name] = entry.source_id
        raw_candidates.append(
            CombinationCandidate(
                rank_tuple=rank_tuple,
                rank_sum=sum(rank_tuple),
                config=cfg,
                source_ids=source_ids,
            )
        )

    raw_candidates.sort(key=lambda c: (c.rank_sum, c.rank_tuple))

    seen_keys: set[str] = {baseline_key}
    ordered: list[CombinationCandidate] = []
    for cand in raw_candidates:
        cfg_key = canonical_json(cand.config)
        if cfg_key in seen_keys:
            continue
        seen_keys.add(cfg_key)
        ordered.append(cand)
    return ordered
