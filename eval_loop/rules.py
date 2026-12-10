"""Pure decision, scoring, ranking, and combination-order rules (SPEC §1–§2)."""

from __future__ import annotations

import heapq
import json
import math
from dataclasses import dataclass
from typing import Any, Iterator


MAX_EXCLUDE_PATTERNS = 64
MAX_EXCLUSION_COUNT_STEPS = 10000


def canonical_json(obj: Any) -> str:
    """Return a deterministic compact JSON string for hashing and keys."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def is_finite_number(value: Any) -> bool:
    """Return True if value is an int or float (excluding bool) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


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
    gain_vs_baseline: float = 0.0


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
    gain_vs_baseline: float = 0.0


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
        is_base = val_key == baseline_key and cand.source_id == "baseline"
        entries.append(
            ShortlistEntry(
                rank=idx,
                value=cand.value,
                mean_primary=cand.mean_primary,
                oriented_mean_primary=cand.oriented_mean_primary,
                trial_ordinal=cand.trial_ordinal,
                source_id=cand.source_id,
                is_baseline=is_base,
                scores_by_seed=cand.scores_by_seed,
                guardrails_by_seed=cand.guardrails_by_seed,
                gain_vs_baseline=0.0 if is_base else float(cand.gain_vs_baseline),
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
                gain_vs_baseline=0.0,
            )
        )

    return entries


def _entry_gain(entry: ShortlistEntry) -> float:
    """Return an entry's gain over baseline (baseline entries contribute 0)."""
    return 0.0 if entry.is_baseline else float(entry.gain_vs_baseline)


def compute_lever_influence(
    entries: list[ShortlistEntry],
    baseline_scores_by_seed: dict[int, float],
    seeds: list[int],
    direction: str,
) -> float:
    """Return a lever's influence: paired-delta gain over baseline of its rank-1 eligible setting.

    A lever whose shortlist holds only the baseline has influence 0.0.
    """
    if not entries:
        return 0.0
    top = sorted(entries, key=lambda e: e.rank)[0]
    if top.is_baseline:
        return 0.0
    deltas = paired_deltas(top.scores_by_seed, baseline_scores_by_seed, seeds, direction)
    gain, _ = compute_gain_and_spread(deltas)
    return float(gain)


@dataclass(frozen=True)
class LeverInfluenceDecision:
    """Influence screening decision for one lever entering combination search."""

    lever_name: str
    influence: float
    share: float
    included: bool


def select_influential_levers(
    lever_names: list[str],
    influences: dict[str, float],
    min_influence_share: float,
) -> tuple[float, list[LeverInfluenceDecision], list[str]]:
    """Screen levers by share of max_influence.

    A lever with influence below min_influence_share * max_influence is fixed at baseline
    and excluded. If max_influence is 0, no lever enters.
    Returns (max_influence, decisions_in_declared_order, included_lever_names).
    """
    max_influence = max((float(influences.get(name, 0.0)) for name in lever_names), default=0.0)
    if max_influence <= 0.0:
        decisions = [
            LeverInfluenceDecision(
                lever_name=name,
                influence=float(influences.get(name, 0.0)),
                share=0.0,
                included=False,
            )
            for name in lever_names
        ]
        return 0.0, decisions, []

    decisions = []
    included_names: list[str] = []
    for name in lever_names:
        infl = float(influences.get(name, 0.0))
        ratio = infl / max_influence
        share = round(ratio, 4)
        included = infl > 0.0 and ratio >= min_influence_share - 1e-9
        decisions.append(
            LeverInfluenceDecision(
                lever_name=name,
                influence=infl,
                share=share,
                included=included,
            )
        )
        if included:
            included_names.append(name)
    return max_influence, decisions, included_names


@dataclass(frozen=True)
class CombinationCandidate:
    """One shortlisted combination tuple in search order."""

    rank_tuple: tuple[int, ...]
    rank_sum: int
    config: dict[str, Any]
    source_ids: dict[str, str]
    gain_sum: float = 0.0


def count_combination_search_space(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
) -> int:
    """Compute the number of distinct non-baseline combination tuples arithmetically."""
    if not lever_names:
        return 0
    total = 1
    all_contain_baseline = True
    for name in lever_names:
        entries = shortlists.get(name, [])
        distinct_keys = {canonical_json(e.value) for e in entries}
        if not distinct_keys:
            return 0
        total *= len(distinct_keys)
        if canonical_json(baseline_config[name]) not in distinct_keys:
            all_contain_baseline = False
    if all_contain_baseline:
        total -= 1
    return max(0, total)


def build_combination_candidate(
    config: dict[str, Any],
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
) -> CombinationCandidate | None:
    """Validate config against lever shortlists and build its CombinationCandidate, or None."""
    if not isinstance(config, dict):
        return None
    if set(config.keys()) != set(baseline_config.keys()):
        return None
    lever_set = set(lever_names)
    for k, base_val in baseline_config.items():
        if k not in lever_set and canonical_json(config[k]) != canonical_json(base_val):
            return None
    if canonical_json(config) == canonical_json(baseline_config):
        return None

    ranks: list[int] = []
    gains: list[float] = []
    source_ids: dict[str, str] = {}
    for name in lever_names:
        entries = sorted(shortlists.get(name, []), key=lambda e: (-_entry_gain(e), e.rank))
        target_key = canonical_json(config[name])
        matched: ShortlistEntry | None = None
        for entry in entries:
            if canonical_json(entry.value) == target_key:
                matched = entry
                break
        if matched is None:
            return None
        ranks.append(matched.rank)
        gains.append(_entry_gain(matched))
        source_ids[name] = matched.source_id

    rank_tuple = tuple(ranks)
    return CombinationCandidate(
        rank_tuple=rank_tuple,
        rank_sum=sum(rank_tuple),
        config=dict(config),
        source_ids=source_ids,
        gain_sum=math.fsum(gains),
    )


def iter_combination_tuples(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
) -> Iterator[CombinationCandidate]:
    """Lazily yield ordered distinct non-baseline combination tuples from lever shortlists.

    Order by decreasing sum of each chosen entry's gain over the baseline (a baseline entry
    contributes 0), breaking ties by increasing sum of 1-based shortlist ranks, then
    lexicographically by rank tuple. Skip duplicates and the full baseline configuration.
    Uses a min-heap over index tuples so the full Cartesian product is never materialized.
    """
    if not lever_names:
        return

    sorted_lists = [
        sorted(shortlists[name], key=lambda e: (-_entry_gain(e), e.rank))
        for name in lever_names
    ]
    if any(not lst for lst in sorted_lists):
        return

    num_levers = len(lever_names)
    baseline_key = canonical_json(baseline_config)
    seen_keys: set[str] = {baseline_key}

    start_idx = (0,) * num_levers
    start_gain_sum = math.fsum(_entry_gain(sorted_lists[i][0]) for i in range(num_levers))
    start_ranks = tuple(sorted_lists[i][0].rank for i in range(num_levers))
    start_sum = sum(start_ranks)

    heap: list[tuple[float, int, tuple[int, ...], tuple[int, ...], float]] = [
        (-start_gain_sum, start_sum, start_ranks, start_idx, start_gain_sum)
    ]
    visited: set[tuple[int, ...]] = {start_idx}

    while heap:
        _, r_sum, r_tuple, idx_tuple, g_sum = heapq.heappop(heap)

        cfg = dict(baseline_config)
        source_ids: dict[str, str] = {}
        for i, name in enumerate(lever_names):
            entry = sorted_lists[i][idx_tuple[i]]
            cfg[name] = entry.value
            source_ids[name] = entry.source_id

        cfg_key = canonical_json(cfg)
        if cfg_key not in seen_keys:
            seen_keys.add(cfg_key)
            yield CombinationCandidate(
                rank_tuple=r_tuple,
                rank_sum=r_sum,
                config=cfg,
                source_ids=source_ids,
                gain_sum=g_sum,
            )

        for j in range(num_levers):
            next_pos = idx_tuple[j] + 1
            if next_pos < len(sorted_lists[j]):
                nxt_idx = idx_tuple[:j] + (next_pos,) + idx_tuple[j + 1 :]
                if nxt_idx not in visited:
                    visited.add(nxt_idx)
                    new_entry = sorted_lists[j][next_pos]
                    nxt_ranks = r_tuple[:j] + (new_entry.rank,) + r_tuple[j + 1 :]
                    nxt_sum = r_sum - r_tuple[j] + new_entry.rank
                    nxt_gain_sum = math.fsum(
                        _entry_gain(sorted_lists[i][nxt_idx[i]]) for i in range(num_levers)
                    )
                    heapq.heappush(
                        heap,
                        (
                            -nxt_gain_sum,
                            nxt_sum,
                            nxt_ranks,
                            nxt_idx,
                            nxt_gain_sum,
                        ),
                    )


def generate_combination_tuples(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
    limit: int | None = None,
) -> list[CombinationCandidate]:
    """Generate ordered distinct non-baseline combination tuples from lever shortlists."""
    if limit is not None and limit <= 0:
        return []
    ordered: list[CombinationCandidate] = []
    for cand in iter_combination_tuples(shortlists, lever_names, baseline_config):
        ordered.append(cand)
        if limit is not None and len(ordered) >= limit:
            break
    return ordered


def matches_exclude_pattern(config: dict[str, Any], pattern: dict[str, Any]) -> bool:
    """Return True if config matches all key/value pairs of pattern."""
    for key, val in pattern.items():
        if key not in config:
            return False
        if canonical_json(config[key]) != canonical_json(val):
            return False
    return True


def is_excluded_config(config: dict[str, Any], exclude_patterns: list[dict[str, Any]]) -> bool:
    """Return True if config matches any exclude pattern."""
    return any(matches_exclude_pattern(config, pat) for pat in exclude_patterns)


def count_excluded_combination_tuples(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
    exclude_patterns: list[dict[str, Any]],
    *,
    max_steps: int = MAX_EXCLUSION_COUNT_STEPS,
) -> int | None:
    """Count distinct non-baseline tuples in the lever_names search space matched by exclude_patterns.

    Returns None if the inclusion-exclusion work exceeds max_steps.
    """
    if not lever_names or not exclude_patterns:
        return 0
    if len(exclude_patterns) > MAX_EXCLUDE_PATTERNS:
        raise ValueError(
            f"exclude_patterns cannot exceed {MAX_EXCLUDE_PATTERNS} patterns "
            f"(got {len(exclude_patterns)})"
        )

    distinct_keys_by_lever: dict[str, set[str]] = {}
    for name in lever_names:
        keys = {canonical_json(e.value) for e in shortlists.get(name, [])}
        if not keys:
            return 0
        distinct_keys_by_lever[name] = keys

    baseline_keys = {k: canonical_json(v) for k, v in baseline_config.items()}
    all_contain_baseline = all(
        baseline_keys[name] in distinct_keys_by_lever[name] for name in lever_names
    )
    lever_set = set(lever_names)

    norm_patterns: list[dict[str, str]] = []
    seen_patterns: set[str] = set()
    for pat in exclude_patterns:
        norm: dict[str, str] = {}
        satisfiable = True
        for k, v in pat.items():
            v_key = canonical_json(v)
            if k not in lever_set:
                if k not in baseline_keys or v_key != baseline_keys[k]:
                    satisfiable = False
                    break
            else:
                if v_key not in distinct_keys_by_lever[k]:
                    satisfiable = False
                    break
                norm[k] = v_key
        if not satisfiable:
            continue
        if not norm:
            return count_combination_search_space(shortlists, lever_names, baseline_config)
        pat_sig = canonical_json(norm)
        if pat_sig not in seen_patterns:
            seen_patterns.add(pat_sig)
            norm_patterns.append(norm)

    if not norm_patterns:
        return 0

    def _count_single(constraint: dict[str, str]) -> int:
        total = 1
        matches_baseline = all_contain_baseline
        for name in lever_names:
            if name in constraint:
                if constraint[name] != baseline_keys[name]:
                    matches_baseline = False
            else:
                total *= len(distinct_keys_by_lever[name])
        if matches_baseline:
            total -= 1
        return max(0, total)

    steps = 0
    budget_exceeded = False

    def _dfs(idx: int, current: dict[str, str], sign: int) -> int:
        nonlocal steps, budget_exceeded
        acc = 0
        for i in range(idx, len(norm_patterns)):
            steps += 1
            if steps > max_steps:
                budget_exceeded = True
                return 0
            pat = norm_patterns[i]
            conflict = False
            merged = dict(current)
            for k, v in pat.items():
                if k in merged and merged[k] != v:
                    conflict = True
                    break
                merged[k] = v
            if conflict:
                continue
            acc += sign * _count_single(merged)
            acc += _dfs(i + 1, merged, -sign)
            if budget_exceeded:
                return 0
        return acc

    result = _dfs(0, {}, 1)
    if budget_exceeded:
        return None
    return result


def within_cost_limit(value: float, limit: float) -> bool:
    """Return True if value is within limit allowing a 1e-9 relative tolerance."""
    return math.isfinite(value) and math.isfinite(limit) and (value - limit) <= abs(limit) * 1e-9


def iter_planned_combination_tuples(
    shortlists: dict[str, list[ShortlistEntry]],
    lever_names: list[str],
    baseline_config: dict[str, Any],
    *,
    explicit_order: list[CombinationCandidate] | None = None,
    exclude_patterns: list[dict[str, Any]] | None = None,
    max_consecutive_excluded: int | None = None,
    walk_state: dict[str, Any] | None = None,
) -> Iterator[CombinationCandidate]:
    """Lazily yield explicit_order tuples first, then default order, skipping excludes and duplicates."""
    patterns = exclude_patterns or []
    seen_keys: set[str] = {canonical_json(baseline_config)}
    consecutive_excluded = 0

    if explicit_order:
        for cand in explicit_order:
            cfg_key = canonical_json(cand.config)
            if cfg_key in seen_keys:
                continue
            if patterns and is_excluded_config(cand.config, patterns):
                consecutive_excluded += 1
                if (
                    max_consecutive_excluded is not None
                    and consecutive_excluded >= max_consecutive_excluded
                ):
                    if walk_state is not None:
                        walk_state["exclusion_limit_hit"] = True
                        walk_state["consecutive_excluded"] = consecutive_excluded
                    return
                continue
            consecutive_excluded = 0
            seen_keys.add(cfg_key)
            yield cand

    for cand in iter_combination_tuples(shortlists, lever_names, baseline_config):
        cfg_key = canonical_json(cand.config)
        if cfg_key in seen_keys:
            continue
        if patterns and is_excluded_config(cand.config, patterns):
            consecutive_excluded += 1
            if (
                max_consecutive_excluded is not None
                and consecutive_excluded >= max_consecutive_excluded
            ):
                if walk_state is not None:
                    walk_state["exclusion_limit_hit"] = True
                    walk_state["consecutive_excluded"] = consecutive_excluded
                return
            continue
        consecutive_excluded = 0
        seen_keys.add(cfg_key)
        yield cand
