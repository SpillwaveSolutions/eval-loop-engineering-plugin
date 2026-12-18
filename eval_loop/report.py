"""Report generator: builds report.json and report.md from events.jsonl alone (SPEC §4–§5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .record import read_events


def build_report_data(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Assemble structured report data solely from the append-only event stream."""
    decl: dict[str, Any] = {}
    baseline: dict[str, Any] = {}
    plans: list[dict[str, Any]] = []
    pauses: list[dict[str, Any]] = []
    shortlists: dict[str, dict[str, Any]] = {}
    combination_checkpoint: dict[str, Any] = {}
    combination_plan: dict[str, Any] = {}
    loop_starts: dict[str, dict[str, Any]] = {}
    loop_stops: dict[str, dict[str, Any]] = {}
    trials: list[dict[str, Any]] = []
    freeze: dict[str, Any] = {}
    holdout_open: dict[str, Any] = {}
    validation: dict[str, Any] = {}
    report_ev: dict[str, Any] = {}

    reservations_by_global: dict[int, dict[str, Any]] = {}
    pending_baseline_reservations: list[dict[str, Any]] = []
    pending_holdout_reservations: list[dict[str, Any]] = []

    for ev in events:
        etype = ev.get("type")
        if etype == "declaration":
            decl = ev
        elif etype == "stage_reservation":
            stage = ev.get("stage")
            if stage == "baseline":
                pending_baseline_reservations.append(ev)
            elif stage == "holdout":
                pending_holdout_reservations.append(ev)
        elif etype == "baseline":
            baseline = ev
            if pending_baseline_reservations:
                pending_baseline_reservations.pop()
        elif etype in ("plan", "replan"):
            plans.append(ev)
        elif etype == "pause":
            pauses.append(ev)
        elif etype == "reservation":
            reservations_by_global[int(ev["global_ordinal"])] = ev
        elif etype in ("result", "error"):
            g_ord = int(ev["global_ordinal"])
            res = reservations_by_global.get(g_ord, {})
            trials.append(
                {
                    "global_ordinal": g_ord,
                    "loop_id": ev.get("loop_id", res.get("loop_id")),
                    "loop_kind": ev.get("loop_kind", res.get("loop_kind")),
                    "trial_ordinal": ev.get("trial_ordinal", res.get("trial_ordinal")),
                    "plan_revision": ev.get("plan_revision", res.get("plan_revision")),
                    "config": ev.get("config", res.get("config")),
                    "status": "ok" if etype == "result" else "error",
                    "seq": ev.get("seq"),
                    "reservation_seq": res.get("seq"),
                    "mean_primary": ev.get("mean_primary"),
                    "scores_by_seed": ev.get("scores_by_seed"),
                    "guardrails_passed": ev.get("guardrails_passed"),
                    "gain_vs_baseline": ev.get("gain_vs_baseline"),
                    "spread_vs_baseline": ev.get("spread_vs_baseline"),
                    "gain_vs_incumbent": ev.get("gain_vs_incumbent"),
                    "spread_vs_incumbent": ev.get("spread_vs_incumbent"),
                    "eligible": ev.get("eligible"),
                    "promoted": ev.get("promoted"),
                    "miss_streak": ev.get("miss_streak"),
                    "cost": ev.get("cost", 0.0),
                    "reason": ev.get("reason"),
                }
            )
        elif etype == "shortlist":
            shortlists[str(ev["loop_id"])] = ev
        elif etype == "combination_checkpoint":
            combination_checkpoint = ev
        elif etype == "combination_plan":
            combination_plan = ev
        elif etype == "loop_start":
            loop_starts[str(ev["loop_id"])] = ev
        elif etype == "loop_stop":
            loop_stops[str(ev["loop_id"])] = ev
        elif etype == "freeze":
            freeze = ev
        elif etype == "holdout_open":
            holdout_open = ev
        elif etype == "validation":
            validation = ev
            if pending_holdout_reservations:
                pending_holdout_reservations.pop()
        elif etype == "report":
            report_ev = ev

    combo_start = loop_starts.get("combination", {})
    combo_stop = loop_stops.get("combination", {})
    search_space_size = combo_stop.get("search_space_size")
    evaluated_tuples = combo_stop.get("evaluated_tuples")
    excluded_tuples = combo_stop.get("excluded_tuples", combo_start.get("excluded_tuples"))
    effective_space = (
        search_space_size - excluded_tuples
        if search_space_size is not None and isinstance(excluded_tuples, int)
        else search_space_size
    )
    if search_space_size == 0 or (effective_space is not None and effective_space <= 0):
        coverage_text = "nothing to search"
        coverage_ratio = None
    elif effective_space is not None and evaluated_tuples is not None:
        coverage_ratio = evaluated_tuples / effective_space
        coverage_text = f"{evaluated_tuples}/{effective_space} ({coverage_ratio:.1%})"
    else:
        coverage_ratio = None
        coverage_text = "not reached"

    # Compute costs separately: tuning baseline, tuning trials, holdout validation.
    unmatched_baseline_cost = sum(
        float(r.get("cost_bound") or 0.0) for r in pending_baseline_reservations
    )
    unmatched_holdout_cost = sum(
        float(r.get("cost_bound") or 0.0) for r in pending_holdout_reservations
    )
    baseline_cost = (float(baseline.get("cost", 0.0)) if baseline else 0.0) + unmatched_baseline_cost
    tuning_trial_cost = sum(float(t.get("cost") or 0.0) for t in trials)
    holdout_cost = (float(validation.get("cost", 0.0)) if validation else 0.0) + unmatched_holdout_cost

    # Limitations list
    limitations: list[str] = [
        "The gain >= min_gain and gain > spread rule is a conservative, reproducible noise screen; it is not a statistical significance test.",
    ]
    if holdout_open:
        scope = holdout_open.get("history_scope", "local shared history file")
        if isinstance(scope, dict):
            scope_text = (
                f"{scope.get('scope', 'local shared history file')} "
                f"(lock={scope.get('lock', 'unknown')})"
            )
        else:
            scope_text = str(scope)
        limitations.append(
            f"Holdout prior-use check scope: {scope_text}. Independent or missing histories cannot establish first use."
        )
    if validation.get("prior_use_status") == "previously_seen":
        limitations.append(
            "Holdout dataset digest was previously seen in history; this validation result is exploratory."
        )
    for lid, stop in loop_stops.items():
        reason = stop.get("stop_reason", "")
        fallback = stop.get("fallback_reason")
        if reason.startswith("skipped_") or reason in (
            "max_total_trials",
            "cost_ceiling",
            "exclusion_work_limit",
        ):
            if fallback:
                limitations.append(
                    f"Loop {lid} stopped early or was skipped ({reason}): {fallback}."
                )
            else:
                limitations.append(f"Loop {lid} stopped early or was skipped ({reason}).")
        elif fallback:
            limitations.append(f"Loop {lid} fallback ({reason}): {fallback}.")
    design = decl.get("experiment_design")
    if design:
        limitations.append(
            "Holdout significance uses observed paired differences, one per experimental unit "
            "(seeds averaged, cases averaged within a user or session): the exact sign test for "
            "a proportion metric and the paired t-test for a continuous one."
        )
    elif decl:
        limitations.append(
            "No experiment_design was recorded, so no hypothesis, sample size, or secondary-metric "
            "check backs this decision."
        )
    if any(p.get("council_mode") == "unavailable" for p in plans):
        limitations.append(
            "Tech Council advice was unavailable for one or more planning steps; local plan was used."
        )

    decision = validation.get("decision") or report_ev.get("decision") or "incomplete"
    reason = validation.get("reason") or report_ev.get("reason") or "incomplete"
    if combination_checkpoint and not combo_start and not validation and not report_ev:
        status = "awaiting_combination_plan"
    elif report_ev:
        status = "completed"
    else:
        status = "incomplete"

    return {
        "schema_version": decl.get("schema_version", "1.0"),
        "run_id": decl.get("run_id"),
        "experiment_id": decl.get("experiment_id"),
        "status": status,
        "revisions": {
            "controller_version": decl.get("controller_version"),
            "scorer_revision": decl.get("scorer_revision"),
            "harness_revision": decl.get("harness_revision"),
        },
        "experiment_design": design or None,
        "results_check": validation.get("results_check"),
        "metric": {
            "primary_metric": decl.get("primary_metric"),
            "min_gain": decl.get("min_gain"),
            "guardrails": decl.get("guardrails"),
            "secondary_metrics": decl.get("secondary_metrics", []),
            "seeds": decl.get("seeds"),
        },
        "limits": {
            "loop_cap": decl.get("loop_cap"),
            "combination_cap": decl.get("combination_cap"),
            "combination_min_influence_share": decl.get("combination_min_influence_share"),
            "max_total_trials": decl.get("max_total_trials"),
            "miss_threshold": decl.get("miss_threshold"),
            "shortlist_k": decl.get("shortlist_k"),
            "cost_ceiling": decl.get("cost_ceiling"),
            "total_trials_used": len(trials),
        },
        "costs": {
            "baseline_cost": baseline_cost,
            "tuning_trials_cost": tuning_trial_cost,
            "holdout_validation_cost": holdout_cost,
            "total_cost": baseline_cost + tuning_trial_cost + holdout_cost,
        },
        "datasets": {
            "tuning_digest": decl.get("tuning_digest"),
            "holdout_digest": decl.get("holdout_digest"),
            "holdout_prior_use_status": holdout_open.get("prior_use_status"),
        },
        "tuning_baseline": {
            "config": baseline.get("config"),
            "mean_primary": baseline.get("mean_primary"),
            "scores_by_seed": baseline.get("scores_by_seed"),
            "guardrails_by_seed": baseline.get("guardrails_by_seed"),
            "guardrails_passed": baseline.get("guardrails_passed"),
        },
        "plan_revisions": [
            {
                "revision": p.get("revision"),
                "parent_revision": p.get("parent_revision"),
                "type": p.get("type"),
                "affected_loop": p.get("affected_loop"),
                "council_mode": p.get("council_mode"),
                "unavailable_reason": p.get("unavailable_reason"),
                "adopted": p.get("adopted"),
                "declined": p.get("declined"),
                "dispositions": p.get("dispositions"),
                "seq": p.get("seq"),
            }
            for p in plans
        ],
        "shortlists": shortlists,
        "combination_checkpoint": combination_checkpoint or None,
        "combination_plan": combination_plan or None,
        "loop_stops": loop_stops,
        "combination_coverage": {
            "strategy": combo_stop.get("strategy") or combo_start.get("strategy"),
            "included_levers": combo_start.get("included_levers"),
            "lever_influences": combo_start.get("lever_influences"),
            "evaluated_tuples": evaluated_tuples,
            "search_space_size": search_space_size,
            "excluded_tuples": combo_stop.get("excluded_tuples", combo_start.get("excluded_tuples")),
            "coverage_ratio": coverage_ratio,
            "coverage_text": coverage_text,
        },
        "trials": trials,
        "freeze": {
            "config": freeze.get("config"),
            "config_digest": freeze.get("config_digest"),
            "source_trial_id": freeze.get("source_trial_id"),
            "tuning_winner": freeze.get("tuning_winner"),
            "seq": freeze.get("seq"),
        },
        "holdout_validation": {
            "holdout_open_seq": holdout_open.get("seq"),
            "validation_seq": validation.get("seq"),
            "prior_use_status": validation.get("prior_use_status"),
            "exploratory": validation.get("exploratory", False),
            "baseline_mean_primary": validation.get("baseline_mean_primary"),
            "baseline_scores_by_seed": validation.get("baseline_scores_by_seed"),
            "candidate_mean_primary": validation.get("candidate_mean_primary"),
            "candidate_scores_by_seed": validation.get("candidate_scores_by_seed"),
            "candidate_guardrails_passed": validation.get("candidate_guardrails_passed"),
            "gain": validation.get("gain"),
            "spread": validation.get("spread"),
            "deltas": validation.get("deltas"),
            "decision": decision,
            "reason": reason,
            "tuning_winner": validation.get("tuning_winner") or freeze.get("tuning_winner"),
        },
        "decision": decision,
        "reason": reason,
        "limitations": limitations,
    }


def render_report_markdown(data: dict[str, Any]) -> str:
    """Render a human-readable Markdown report from structured report data."""
    lines: list[str] = []
    exp_id = data.get("experiment_id") or "eval-loop-run"
    lines.append(f"# Evaluation Loop Report: {exp_id}")
    lines.append("")
    lines.append(f"- **Status**: `{data.get('status')}`")
    lines.append(f"- **Decision**: `{data['decision']}`")
    lines.append(f"- **Reason**: {data['reason']}")
    revs = data["revisions"]
    lines.append(
        f"- **Revisions**: controller `{revs.get('controller_version')}`, "
        f"scorer `{revs.get('scorer_revision')}`, harness `{revs.get('harness_revision')}`"
    )
    ds = data["datasets"]
    lines.append(f"- **Tuning Dataset Digest**: `{ds.get('tuning_digest')}`")
    lines.append(
        f"- **Holdout Dataset Digest**: `{ds.get('holdout_digest')}` "
        f"(prior use: `{ds.get('holdout_prior_use_status')}`)"
    )
    lines.append("")

    design = data.get("experiment_design")
    lines.append("## Experiment Design (declared before running)")
    if design:
        hyp = design["hypothesis"]
        asg = design["assignment"]
        ss = design["sample_size"]
        pm = (data.get("metric") or {}).get("primary_metric") or {}
        lines.append(f"- **Hypothesis**: {hyp['statement']}")
        lines.append(f"- **Treatment**: {hyp['treatment']}")
        lines.append(f"- **Control**: {hyp['control']}")
        lines.append(
            f"- **Primary metric**: `{pm.get('name')}` ({pm.get('direction')}), expected to "
            f"{hyp['expected_direction']}"
        )
        for c in hyp["secondary_constraints"]:
            limits = []
            if c.get("max_relative_degradation") is not None:
                limits.append(f"{c['max_relative_degradation']:.0%} relative")
            if c.get("max_absolute_degradation") is not None:
                limits.append(f"{c['max_absolute_degradation']} absolute")
            lines.append(
                f"- **Secondary constraint**: `{c['metric']}` ({c['better']} is better) may "
                f"degrade at most {' and '.join(limits)}"
            )
        lines.append(f"- **Assignment**: {asg['method']} by {asg['unit']}")
        lines.append(
            f"- **Sample size**: {ss['required_units']} units needed "
            f"({ss['required_n_per_arm']} per arm) to detect {ss['minimum_detectable_effect']} at "
            f"{ss['confidence']:.0%} confidence and {ss['power']:.0%} power, LLM variance factor "
            f"{ss['llm_variance_factor']}"
        )
    else:
        lines.append("- None recorded.")
    lines.append("")

    # Tuning baseline
    tb = data["tuning_baseline"]
    lines.append("## Tuning Baseline")
    lines.append(f"- Mean primary: `{tb.get('mean_primary')}`")
    lines.append(f"- Guardrails passed: `{tb.get('guardrails_passed')}`")
    lines.append(f"- Config: `{json.dumps(tb.get('config'), sort_keys=True)}`")
    lines.append("")

    # Limits and costs
    lim = data["limits"]
    costs = data["costs"]
    lines.append("## Budgets & Costs")
    lines.append(
        f"- Trials used: `{lim.get('total_trials_used')}` / `{lim.get('max_total_trials')}` "
        f"(loop_cap={lim.get('loop_cap')}, combination_cap={lim.get('combination_cap')}, "
        f"miss_threshold={lim.get('miss_threshold')})"
    )
    if lim.get("cost_ceiling") is not None:
        lines.append(f"- Cost ceiling: `{lim.get('cost_ceiling')}`")
    lines.append(
        f"- Costs: baseline={costs['baseline_cost']}, tuning_trials={costs['tuning_trials_cost']}, "
        f"holdout={costs['holdout_validation_cost']}, total={costs['total_cost']}"
    )
    lines.append("")

    # Plan revisions
    lines.append("## Plan Revisions")
    for p in data["plan_revisions"]:
        lines.append(
            f"- Rev {p.get('revision')} ({p.get('type')}, loop=`{p.get('affected_loop')}`, "
            f"council=`{p.get('council_mode')}`, seq={p.get('seq')})"
        )
    lines.append("")

    # Combination search coverage
    cov = data["combination_coverage"]
    lines.append("## Search Coverage")
    lines.append(f"- Combination search coverage: {cov['coverage_text']}")
    for lid, stop in data["loop_stops"].items():
        lines.append(
            f"- Loop `{lid}`: stop_reason=`{stop.get('stop_reason')}`, "
            f"trials_used={stop.get('trials_used')}"
        )
    lines.append("")

    # Freeze & Tuning Winner
    fr = data["freeze"]
    lines.append("## Freeze & Tuning Winner")
    lines.append(f"- Frozen config: `{json.dumps(fr.get('config'), sort_keys=True)}`")
    lines.append(f"- Frozen config digest: `{fr.get('config_digest')}`")
    lines.append(f"- Source trial: `{fr.get('source_trial_id')}`")
    tw = fr.get("tuning_winner")
    if tw:
        lines.append(
            f"- Tuning winner (visible regardless of holdout outcome): "
            f"`{json.dumps(tw.get('config'), sort_keys=True)}` "
            f"(mean_primary={tw.get('mean_primary')}, source={tw.get('source_trial_id')})"
        )
    lines.append("")

    # Holdout Validation
    hv = data["holdout_validation"]
    lines.append("## Holdout Validation")
    lines.append(f"- Baseline holdout mean primary: `{hv.get('baseline_mean_primary')}`")
    lines.append(f"- Candidate holdout mean primary: `{hv.get('candidate_mean_primary')}`")
    lines.append(f"- Paired gain: `{hv.get('gain')}`, spread: `{hv.get('spread')}`")
    lines.append(f"- Guardrails passed: `{hv.get('candidate_guardrails_passed')}`")
    lines.append(f"- Prior use status: `{hv.get('prior_use_status')}` (exploratory={hv.get('exploratory')})")
    lines.append(f"- Final decision: `{hv.get('decision')}` ({hv.get('reason')})")
    lines.append("")

    rc = data.get("results_check")
    if rc:
        lines.append("## Reading the Result")
        lines.append(f"- Hypothesis supported: `{rc['hypothesis_supported']}`")
        if rc.get("failed_check"):
            lines.append(f"- Failed check: {rc['failed_check']}")
        lines.append(
            f"- Powered: `{rc['powered']}` ({rc['n_units']} units, {rc['required_units']} required)"
        )
        ci = rc.get("confidence_interval") or [None, None]
        lines.append(
            f"- Statistically significant: `{rc['statistically_significant']}` "
            f"({rc.get('test')}, p={rc.get('p_value')}, mean difference "
            f"{rc.get('mean_difference')}, {rc['confidence']:.0%} CI [{ci[0]}, {ci[1]}])"
        )
        lines.append(
            f"- Practically significant: `{rc['practically_significant']}` "
            f"(gain must be at least min_gain {rc['min_gain']})"
        )
        for row in rc.get("secondary_checks", []):
            lines.append(
                f"- Secondary `{row['metric']}`: {row['status']} "
                f"(baseline {row['baseline']}, candidate {row['candidate']})"
            )
        lines.append("")

    # Limitations
    lines.append("## Limitations")
    for item in data["limitations"]:
        lines.append(f"- {item}")
    lines.append("")

    return "\n".join(lines)


def generate_report_files(run_dir: str | Path) -> dict[str, Any]:
    """Read events.jsonl in run_dir and write report.json and report.md."""
    rd = Path(run_dir)
    events = read_events(rd / "events.jsonl")
    data = build_report_data(events)
    (rd / "report.json").write_text(
        json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (rd / "report.md").write_text(render_report_markdown(data), encoding="utf-8")
    return data
