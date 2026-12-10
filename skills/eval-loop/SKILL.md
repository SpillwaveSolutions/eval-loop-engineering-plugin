---
name: eval-loop
description: >
  Run a reproducible evaluation loop from a measured baseline to a holdout-tested
  decision. Measure a baseline, tune one lever at a time with independent budgets,
  shortlist top settings, test shortlisted combinations, enforce caps and replanning,
  freeze a candidate, and validate once on a sealed holdout. Use when asked for
  "eval loop", "tune this eval", "run the eval loop", "baseline then tune",
  "lever tuning", or "holdout".
---

# eval-loop

Drive a user's evaluation harness from a measured tuning baseline to a sealed holdout decision using the shared controller. Every decision must be explainable from the append-only run record alone.

## Agent boundaries

What you may do:
- Propose ordered levers, candidate settings, and a hypothesis for each lever.
- Propose in-scope replans when a loop pauses on consecutive misses (untried values or order for that lever only, or untried shortlisted tuples in the combination loop).
- Supply Tech Council advice JSON (recorded or live) or mark advice unavailable with a reason.
- Write or help wire the experiment declaration JSON and harness adapter script.

What you may not do:
- Assign or modify primary, secondary, or guardrail scores.
- Increment, reset, or override trial counters, miss streaks, or budget caps.
- Edit, delete, or reorder earlier lines in `events.jsonl`.
- Inspect holdout case contents or scores before the controller freezes a candidate and opens the holdout.

## Launcher path by host

Use Python 3.10+ with no `PYTHONPATH` setup required:

- Claude Code: `"${CLAUDE_PLUGIN_ROOT}/scripts/eval_loop.py"`
- Codex and Grok Build: `scripts/eval_loop.py` in the installed plugin directory (the parent of this skill's `skills/` directory)

On any host, if `CLAUDE_PLUGIN_ROOT` is unset, resolve the plugin directory from this `SKILL.md` file location (two directories up) instead of guessing.

Below, `<launcher>` refers to that path.

## Smoke test (shipped demo)

Run the shipped synthetic demo to verify the installation before tuning a real harness:

```bash
python3 <launcher> demo --run-dir runs/demo-smoke/run
```

A healthy installation prints `DEMO MATCH` and exits with code 0. Holdout history for the demo is stored in the parent of `--run-dir` (`runs/demo-smoke/holdout-history.jsonl`), so a fresh parent directory always tests a fresh holdout.

## Running an experiment

1. Write the experiment declaration JSON. See [Declare metrics and limits](../../README.md#declare-metrics-and-limits).
2. Wire a harness adapter (command or Python callable). See [Write a harness adapter](../../README.md#write-a-harness-adapter).
3. Prepare an advice file for recorded mode, or omit `--advice` for unavailable mode. See [Write the advice file](../../README.md#write-the-advice-file).
4. Run the controller:

```bash
python3 <launcher> run \
  --experiment path/to/experiment.json \
  --advice path/to/advice.json \
  --run-dir runs/<experiment-name>/run-001
```

Omit `--advice` if Tech Council advice is unavailable. The controller records the unavailable reason and continues with the local plan.

Before combination search, the controller computes a default suggestion that drops levers whose rank-1 eligible gain over baseline is below `combination_min_influence_share` (default `0.25`) of the strongest lever and orders tuples lazily by decreasing gain sum, breaking ties by rank sum and rank tuple.

## Combination plan

The 25% influence rule and gain-sum order are a default suggestion, not a fixed rule. You decide the combination plan when you know something about the system (incompatible settings, lever dependencies, or evaluation cost):

1. Run with `--stop-at combination-plan` so the controller finishes the baseline and lever loops, appends a `combination_checkpoint` event, writes `report.json` with `status: "awaiting_combination_plan"`, and exits 0.
2. Read the `combination_checkpoint` event (lever influence table, shortlists, and default plan) in `events.jsonl` or `report.json`.
3. Write a `combination_plan` section in the advice file with a required `reason` and optional `levers`, `exclude`, and `order` fields.
4. Resume by running `run` again on the same `--run-dir` without `--stop-at`, passing the updated advice file.

The controller still enforces all hard limits: tuples use only shortlisted values, levers must have at least one eligible setting, caps and cost ceilings stay fixed, and holdout opens once after freeze. Invalid parts of `combination_plan` are declined with reasons while valid parts still apply.

## Reading the record and report

Every run writes three files inside `--run-dir`:
- `events.jsonl`: the append-only, versioned event stream owned by the controller.
- `report.md`: the human-readable summary of baseline, budgets, plans, coverage, freeze, holdout validation, decision, and limitations.
- `report.json`: the structured report built solely from `events.jsonl`.

To regenerate reports from an existing record without running the harness:

```bash
python3 <launcher> report --run-dir runs/<experiment-name>/run-001
```

To print a normalized record with run IDs, timestamps, host metadata, and local path prefixes stripped for cross-host comparison:

```bash
python3 <launcher> normalize --run-dir runs/<experiment-name>/run-001
```

See [Read the record](../../README.md#read-the-record) for event types and annotated examples.

## Run directory hygiene

Store real runs and generated outputs in `runs/` (or a private directory outside the repository). Ensure `runs/` and `.eval-loop/` are listed in `.gitignore` so private inputs and run records are never committed.
