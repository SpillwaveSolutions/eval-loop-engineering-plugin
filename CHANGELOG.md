# Changelog

## 0.2.0

Breaking: every experiment declaration needs an `experiment_design` block. Declarations and runs from 0.1.x without one are refused (exit code 2), and a 0.1.x run directory cannot be resumed.

### Migrating from 0.1.x

1. Add an `experiment_design` block to each experiment JSON. Copy the one in `fixtures/demo/experiment.json` and replace each value. The README section "Design the experiment first" explains every field.
2. Write a hypothesis `statement` that names your primary metric and each constrained secondary metric. Add at least one `secondary_constraints` entry; `cost` is always available.
3. Set `assignment` to `{"unit": "case", "method": "paired"}` for an ordinary offline run. If several holdout cases come from one user or session, use that unit instead and add a `unit_id` to each holdout case.
4. Fill `sample_size` with the baseline value (and `baseline_std` for a continuous metric) and a `minimum_detectable_effect` no larger than `min_gain`.
5. Make the harness return `per_case` scores, keyed by every holdout case ID. Without them the controller always retains the baseline.
6. Run `design --experiment <file>` and continue when it prints `"ready_to_run": true`. If it says the holdout is too small, add holdout cases.
7. Start each run in a new `--run-dir`. A 0.1.x run directory cannot be resumed, because its declaration has no design. `report` and `normalize` still read 0.1.x records.
8. Records now carry `schema_version` `"2.0"`. Tools that compare normalized records against a 0.1.x golden file need a new golden file.

- Require a falsifiable hypothesis: treatment, control, expected direction of the single primary metric, and at least one secondary-metric constraint. The statement must name the primary metric and each constrained metric.
- Require an assignment design: `paired` (every case under both arms with identical seeds) for offline runs, or `hash` by user or session for live experiments.
- Compute the sample size from the minimum detectable effect, baseline, confidence and power, inflated by `llm_variance_factor` (default 1.5). Refuse a minimum detectable effect larger than `min_gain`, and refuse an underpowered holdout before any trial runs.
- Add `results_check` to the `validation` event: power, a test on observed paired differences per experimental unit (exact sign test for proportions, paired t-test for continuous metrics) with p value and confidence interval, practical significance against `min_gain`, and each secondary constraint. The candidate is recommended only when every check passes.
- Harnesses report `per_case` scores on the holdout. Holdout manifests may give each case a `unit_id`; a `user` or `session` design counts distinct `unit_id`s for power and tests one averaged difference per unit.
- Add `design` (check a design before running) and `assign` (deterministic per-user or per-session assignment with a sample ratio mismatch check) commands, and `eval_loop.design.assign_arm`.
- `report.md` opens with the declared design and adds a "Reading the Result" section.
- The demo declares a design, and its expected normalized record is regenerated.
- `design` reports `mode` (`offline` or `live`). A valid hash design prints `ready_to_run: true` with `required_units` and `next_step`.
- A proportion metric records no confidence interval, so the report cannot show an interval that disagrees with the sign test. `t_critical` widens its search for extreme confidence levels.
- A `unit_id` with leading or trailing whitespace is refused.
- Event records use `schema_version` `"2.0"`.

## 0.1.1

- Resumed combination searches replay the recorded `included_levers` lever set instead of recomputing default levers.
- An all-excluded combination search stops early without walking the Cartesian product and records the fallback reason (and stops with `stop_reason` `exclusion_work_limit` after `MAX_EXCLUSION_COUNT_STEPS` consecutive excluded candidates when the exact exclusion count is unknown).
- Holdout history locking adds a Windows lock fallback using `msvcrt.locking` and exits with code 2 when no file lock is available.
- `holdout_open.history_scope` is now always an object with `scope` and `lock`, and the report shows the lock name.
- Event log tail repair runs only after resumed declaration and holdout history path checks pass.
- Every cost gate uses a shared relative cost tolerance (`1e-9`) instead of a fixed absolute allowance.
- Resuming after a recorded `combination_plan` in the crash window before combination search starts records a declined `combination_plan` entry when new advice differs.
- Event log scanning rejects JSON lines that are not objects or have no string `type`, exiting with code 2 and a clear message.
- Split `_resolve_combination_plan` into path-specific helpers along with shared `_combination_plan_payload` and `_excluded_tuple_fields` helpers.
- Event log tail repair and append operations use an exclusive file lock on the `events.jsonl.lock` sidecar file, and stale repair refuses to write and raises `ValueError` if `events.jsonl` changed size or tail bytes since it was opened.
- The controller checks that a file lock module (`fcntl` or `msvcrt`) is available before running baseline or tuning trials.
- On Windows, a failed unlock of the holdout history file exits with code 2 after the row is written, and a resume is safe.
- Report limitations include `exclusion_work_limit` stops along with the recorded `fallback_reason` text, and resuming a run preserves the exclusion work-limit reason with or without a replan.

## 0.1.0

- First release.
