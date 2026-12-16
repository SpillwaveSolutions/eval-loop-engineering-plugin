# eval-loop-engineering

## What the plugin does

Every experiment starts with a design: a falsifiable hypothesis, a single primary metric chosen before anything runs, consistent treatment and control assignment, and a sample size computed from the effect you need to detect. The controller refuses to run without one. See [Design the experiment first](#design-the-experiment-first).

`eval-loop-engineering` takes an evaluation harness from a measured baseline to a holdout-tested decision using one shared controller and one portable skill across Claude Code, Codex, and Grok Build. The controller runs the harness, checks guardrails, tunes one lever at a time, shortlists eligible settings, searches shortlisted combinations, enforces trial and cost caps, records Tech Council advice on pauses, freezes one candidate, and validates once on a sealed holdout. Every decision can be explained and regenerated from the append-only `events.jsonl` record alone.

## Install

### Claude Code

```bash
claude plugin marketplace add SpillwaveSolutions/eval-loop-engineering-plugin
claude plugin install eval-loop-engineering@eval-loop-engineering-marketplace
```

### Codex

```bash
codex plugin marketplace add SpillwaveSolutions/eval-loop-engineering-plugin
codex plugin add eval-loop-engineering@eval-loop-engineering-marketplace
```

### Grok Build

```bash
grok plugin install SpillwaveSolutions/eval-loop-engineering-plugin
```

Grok asks you to confirm trust during install. Add `--trust` only for non-interactive installs after you have reviewed the plugin. For a local clone, you can optionally validate the manifest first:

```bash
grok plugin validate <path>
```

Grok Build loads `.claude-plugin/` with no extra setup. `.grok-plugin/marketplace.json` provides a native marketplace descriptor.

## Tested hosts

Acceptance runs on 2026-12-09 on macOS verified all three hosts against the 0.1.x `fixtures/demo/expected-normalized.jsonl`. Version 0.2.0 changes the demo record (it now declares a design), so these host checks need a rerun on 0.2.0:

| Host | Version | Install source | Result |
| --- | --- | --- | --- |
| Claude Code | 2.1.340 | Marketplace (`eval-loop-engineering@eval-loop-engineering-marketplace`) | `DEMO MATCH`, normalized record identical |
| Codex | 0.174.0 | Marketplace (`eval-loop-engineering@eval-loop-engineering-marketplace`) | `DEMO MATCH`, normalized record identical |
| Grok Build | 2.0.15 | Direct install (git URL, `owner/repo`, or local path) | `DEMO MATCH`, normalized record identical |

## Run the demo

Run the shipped synthetic demo from any working directory. It runs the controller on `fixtures/demo/experiment.json` and compares the normalized output against `fixtures/demo/expected-normalized.jsonl`. A healthy install prints `DEMO MATCH` and exits with code 0.

### Claude Code

`CLAUDE_PLUGIN_ROOT` is not set in the Claude Code Bash tool. The skill resolves the launcher from the installed plugin directory, which is two directories above `skills/eval-loop/SKILL.md`, by default `~/.claude/plugins/cache/eval-loop-engineering-marketplace/eval-loop-engineering/<version>/scripts/eval_loop.py`:

```bash
python3 ~/.claude/plugins/cache/eval-loop-engineering-marketplace/eval-loop-engineering/<version>/scripts/eval_loop.py demo --run-dir runs/demo-claude/run
```

In the Claude Code and Codex cache paths, `<version>` is the installed plugin version.

If `CLAUDE_PLUGIN_ROOT` is set in your environment, you can run:

```bash
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/eval_loop.py" demo --run-dir runs/demo-claude/run
```

### Codex

Run the launcher from the installed plugin directory (by default under `~/.codex/plugins/cache/`):

```bash
python3 ~/.codex/plugins/cache/eval-loop-engineering-marketplace/eval-loop-engineering/<version>/scripts/eval_loop.py demo --run-dir runs/demo-codex/run
```

### Grok Build

`CLAUDE_PLUGIN_ROOT` is not set in Grok shells. Find the installed plugin directory under `~/.grok/installed-plugins/<id>/` with `grok plugin list` and `grok plugin details <id>`:

```bash
grok plugin list
grok plugin details <id>
```

Then run the launcher from that directory:

```bash
python3 <grok-plugin-dir>/scripts/eval_loop.py demo --run-dir runs/demo-grok/run
```

### Local clone

```bash
python3 scripts/eval_loop.py demo --run-dir runs/demo-local/run
```

Holdout history for the demo is stored in the parent of `--run-dir` (`holdout-history.jsonl`). Use a fresh parent directory to verify a fresh holdout.

## Design the experiment first

An experiment without a design can be read as a win whatever happens. If you look at enough metrics after the fact, one of them will have moved the right way. Write these four parts down before anything runs. The controller refuses to run without them (exit code 2), and it records them in the `declaration` event so the decision can be checked against them later.

| Component | What it requires | What goes wrong when it is missing |
| --- | --- | --- |
| Hypothesis | A specific, falsifiable statement naming the treatment, the expected direction of the primary metric, and limits on secondary metrics. | Any result can be read as a win. |
| Treatment and control assignment | Random assignment, consistent for a given user or session. | The groups are not comparable, and an apparent win may come from the inputs each group happened to get. |
| Primary metric | One metric, chosen before the experiment runs. | Choosing it after seeing results is outcome-shopping, and the experiment becomes a weak retrospective correlation. |
| Sample size | Computed from the minimum detectable effect, the baseline value, the confidence level and power. LLM outputs vary more than deterministic code, so the size is inflated. | An underpowered experiment cannot tell a real effect from noise. |

"The new prompt is better" fails: it names no treatment, metric, threshold, or constraint. A usable hypothesis reads like this: "Replacing the instruction to summarize with an instruction to extract the three most important action items will increase task_success by at least 5% without degrading latency_p95."

Add an `experiment_design` block to the declaration. The demo's block:

```json
"experiment_design": {
  "hypothesis": {
    "statement": "Moving levers A and B off their baseline settings will increase accuracy_score by at least 2.0 points on the holdout without raising latency_ms by more than 5% or cost by more than 10%.",
    "treatment": "Best frozen A and B settings found during tuning",
    "control": "Baseline settings A0 and B0",
    "expected_direction": "increase",
    "secondary_constraints": [
      {"metric": "latency_ms", "better": "lower", "max_relative_degradation": 0.05},
      {"metric": "cost", "better": "lower", "max_relative_degradation": 0.10}
    ]
  },
  "assignment": {"unit": "case", "method": "paired"},
  "sample_size": {
    "metric_type": "continuous",
    "baseline_value": 100.0,
    "baseline_std": 0.8,
    "minimum_detectable_effect": 2.0,
    "confidence": 0.95,
    "power": 0.8,
    "llm_variance_factor": 1.5
  }
}
```

The controller enforces these rules:

- **Hypothesis.** `statement`, `treatment` and `control` are required, and treatment and control must differ. The statement must name the primary metric and every constrained secondary metric. `expected_direction` (`increase` or `decrease`) must agree with `primary_metric.direction`. `secondary_constraints` must name at least one metric: `cost` (the harness cost of an evaluation) or a metric listed in `secondary_metrics`. Each constraint gives `better` (`lower` or `higher`) and `max_relative_degradation` (a fraction, `0.1` = 10%), `max_absolute_degradation` (metric units), or both.
- **Primary metric.** `primary_metric` names one metric. It is pinned in the declaration and cannot change on resume, and neither can the design.
- **Assignment.** `method` is `paired` or `hash`. In a `paired` design every holdout case runs under both treatment and control with identical seeds, so input mix cannot differ between arms. The offline `run` command uses `paired`. With `unit: "case"` each case is one unit. With `unit: "user"` or `"session"`, every holdout case needs a `unit_id` naming its user or session; power counts distinct `unit_id`s, and cases from one unit are averaged into one observation, so four cases from one user count as one user. A `unit_id` joins the holdout digest only when present. A `hash` design is for a live experiment: `unit` must be `user` or `session` so a person or conversation always sees the same arm, and `salt` is required. Route units with the `assign` command below. `treatment_share` defaults to `0.5`.
- **Sample size.** `metric_type` is `proportion` (`baseline_value` strictly between 0 and 1, on the harness's scale) or `continuous` (`baseline_std` required). The per-arm size is the standard two-sided two-sample formula, multiplied by `llm_variance_factor` (default `1.5`, at least `1`). `minimum_detectable_effect` cannot exceed `min_gain`, or the experiment could not detect the smallest gain you would ship. A paired design needs that many units in the holdout: cases for `unit: "case"`, or distinct `unit_id`s for `user` or `session`. A hash design needs the per-arm size divided by the smaller arm's share. Preflight refuses an underpowered holdout before any trial runs.

Report per-case scores on the holdout so the test can use observed outcomes. Add `per_case` to the harness output, mapping every case ID in the dataset to that case's primary score for this seed:

```json
{"primary": 0.71, "per_case": {"case-001": 1.0, "case-002": 0.0}, "secondary": {"latency_ms": 48.0}, "guardrails": {"error_rate": 0.01}, "cost": 1.0}
```

`per_case` is optional during tuning. On the holdout, missing scores or IDs that do not match the holdout manifest block a win with reason `per-case scores not reported`.

Check a design before running:

```bash
python3 scripts/eval_loop.py design --experiment path/to/experiment.json
```

It prints the computed sample size, `mode`, and `ready_to_run`, and exits 2 when the design is invalid or the holdout is too small. For an offline paired design (`"mode": "offline"`), `ready_to_run: true` means the holdout has enough units. For a live hash design (`"mode": "live"`), it means the design is valid; `required_units` and `next_step` say how many users or sessions to collect before reading the result.

Assign users or sessions in a live experiment. The same salt and ID always return the same arm. The output also includes a sample ratio mismatch check. A mismatch means assignment or logging is broken, and the result should not be read.

```bash
python3 scripts/eval_loop.py assign --salt exp-2026-12-prompt --unit-id user-123 --unit-id user-456
python3 scripts/eval_loop.py assign --salt exp-2026-12-prompt --ids-file users.txt --treatment-share 0.5
```

In Python, use `eval_loop.design.assign_arm(unit_id, salt, treatment_share)`.

### Reading results without overclaiming

Statistical significance means the result is unlikely to be chance at this sample size. Whether it is large enough to matter is a separate question. After the holdout comparison the controller writes `results_check` on the `validation` event and a "Reading the Result" section in `report.md`. It recommends the candidate only when all of these hold:

1. **Powered.** The holdout has at least the planned number of units.
2. **Statistically significant.** The observed paired differences clear a two-sided test at the declared confidence. The controller takes each holdout case's treatment-minus-control difference (averaged over seeds), averages cases within each unit, and tests one difference per unit: the exact sign test (exact McNemar for 0/1 outcomes) for a `proportion` metric, and the paired t-test for a `continuous` one. The planned variance is used only for sizing. The record shows the test, p value and mean difference. A continuous metric also records a t interval on the mean difference. A proportion metric records wins and losses instead, because no interval on the mean difference matches the sign test. This needs per-case scores from the harness (see below); without them the win is blocked.
3. **Practically significant.** The gain is at least `min_gain`, the smallest change worth the cost of shipping and maintaining the new version.
4. **No secondary metric degraded.** Every constraint holds on the holdout. A prompt that lifts task success but raises cost 30% is not a win if the budget says otherwise. A constrained metric the harness did not report blocks the win too.

The existing guardrail, `gain > spread`, and previously-seen holdout rules still apply first. When a check fails, the decision is `retain_baseline` and `reason` names the check, for example `secondary metric degraded: cost`.

## Declare metrics and limits

An experiment declaration is a JSON file passed via `--experiment`. Paths in the file are resolved relative to the experiment file.

```json
{
  "experiment_id": "retrieval-tuning-01",
  "primary_metric": {
    "name": "accuracy_score",
    "direction": "maximize"
  },
  "min_gain": 2.0,
  "guardrails": {
    "error_rate": {
      "min": 0.0,
      "max": 0.05
    }
  },
  "secondary_metrics": [
    "latency_ms"
  ],
  "seeds": [1, 2, 3],
  "deterministic": false,
  "baseline_config": {
    "A": "A0",
    "B": "B0"
  },
  "levers": [
    {
      "name": "A",
      "baseline": "A0",
      "candidates": ["A1", "A2", "A3"],
      "hypothesis": "Improve primary score by tuning lever A with B fixed."
    },
    {
      "name": "B",
      "baseline": "B0",
      "candidates": ["B1", "B2"],
      "hypothesis": "Improve primary score by tuning lever B with A fixed."
    }
  ],
  "shortlist_k": 3,
  "loop_cap": 10,
  "combination_cap": 10,
  "combination_min_influence_share": 0.25,
  "miss_threshold": 3,
  "max_total_trials": 30,
  "cost_ceiling": null,
  "tuning_dataset": "tuning.json",
  "holdout_dataset": "holdout.json",
  "holdout_history_path": null,
  "harness": {
    "command": ["{python}", "my_harness.py"],
    "cost_bound_per_repeat": 1.0
  },
  "scorer_revision": "scorer-v1",
  "harness_revision": "harness-v1"
}
```

Field reference and defaults:

| Field | Required | Default | Meaning |
| --- | --- | --- | --- |
| `experiment_design` | Yes | None | Hypothesis, assignment, and sample size. See [Design the experiment first](#design-the-experiment-first). |
| `experiment_id` | No | `"eval-loop-experiment"` | Label recorded in events and reports. |
| `primary_metric` | Yes | None | Object with `name` (string) and `direction` (`"maximize"` or `"minimize"`). |
| `min_gain` | Yes | None | Positive finite threshold in primary metric units. |
| `guardrails` | No | `{}` | Map of metric name to inclusive `{"min": ..., "max": ...}` bounds. Omit or set `null` for an open side. |
| `secondary_metrics` | No | `[]` | Extra numeric metrics recorded for explanation only. |
| `seeds` | No | `[1, 2, 3]` | Distinct integer seeds used identically for every measurement. |
| `deterministic` | No | `false` | Must be `true` to allow a single-element `seeds` list. |
| `baseline_config` | Yes | None | Full starting configuration object. Must include every declared lever. |
| `levers` | Yes | None | Ordered list of levers with `name`, `baseline`, distinct `candidates`, and `hypothesis`. |
| `shortlist_k` | No | `3` | Maximum eligible settings kept per lever. Must be `2` or `3`. |
| `loop_cap` | No | `10` | Positive integer trial slot cap for each lever loop. |
| `combination_cap` | No | `10` | Positive integer trial slot cap for the combination loop. |
| `combination_min_influence_share` | No | `0.25` | Number in `[0, 1)`. Levers whose influence is below this share of the strongest lever stay fixed at baseline in combination search. |
| `miss_threshold` | No | `3` | Consecutive misses before pausing for replanning. |
| `max_total_trials` | No | `loop_cap * len(levers) + combination_cap` | Run-level trial slot cap across all loops. |
| `cost_ceiling` | No | `null` | Optional positive hard cost ceiling. Requires `cost_bound_per_repeat` or `cost_bound_per_eval` in `harness`. |
| `tuning_dataset` | Yes | None | Path to the tuning dataset manifest JSON. |
| `holdout_dataset` | Yes | None | Path to the holdout dataset manifest JSON. Must be disjoint from tuning by case ID and content hash. |
| `holdout_history_path` | No | `<run-dir-parent>/holdout-history.jsonl` | Path to the shared holdout digest history file. The history file must not be a dataset or a link to one, and every history row needs `holdout_digest` and `run_id`. The holdout history lock uses `fcntl` on POSIX and `msvcrt` on Windows, and the run exits 2 when neither is available. |
| `harness` | Yes | None | Either `{"command": [...]}` or `{"python": "module:function"}`, plus optional `cost_bound_per_repeat` (per-repeat limit), `cost_bound_per_eval` (enforced on the total cost of one evaluation summed across seeds, not split evenly per repeat), and `timeout_seconds` (positive number, command harnesses only). |
| `scorer_revision` | Yes | None | Revision identifier for the scorer. |
| `harness_revision` | Yes | None | Revision identifier for the harness. |

## Write a harness adapter

A command harness reads one JSON object from `stdin` and writes one JSON object to `stdout`. Use `"{python}"` as the first command token to reuse the active Python interpreter.

Minimal Python command adapter (`my_harness.py`):

```python
import json
import sys


def main() -> int:
    request = json.loads(sys.stdin.read())
    config = request["config"]
    seed = request["seed"]
    dataset_path = request["dataset"]["path"]

    # Replace this block with your real evaluation call.
    score = 100.0 + (5.0 if config.get("A") == "A1" else 0.0)
    response = {
        "primary": score,
        "secondary": {"latency_ms": 48.0},
        "guardrails": {"error_rate": 0.01},
        "cost": 1.0,
    }
    sys.stdout.write(json.dumps(response) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Sample `stdin` JSON sent by the controller:

```json
{
  "config": {"A": "A1", "B": "B0"},
  "dataset": {
    "digest": "34e6ddb23501591d18daed643ee0e5a9792e9f292ee584e22c3109683a2c9daa",
    "path": "/path/to/tuning.json"
  },
  "seed": 1,
  "stage": "tuning"
}
```

Sample `stdout` JSON returned by the adapter:

```json
{
  "cost": 1.0,
  "guardrails": {"error_rate": 0.01},
  "primary": 105.0,
  "secondary": {"latency_ms": 48.0}
}
```

## Write the advice file

Pass `--advice path/to/advice.json` for recorded Tech Council input, or omit `--advice` to run in unavailable mode. Passing a missing or invalid JSON `--advice` file fails with exit code 2. Advice never has veto power over the controller.

### Offline recorded mode

```json
{
  "mode": "recorded",
  "initial_plan": {
    "critiques": [
      {"reviewer": "council-architect", "comment": "Hold other levers at baseline during single-lever loops."}
    ],
    "consolidation": "Proceed with ordered independent lever loops followed by combination search.",
    "dispositions": [
      {
        "suggestion": "Keep seeds [1, 2, 3] identical across all stages",
        "status": "adopted",
        "reason": "Required for valid paired deltas."
      }
    ]
  },
  "pauses": {
    "lever:A": {
      "1": {
        "critiques": [
          {"reviewer": "council-architect", "comment": "Try A9_revised before A10."}
        ],
        "consolidation": "Replace untried A9 with A9_revised and decline raising loop_cap.",
        "adopted": [
          {"suggestion": "Replace untried candidate A9 with A9_revised", "reason": "Stays within untried lever A values."}
        ],
        "declined": [
          {"suggestion": "Increase loop_cap from 10 to 12", "reason": "Out of replan scope; caps are frozen."}
        ],
        "candidates": ["A9_revised", "A10", "A11"]
      }
    }
  }
}
```

### Combination plan (`combination_plan`)

An advice file may include an optional `combination_plan` section so the agent running the experiment can decide which levers to combine, which incompatible tuples to skip, and which tuples to try first. To inspect lever results before writing the plan, run the controller with `--stop-at combination-plan`:

```bash
python3 scripts/eval_loop.py run \
  --experiment path/to/experiment.json \
  --advice path/to/advice.json \
  --run-dir runs/<experiment-name>/run-001 \
  --stop-at combination-plan
```

The controller runs the baseline and lever loops, appends a `combination_checkpoint` event (per-lever baseline, shortlist entries, influence, share, default inclusion, and the default plan with its first 10 tuples), writes `report.json` with `"status": "awaiting_combination_plan"`, and exits 0. Resume on the same `--run-dir` without `--stop-at` (a new or updated `--advice` file is allowed on resume because advice is not part of the declaration digest check). A second checkpoint event is never written on resume.

```json
{
  "mode": "recorded",
  "combination_plan": {
    "reason": "Re-include lever B for known interaction with A, skip incompatible (A5, B2), and probe (A5, B1) first.",
    "levers": ["A", "B"],
    "exclude": [{"A": "A5", "B": "B2"}],
    "order": [{"A": "A5", "B": "B1"}]
  }
}
```

Fields in `combination_plan`:

- `reason` (required): non-empty string explaining the plan. A missing or empty `reason` or wrong JSON shape fails with exit code 2 (`DeclarationError`).
- `levers` (optional): list of lever names to combine. May include a lever that the 25% default rule dropped, as long as the lever has at least one eligible setting.
- `exclude` (optional): list of up to 64 partial or full lever-to-value objects. Any tuple matching all key/value pairs of an entry is skipped lazily. Exceeding 64 patterns fails with exit code 2 (`DeclarationError`).
- `order` (optional): list of tuples to try first, in order; remaining non-excluded tuples follow the default gain-sum order without duplicates.

Hard limits remain in the controller:

- Every combination tuple uses only shortlisted (measured, eligible, or baseline) values, and every included lever must have at least one eligible setting.
- Unknown levers, levers with no eligible setting, and values not in a lever's shortlist are declined and recorded with reasons in `combination_plan`; valid parts still apply and invalid advice never stops the run. If every named lever is declined, the fallback to the default lever set is recorded in `declined`.
- Once combination search starts (`loop_start` or any combination reservation), the effective plan is fixed and any new `combination_plan` supplied on resume is declined with reason `"combination search already started"`.
- `combination_cap`, `max_total_trials`, `cost_ceiling`, freeze before holdout, and single holdout validation remain enforced.
- Combination-loop replans after misses may use any lever in the active plan's lever set (agent or default).
- Excluded tuples are not evaluated; `combination_plan`, `loop_start`, and `loop_stop` record both `search_space_size` for the chosen levers and `excluded_tuples` (or `null` with a reason if exact inclusion-exclusion exceeds the work bound). Coverage divides by `search_space_size - excluded_tuples` when that difference is positive.

### Unavailable mode

Omit `--advice`, or pass an advice file with `"mode": "unavailable"`:

```json
{
  "mode": "unavailable",
  "unavailable_reason": "Offline run with no Council seats configured"
}
```

The controller records `council_mode: "unavailable"` and the reason in the plan and replan events, then continues with the local plan.

## Read the record

Every run writes `events.jsonl`, `report.md`, and `report.json` to `--run-dir`. Each line in `events.jsonl` has `schema_version`, `run_id`, monotonic `seq`, `type`, and `time`.

Event types:

- `declaration`: pinned revisions, metrics, guardrails, seeds, baseline, levers, caps, and dataset digests.
- `baseline`: tuning baseline scores, guardrails, and cost.
- `plan`: initial plan revision with Council mode, critiques, consolidation, and dispositions.
- `reservation`: slot reserved before dispatching a trial.
- `result`: completed trial scores, paired gain and spread, eligibility, promotion, miss streak, and remaining budgets.
- `error`: harness error or interrupted reservation that consumed its slot and counted as a miss.
- `pause`: recorded when a loop reaches `miss_threshold` with budget and candidates remaining.
- `replan`: new plan revision with adopted and declined advice and the updated untried queue.
- `shortlist`: ranked eligible settings retained for a lever loop, along with each lever's influence.
- `combination_checkpoint`: written when `--stop-at combination-plan` stops before combination search; holds per-lever shortlists, influences, shares, default inclusion, and the default plan.
- `combination_plan`: written before combination search when an agent plan is supplied or after a checkpoint; holds `source` (`"agent"` or `"default"`), `reason`, chosen `levers`, applied `exclude` patterns and explicit `order`, any `declined` parts with reasons, `search_space_size`, `excluded_tuples`, and `default_plan` for comparison.
- `loop_start`: combination loop setup with strategy (`gain_sum_then_rank_sum`), per-lever influence, share of `max_influence`, inclusion decisions, and search space size.
- `loop_stop`: loop summary with `stop_reason`, `trials_used`, and combination coverage.
- `freeze`: selected configuration, its digest, source trial ID, and tuning winner.
- `holdout_open`: verified holdout digest, prior-use status (`fresh` or `previously_seen`), and history scope.
- `validation`: paired holdout baseline vs frozen candidate scores, gain, spread, guardrails, and final decision.
- `report`: terminal summary event.

Annotated trial `result` event:

```json
{
  "type": "result",
  "seq": 37,
  "loop_id": "combination",
  "loop_kind": "combination",
  "trial_ordinal": 3,
  "global_ordinal": 15,
  "plan_revision": 2,
  "source_id": "combination:t3",
  "rank_tuple": [2, 1],
  "rank_sum": 3,
  "config": {"A": "A5", "B": "B1"},
  "reference_id": "baseline",
  "incumbent_id": "combination:t2",
  "scores_by_seed": {"1": 118.0, "2": 118.0, "3": 118.0},
  "mean_primary": 118.0,
  "guardrails_passed": true,
  "gain_vs_baseline": 18.0,
  "spread_vs_baseline": 0.0,
  "gain_vs_incumbent": 8.0,
  "spread_vs_incumbent": 0.0,
  "eligible": true,
  "promoted": true,
  "miss_streak": 0,
  "remaining_loop_budget": 7,
  "remaining_total_budget": 15
}
```

How to read this event: trial 3 of the combination loop tested `(A5, B1)` at shortlist rank tuple `(2, 1)`. All guardrails passed. Its mean primary score was `118.0`, beating the baseline (`100.0`) by `+18.0` and beating the prior incumbent `combination:t2` (`110.0`) by `+8.0` with `0.0` spread. Because it promoted, `miss_streak` reset to `0`.

Annotated `validation` decision event:

```json
{
  "type": "validation",
  "seq": 43,
  "status": "completed",
  "prior_use_status": "fresh",
  "exploratory": false,
  "baseline_mean_primary": 100.0,
  "candidate_mean_primary": 117.0,
  "candidate_guardrails_passed": true,
  "deltas": [17.0, 17.0, 17.0],
  "gain": 17.0,
  "spread": 0.0,
  "decision": "recommend_candidate",
  "reason": "meaningful_improvement"
}
```

How to read this event: on a fresh holdout, the frozen candidate scored `117.0` against baseline `100.0` across all three seeds. Every guardrail passed, `gain` (`17.0`) met `min_gain` (`2.0`), and `gain` (`17.0`) was strictly greater than `spread` (`0.0`). The controller recommended the candidate.

## Decision rules in plain words

- **Gain, spread, and `min_gain`**: Pair primary scores by seed against the reference. Compute oriented delta as `candidate - reference` for `maximize`, or `reference - candidate` for `minimize`. `gain` is the mean of those deltas. `spread` is `max(deltas) - min(deltas)` (zero for one repeat). A comparison is meaningful only if every guardrail passes on every seed, `gain >= min_gain`, and `gain > spread`. Equality at `min_gain` passes. Equality at `spread` fails.
- **Eligibility vs promotion**: In a lever loop, a setting is eligible for the shortlist if it meaningfully beats the original tuning baseline. It promotes and resets the miss streak only if it meaningfully beats the current loop incumbent. An eligible runner-up still increments the miss streak.
- **Shortlist**: Keep up to `shortlist_k` (2 or 3) distinct eligible settings per lever, ranked by oriented mean primary score and then earliest trial on exact ties. If fewer than `shortlist_k` qualify, append the original baseline setting once. Never pad with failed or unmeasured settings.
- **Lever influence and combination order**: After each lever loop, the lever's influence is the oriented paired-delta gain over the original baseline of its rank-1 eligible shortlist setting (0 if the shortlist holds only baseline). Let `max_influence` be the largest lever influence. By default, any lever with influence below `combination_min_influence_share * max_influence` (default `0.25`) is fixed at baseline and excluded from combination search; if `max_influence` is 0, the combination loop is skipped. Over the included levers, tuples are generated lazily by largest sum of chosen entry gains over baseline (a baseline entry contributes 0), breaking ties by increasing rank sum and then lexicographically by rank tuple (`gain_sum_then_rank_sum`). Duplicates and the full baseline configuration are skipped. An agent-authored `combination_plan` may override the default lever set, exclude incompatible patterns, and place specific tuples first while keeping all controller hard limits intact.
- **Caps**: Each lever loop has its own `loop_cap` (default 10). The combination loop has its own `combination_cap` (default 10). `max_total_trials` bounds total trials across all loops. Baseline, advice, freeze, and holdout evaluations do not consume trial slots.
- **Misses**: Every non-promoting completed trial or harness error increments `miss_streak`. Reaching `miss_threshold` (default 3) pauses the loop if budget and candidates remain. Reaching the loop cap or exhausting candidates stops the loop before any pause.
- **Replanning scope**: A lever-loop replan may only change untried values or their order for that lever. A combination-loop replan may only reorder or select untried shortlisted tuples over the included levers (excluded weak levers stay at baseline). Changing baseline, levers, metrics, guardrails, seeds, scorer, data, or caps is rejected.
- **Freeze**: After tuning stops, the controller freezes the promoted combination incumbent (or baseline if no combination promoted) before opening the holdout.
- **Holdout**: Preflight verifies tuning and holdout manifests are disjoint by case ID and canonical content hash. The controller verifies the pinned holdout digest when opening, scores baseline and frozen candidate on identical seeds and scorer pins, and forbids further tuning afterward.
- **Results check**: With an `experiment_design`, a holdout win also needs the planned sample size, statistical significance, `gain >= min_gain`, and no violated secondary constraint. Otherwise the decision is `retain_baseline` and the reason names the failed check.
- **Previously seen**: The controller logs every opened holdout digest in `holdout-history.jsonl`. Reusing a digest marks the run `previously_seen` and `exploratory`, retaining baseline instead of recommending the candidate.

## Limitations

- During tuning, the `gain >= min_gain` and `gain > spread` rule is a conservative, reproducible noise screen, not a significance test. The holdout decision adds the significance and secondary-metric checks in [Reading results without overclaiming](#reading-results-without-overclaiming).
- The holdout test treats units as independent. Cases that share a user or session are averaged into one unit only when the design declares that unit and the manifest gives `unit_id`s.
- This repository contains synthetic datasets and synthetic expected results only.
- Keep real datasets and generated runs in `runs/` or a private path outside the repository. Both `runs/` and `.eval-loop/` are listed in `.gitignore`.
- Holdout prior-use checks cover only the configured local history file. Independent or missing history files cannot prove first use across machines.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for release notes.
