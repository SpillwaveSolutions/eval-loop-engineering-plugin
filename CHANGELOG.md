# Changelog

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
