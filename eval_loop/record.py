"""Append-only versioned JSON Lines run record, hashing, and normalization (SPEC §5)."""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any, BinaryIO, Iterator

from . import advisor as _lock_mod
from .advisor import DeclarationError, lock_kind
from .rules import canonical_json

SCHEMA_VERSION = "1.0"

VALID_EVENT_TYPES = frozenset(
    {
        "declaration",
        "baseline",
        "plan",
        "pause",
        "replan",
        "reservation",
        "stage_reservation",
        "result",
        "error",
        "shortlist",
        "combination_checkpoint",
        "combination_plan",
        "loop_start",
        "loop_stop",
        "freeze",
        "holdout_open",
        "validation",
        "report",
    }
)


def sha256_text(text: str) -> str:
    """Return lowercase hex SHA-256 digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_canonical(obj: Any) -> str:
    """Return lowercase hex SHA-256 digest of canonical JSON."""
    return sha256_text(canonical_json(obj))


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class EventStore:
    """Append-only JSON Lines event log at <run-dir>/events.jsonl."""

    def __init__(self, run_dir: str | Path, run_id: str | None = None) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self.events: list[dict[str, Any]] = []
        self._pending_truncate_offset: int | None = None
        self._pending_trailing_newline: bool = False
        self._pending_repair_size: int | None = None
        self._pending_tail_bytes: bytes | None = None

        if self.events_path.exists():
            (
                events,
                truncate_offset,
                needs_trailing_newline,
                partial_tail_bytes,
                scanned_size,
            ) = _scan_events_file(self.events_path)
            self._pending_truncate_offset = truncate_offset
            self._pending_trailing_newline = needs_trailing_newline
            if truncate_offset is not None or needs_trailing_newline:
                self._pending_repair_size = scanned_size
                self._pending_tail_bytes = partial_tail_bytes
            self.events = events
            if self.events:
                self.run_id = str(self.events[0]["run_id"])
                self._next_seq = int(self.events[-1]["seq"]) + 1
            else:
                self.run_id = run_id or str(uuid.uuid4())
                self._next_seq = 1
        else:
            self.run_id = run_id or str(uuid.uuid4())
            self._next_seq = 1

    @contextlib.contextmanager
    def _locked_events_file(self) -> Iterator[BinaryIO]:
        """Open events.jsonl in 'a+b' mode and hold an exclusive file lock."""
        kind = lock_kind()
        with self.events_path.open("a+b") as wf:
            fd = wf.fileno()
            if kind == "flock":
                _lock_mod.fcntl.flock(fd, _lock_mod.fcntl.LOCK_EX)
            else:
                wf.seek(0)
                try:
                    _lock_mod.msvcrt.locking(fd, _lock_mod.msvcrt.LK_LOCK, 1)
                except OSError as exc:
                    raise DeclarationError(f"could not lock events.jsonl: {exc}") from exc
            in_flight_exc = False
            try:
                yield wf
            except BaseException:
                in_flight_exc = True
                raise
            finally:
                if kind == "flock":
                    _lock_mod.fcntl.flock(fd, _lock_mod.fcntl.LOCK_UN)
                else:
                    try:
                        wf.seek(0)
                        _lock_mod.msvcrt.locking(fd, _lock_mod.msvcrt.LK_UNLCK, 1)
                    except OSError as exc:
                        if not in_flight_exc:
                            raise DeclarationError(
                                f"could not unlock events.jsonl: {exc}"
                            ) from exc

    def _repair_tail_locked(self, wf: BinaryIO) -> None:
        """Apply pending tail repair while holding the exclusive lock on wf."""
        if self._pending_truncate_offset is None and not self._pending_trailing_newline:
            return
        fd = wf.fileno()
        current_size = os.fstat(fd).st_size
        if self._pending_repair_size is not None and current_size != self._pending_repair_size:
            raise ValueError("events.jsonl changed since it was opened; reopen the run")
        if self._pending_truncate_offset is not None:
            wf.seek(self._pending_truncate_offset)
            current_tail = wf.read()
            if current_tail != self._pending_tail_bytes:
                raise ValueError("events.jsonl changed since it was opened; reopen the run")
            wf.truncate(self._pending_truncate_offset)
            wf.flush()
            os.fsync(fd)
            self._pending_truncate_offset = None
            self._pending_trailing_newline = False
            self._pending_repair_size = None
            self._pending_tail_bytes = None
        elif self._pending_trailing_newline:
            if current_size == 0:
                raise ValueError("events.jsonl changed since it was opened; reopen the run")
            wf.seek(current_size - 1)
            last_byte = wf.read(1)
            if last_byte == b"\n":
                raise ValueError("events.jsonl changed since it was opened; reopen the run")
            wf.seek(0, os.SEEK_END)
            wf.write(b"\n")
            wf.flush()
            os.fsync(fd)
            self._pending_trailing_newline = False
            self._pending_repair_size = None
            self._pending_tail_bytes = None

    def repair_tail(self) -> None:
        """Apply any pending tail truncation or trailing newline repair."""
        if self._pending_truncate_offset is None and not self._pending_trailing_newline:
            return
        if not self.events_path.exists():
            raise ValueError("events.jsonl changed since it was opened; reopen the run")
        with self._locked_events_file() as wf:
            self._repair_tail_locked(wf)

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Append a single versioned event and flush to disk."""
        if (
            self._pending_truncate_offset is not None or self._pending_trailing_newline
        ) and not self.events_path.exists():
            raise ValueError("events.jsonl changed since it was opened; reopen the run")
        with self._locked_events_file() as wf:
            self._repair_tail_locked(wf)
            if event_type not in VALID_EVENT_TYPES:
                raise ValueError(f"Unknown event type: {event_type!r}")
            event: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.run_id,
                "seq": self._next_seq,
                "type": event_type,
                "time": utc_now_iso(),
            }
            event.update(payload)
            line = json.dumps(event, sort_keys=True, ensure_ascii=False)
            wf.seek(0, os.SEEK_END)
            wf.write((line + "\n").encode("utf-8"))
            wf.flush()
            os.fsync(wf.fileno())
        self._next_seq += 1
        self.events.append(event)
        return event


def _scan_events_file(
    events_path: Path,
) -> tuple[list[dict[str, Any]], int | None, bool, bytes | None, int]:
    """Scan JSONL events without mutating the file.

    Returns (events, truncate_offset, needs_trailing_newline, partial_tail_bytes, scanned_size).
    """
    events: list[dict[str, Any]] = []
    truncate_offset: int | None = None
    partial_tail_bytes: bytes | None = None
    last_raw_ended_with_newline = True
    saw_any_bytes = False
    with events_path.open("rb") as f:
        line_no = 0
        while True:
            offset = f.tell()
            raw_bytes = f.readline()
            if not raw_bytes:
                break
            saw_any_bytes = True
            line_no += 1
            has_newline = raw_bytes.endswith(b"\n")
            last_raw_ended_with_newline = has_newline
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                if not has_newline:
                    truncate_offset = offset
                    partial_tail_bytes = raw_bytes
                    break
                raise ValueError(
                    f"Invalid UTF-8 on line {line_no} of {events_path}: {exc}"
                ) from exc
            stripped = text.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                if not has_newline:
                    truncate_offset = offset
                    partial_tail_bytes = raw_bytes
                    break
                raise ValueError(
                    f"Invalid JSON on line {line_no} of {events_path}: {exc}"
                ) from exc
            if not isinstance(obj, dict) or not isinstance(obj.get("type"), str) or not obj["type"]:
                raise ValueError(f"events.jsonl line {line_no}: event has no type")
            events.append(obj)
        scanned_size = f.tell()
    needs_trailing_newline = (
        truncate_offset is None and saw_any_bytes and not last_raw_ended_with_newline
    )
    return events, truncate_offset, needs_trailing_newline, partial_tail_bytes, scanned_size


def read_events(path: str | Path) -> list[dict[str, Any]]:
    """Read all complete JSONL events from a file without modifying it.

    An incomplete trailing line without a newline is skipped.
    """
    events, _, _, _, _ = _scan_events_file(Path(path))
    return events


def _normalize_path_string(value: str, run_dir: Path | None) -> str:
    """Strip machine-local path prefixes for cross-host diffs."""
    norm = value.replace("\\", "/")
    if run_dir is not None:
        rd = str(run_dir.resolve()).replace("\\", "/")
        rd_parent = str(run_dir.resolve().parent).replace("\\", "/")
        if norm == rd:
            return "<RUN_DIR>"
        if norm.startswith(rd + "/"):
            return "<RUN_DIR>/" + norm[len(rd) + 1 :]
        if norm.startswith(rd_parent + "/"):
            rel = norm[len(rd_parent) + 1 :]
            if rel == "holdout-history.jsonl" or rel.endswith("/holdout-history.jsonl"):
                return "<HISTORY_DIR>/holdout-history.jsonl"
            return "<RUN_PARENT>/" + rel

    # Normalize holdout history files regardless of parent directory.
    if norm == "holdout-history.jsonl" or norm.endswith("/holdout-history.jsonl"):
        return "<HISTORY_DIR>/holdout-history.jsonl"

    # Strip absolute prefixes down to repo-relative anchors if present.
    for anchor in ("/fixtures/", "/eval_loop/", "/scripts/", "/tests/", "/plugin/"):
        idx = norm.find(anchor)
        if idx != -1:
            return "<ROOT>" + norm[idx:]

    # Generic absolute path fallback: keep only basename for local paths.
    if re.match(r"^(/|[A-Za-z]:/)", norm):
        base = norm.rstrip("/").rsplit("/", 1)[-1]
        if base:
            return f"<PATH>/{base}"
    return norm


_PATH_KEYS = frozenset(
    {
        "path",
        "dataset_path",
        "tuning_dataset",
        "holdout_dataset",
        "history_path",
        "holdout_history_path",
        "run_dir",
        "experiment_path",
        "advice_path",
    }
)

_VOLATILE_KEYS = frozenset({"run_id", "time", "host", "hostname", "host_info"})


def _normalize_value(
    obj: Any,
    run_dir: Path | None,
    key: str | None = None,
    *,
    top_level: bool = False,
) -> Any:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        is_declaration = top_level and obj.get("type") == "declaration"
        is_holdout_open = top_level and obj.get("type") == "holdout_open"
        for k, v in obj.items():
            if top_level and k in _VOLATILE_KEYS:
                continue
            norm_v = _normalize_value(v, run_dir, key=k, top_level=False)
            if (
                is_declaration
                and k == "holdout_history_path"
                and norm_v == "<HISTORY_DIR>/holdout-history.jsonl"
            ):
                continue
            if (
                is_holdout_open
                and k == "history_scope"
                and isinstance(norm_v, dict)
                and "scope" in norm_v
                and norm_v.get("lock") in ("flock", "msvcrt")
            ):
                norm_v = norm_v["scope"]
            out[k] = norm_v
        return out
    if isinstance(obj, list):
        if key == "command":
            # Normalize executable path and file paths in command argv.
            norm_cmd: list[Any] = []
            for idx, item in enumerate(obj):
                if isinstance(item, str):
                    if idx == 0 and ("python" in os.path.basename(item).lower()):
                        norm_cmd.append("<PYTHON>")
                    else:
                        norm_cmd.append(_normalize_path_string(item, run_dir))
                else:
                    norm_cmd.append(_normalize_value(item, run_dir, top_level=False))
            return norm_cmd
        return [_normalize_value(item, run_dir, top_level=False) for item in obj]
    if isinstance(obj, str):
        if key in _PATH_KEYS or (obj.startswith("/") and "/" in obj[1:]):
            return _normalize_path_string(obj, run_dir)
    return obj


def normalize_events(
    events: list[dict[str, Any]],
    run_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return a deep-copied normalized event list suitable for cross-host diffs."""
    rd = Path(run_dir) if run_dir is not None else None
    return [_normalize_value(copy.deepcopy(ev), rd, top_level=True) for ev in events]


def format_normalized_jsonl(
    events: list[dict[str, Any]],
    run_dir: str | Path | None = None,
) -> str:
    """Return canonical normalized JSONL string for cross-host comparison."""
    normalized = normalize_events(events, run_dir=run_dir)
    lines = [json.dumps(ev, sort_keys=True, ensure_ascii=False) for ev in normalized]
    return "\n".join(lines) + ("\n" if lines else "")
