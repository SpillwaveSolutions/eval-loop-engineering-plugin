"""Advisory input (recorded offline Tech Council or unavailable mode) and replan scope validation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .rules import MAX_EXCLUDE_PATTERNS, canonical_json

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]


class DeclarationError(Exception):
    """Raised when an experiment or advice declaration is invalid (CLI exit code 2)."""


def lock_kind() -> str:
    """Return the available file lock backend ('flock' or 'msvcrt'), or raise DeclarationError."""
    if fcntl is not None:
        return "flock"
    if msvcrt is not None:
        return "msvcrt"
    raise DeclarationError("no file lock available for the holdout history file")


class ReplanScopeError(Exception):
    """Raised when a replan attempts an out-of-scope change (SPEC §3)."""


_FORBIDDEN_REPLAN_KEYS = frozenset(
    {
        "baseline_config",
        "baseline",
        "levers",
        "primary_metric",
        "min_gain",
        "guardrails",
        "seeds",
        "scorer_revision",
        "harness_revision",
        "tuning_dataset",
        "holdout_dataset",
        "loop_cap",
        "combination_cap",
        "combination_min_influence_share",
        "max_total_trials",
        "cost_ceiling",
        "miss_threshold",
        "shortlist_k",
        "other_levers",
    }
)


@dataclass(frozen=True)
class InitialAdvice:
    """Initial plan advisory output."""

    council_mode: str  # "recorded" | "unavailable" | "live"
    critiques: list[dict[str, Any]]
    consolidation: str
    dispositions: list[dict[str, Any]]
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class PauseAdvice:
    """Per-pause advisory output."""

    council_mode: str
    adopted: list[dict[str, Any]]
    declined: list[dict[str, Any]]
    critiques: list[dict[str, Any]]
    consolidation: str
    proposed_candidates: list[Any] | None
    unavailable_reason: str | None = None
    raw_extra_fields: dict[str, Any] | None = None


@dataclass(frozen=True)
class CombinationPlanAdvice:
    """Agent-supplied combination search plan."""

    reason: str
    levers: list[str] | None = None
    exclude: list[dict[str, Any]] | None = None
    order: list[dict[str, Any]] | None = None


def _validate_advice_shape(data: Any, source: str) -> None:
    """Validate the full shape of an advice JSON object before the run starts."""
    if not isinstance(data, dict):
        raise DeclarationError(f"Advice file {source} must contain a JSON object")

    mode = data.get("mode", "recorded")
    if not isinstance(mode, str) or mode not in ("recorded", "unavailable", "live"):
        raise DeclarationError(f"Unsupported advisor mode in {source}: {mode!r}")

    if "unavailable_reason" in data and data["unavailable_reason"] is not None:
        if not isinstance(data["unavailable_reason"], str):
            raise DeclarationError(
                f"Advice file {source} 'unavailable_reason' must be a string"
            )

    if "initial_plan" in data:
        init = data["initial_plan"]
        if not isinstance(init, dict):
            raise DeclarationError(
                f"Advice file {source} 'initial_plan' must be a JSON object"
            )
        if "mode" in init:
            imode = init["mode"]
            if not isinstance(imode, str) or imode not in ("recorded", "unavailable", "live"):
                raise DeclarationError(
                    f"Advice file {source} 'initial_plan.mode' must be a valid mode string"
                )
        if "unavailable_reason" in init and init["unavailable_reason"] is not None:
            if not isinstance(init["unavailable_reason"], str):
                raise DeclarationError(
                    f"Advice file {source} 'initial_plan.unavailable_reason' must be a string"
                )
        if "consolidation" in init and not isinstance(init["consolidation"], str):
            raise DeclarationError(
                f"Advice file {source} 'initial_plan.consolidation' must be a string"
            )
        for list_key in ("critiques", "dispositions"):
            if list_key in init:
                val = init[list_key]
                if not isinstance(val, list) or not all(isinstance(item, dict) for item in val):
                    raise DeclarationError(
                        f"Advice file {source} 'initial_plan.{list_key}' must be a list of objects"
                    )

    if "pauses" in data:
        pauses = data["pauses"]
        if not isinstance(pauses, dict):
            raise DeclarationError(f"Advice file {source} 'pauses' must be a JSON object")
        for loop_id, loop_pauses in pauses.items():
            if not isinstance(loop_id, str) or not loop_id.strip():
                raise DeclarationError(
                    f"Advice file {source} 'pauses' keys must be non-empty loop ID strings"
                )
            if not isinstance(loop_pauses, dict):
                raise DeclarationError(
                    f"Advice file {source} 'pauses[{loop_id!r}]' must be a JSON object"
                )
            for pause_key, entry in loop_pauses.items():
                if not isinstance(pause_key, str) or re.fullmatch(r"[1-9][0-9]*", pause_key) is None:
                    raise DeclarationError(
                        f"Advice file {source} 'pauses[{loop_id!r}]' pause index {pause_key!r} "
                        "must be a positive integer string"
                    )
                if not isinstance(entry, dict):
                    raise DeclarationError(
                        f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}]' "
                        "must be a JSON object"
                    )
                if "mode" in entry:
                    emode = entry["mode"]
                    if not isinstance(emode, str) or emode not in (
                        "recorded",
                        "unavailable",
                        "live",
                    ):
                        raise DeclarationError(
                            f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}].mode' "
                            "must be a valid mode string"
                        )
                if "unavailable_reason" in entry and entry["unavailable_reason"] is not None:
                    if not isinstance(entry["unavailable_reason"], str):
                        raise DeclarationError(
                            f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}]"
                            ".unavailable_reason' must be a string"
                        )
                if "consolidation" in entry and not isinstance(entry["consolidation"], str):
                    raise DeclarationError(
                        f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}]"
                        ".consolidation' must be a string"
                    )
                for list_key in ("adopted", "declined", "critiques"):
                    if list_key in entry:
                        val = entry[list_key]
                        if not isinstance(val, list) or not all(
                            isinstance(item, dict) for item in val
                        ):
                            raise DeclarationError(
                                f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}]"
                                f".{list_key}' must be a list of objects"
                            )
                if "candidates" in entry and entry["candidates"] is not None:
                    if not isinstance(entry["candidates"], list):
                        raise DeclarationError(
                            f"Advice file {source} 'pauses[{loop_id!r}][{pause_key!r}]"
                            ".candidates' must be a list"
                        )

    if "combination_plan" in data:
        cp = data["combination_plan"]
        if not isinstance(cp, dict):
            raise DeclarationError(
                f"Advice file {source} 'combination_plan' must be a JSON object"
            )
        reason = cp.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise DeclarationError(
                f"Advice file {source} 'combination_plan.reason' must be a non-empty string"
            )
        if "levers" in cp and cp["levers"] is not None:
            levers = cp["levers"]
            if not isinstance(levers, list) or not all(
                isinstance(item, str) and bool(item.strip()) for item in levers
            ):
                raise DeclarationError(
                    f"Advice file {source} 'combination_plan.levers' must be a list of non-empty strings"
                )
        for dict_list_key in ("exclude", "order"):
            if dict_list_key in cp and cp[dict_list_key] is not None:
                items = cp[dict_list_key]
                if not isinstance(items, list):
                    raise DeclarationError(
                        f"Advice file {source} 'combination_plan.{dict_list_key}' must be a list of objects"
                    )
                if dict_list_key == "exclude" and len(items) > MAX_EXCLUDE_PATTERNS:
                    raise DeclarationError(
                        f"Advice file {source} 'combination_plan.exclude' cannot exceed "
                        f"{MAX_EXCLUDE_PATTERNS} patterns (got {len(items)})"
                    )
                for idx, item in enumerate(items):
                    if (
                        not isinstance(item, dict)
                        or not item
                        or not all(isinstance(k, str) and bool(k.strip()) for k in item.keys())
                    ):
                        raise DeclarationError(
                            f"Advice file {source} 'combination_plan.{dict_list_key}[{idx}]' "
                            "must be a non-empty object with non-empty string keys"
                        )


class Advisor:
    """Loads recorded offline advice or runs in unavailable mode. Advice never vetoes."""

    def __init__(
        self,
        *,
        mode: str = "unavailable",
        advice_data: dict[str, Any] | None = None,
        unavailable_reason: str | None = None,
    ) -> None:
        if mode not in ("recorded", "unavailable", "live"):
            raise ValueError(f"Unsupported advisor mode: {mode!r}")
        self.mode = mode
        self.data = advice_data or {}
        self.unavailable_reason = unavailable_reason or self.data.get(
            "unavailable_reason", "Council unavailable"
        )

    @classmethod
    def from_file(cls, path: str | Path | None) -> "Advisor":
        """Create an Advisor from a JSON file path, or unavailable mode if path is None."""
        if path is None:
            return cls(mode="unavailable", unavailable_reason="No advice file supplied")
        p = Path(path)
        if not p.exists():
            raise DeclarationError(f"Advice file not found: {p}")
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            raise DeclarationError(f"Invalid JSON in advice file {p}: {exc}") from exc
        _validate_advice_shape(data, str(p))
        mode = data.get("mode", "recorded")
        if mode == "unavailable":
            return cls(
                mode="unavailable",
                advice_data=data,
                unavailable_reason=data.get("unavailable_reason", "Council unavailable"),
            )
        return cls(mode=mode, advice_data=data)

    def get_initial_advice(self) -> InitialAdvice:
        """Return initial plan critiques, consolidation, and dispositions."""
        if self.mode == "unavailable":
            return InitialAdvice(
                council_mode="unavailable",
                critiques=[],
                consolidation="",
                dispositions=[],
                unavailable_reason=self.unavailable_reason,
            )
        init = self.data.get("initial_plan", {})
        return InitialAdvice(
            council_mode=self.mode,
            critiques=list(init.get("critiques", [])),
            consolidation=str(init.get("consolidation", "")),
            dispositions=list(init.get("dispositions", [])),
            unavailable_reason=None,
        )

    def get_pause_advice(self, loop_id: str, pause_index: int) -> PauseAdvice:
        """Return pause advice for a given loop_id and 1-based pause_index."""
        if self.mode == "unavailable":
            return PauseAdvice(
                council_mode="unavailable",
                adopted=[],
                declined=[],
                critiques=[],
                consolidation="",
                proposed_candidates=None,
                unavailable_reason=self.unavailable_reason,
            )

        pauses = self.data.get("pauses", {})
        loop_pauses = pauses.get(loop_id, {})
        entry = loop_pauses.get(str(pause_index))
        if entry is None:
            return PauseAdvice(
                council_mode=self.mode,
                adopted=[],
                declined=[],
                critiques=[],
                consolidation="No changes proposed for this pause.",
                proposed_candidates=None,
                unavailable_reason=None,
            )

        if entry.get("mode") == "unavailable":
            return PauseAdvice(
                council_mode="unavailable",
                adopted=[],
                declined=[],
                critiques=[],
                consolidation="",
                proposed_candidates=None,
                unavailable_reason=entry.get("unavailable_reason", "Council unavailable"),
            )

        extra = {
            k: v
            for k, v in entry.items()
            if k
            not in {
                "adopted",
                "declined",
                "critiques",
                "consolidation",
                "candidates",
                "mode",
                "unavailable_reason",
            }
        }
        return PauseAdvice(
            council_mode=self.mode,
            adopted=list(entry.get("adopted", [])),
            declined=list(entry.get("declined", [])),
            critiques=list(entry.get("critiques", [])),
            consolidation=str(entry.get("consolidation", "")),
            proposed_candidates=entry.get("candidates"),
            unavailable_reason=None,
            raw_extra_fields=extra or None,
        )

    def get_combination_plan(self) -> CombinationPlanAdvice | None:
        """Return the optional agent-supplied combination_plan, or None if absent."""
        cp = self.data.get("combination_plan")
        if cp is None:
            return None
        return CombinationPlanAdvice(
            reason=str(cp["reason"]),
            levers=list(cp["levers"]) if cp.get("levers") is not None else None,
            exclude=[dict(item) for item in cp["exclude"]] if cp.get("exclude") is not None else None,
            order=[dict(item) for item in cp["order"]] if cp.get("order") is not None else None,
        )


def validate_lever_replan(
    *,
    proposed_candidates: list[Any] | None,
    current_queue: list[Any],
    tried_values: set[str],
    extra_fields: dict[str, Any] | None = None,
) -> list[Any]:
    """Validate a lever-loop replan: only untried values or their order for this lever."""
    if extra_fields:
        forbidden = _FORBIDDEN_REPLAN_KEYS.intersection(extra_fields.keys())
        if forbidden:
            raise ReplanScopeError(
                f"Replan attempted forbidden out-of-scope changes: {sorted(forbidden)}"
            )

    if proposed_candidates is None:
        return list(current_queue)

    if not isinstance(proposed_candidates, list):
        raise ReplanScopeError("Replan candidates must be a list")

    seen: set[str] = set()
    validated: list[Any] = []
    for val in proposed_candidates:
        key = canonical_json(val)
        if key in tried_values:
            raise ReplanScopeError(
                f"Replan proposed already-tried candidate value: {val!r}"
            )
        if key in seen:
            raise ReplanScopeError(f"Replan proposed duplicate candidate value: {val!r}")
        seen.add(key)
        validated.append(val)
    return validated


def validate_combination_replan(
    *,
    proposed_candidates: list[Any] | None,
    current_queue_keys: list[str],
    allowed_shortlisted_keys: set[str] | None = None,
    is_allowed_config: Callable[[dict[str, Any]], bool] | None = None,
    tried_config_keys: set[str],
    baseline_key: str,
    extra_fields: dict[str, Any] | None = None,
) -> list[str]:
    """Validate a combination-loop replan: only untried shortlisted tuples."""
    if extra_fields:
        forbidden = _FORBIDDEN_REPLAN_KEYS.intersection(extra_fields.keys())
        if forbidden:
            raise ReplanScopeError(
                f"Replan attempted forbidden out-of-scope changes: {sorted(forbidden)}"
            )

    if proposed_candidates is None:
        return list(current_queue_keys)

    if not isinstance(proposed_candidates, list):
        raise ReplanScopeError("Combination replan candidates must be a list of config dicts")

    seen: set[str] = set()
    validated_keys: list[str] = []
    for item in proposed_candidates:
        if not isinstance(item, dict):
            raise ReplanScopeError(
                f"Combination replan entry must be a full config dict, got {type(item).__name__}"
            )
        cfg_key = canonical_json(item)
        if cfg_key == baseline_key:
            raise ReplanScopeError("Combination replan cannot include the full baseline config")
        if is_allowed_config is not None:
            allowed = is_allowed_config(item)
        elif allowed_shortlisted_keys is not None:
            allowed = cfg_key in allowed_shortlisted_keys
        else:
            allowed = False
        if not allowed:
            raise ReplanScopeError(
                f"Combination replan proposed a config outside shortlisted tuples: {item!r}"
            )
        if cfg_key in tried_config_keys:
            raise ReplanScopeError(
                f"Combination replan proposed an already-tried tuple: {item!r}"
            )
        if cfg_key in seen:
            raise ReplanScopeError(f"Combination replan proposed a duplicate tuple: {item!r}")
        seen.add(cfg_key)
        validated_keys.append(cfg_key)
    return validated_keys
