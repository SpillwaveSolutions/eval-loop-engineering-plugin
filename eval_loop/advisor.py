"""Advisory input (recorded offline Tech Council or unavailable mode) and replan scope validation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .rules import canonical_json


class DeclarationError(Exception):
    """Raised when an experiment or advice declaration is invalid (CLI exit code 2)."""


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
        if not isinstance(data, dict):
            raise DeclarationError(f"Advice file {p} must contain a JSON object")
        mode = data.get("mode", "recorded")
        if mode == "unavailable":
            return cls(
                mode="unavailable",
                advice_data=data,
                unavailable_reason=data.get("unavailable_reason", "Council unavailable"),
            )
        if mode not in ("recorded", "live"):
            raise DeclarationError(f"Unsupported advisor mode in {p}: {mode!r}")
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
    allowed_shortlisted_keys: set[str],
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
        if cfg_key not in allowed_shortlisted_keys:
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
