"""Harness adapter for command and in-process Python evaluators (SPEC §1)."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable

from .rules import is_finite_number, within_cost_limit


class HarnessError(Exception):
    """Raised when a harness invocation fails or returns an invalid result."""

    def __init__(self, message: str, *, charged_cost: float | None = None) -> None:
        super().__init__(message)
        self.charged_cost = charged_cost


@dataclass(frozen=True)
class RepeatResult:
    """Validated result of a single seed evaluation."""

    seed: int
    primary: float
    secondary: dict[str, float]
    guardrails: dict[str, float]
    cost: float
    per_case: dict[str, float] | None = None


def validate_repeat_output(
    raw: Any,
    seed: int,
    declared_guardrails: list[str],
    declared_secondary: list[str],
    max_cost_per_repeat: float | None = None,
) -> RepeatResult:
    """Validate harness response dict for finite numbers and required keys."""
    if not isinstance(raw, dict):
        raise HarnessError(f"Harness returned non-dict result: {type(raw).__name__}")

    if "cost" not in raw:
        raise HarnessError(
            "Harness result missing required 'cost' field",
            charged_cost=None,
        )
    cost_raw = raw["cost"]
    if not is_finite_number(cost_raw) or float(cost_raw) < 0:
        raise HarnessError(f"Harness 'cost' must be a non-negative finite number: {cost_raw!r}")
    cost_val = float(cost_raw)
    if max_cost_per_repeat is not None and not within_cost_limit(cost_val, max_cost_per_repeat):
        raise HarnessError(
            f"Harness 'cost' ({cost_val}) exceeds declared per-repeat bound ({max_cost_per_repeat})",
            charged_cost=cost_val,
        )

    if "primary" not in raw:
        raise HarnessError(
            "Harness result missing required 'primary' field",
            charged_cost=cost_val,
        )
    primary = raw["primary"]
    if not is_finite_number(primary):
        raise HarnessError(
            f"Harness 'primary' value is not a finite number: {primary!r}",
            charged_cost=cost_val,
        )

    guardrails_raw = raw.get("guardrails")
    if not isinstance(guardrails_raw, dict):
        raise HarnessError(
            "Harness result missing 'guardrails' dict",
            charged_cost=cost_val,
        )
    guardrails: dict[str, float] = {}
    for g_name in declared_guardrails:
        if g_name not in guardrails_raw:
            raise HarnessError(
                f"Harness result missing declared guardrail {g_name!r}",
                charged_cost=cost_val,
            )
        g_val = guardrails_raw[g_name]
        if not is_finite_number(g_val):
            raise HarnessError(
                f"Harness guardrail {g_name!r} is not a finite number: {g_val!r}",
                charged_cost=cost_val,
            )
        guardrails[g_name] = float(g_val)
    # Also preserve any extra guardrails if finite.
    for g_name, g_val in guardrails_raw.items():
        if g_name not in guardrails:
            if not is_finite_number(g_val):
                raise HarnessError(
                    f"Harness guardrail {g_name!r} is not a finite number: {g_val!r}",
                    charged_cost=cost_val,
                )
            guardrails[g_name] = float(g_val)

    secondary_raw = raw.get("secondary", {})
    if secondary_raw is None:
        secondary_raw = {}
    if not isinstance(secondary_raw, dict):
        raise HarnessError(
            "Harness 'secondary' field must be a dict",
            charged_cost=cost_val,
        )
    secondary: dict[str, float] = {}
    for s_name, s_val in secondary_raw.items():
        if not is_finite_number(s_val):
            raise HarnessError(
                f"Harness secondary metric {s_name!r} is not a finite number: {s_val!r}",
                charged_cost=cost_val,
            )
        secondary[s_name] = float(s_val)
    for s_name in declared_secondary:
        if s_name in secondary_raw and not is_finite_number(secondary_raw[s_name]):
            raise HarnessError(
                f"Harness secondary metric {s_name!r} is invalid",
                charged_cost=cost_val,
            )

    per_case: dict[str, float] | None = None
    per_case_raw = raw.get("per_case")
    if per_case_raw is not None:
        if not isinstance(per_case_raw, dict) or not per_case_raw:
            raise HarnessError(
                "Harness 'per_case' must be a non-empty object mapping case ID to score",
                charged_cost=cost_val,
            )
        per_case = {}
        for cid, val in per_case_raw.items():
            if not isinstance(cid, str) or not cid or not is_finite_number(val):
                raise HarnessError(
                    f"Harness 'per_case' entry {cid!r} must map a case ID to a finite number",
                    charged_cost=cost_val,
                )
            per_case[cid] = float(val)

    return RepeatResult(
        seed=seed,
        primary=float(primary),
        secondary=secondary,
        guardrails=guardrails,
        cost=cost_val,
        per_case=per_case,
    )


def _resolve_python_callable(spec: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Import 'module:function' and return the callable."""
    if ":" not in spec:
        raise ValueError(f"Python harness spec must be 'module:function', got {spec!r}")
    mod_name, attr_path = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    obj: Any = module
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Harness target {spec!r} is not callable")
    return obj


class HarnessAdapter:
    """Invokes either a command-based or Python in-process evaluation harness."""

    def __init__(
        self,
        harness_spec: dict[str, Any],
        declared_guardrails: list[str],
        declared_secondary: list[str],
    ) -> None:
        if not isinstance(harness_spec, dict):
            raise ValueError("harness spec must be a dict")
        has_cmd = "command" in harness_spec
        has_py = "python" in harness_spec
        if has_cmd == has_py:
            raise ValueError("harness spec must specify exactly one of 'command' or 'python'")

        self.spec = dict(harness_spec)
        self.declared_guardrails = list(declared_guardrails)
        self.declared_secondary = list(declared_secondary)
        self._command: list[str] | None = None
        self._callable: Callable[[dict[str, Any]], dict[str, Any]] | None = None

        timeout_raw = harness_spec.get("timeout_seconds")
        if timeout_raw is not None:
            if not is_finite_number(timeout_raw) or float(timeout_raw) <= 0:
                raise ValueError("harness 'timeout_seconds' must be a positive finite number")
            self.timeout_seconds: float | None = float(timeout_raw)
        else:
            self.timeout_seconds = None

        if has_cmd:
            cmd = harness_spec["command"]
            if not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd):
                raise ValueError("harness 'command' must be a non-empty list of strings")
            # Support "{python}" placeholder so scenarios stay portable across python/python3.
            self._command = [sys.executable if x == "{python}" else x for x in cmd]
        else:
            py_spec = harness_spec["python"]
            if not isinstance(py_spec, str) or ":" not in py_spec:
                raise ValueError("harness 'python' must be a 'module:function' string")
            self._callable = _resolve_python_callable(py_spec)

    def eval_cost_bound(self, num_seeds: int) -> float | None:
        """Return conservative cost bound for one full measurement (all seeds), if declared."""
        if "cost_bound_per_eval" in self.spec:
            val = self.spec["cost_bound_per_eval"]
            if not is_finite_number(val) or float(val) < 0:
                raise ValueError("cost_bound_per_eval must be a non-negative finite number")
            return float(val)
        if "cost_bound_per_repeat" in self.spec:
            val = self.spec["cost_bound_per_repeat"]
            if not is_finite_number(val) or float(val) < 0:
                raise ValueError("cost_bound_per_repeat must be a non-negative finite number")
            derived = float(val) * num_seeds
            if not is_finite_number(derived):
                raise ValueError("derived eval_cost_bound must be a finite number")
            return derived
        return None

    def repeat_cost_bound(self, num_seeds: int = 1) -> float | None:
        """Return declared per-repeat cost bound, if cost_bound_per_repeat is set."""
        if "cost_bound_per_repeat" in self.spec:
            val = self.spec["cost_bound_per_repeat"]
            if not is_finite_number(val) or float(val) < 0:
                raise ValueError("cost_bound_per_repeat must be a non-negative finite number")
            return float(val)
        return None

    def invoke_repeat(
        self,
        *,
        config: dict[str, Any],
        dataset_path: str,
        dataset_digest: str,
        seed: int,
        stage: str,
        max_cost_per_repeat: float | None = None,
    ) -> RepeatResult:
        """Run one repeat evaluation and return a validated RepeatResult."""
        request = {
            "config": config,
            "dataset": {"path": dataset_path, "digest": dataset_digest},
            "seed": seed,
            "stage": stage,
        }

        if self._command is not None:
            raw_output = self._run_command(request)
        else:
            assert self._callable is not None
            try:
                raw_output = self._callable(request)
            except HarnessError:
                raise
            except Exception as exc:
                raise HarnessError(f"Python harness raised {type(exc).__name__}: {exc}") from exc

        return validate_repeat_output(
            raw_output,
            seed=seed,
            declared_guardrails=self.declared_guardrails,
            declared_secondary=self.declared_secondary,
            max_cost_per_repeat=max_cost_per_repeat,
        )

    def _run_command(self, request: dict[str, Any]) -> Any:
        assert self._command is not None
        payload = json.dumps(request, sort_keys=True, ensure_ascii=False)
        try:
            proc = subprocess.run(
                self._command,
                input=payload,
                capture_output=True,
                text=True,
                check=False,
                timeout=self.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise HarnessError(
                f"Command harness timed out after {self.timeout_seconds}s"
            ) from exc
        except Exception as exc:
            raise HarnessError(f"Command harness execution failed: {exc}") from exc

        if proc.returncode != 0:
            stderr = (proc.stderr or "").strip()
            raise HarnessError(
                f"Command harness exited with code {proc.returncode}: {stderr}"
            )
        stdout = (proc.stdout or "").strip()
        if not stdout:
            raise HarnessError("Command harness produced empty stdout")
        try:
            return json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise HarnessError(f"Command harness produced invalid JSON: {exc}") from exc
