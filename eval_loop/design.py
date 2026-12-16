"""Experiment design: hypothesis, assignment, primary metric, sample size, and results checks.

Every experiment starts here. The declaration must carry an ``experiment_design`` block
that states, before anything runs:

1. A specific, falsifiable hypothesis naming the treatment, the control, the expected
   direction of the single primary metric, and the limits on secondary metrics.
2. How units are assigned to treatment and control, consistently per user or session.
3. The sample size, computed from the minimum detectable effect, the baseline value,
   the confidence level and power, and inflated for LLM output variance.
   The planned variance is used only for sizing; inference uses observed per-case data.

After the holdout comparison, ``read_results`` answers the questions to ask before
declaring a winner: is the effect statistically significant, is it large enough to
matter, and did any secondary metric (cost, latency, ...) get worse.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

from .rules import is_finite_number


class DesignError(ValueError):
    """Raised when the experiment design is missing, vague, or underpowered."""


ASSIGNMENT_UNITS = ("user", "session", "case")
ASSIGNMENT_METHODS = ("paired", "hash")
METRIC_TYPES = ("proportion", "continuous")
DEFAULT_LLM_VARIANCE_FACTOR = 1.5
COST_METRIC = "cost"


@dataclass(frozen=True)
class SecondaryConstraint:
    metric: str
    better: str  # "lower" or "higher"
    max_relative_degradation: float | None
    max_absolute_degradation: float | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "better": self.better,
            "max_relative_degradation": self.max_relative_degradation,
            "max_absolute_degradation": self.max_absolute_degradation,
        }


@dataclass(frozen=True)
class SampleSizePlan:
    metric_type: str
    baseline_value: float
    baseline_std: float | None
    minimum_detectable_effect: float
    confidence: float
    power: float
    llm_variance_factor: float
    raw_n_per_arm: float
    required_n_per_arm: int
    required_units: int

    def to_payload(self) -> dict[str, Any]:
        return {
            "metric_type": self.metric_type,
            "baseline_value": self.baseline_value,
            "baseline_std": self.baseline_std,
            "minimum_detectable_effect": self.minimum_detectable_effect,
            "confidence": self.confidence,
            "power": self.power,
            "llm_variance_factor": self.llm_variance_factor,
            "raw_n_per_arm": round(self.raw_n_per_arm, 6),
            "required_n_per_arm": self.required_n_per_arm,
            "required_units": self.required_units,
        }


@dataclass(frozen=True)
class ExperimentDesign:
    statement: str
    treatment: str
    control: str
    expected_direction: str  # "increase" or "decrease"
    secondary_constraints: list[SecondaryConstraint]
    assignment_unit: str
    assignment_method: str
    assignment_salt: str | None
    treatment_share: float
    sample_size: SampleSizePlan

    def to_payload(self) -> dict[str, Any]:
        return {
            "hypothesis": {
                "statement": self.statement,
                "treatment": self.treatment,
                "control": self.control,
                "expected_direction": self.expected_direction,
                "secondary_constraints": [c.to_payload() for c in self.secondary_constraints],
            },
            "assignment": {
                "unit": self.assignment_unit,
                "method": self.assignment_method,
                "salt": self.assignment_salt,
                "treatment_share": self.treatment_share,
            },
            "sample_size": self.sample_size.to_payload(),
        }


def _nonempty_str(obj: dict[str, Any], key: str, where: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise DesignError(f"{where}.{key} must be a non-empty string")
    return val.strip()


def _mentions(statement: str, metric: str) -> bool:
    text = statement.lower()
    name = metric.lower()
    return name in text or name.replace("_", " ") in text or name.replace("-", " ") in text


def _z(p: float) -> float:
    return NormalDist().inv_cdf(p)


def required_sample_size(
    *,
    metric_type: str,
    baseline_value: float,
    baseline_std: float | None,
    minimum_detectable_effect: float,
    confidence: float,
    power: float,
    llm_variance_factor: float,
    expected_direction: str,
) -> float:
    """Return the uninflated per-arm sample size for a two-sided two-sample test.

    Continuous: n = 2 * (z_a + z_b)^2 * sd^2 / mde^2.
    Proportion: n = (z_a * sqrt(2 p q) + z_b * sqrt(p1 q1 + p2 q2))^2 / mde^2, where p is
    the mean of the baseline p1 and the target p2.
    The caller applies ``llm_variance_factor``.
    """
    z_a = _z(1.0 - (1.0 - confidence) / 2.0)
    z_b = _z(power)
    delta = minimum_detectable_effect
    if metric_type == "continuous":
        assert baseline_std is not None
        return 2.0 * (z_a + z_b) ** 2 * baseline_std**2 / delta**2
    p1 = baseline_value
    p2 = p1 + delta if expected_direction == "increase" else p1 - delta
    if not (0.0 < p2 < 1.0):
        raise DesignError(
            "sample_size: baseline_value +/- minimum_detectable_effect must stay strictly "
            f"between 0 and 1 for a proportion metric (got target {p2})"
        )
    p_bar = (p1 + p2) / 2.0
    num = z_a * math.sqrt(2.0 * p_bar * (1.0 - p_bar)) + z_b * math.sqrt(
        p1 * (1.0 - p1) + p2 * (1.0 - p2)
    )
    return num**2 / delta**2


def load_design(
    raw: Any,
    *,
    primary_metric_name: str,
    primary_direction: str,
    min_gain: float,
    secondary_metrics: list[str],
) -> ExperimentDesign:
    """Validate the required ``experiment_design`` block and compute the sample size."""
    if raw is None:
        raise DesignError(
            "experiment_design is required: state the hypothesis, the treatment and control "
            "assignment, and the sample size before running. See README 'Design the "
            "experiment first'."
        )
    if not isinstance(raw, dict):
        raise DesignError("experiment_design must be an object")

    # 1. Hypothesis
    hyp = raw.get("hypothesis")
    if not isinstance(hyp, dict):
        raise DesignError("experiment_design.hypothesis must be an object")
    where = "experiment_design.hypothesis"
    statement = _nonempty_str(hyp, "statement", where)
    treatment = _nonempty_str(hyp, "treatment", where)
    control = _nonempty_str(hyp, "control", where)
    if treatment == control:
        raise DesignError(f"{where}.treatment and control must differ")
    expected_direction = hyp.get("expected_direction")
    if expected_direction not in ("increase", "decrease"):
        raise DesignError(f"{where}.expected_direction must be 'increase' or 'decrease'")
    wanted = "increase" if primary_direction == "maximize" else "decrease"
    if expected_direction != wanted:
        raise DesignError(
            f"{where}.expected_direction is {expected_direction!r} but primary_metric "
            f"{primary_metric_name!r} is set to {primary_direction}; they must agree"
        )
    if not _mentions(statement, primary_metric_name):
        raise DesignError(
            f"{where}.statement must name the primary metric {primary_metric_name!r} so the "
            "hypothesis can be falsified (for example: 'Replacing X with Y will increase "
            "task_success by at least 5% without degrading latency_p95')"
        )

    constraints_raw = hyp.get("secondary_constraints")
    if not isinstance(constraints_raw, list) or not constraints_raw:
        raise DesignError(
            f"{where}.secondary_constraints must be a non-empty list. Name at least the "
            f"metric you will not let degrade, such as {COST_METRIC!r} or a declared "
            "secondary metric like latency"
        )
    allowed = set(secondary_metrics) | {COST_METRIC}
    constraints: list[SecondaryConstraint] = []
    seen: set[str] = set()
    for idx, c in enumerate(constraints_raw):
        cw = f"{where}.secondary_constraints[{idx}]"
        if not isinstance(c, dict):
            raise DesignError(f"{cw} must be an object")
        metric = _nonempty_str(c, "metric", cw)
        if metric == primary_metric_name:
            raise DesignError(f"{cw}.metric cannot be the primary metric")
        if metric not in allowed:
            raise DesignError(
                f"{cw}.metric {metric!r} must be {COST_METRIC!r} or listed in secondary_metrics"
            )
        if metric in seen:
            raise DesignError(f"{cw}.metric {metric!r} is listed twice")
        seen.add(metric)
        better = c.get("better")
        if better not in ("lower", "higher"):
            raise DesignError(f"{cw}.better must be 'lower' or 'higher'")
        rel = c.get("max_relative_degradation")
        ab = c.get("max_absolute_degradation")
        if rel is None and ab is None:
            raise DesignError(
                f"{cw} needs max_relative_degradation (fraction, 0.1 = 10%) or "
                "max_absolute_degradation (metric units)"
            )
        for label, v in (("max_relative_degradation", rel), ("max_absolute_degradation", ab)):
            if v is not None and (not is_finite_number(v) or float(v) < 0):
                raise DesignError(f"{cw}.{label} must be a finite number >= 0")
        constraints.append(
            SecondaryConstraint(
                metric=metric,
                better=better,
                max_relative_degradation=float(rel) if rel is not None else None,
                max_absolute_degradation=float(ab) if ab is not None else None,
            )
        )
        if not _mentions(statement, metric):
            raise DesignError(
                f"{where}.statement must name the constrained secondary metric {metric!r}"
            )

    # 2. Assignment
    asg = raw.get("assignment")
    if not isinstance(asg, dict):
        raise DesignError("experiment_design.assignment must be an object")
    aw = "experiment_design.assignment"
    unit = asg.get("unit")
    if unit not in ASSIGNMENT_UNITS:
        raise DesignError(f"{aw}.unit must be one of {list(ASSIGNMENT_UNITS)}")
    method = asg.get("method")
    if method not in ASSIGNMENT_METHODS:
        raise DesignError(f"{aw}.method must be one of {list(ASSIGNMENT_METHODS)}")
    salt: str | None = None
    share = 0.5
    if method == "hash":
        if unit not in ("user", "session"):
            raise DesignError(
                f"{aw}: hash assignment must use unit 'user' or 'session' so one person or "
                "conversation always sees the same arm (no contamination)"
            )
        salt = _nonempty_str(asg, "salt", aw)
        share_raw = asg.get("treatment_share", 0.5)
        if not is_finite_number(share_raw) or not (0.0 < float(share_raw) < 1.0):
            raise DesignError(f"{aw}.treatment_share must be a number strictly between 0 and 1")
        share = float(share_raw)
    elif "salt" in asg or "treatment_share" in asg:
        raise DesignError(
            f"{aw}: salt and treatment_share apply only to method 'hash'. A paired design "
            "runs every unit through both arms with identical seeds"
        )

    # 3. Sample size
    ss = raw.get("sample_size")
    if not isinstance(ss, dict):
        raise DesignError("experiment_design.sample_size must be an object")
    sw = "experiment_design.sample_size"
    metric_type = ss.get("metric_type")
    if metric_type not in METRIC_TYPES:
        raise DesignError(f"{sw}.metric_type must be one of {list(METRIC_TYPES)}")
    for key in ("baseline_value", "minimum_detectable_effect", "confidence", "power"):
        if not is_finite_number(ss.get(key)):
            raise DesignError(f"{sw}.{key} must be a finite number")
    baseline_value = float(ss["baseline_value"])
    mde = float(ss["minimum_detectable_effect"])
    confidence = float(ss["confidence"])
    power = float(ss["power"])
    if mde <= 0:
        raise DesignError(f"{sw}.minimum_detectable_effect must be positive")
    if mde > min_gain:
        raise DesignError(
            f"{sw}.minimum_detectable_effect ({mde}) is larger than min_gain ({min_gain}). "
            "The experiment would be too small to detect the smallest gain you would ship"
        )
    if not (0.5 < confidence < 1.0):
        raise DesignError(f"{sw}.confidence must be between 0.5 and 1 (for example 0.95)")
    if not (0.5 <= power < 1.0):
        raise DesignError(f"{sw}.power must be at least 0.5 and below 1 (for example 0.8)")
    baseline_std: float | None = None
    if metric_type == "continuous":
        if not is_finite_number(ss.get("baseline_std")) or float(ss["baseline_std"]) <= 0:
            raise DesignError(f"{sw}.baseline_std must be a positive number for a continuous metric")
        baseline_std = float(ss["baseline_std"])
    else:
        if not (0.0 < baseline_value < 1.0):
            raise DesignError(
                f"{sw}.baseline_value must be a rate strictly between 0 and 1 for a proportion "
                "metric, on the same scale the harness reports"
            )
    factor_raw = ss.get("llm_variance_factor", DEFAULT_LLM_VARIANCE_FACTOR)
    if not is_finite_number(factor_raw) or float(factor_raw) < 1.0:
        raise DesignError(
            f"{sw}.llm_variance_factor must be a number >= 1 (default "
            f"{DEFAULT_LLM_VARIANCE_FACTOR}); LLM outputs vary more than deterministic code"
        )
    factor = float(factor_raw)

    raw_n = required_sample_size(
        metric_type=metric_type,
        baseline_value=baseline_value,
        baseline_std=baseline_std,
        minimum_detectable_effect=mde,
        confidence=confidence,
        power=power,
        llm_variance_factor=factor,
        expected_direction=expected_direction,
    )
    n_arm = max(2, math.ceil(raw_n * factor - 1e-9))
    if method == "paired":
        units = n_arm
    else:
        units = math.ceil(n_arm / min(share, 1.0 - share) - 1e-9)

    return ExperimentDesign(
        statement=statement,
        treatment=treatment,
        control=control,
        expected_direction=expected_direction,
        secondary_constraints=constraints,
        assignment_unit=unit,
        assignment_method=method,
        assignment_salt=salt,
        treatment_share=share,
        sample_size=SampleSizePlan(
            metric_type=metric_type,
            baseline_value=baseline_value,
            baseline_std=baseline_std,
            minimum_detectable_effect=mde,
            confidence=confidence,
            power=power,
            llm_variance_factor=factor,
            raw_n_per_arm=raw_n,
            required_n_per_arm=n_arm,
            required_units=units,
        ),
    )


def assign_arm(unit_id: str, salt: str, treatment_share: float = 0.5) -> str:
    """Deterministically assign a user or session to 'treatment' or 'control'.

    The same (salt, unit_id) always lands in the same arm, so a user never switches
    arms mid-experiment. A new salt reshuffles everyone for a new experiment.
    """
    if not isinstance(unit_id, str) or not unit_id:
        raise DesignError("unit_id must be a non-empty string")
    if not isinstance(salt, str) or not salt:
        raise DesignError("salt must be a non-empty string")
    if not (0.0 < treatment_share < 1.0):
        raise DesignError("treatment_share must be strictly between 0 and 1")
    digest = hashlib.sha256(f"{salt}:{unit_id}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    return "treatment" if bucket < treatment_share else "control"


def sample_ratio_check(
    treatment_count: int, control_count: int, treatment_share: float, alpha: float = 0.001
) -> dict[str, Any]:
    """Chi-square sample ratio mismatch check for observed arm counts.

    A failing check means assignment is broken (or units dropped unevenly), so the
    groups are not comparable and the result should not be read.
    """
    total = treatment_count + control_count
    if total <= 0:
        return {"total": 0, "p_value": None, "mismatch": None}
    exp_t = total * treatment_share
    exp_c = total * (1.0 - treatment_share)
    chi2 = (treatment_count - exp_t) ** 2 / exp_t + (control_count - exp_c) ** 2 / exp_c
    # One degree of freedom: P(chi2 > x) = 2 * (1 - Phi(sqrt(x))).
    p_value = 2.0 * (1.0 - NormalDist().cdf(math.sqrt(chi2)))
    return {
        "total": total,
        "treatment": treatment_count,
        "control": control_count,
        "expected_treatment_share": treatment_share,
        "chi2": chi2,
        "p_value": p_value,
        "mismatch": p_value < alpha,
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values)


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for the regularized incomplete beta function (Lentz)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = tiny if abs(d) < tiny else d
    d = 1.0 / d
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = tiny if abs(d) < tiny else d
        c = 1.0 + aa / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = (
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    )
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_two_sided_p(t: float, df: int) -> float:
    """Two-sided p value of Student's t with ``df`` degrees of freedom."""
    if not math.isfinite(t):
        return 0.0
    return _reg_inc_beta(df / 2.0, 0.5, df / (df + t * t))


def t_critical(confidence: float, df: int) -> float:
    """Two-sided critical value of Student's t, by bisection on ``t_two_sided_p``."""
    alpha = 1.0 - confidence
    lo, hi = 0.0, 1.0
    while t_two_sided_p(hi, df) > alpha and hi < 1e300:
        hi *= 2.0
    for _ in range(400):
        mid = (lo + hi) / 2.0
        if t_two_sided_p(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def sign_test_two_sided_p(wins: int, losses: int) -> float:
    """Exact two-sided sign test (exact McNemar for binary outcomes); ties are dropped."""
    m = wins + losses
    if m == 0:
        return 1.0
    k = min(wins, losses)
    log_half_m = -m * math.log(2.0)
    tail = 0.0
    for i in range(k + 1):
        tail += math.exp(
            math.lgamma(m + 1) - math.lgamma(i + 1) - math.lgamma(m - i + 1) + log_half_m
        )
    return min(1.0, 2.0 * tail)


def paired_test(per_case_deltas: list[float], metric_type: str, confidence: float) -> dict[str, Any]:
    """Test oriented per-unit paired differences (positive = treatment better).

    Proportion metrics use the exact sign test on the units that differ, which is the exact
    McNemar test when each unit is a 0/1 outcome. Continuous metrics use the paired t-test.
    Both read the observed variance, not the variance assumed when planning.
    """
    n = len(per_case_deltas)
    alpha = 1.0 - confidence
    mean_d = _mean(per_case_deltas) if n else 0.0
    sd = (
        math.sqrt(sum((d - mean_d) ** 2 for d in per_case_deltas) / (n - 1)) if n > 1 else 0.0
    )
    se = sd / math.sqrt(n) if n > 1 else math.inf
    ci: list[float] | None = None
    ci_method: str | None = None
    if n > 1 and metric_type != "proportion":
        tc = t_critical(confidence, n - 1)
        ci = [mean_d - tc * se, mean_d + tc * se]
        ci_method = "t_interval_on_mean_difference"
    if metric_type == "proportion":
        wins = sum(1 for d in per_case_deltas if d > 0)
        losses = sum(1 for d in per_case_deltas if d < 0)
        p_value = sign_test_two_sided_p(wins, losses)
        out: dict[str, Any] = {"test": "exact_sign_test", "wins": wins, "losses": losses}
        stat = None
    else:
        out = {"test": "paired_t_test"}
        if n < 2:
            stat, p_value = None, 1.0
        elif sd == 0.0:
            stat = None
            p_value = 0.0 if mean_d != 0 else 1.0
        else:
            stat = mean_d / se
            p_value = t_two_sided_p(stat, n - 1)
    out.update(
        {
            "n_units": n,
            "mean_difference": mean_d,
            "sd_difference": sd,
            "standard_error": se if math.isfinite(se) else None,
            "t": stat,
            "p_value": p_value,
            # A proportion metric is decided by the sign test, which has no matching interval
            # on the mean difference, so none is recorded rather than one that could disagree.
            "confidence_interval": ci,
            "confidence_interval_method": ci_method,
            "statistically_significant": bool(n > 0 and mean_d > 0 and p_value < alpha),
        }
    )
    return out


def read_results(
    design: dict[str, Any],
    *,
    per_case_deltas: list[float] | None,
    gain: float,
    min_gain: float,
    baseline_secondary: dict[str, float | None],
    candidate_secondary: dict[str, float | None],
    per_case_problem: str | None = None,
) -> dict[str, Any]:
    """Answer the questions to ask before declaring a winner.

    ``design`` is the recorded design payload, so the report can be regenerated from
    the event record alone. ``per_case_deltas`` holds one oriented treatment-minus-control
    difference per holdout case (mean over seeds); ``None`` means the harness did not
    report usable per-case scores, and the win is blocked. ``gain`` is the oriented
    seed-level gain used for practical significance.
    """
    ss = design["sample_size"]
    hyp = design["hypothesis"]
    confidence = float(ss["confidence"])
    if per_case_deltas is None:
        test: dict[str, Any] = {
            "test": None,
            "n_units": 0,
            "p_value": None,
            "confidence_interval": None,
            "statistically_significant": False,
        }
    else:
        test = paired_test(per_case_deltas, ss["metric_type"], confidence)
    n = int(test["n_units"])
    statistically_significant = bool(test["statistically_significant"])
    practically_significant = gain >= min_gain
    powered = n >= int(ss["required_units"])

    secondary_checks: list[dict[str, Any]] = []
    for c in hyp["secondary_constraints"]:
        metric = c["metric"]
        base = baseline_secondary.get(metric)
        cand = candidate_secondary.get(metric)
        row: dict[str, Any] = {
            "metric": metric,
            "better": c["better"],
            "baseline": base,
            "candidate": cand,
            "max_relative_degradation": c.get("max_relative_degradation"),
            "max_absolute_degradation": c.get("max_absolute_degradation"),
        }
        if base is None or cand is None:
            row.update({"degradation": None, "relative_degradation": None, "status": "unmeasured"})
            secondary_checks.append(row)
            continue
        degradation = (cand - base) if c["better"] == "lower" else (base - cand)
        degradation = max(0.0, degradation)
        rel = (degradation / abs(base)) if base != 0 else (math.inf if degradation > 0 else 0.0)
        ok = True
        if c.get("max_absolute_degradation") is not None and degradation > float(
            c["max_absolute_degradation"]
        ) + 1e-12:
            ok = False
        if c.get("max_relative_degradation") is not None and rel > float(
            c["max_relative_degradation"]
        ) + 1e-12:
            ok = False
        row.update(
            {
                "degradation": degradation,
                "relative_degradation": rel if math.isfinite(rel) else None,
                "status": "ok" if ok else "degraded",
            }
        )
        secondary_checks.append(row)

    degraded = [r["metric"] for r in secondary_checks if r["status"] == "degraded"]
    unmeasured = [r["metric"] for r in secondary_checks if r["status"] == "unmeasured"]
    if per_case_deltas is None:
        failure: str | None = "per-case scores not reported" + (
            f": {per_case_problem}" if per_case_problem else ""
        )
    elif not powered:
        failure = "underpowered"
    elif not statistically_significant:
        failure = "not statistically significant"
    elif not practically_significant:
        failure = "not practically significant"
    elif degraded:
        failure = "secondary metric degraded: " + ", ".join(degraded)
    elif unmeasured:
        failure = "secondary metric not measured: " + ", ".join(unmeasured)
    else:
        failure = None
    out = dict(test)
    out.update(
        {
            "hypothesis_supported": failure is None,
            "failed_check": failure,
            "n_units": n,
            "required_units": int(ss["required_units"]),
            "powered": powered,
            "confidence": confidence,
            "statistically_significant": statistically_significant,
            "practically_significant": practically_significant,
            "gain": gain,
            "min_gain": min_gain,
            "secondary_checks": secondary_checks,
        }
    )
    return _rounded(out)


def _rounded(obj: Any) -> Any:
    """Round floats so records match across platforms whose libm differs in the last bits."""
    if isinstance(obj, float):
        return round(obj, 9) if math.isfinite(obj) else obj
    if isinstance(obj, dict):
        return {k: _rounded(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_rounded(v) for v in obj]
    return obj


def mean_secondary(
    secondary_by_seed: dict[int, dict[str, float]],
    seeds: list[int],
    cost: float,
    metrics: list[str],
) -> dict[str, float | None]:
    """Mean of each secondary metric across seeds; ``cost`` is the evaluation's total cost."""
    out: dict[str, float | None] = {}
    for m in metrics:
        if m == COST_METRIC:
            out[m] = float(cost)
            continue
        vals = [secondary_by_seed.get(s, {}).get(m) for s in seeds]
        if any(v is None for v in vals) or not vals:
            out[m] = None
        else:
            out[m] = _mean([float(v) for v in vals])  # type: ignore[arg-type]
    return out
