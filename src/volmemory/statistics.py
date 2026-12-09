"""Prespecified, replication-level statistics for the volatility-memory study.

Original project implementation, AI-assisted by OpenAI tools, 2026-12-08.
Methods: paired Student tests; Holm (1979), Scandinavian Journal of Statistics
6(2), 65-70; HC3 covariance (MacKinnon & White, 1985,
doi:10.1016/0304-4076(85)90158-7).  No simulation time step is an independent
statistical observation.  Calibration and exploratory outputs are not evidence
that the confirmatory hypotheses have been accepted.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats

WINDOWS = (10, 20, 40, 60, 120)
EXPOSURES = (0.5, 0.75, 1.0, 1.25, 1.5)
CORE_METRICS = ("realized_volatility", "hedge_turnover", "hedge_turnover_total")
ALPHA = 0.05


def json_safe(value: Any) -> Any:
    """Convert NumPy scalars and non-finite numbers to strict-JSON values."""
    if isinstance(value, Mapping):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if value is pd.NA:
        return None
    return value


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm familywise adjusted p-values, in their original order.

    Original implementation from Holm's sequentially rejective procedure.
    Holm, S. (1979), https://www.jstor.org/stable/4615733.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must be a finite one-dimensional array in [0, 1]")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    if len(p):
        sorted_adjusted = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
        adjusted[order] = np.minimum(sorted_adjusted, 1.0)
    return adjusted


def _vector(values: Sequence[float], name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be a finite one-dimensional array")
    return array


def sample_diagnostics(values: Sequence[float]) -> dict[str, Any]:
    """Describe independent contrasts without changing the registered test.

    Shapiro-Wilk and normal QQ coordinates are diagnostics, not a rule for
    selecting whichever inferential test produces the most favorable p-value.
    Outliers are reported and retained.
    """
    x = _vector(values, "values")
    result: dict[str, Any] = {
        "n": len(x),
        "note": "Diagnostics do not automatically select a different test or delete observations.",
    }
    if not len(x):
        return result
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    result.update(mean=float(np.mean(x)), sd=sd, minimum=float(np.min(x)), maximum=float(np.max(x)))
    q25, q75 = np.quantile(x, [0.25, 0.75])
    iqr = q75 - q25
    result["extreme_outlier_count_3iqr"] = int(np.sum((x < q25 - 3 * iqr) | (x > q75 + 3 * iqr)))
    if len(x) >= 3 and sd > 0:
        result["skewness"] = float(stats.skew(x, bias=False))
        if len(x) >= 4:
            result["excess_kurtosis"] = float(stats.kurtosis(x, fisher=True, bias=False))
        if len(x) <= 5000:
            shapiro = stats.shapiro(x)
            result["shapiro_wilk"] = {"statistic": float(shapiro.statistic), "p_value": float(shapiro.pvalue)}
            result["normality_flag_at_0_05"] = bool(shapiro.pvalue < 0.05)
        theoretical = stats.norm.ppf((np.arange(1, len(x) + 1) - 0.375) / (len(x) + 0.25))
        result["qq"] = {"theoretical_standard_normal": theoretical.tolist(), "standardized_sample": np.sort((x - np.mean(x)) / sd).tolist()}
    else:
        result["degenerate_or_too_small"] = True
    return json_safe(result)


def bootstrap_mean_ci(values: Sequence[float], *, repetitions: int = 2000, seed: int = 43117, alpha: float = ALPHA) -> list[float] | None:
    """Percentile interval resampling independent paired contrasts as units."""
    x = _vector(values, "values")
    if len(x) < 2 or repetitions <= 0:
        return None
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=float)
    # Batching keeps diagnostics inexpensive even for a larger future study.
    for start in range(0, repetitions, 256):
        count = min(256, repetitions - start)
        indices = rng.integers(0, len(x), size=(count, len(x)))
        estimates[start:start + count] = np.mean(x[indices], axis=1)
    return np.quantile(estimates, [alpha / 2, 1 - alpha / 2]).tolist()


def paired_greater(short: Sequence[float], long: Sequence[float], *, alpha: float = ALPHA, bootstrap_repetitions: int = 2000, bootstrap_seed: int = 43117) -> dict[str, Any]:
    """One-sided paired t-test of E[short - long] > 0.

    Matching by seed must happen before this function is called.  Equal lengths
    alone do not establish that observations are paired correctly.  The 95%
    interval is two-sided and individual, not a simultaneous Holm interval.
    """
    x, y = _vector(short, "short"), _vector(long, "long")
    if len(x) != len(y):
        raise ValueError("paired arrays must have equal lengths")
    d = x - y
    result: dict[str, Any] = {
        "method": "paired_t_test", "alternative": "greater", "n_pairs": len(d),
        "null": "E[short - long] <= 0", "alternative_hypothesis": "E[short - long] > 0",
        "diagnostics": sample_diagnostics(d), "ci_scope": "individual, two-sided",
        "ci_level": 1 - alpha,
    }
    if len(d) < 2:
        return {**result, "status": "not_estimable", "reason": "fewer than two independent pairs", "p_value": None}
    mean, sd = float(np.mean(d)), float(np.std(d, ddof=1))
    result.update(effect_size=mean, short_mean=float(np.mean(x)), long_mean=float(np.mean(y)), degrees_of_freedom=len(d) - 1)
    if sd <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(d)))):
        # A zero empirical variance is not evidence that an unobserved sampling
        # distribution has zero uncertainty.  Do not manufacture a p=0 result.
        return {**result, "status": "not_estimable", "reason": "zero or numerically degenerate contrast variance", "p_value": None, "confidence_interval": [mean, mean]}
    se = sd / np.sqrt(len(d))
    statistic = mean / se
    critical = stats.t.ppf(1 - alpha / 2, len(d) - 1)
    result.update(
        status="estimated", statistic=float(statistic), p_value=float(stats.t.sf(statistic, len(d) - 1)),
        standard_error=float(se), confidence_interval=[float(mean - critical * se), float(mean + critical * se)],
        bootstrap_confidence_interval=bootstrap_mean_ci(d, repetitions=bootstrap_repetitions, seed=bootstrap_seed, alpha=alpha),
        bootstrap_unit="independent seed pair; not time step",
    )
    return json_safe(result)


def ols_hc3(design: Sequence[Sequence[float]], outcome: Sequence[float]) -> dict[str, Any]:
    """OLS and HC3 covariance, implemented directly with NumPy.

    X must include its own intercept column.  HC3 adjusts each squared residual
    by (1 - leverage)^2.  Rows must be independent; this is NOT cluster-robust.
    Method: MacKinnon & White (1985), doi:10.1016/0304-4076(85)90158-7.
    """
    x = np.asarray(design, dtype=float)
    y = _vector(outcome, "outcome")
    if x.ndim != 2 or x.shape[0] != len(y) or not np.all(np.isfinite(x)):
        raise ValueError("design must be finite and have one row per outcome")
    n, k = x.shape
    if n <= k or np.linalg.matrix_rank(x) < k:
        raise ValueError("regression needs positive residual degrees of freedom and full-rank design")
    bread = np.linalg.inv(x.T @ x)
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    residuals = y - x @ beta
    leverage = np.einsum("ij,jk,ik->i", x, bread, x)
    if np.any(1 - leverage <= np.finfo(float).eps * 10):
        raise ValueError("unit leverage makes HC3 undefined")
    weights = (residuals / (1 - leverage)) ** 2
    meat = x.T @ (x * weights[:, None])
    covariance = bread @ meat @ bread
    covariance = (covariance + covariance.T) / 2
    return {
        "coefficients": beta, "covariance": covariance,
        "standard_errors": np.sqrt(np.maximum(np.diag(covariance), 0.0)),
        "residuals": residuals, "leverage": leverage, "n": n, "degrees_of_freedom": n - k,
    }


def exposure_regression(exposure: Sequence[float], contrasts: Sequence[float], *, alpha: float = ALPHA, bootstrap_repetitions: int = 2000, bootstrap_seed: int = 43119) -> dict[str, Any]:
    """Test a positive exposure slope with independent seed ensembles by level.

    Outcome is the RAW annualized-volatility contrast V(window=10)-V(120).
    HC3 handles heteroskedasticity across independent rows, not dependence due
    to reusing the same seed across exposure levels.  That reuse is prohibited
    by the study design and checked in analyze_study.
    """
    e, d = _vector(exposure, "exposure"), _vector(contrasts, "contrasts")
    if len(e) != len(d):
        raise ValueError("exposure and contrast arrays must have equal lengths")
    levels = sorted(np.unique(e).tolist())
    result: dict[str, Any] = {
        "method": "ols_hc3_regression", "alternative": "greater", "n_independent_pairs": len(d),
        "exposure_levels": levels, "formula": "V_10 - V_120 = intercept + beta * (exposure - 1) + error",
        "null": "beta <= 0", "alternative_hypothesis": "beta > 0",
        "ci_scope": "individual, two-sided", "ci_level": 1 - alpha,
        "inference_note": "HC3 Student-t reference is an approximation; exposure ensembles use independent seeds.",
    }
    if len(d) <= 2 or len(levels) < 2:
        return {**result, "status": "not_estimable", "reason": "insufficient independent observations or exposure variation", "p_value": None}
    x = np.column_stack([np.ones(len(e)), e - 1.0])
    fit = ols_hc3(x, d)
    beta, se = float(fit["coefficients"][1]), float(fit["standard_errors"][1])
    result.update(effect_size=beta, intercept=float(fit["coefficients"][0]), standard_error=se, degrees_of_freedom=fit["degrees_of_freedom"], max_leverage=float(np.max(fit["leverage"])), residual_diagnostics=sample_diagnostics(fit["residuals"]))
    if se <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(d)))):
        return {**result, "status": "not_estimable", "reason": "zero or numerically degenerate regression uncertainty", "p_value": None}
    statistic = beta / se
    critical = stats.t.ppf(1 - alpha / 2, fit["degrees_of_freedom"])
    result.update(status="estimated", statistic=statistic, p_value=float(stats.t.sf(statistic, fit["degrees_of_freedom"])), confidence_interval=[beta - critical * se, beta + critical * se])
    if bootstrap_repetitions > 0:
        rng = np.random.default_rng(bootstrap_seed)
        indices_by_level = [np.flatnonzero(e == level) for level in levels]
        xc = e - np.mean(e)
        denominator = float(xc @ xc)
        bootstrap = np.empty(bootstrap_repetitions)
        for b in range(bootstrap_repetitions):
            resampled = d.copy()
            for indices in indices_by_level:
                resampled[indices] = d[rng.choice(indices, size=len(indices), replace=True)]
            bootstrap[b] = float(xc @ resampled / denominator)
        result["bootstrap_confidence_interval"] = np.quantile(bootstrap, [alpha / 2, 1 - alpha / 2]).tolist()
        result["bootstrap_unit"] = "independent seed pair, stratified by exposure"
    return json_safe(result)


def sensitivity_summary(exposure: Sequence[float], contrasts: Sequence[float], *, alpha: float = ALPHA, bootstrap_repetitions: int = 2000, bootstrap_seed: int = 43120, planned_pairs_per_level: int | None = None) -> dict[str, Any]:
    """Describe window effects at all five registered exposure levels.

    Each input row is an already matched independent seed-pair contrast
    V(window=10)-V(window=120), not a market time step.  This conditional
    sensitivity description adds no hypothesis tests to the three-test Holm
    family.  Its intervals are pointwise, not simultaneous; neither the
    intervals nor the normality diagnostics are five extra rejection rules.
    Original project implementation, AI-assisted by OpenAI tools, 2026-12-09.
    """
    e, d = _vector(exposure, "exposure"), _vector(contrasts, "contrasts")
    if len(e) != len(d):
        raise ValueError("exposure and contrast arrays must have equal lengths")
    if not 0 < alpha < 1 or bootstrap_repetitions < 0:
        raise ValueError("alpha must be in (0, 1) and bootstrap repetitions nonnegative")
    if not set(np.unique(e)).issubset(EXPOSURES):
        raise ValueError("sensitivity exposures must belong to the five registered levels")
    if planned_pairs_per_level is not None and (
            isinstance(planned_pairs_per_level, bool)
            or not isinstance(planned_pairs_per_level, (int, np.integer))
            or planned_pairs_per_level < 1):
        raise ValueError("planned pairs must be a positive integer when supplied")
    result: dict[str, Any] = {
        "status": "exploratory_conditional",
        "metric": "V(window=10) - V(window=120)",
        "effect_units": "annualized volatility as a fraction",
        "unit_of_analysis": "independent seed pair; not time step",
        "ci_level": 1 - alpha,
        "ci_scope": "individual, two-sided; pointwise, not simultaneous",
        "inference_note": "Conditional sensitivity description; no additional hypothesis tests or rejection decisions. The Holm family remains H1, H2, H3.",
        "levels": [],
    }
    for index, level in enumerate(EXPOSURES):
        values = d[e == level]
        n = len(values)
        if planned_pairs_per_level is not None and n > planned_pairs_per_level:
            raise ValueError("more complete pairs than the registered count at an exposure level")
        record: dict[str, Any] = {
            "exposure": level, "n_pairs": n,
            "mean_difference": float(np.mean(values)) if n else None,
            "confidence_interval": None, "bootstrap_confidence_interval": None,
            "diagnostics": sample_diagnostics(values),
        }
        if planned_pairs_per_level is not None:
            record.update(planned_pairs=planned_pairs_per_level, unavailable_pairs=planned_pairs_per_level - n)
        if n < 2:
            record.update(status="not_estimable", reason="fewer than two independent complete pairs")
        else:
            mean, sd = float(np.mean(values)), float(np.std(values, ddof=1))
            if sd <= np.finfo(float).eps * max(1.0, float(np.max(np.abs(values)))):
                record.update(status="not_estimable", reason="zero or numerically degenerate contrast variance; uncertainty not estimated")
            else:
                se = sd / np.sqrt(n)
                critical = stats.t.ppf(1 - alpha / 2, n - 1)
                record.update(
                    status="estimated", standard_error=float(se), degrees_of_freedom=n - 1,
                    confidence_interval=[float(mean - critical * se), float(mean + critical * se)],
                    bootstrap_confidence_interval=bootstrap_mean_ci(values, repetitions=bootstrap_repetitions, seed=bootstrap_seed + index, alpha=alpha),
                )
        record["mean_difference_percentage_points"] = None if record["mean_difference"] is None else 100 * record["mean_difference"]
        for name in ("confidence_interval", "bootstrap_confidence_interval"):
            record[name + "_percentage_points"] = None if record[name] is None else [100 * value for value in record[name]]
        result["levels"].append(record)
    return json_safe(result)


def _configuration_keys() -> set[tuple[float, int]]:
    return {(1.0, w) for w in WINDOWS} | {(e, w) for e in EXPOSURES for w in (10, 120)}


def _descriptive(frame: pd.DataFrame) -> list[dict[str, Any]]:
    required = {"status", "exposure", "window"}
    if not required.issubset(frame.columns):
        return []
    result = []
    good = frame.loc[frame["status"].astype(str) == "ok"].copy()
    for (exposure, window), group in good.groupby(["exposure", "window"], dropna=False, sort=True):
        record: dict[str, Any] = {"exposure": exposure, "window": window, "n_ok_rows": len(group)}
        for metric in CORE_METRICS + ("excess_kurtosis", "abs_acf_1_5", "return_acf_1"):
            if metric not in group:
                continue
            numeric = pd.to_numeric(group[metric], errors="coerce").to_numpy(dtype=float)
            finite = numeric[np.isfinite(numeric)]
            record[metric] = {
                "n_finite": len(finite), "mean": float(np.mean(finite)) if len(finite) else None,
                "sd": float(np.std(finite, ddof=1)) if len(finite) > 1 else None,
            }
        result.append(json_safe(record))
    return result


def analyze_study(frame: pd.DataFrame, production: bool = True, *, diagnostic: bool = False, alpha: float = ALPHA, bootstrap_repetitions: int = 2000, bootstrap_seed: int = 43117, expected_repetitions: int | None = None) -> dict[str, Any]:
    """Audit the full design, align seed pairs, then analyze three hypotheses.

    By default any failed, missing or non-finite run blocks inference.  Only an
    explicit diagnostic=True permits exploratory complete-pair summaries after
    exclusions; they can never acquire confirmatory status.  Duplicated or
    ambiguously matched observations always block tests.  Production requires
    phase='confirmatory', >=30 repeats and the persisted planned run count.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    if bootstrap_repetitions < 0:
        raise ValueError("bootstrap_repetitions must be nonnegative")
    df = pd.DataFrame(frame).copy()
    result: dict[str, Any] = {
        "status": "blocked", "production_requested": bool(production), "diagnostic_mode": bool(diagnostic),
        "n_rows": len(df), "alpha_familywise": alpha, "multiplicity": "Holm across the three prespecified hypotheses",
        "confidence_intervals": "95% individual two-sided intervals; not simultaneous Holm intervals" if alpha == .05 else f"{100*(1-alpha):g}% individual two-sided intervals",
        "descriptive": _descriptive(df), "tests": {}, "sensitivity_summary": {}, "issues": [], "warnings": [],
        "unit_of_analysis": "independent seed replication; windows within a seed are paired",
        "design_note": "Raw annualized volatility differences; independent seed ensembles between exposure levels.",
    }
    issues: list[str] = result["issues"]
    warnings: list[str] = result["warnings"]
    required = {"phase", "replication", "seed", "exposure", "window", "status", *CORE_METRICS}
    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        issues.append("missing required columns: " + ", ".join(missing_columns))
        return json_safe(result)
    if df.empty:
        issues.append("no study runs are available")
        return result
    phases = set(df["phase"].dropna().astype(str))
    if len(phases) != 1 or not phases.issubset({"pilot", "confirmatory"}) or df["phase"].isna().any():
        issues.append("all input rows must have the same valid phase")
        return json_safe(result)
    phase = next(iter(phases))
    result["phase"] = phase
    if production and phase != "confirmatory":
        issues.append("pilot rows cannot be analyzed as confirmatory evidence")
        return json_safe(result)
    if production and alpha != ALPHA:
        issues.append("confirmatory alpha is fixed at 0.05 by the prespecified protocol")
        return json_safe(result)
    for column in ("replication", "seed", "exposure", "window"):
        df[column] = pd.to_numeric(df[column], errors="coerce")
        if not np.all(np.isfinite(df[column].to_numpy(dtype=float))):
            issues.append(f"non-finite or missing design identifier: {column}")
    if issues:
        return json_safe(result)
    for column in ("replication", "seed", "window"):
        if not np.all(df[column] == np.floor(df[column])):
            issues.append(f"design identifier must be integer: {column}")
        df[column] = df[column].astype(np.int64)
    if issues:
        return json_safe(result)
    if df.duplicated(["exposure", "window", "replication"]).any() or ("run_id" in df and df["run_id"].duplicated().any()):
        issues.append("duplicate run identifiers or configuration/replication rows; pairing is ambiguous")
        return json_safe(result)
    if (df["replication"] < 0).any():
        issues.append("replication indices must be nonnegative")
        return json_safe(result)
    if "planned_repetitions" in df:
        planned = pd.to_numeric(df["planned_repetitions"], errors="coerce")
        if planned.isna().any() or planned.nunique() != 1 or float(planned.iloc[0]) != int(planned.iloc[0]) or int(planned.iloc[0]) < 1:
            issues.append("planned_repetitions must be one positive integer shared by all rows")
            return json_safe(result)
        persisted_n = int(planned.iloc[0])
        if expected_repetitions is not None and expected_repetitions != persisted_n:
            issues.append("requested repetitions disagree with the persisted study design")
            return json_safe(result)
        expected_repetitions = persisted_n
    if expected_repetitions is None:
        if production:
            issues.append("confirmatory completeness requires persisted planned_repetitions or an explicit expected_repetitions")
            return json_safe(result)
        expected_repetitions = int(df["replication"].max()) + 1
        warnings.append("pilot run count inferred from rows; complete truncation cannot be detected without the planned count")
    if not isinstance(expected_repetitions, (int, np.integer)) or expected_repetitions < 1:
        issues.append("expected_repetitions must be a positive integer")
        return json_safe(result)
    result["planned_repetitions"] = int(expected_repetitions)
    if production and expected_repetitions < 30:
        issues.append("confirmatory analysis requires at least 30 replications per configuration")
        return json_safe(result)
    expected_keys = {(e, w, rep) for e, w in _configuration_keys() for rep in range(expected_repetitions)}
    actual_keys = set(zip(df["exposure"], df["window"], df["replication"]))
    extra_keys = actual_keys - expected_keys
    if extra_keys:
        issues.append(f"{len(extra_keys)} rows lie outside the prespecified 13-configuration design")
        return json_safe(result)
    missing_keys = expected_keys - actual_keys
    if missing_keys:
        issues.append(f"{len(missing_keys)} planned runs are missing")
    # A replicate's seed is shared across windows only, never across exposure
    # levels.  Multiple replications must not secretly repeat one random path.
    if (df.groupby(["exposure", "replication"])["seed"].nunique() > 1).any():
        issues.append("windows within an exposure/replication block have different seeds")
        return json_safe(result)
    seed_blocks = df[["exposure", "replication", "seed"]].drop_duplicates()
    if seed_blocks["seed"].duplicated().any():
        issues.append("a seed is reused across independent blocks; HC3 assumptions and replication counts would be invalid")
        return json_safe(result)
    valid = df["status"].astype(str).eq("ok").to_numpy()
    failed_count = int(np.sum(~valid))
    result["failed_run_count"] = failed_count
    result["missing_run_count"] = len(missing_keys)
    if failed_count:
        issues.append(f"{failed_count} runs have non-ok status; none may be silently dropped")
    finite = np.ones(len(df), dtype=bool)
    for metric in CORE_METRICS:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")
        values = df[metric].to_numpy(dtype=float)
        finite &= np.isfinite(values) & (values >= 0)
    invalid_metrics = int(np.sum(valid & ~finite))
    result["invalid_metric_run_count"] = invalid_metrics
    if invalid_metrics:
        issues.append(f"{invalid_metrics} nominally successful runs contain invalid core metrics")
    if issues and not diagnostic:
        return json_safe(result)
    if issues:
        warnings.append("EXPLORATORY ONLY: explicit diagnostic mode selects complete valid pairs after disclosed failures/missing runs.")
    good = df.loc[valid & finite].copy()
    short = good.loc[good["window"] == 10]
    long = good.loc[good["window"] == 120]
    pairs = short.merge(long, on=["exposure", "replication", "seed"], suffixes=("_short", "_long"), validate="one_to_one").sort_values(["exposure", "replication"]).reset_index(drop=True)
    baseline = pairs.loc[pairs["exposure"] == 1.0].sort_values("replication")
    result["complete_baseline_pairs"] = len(baseline)
    result["complete_pairs_by_exposure"] = {str(e): int(np.sum(pairs["exposure"] == e)) for e in EXPOSURES}
    if production and not diagnostic and any(v < 30 for v in result["complete_pairs_by_exposure"].values()):
        issues.append("at least one tested configuration has fewer than 30 complete valid repetitions")
        return json_safe(result)
    result["sensitivity_summary"] = sensitivity_summary(
        pairs["exposure"], pairs["realized_volatility_short"] - pairs["realized_volatility_long"],
        alpha=alpha, bootstrap_repetitions=bootstrap_repetitions, bootstrap_seed=bootstrap_seed + 3,
        planned_pairs_per_level=int(expected_repetitions),
    )
    result["sensitivity_summary"]["complete_pair_selection_after_issues"] = bool(issues)
    h1 = paired_greater(baseline["realized_volatility_short"], baseline["realized_volatility_long"], alpha=alpha, bootstrap_repetitions=bootstrap_repetitions, bootstrap_seed=bootstrap_seed)
    h1.update(hypothesis="H1", description="Short volatility memory increases market realized volatility at baseline exposure.", effect_units="annualized volatility as a fraction")
    h2 = paired_greater(baseline["hedge_turnover_short"], baseline["hedge_turnover_long"], alpha=alpha, bootstrap_repetitions=bootstrap_repetitions, bootstrap_seed=bootstrap_seed + 1)
    h2.update(hypothesis="H2", description="Short volatility memory increases normalized hedging turnover at baseline exposure.", effect_units="normalized daily hedging turnover")
    h3 = exposure_regression(pairs["exposure"], pairs["realized_volatility_short"] - pairs["realized_volatility_long"], alpha=alpha, bootstrap_repetitions=bootstrap_repetitions, bootstrap_seed=bootstrap_seed + 2)
    h3.update(hypothesis="H3", description="The short-minus-long volatility effect increases with dealer option exposure.", effect_units="annualized volatility fraction per one unit of exposure multiplier")
    tests = [h1, h2, h3]
    # An unestimable prespecified hypothesis retains its place in the family;
    # replacing it by p=1 for adjustment does not create an invented raw p-value.
    raw_for_adjustment = [test["p_value"] if test.get("p_value") is not None else 1.0 for test in tests]
    adjusted = holm_adjust(raw_for_adjustment)
    for test, adjusted_p in zip(tests, adjusted):
        available = test.get("p_value") is not None
        test["p_value_holm"] = float(adjusted_p) if available else None
        test["reject_h0_holm"] = bool(adjusted_p <= alpha) if available else None
        if test["hypothesis"] in {"H1", "H3"} and "effect_size" in test:
            test["effect_size_percentage_points"] = 100 * test["effect_size"]
            if test.get("confidence_interval") is not None:
                test["confidence_interval_percentage_points"] = [100 * value for value in test["confidence_interval"]]
    result["tests"] = {test["hypothesis"]: test for test in tests}
    result["status"] = "confirmatory" if production and not diagnostic and not issues else "exploratory"
    result["test_kinds"] = ["paired_t_test", "ols_hc3_regression"]
    result["all_three_tests_estimable"] = all(test.get("p_value") is not None for test in tests)
    if not result["all_three_tests_estimable"]:
        warnings.append("At least one prespecified test is not estimable; the analysis is not a complete three-test result.")
        if result["status"] == "confirmatory":
            result["status"] = "confirmatory_incomplete"
    if not production or diagnostic:
        warnings.append("Pilot/diagnostic statistics are exploratory and must not be presented as confirmatory research results.")
    if any(test.get("diagnostics", {}).get("normality_flag_at_0_05") for test in (h1, h2)):
        warnings.append("At least one paired contrast has a normality diagnostic flag; report and examine assumptions, not an automatic switch of tests.")
    return json_safe(result)
