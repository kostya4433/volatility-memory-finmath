#!/usr/bin/env python3
"""Analyze a separately planned follow-up after the observed v0.3 study.

Original AI-assisted implementation, OpenAI tools, 2026-12-09.
No market simulations are run here. Resampling units are independent seed
pairs; robustness scenarios sharing a seed are resampled together. The old
v0.3 sample is never pooled into the new primary tests.

Methods: Student/HC3/Holm as in the original protocol; studentized bootstrap
intervals (Davison & Hinkley, 1997, ch. 5); single-step bootstrap max-|t|
simultaneous intervals. These are approximate, not exact finite-sample
guarantees. Reference: https://cran.r-project.org/web/packages/boot/boot.pdf
and https://doi.org/10.1111/j.1468-0262.2005.00615.x .
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import special, stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volmemory.statistics import (  # Preserved original test definitions only.
    EXPOSURES, WINDOWS, exposure_regression, json_safe,
    paired_greater, sample_diagnostics,
)

CORE = ("realized_volatility", "hedge_turnover", "hedge_turnover_total")
SECONDARY = ("unit_hedge_turnover", "tail_q99", "tail_expected_shortfall_99", "max_drawdown", "excess_kurtosis", "abs_acf_1_5", "return_acf_1")
KEY = ["block", "scenario", "exposure", "window", "replication", "seed"]


def positive_student_logtail_beta(statistic, degrees_of_freedom):
    """Log P(T_df >= t), t>0, using the exact incomplete-beta identity.

    Used in inference when SciPy sf is below 1e-280, before subnormal values
    lose relative precision or underflow. DLMF 8.17.7 gives
    B_x(a,b)=x**a/a * hyp2f1(a,1-b;a+1;x), with a=df/2, b=1/2,
    x=df/(df+t**2). Log arithmetic avoids forming the tiny x**a.
    This hypergeometric implementation is intended for extreme positive tails;
    it is not a general replacement for sf at small t and very large df.
    Reference: https://dlmf.nist.gov/8.17.E7 .
    """
    t, df = float(statistic), float(degrees_of_freedom)
    if not np.isfinite(t) or not np.isfinite(df) or t <= 0 or df <= 0:
        raise ValueError("Positive finite t and degrees of freedom are required")
    a, b = df / 2, .5
    log_x = np.log(df) - np.logaddexp(np.log(df), 2 * np.log(t))
    x = float(np.exp(log_x))
    hypergeometric = float(special.hyp2f1(a, 1 - b, a + 1, x))
    if not np.isfinite(hypergeometric) or hypergeometric <= 0:
        raise ArithmeticError("Incomplete-beta log-tail fallback failed; no zero p-value invented")
    log_p = np.log(.5) + a * log_x - np.log(a) - special.betaln(a, b) + np.log(hypergeometric)
    if not np.isfinite(log_p) or log_p > 0:
        raise ArithmeticError("Invalid Student log-tail result")
    return float(log_p)


def probability_display(log_probability, probability):
    if log_probability < np.log(1e-300):
        return "<1e-300"
    return f"{probability:.6g}"


def stable_student_tail(statistic, degrees_of_freedom):
    """Keep ordinary SciPy tails; use exact log-tail for sf below 1e-280."""
    t, df = float(statistic), float(degrees_of_freedom)
    if not np.isfinite(t) or not np.isfinite(df) or df <= 0:
        raise ValueError("Finite t and positive finite degrees of freedom required")
    probability = float(stats.t.sf(t, df))
    scipy_underflow = probability == 0
    beta_fallback = probability < 1e-280
    if not beta_fallback:
        log_probability = float(np.log(probability))
    else:
        log_probability = positive_student_logtail_beta(t, df)
        probability = float(np.exp(log_probability))
    return {
        "p_value": probability, "log_p_value": log_probability,
        "p_value_underflow": probability == 0,
        "scipy_sf_underflow": scipy_underflow,
        "log_tail_method": "incomplete_beta_log_identity" if beta_fallback else "log_scipy_sf",
        "p_value_display": probability_display(log_probability, probability),
        "p_value_numeric_note": "A numeric 0 with underflow=true is a floating-point sentinel, not a mathematically zero probability; use log_p_value/display.",
    }


def holm_log_adjust(log_probabilities):
    """The same three-test Holm adjustment, performed entirely in log space."""
    log_p = np.asarray(log_probabilities, dtype=float)
    if log_p.ndim != 1 or not np.isfinite(log_p).all() or (log_p > 0).any():
        raise ValueError("Finite log probabilities <=0 required")
    order = np.argsort(log_p, kind="stable")
    adjusted = np.empty_like(log_p)
    if len(log_p):
        monotone = np.maximum.accumulate(log_p[order] + np.log(len(log_p) - np.arange(len(log_p))))
        adjusted[order] = np.minimum(monotone, 0.)
    return adjusted


def annotate_stable_primary_probabilities(tests):
    """Add stable probability representations without changing the tests."""
    logs = []
    for test in tests.values():
        if test.get("p_value") is not None:
            test.update(stable_student_tail(test["statistic"], test["degrees_of_freedom"]))
            logs.append(test["log_p_value"])
        else:
            logs.append(0.)  # An unavailable test remains in the Holm family.
            test.update(log_p_value=None, p_value_underflow=False, p_value_display=None)
    for test, adjusted_log in zip(tests.values(), holm_log_adjust(logs)):
        if test.get("p_value") is None:
            test.update(log_p_value_holm=None, p_value_holm=None, p_value_holm_underflow=False, p_value_holm_display=None, reject_h0_holm=None)
            continue
        probability = float(np.exp(adjusted_log))
        test.update(log_p_value_holm=float(adjusted_log), p_value_holm=probability,
                    p_value_holm_underflow=probability == 0,
                    p_value_holm_display=probability_display(adjusted_log, probability),
                    reject_h0_holm=bool(adjusted_log <= np.log(.05)))


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def expected_rows(design):
    """Expand a frozen design; no empirical results enter this construction."""
    rows = []
    for group in design["groups"]:
        n = group["repetitions"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError("Every design group needs positive integer repetitions")
        for rep in range(n):
            for point in group["configurations"]:
                config = design["base_config"] | group.get("overrides", {}) | point
                rows.append({
                    "block": group["block"], "scenario": group["scenario"],
                    "replication": rep, "seed": group["seed_base"] + rep,
                    "exposure": point["exposure"], "window": point["window"],
                    "config_sha256": canonical_hash(config),
                })
    result = pd.DataFrame(rows)
    if result.duplicated(KEY).any():
        raise ValueError("The design itself contains duplicated experiment rows")
    return result


def audit_frame(frame, design):
    """Fail closed on incomplete/failed rows or broken registered pairing."""
    f = pd.DataFrame(frame).copy()
    required = set(KEY + ["run_id", "status", "error", "config_sha256", *CORE, *SECONDARY])
    missing = required - set(f.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    for name in ("exposure", "window", "replication", "seed"):
        f[name] = pd.to_numeric(f[name], errors="coerce")
        if not np.isfinite(f[name]).all():
            raise ValueError("Nonfinite design identifier: " + name)
        if name != "exposure":
            if not (f[name] == np.floor(f[name])).all():
                raise ValueError("Noninteger design identifier: " + name)
            f[name] = f[name].astype(np.int64)
    if f.duplicated(KEY).any() or f.run_id.duplicated().any():
        raise ValueError("Duplicate run or pairing identifiers")
    planned = expected_rows(design)
    if len(f) != len(planned) or set(map(tuple, f[KEY].to_numpy())) != set(map(tuple, planned[KEY].to_numpy())):
        raise ValueError(f"Incomplete or unexpected design rows: observed {len(f)}, planned {len(planned)}")
    if not f.status.eq("ok").all() or not f.error.astype("string").fillna("").eq("").all():
        raise ValueError("Failed runs must be reported; no complete-case inferential analysis is allowed")
    match = f[KEY + ["config_sha256"]].merge(planned, on=KEY, suffixes=("_actual", "_planned"), validate="one_to_one")
    if not match.config_sha256_actual.eq(match.config_sha256_planned).all():
        raise ValueError("Recorded configuration hash disagrees with frozen design")
    for name in CORE + SECONDARY:
        f[name] = pd.to_numeric(f[name], errors="coerce")
        if not np.isfinite(f[name]).all():
            raise ValueError("Nonfinite metric: " + name)
    if (f[list(CORE)] < 0).any().any() or (f.hedge_turnover > f.hedge_turnover_total + 1e-12).any():
        raise ValueError("Invalid nonnegative/core turnover metric relation")
    blocks = f[["block", "scenario", "exposure", "replication", "seed"]].drop_duplicates()
    if (blocks.groupby("seed").block.nunique() > 1).any():
        raise ValueError("Seeds are reused across independent experiment blocks")
    rep = blocks.loc[blocks.block == "replication"]
    if rep.seed.duplicated().any() or (rep.groupby(["exposure", "replication"]).seed.nunique() != 1).any():
        raise ValueError("Replication exposure ensembles are not independent or windows are unpaired")
    robust = blocks.loc[blocks.block == "robustness"]
    if not robust.empty and (robust.groupby("replication").seed.nunique() != 1).any():
        raise ValueError("Robustness scenarios must share the same seed at each replication")
    return f.sort_values(KEY).reset_index(drop=True), planned


def paired_table(frame):
    identifiers = ["block", "scenario", "exposure", "replication", "seed"]
    short = frame.loc[frame.window == 10]
    long = frame.loc[frame.window == 120]
    return short.merge(long, on=identifiers, suffixes=("_short", "_long"), validate="one_to_one").sort_values(identifiers).reset_index(drop=True)


def mean_se(values):
    x = np.asarray(values, dtype=float)
    return x.mean(axis=0), x.std(axis=0, ddof=1) / np.sqrt(len(x))


def mean_t_interval(mean, standard_error, n):
    """Leave uncertainty unavailable when a descriptive sample is degenerate."""
    if not np.isfinite(standard_error) or standard_error <= np.finfo(float).eps:
        return None
    return stats.t.interval(.95, n - 1, loc=mean, scale=standard_error)


def precision_comparison(old, new):
    """Compare only estimable uncertainties, without claiming infinite gain."""
    result = {"old_effect_size": old.get("effect_size"), "new_effect_size": new.get("effect_size")}
    for label, test in (("old", old), ("new", new)):
        estimated = test.get("status") == "estimated"
        error = test.get("standard_error")
        error_valid = estimated and error is not None and np.isfinite(error) and error > 0
        interval = test.get("confidence_interval")
        interval_valid = estimated and interval is not None and len(interval) == 2 and np.isfinite(interval).all()
        width = float(np.ptp(interval)) if interval_valid else None
        result[label + "_standard_error"] = float(error) if error_valid else None
        result[label + "_interval_width"] = width if width is not None and width > 0 else None
        result[label + "_test_status"] = test.get("status")
    for field in ("standard_error", "interval_width"):
        old_value, new_value = result["old_" + field], result["new_" + field]
        result["old_to_new_" + field + "_ratio"] = old_value / new_value if old_value is not None and new_value is not None else None
    result["status"] = "available" if all(result["old_to_new_" + name + "_ratio"] is not None for name in ("standard_error", "interval_width")) else "not_estimable"
    if result["status"] != "available":
        result["reason"] = "At least one comparison lacks an estimable uncertainty; no precision gain is claimed."
    return result


def quantile_mc_interval(draws, probability):
    """Binomial order-statistic interval for bootstrap Monte Carlo error only.

    This assesses the finite number of bootstrap draws, not statistical
    uncertainty in the market-model effect. It does not choose a run count.
    """
    values = np.sort(np.asarray(draws, dtype=float))
    n = len(values)
    lower_rank = int(stats.binom.ppf(.025, n, probability))
    upper_rank = int(stats.binom.ppf(.975, n, probability)) + 1
    lower = float(values[lower_rank - 1]) if lower_rank >= 1 else float("-inf")
    upper = float(values[upper_rank - 1]) if upper_rank <= n else float("inf")
    return {"quantile": float(np.quantile(values, probability)), "mc_interval_95": [lower, upper], "draws": n, "probability": probability, "order_statistic_ranks": [lower_rank, upper_rank]}


def studentized_interval(estimate, standard_error, bootstrap_estimates, bootstrap_errors):
    b = np.asarray(bootstrap_estimates)
    errors = np.asarray(bootstrap_errors)
    valid = np.isfinite(b) & np.isfinite(errors) & (errors > np.finfo(float).eps)
    result = {"method": "studentized_bootstrap", "confidence_level": .95, "bootstrap_repetitions": len(b), "invalid_bootstrap_draws": int((~valid).sum()), "confidence_interval": None, "scope": "individual, two-sided; conditional on the fixed model"}
    if not np.isfinite(standard_error) or standard_error <= np.finfo(float).eps or not valid.all():
        return {**result, "status": "not_estimable", "reason": "Degenerate observed/bootstrap uncertainty; no draws dropped or replaced"}
    tstar = (b - estimate) / errors
    lower = quantile_mc_interval(tstar, .025)
    upper = quantile_mc_interval(tstar, .975)
    result.update(
        status="estimated",
        confidence_interval=[float(estimate - upper["quantile"] * standard_error), float(estimate - lower["quantile"] * standard_error)],
        bootstrap_pivot_quantiles={"lower": lower, "upper": upper},
        mc_interval_for_lower_endpoint=[estimate - upper["mc_interval_95"][1] * standard_error, estimate - upper["mc_interval_95"][0] * standard_error],
        mc_interval_for_upper_endpoint=[estimate - lower["mc_interval_95"][1] * standard_error, estimate - lower["mc_interval_95"][0] * standard_error],
        mc_note="Endpoint bands describe bootstrap computation error only, not a second statistical confidence interval.",
    )
    return json_safe(result)


def simultaneous_intervals(estimates, errors, bootstrap_estimates, bootstrap_errors, labels, family):
    """One single-step max-|t| family; joint resampling preserves dependence."""
    estimates, errors = np.asarray(estimates), np.asarray(errors)
    be, bs = np.asarray(bootstrap_estimates), np.asarray(bootstrap_errors)
    result = {"method": "single_step_studentized_bootstrap_max_abs_t", "family": family, "family_size": len(labels), "familywise_confidence_level": .95, "scope": "Approximate simultaneous coverage within this named family only; not across all report families", "intervals": []}
    if not np.isfinite(errors).all() or (errors <= np.finfo(float).eps).any() or not np.isfinite(be).all() or not np.isfinite(bs).all() or (bs <= np.finfo(float).eps).any():
        return {**result, "status": "not_estimable", "reason": "At least one registered component has degenerate uncertainty; family was not silently reduced"}
    maxima = np.max(np.abs((be - estimates) / bs), axis=1)
    critical = quantile_mc_interval(maxima, .95)
    q = critical["quantile"]
    for i, label in enumerate(labels):
        result["intervals"].append({"label": label, "estimate": estimates[i], "standard_error": errors[i], "confidence_interval": [estimates[i] - q * errors[i], estimates[i] + q * errors[i]]})
    checkpoints = sorted(set(n for n in (1000, 5000, 10000, len(maxima)) if n <= len(maxima)))
    result.update(status="estimated", critical_value=q, critical_value_mc=critical, bootstrap_repetitions=len(maxima), bootstrap_mc_progress=[quantile_mc_interval(maxima[:n], .95) for n in checkpoints], stopping_rule="Fixed bootstrap budget; checkpoints are descriptive, never used to stop on significance")
    return json_safe(result)


def bootstrap_means_matrix(values, repetitions, rng):
    """Joint bootstrap of columns measured on the same independent rows."""
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    n, p = x.shape
    means, errors = np.empty((repetitions, p)), np.empty((repetitions, p))
    for start in range(0, repetitions, 128):
        stop = min(start + 128, repetitions)
        sampled = x[rng.integers(0, n, size=(stop - start, n))]
        means[start:stop] = sampled.mean(axis=1)
        errors[start:stop] = sampled.std(axis=1, ddof=1) / np.sqrt(n)
    return means, errors


def balanced_hc3_from_groups(group_means, group_mean_errors, n):
    """Exact OLS/HC3 algebra for equal-size fixed exposure groups.

    The residual sum of squares within a group equals its within-group sum
    plus n times the squared deviation of that group's mean from fitted mean.
    This avoids fitting 20,000 large design matrices but is the same HC3.
    """
    means, errors = np.asarray(group_means), np.asarray(group_mean_errors)
    centered = np.asarray(EXPOSURES) - np.mean(EXPOSURES)
    denominator = np.dot(centered, centered)
    intercept = means.mean(axis=-1)
    slope = means @ centered / denominator
    fitted = intercept[..., None] + slope[..., None] * centered
    residual_ss = n * (n - 1) * errors**2 + n * (means - fitted)**2
    leverage = 1 / (n * len(EXPOSURES)) + centered**2 / (n * denominator)
    influence_slope = centered / (n * denominator)
    variance = np.sum(residual_ss * influence_slope**2 / (1 - leverage)**2, axis=-1)
    return slope, np.sqrt(np.maximum(variance, 0))


def analyze_replication(pairs, design, old_analysis):
    n_by_level = pairs.groupby("exposure").size()
    if set(n_by_level.index) != set(EXPOSURES) or n_by_level.nunique() != 1 or n_by_level.min() < 30:
        raise ValueError("Primary replication requires equal independent samples >=30 at all five exposure levels")
    n = int(n_by_level.iloc[0])
    b = int(design["bootstrap_repetitions"])
    rng = np.random.default_rng(design["bootstrap_seed"])
    bootstrap_d, bootstrap_d_se = np.empty((b, 5)), np.empty((b, 5))
    d_means, d_errors = [], []
    h1_values = h2_values = bootstrap_a = bootstrap_a_se = None
    for i, level in enumerate(EXPOSURES):
        rows = pairs.loc[pairs.exposure == level].sort_values("replication")
        d = (rows.realized_volatility_short - rows.realized_volatility_long).to_numpy()
        turnover = (rows.hedge_turnover_short - rows.hedge_turnover_long).to_numpy()
        mean, se = mean_se(d)
        d_means.append(mean); d_errors.append(se)
        # At baseline resampling indices are shared by D and turnover; the
        # dependence of H1/H2 is preserved rather than resampling each window.
        boot_mean, boot_se = bootstrap_means_matrix(np.column_stack([d, turnover]), b, rng)
        bootstrap_d[:, i], bootstrap_d_se[:, i] = boot_mean[:, 0], boot_se[:, 0]
        if level == 1:
            h1_values, h2_values = d, turnover
            bootstrap_a, bootstrap_a_se = boot_mean[:, 1], boot_se[:, 1]
    base = pairs.loc[pairs.exposure == 1].sort_values("replication")
    h1 = paired_greater(base.realized_volatility_short, base.realized_volatility_long, bootstrap_repetitions=0)
    h2 = paired_greater(base.hedge_turnover_short, base.hedge_turnover_long, bootstrap_repetitions=0)
    h3 = exposure_regression(pairs.exposure, pairs.realized_volatility_short - pairs.realized_volatility_long, bootstrap_repetitions=0)
    tests = {"H1": h1, "H2": h2, "H3": h3}
    annotate_stable_primary_probabilities(tests)
    bootstrap_slope, bootstrap_slope_se = balanced_hc3_from_groups(bootstrap_d, bootstrap_d_se, n)
    observed_slope, observed_slope_se = balanced_hc3_from_groups(np.array(d_means), np.array(d_errors), n)
    if not np.allclose([observed_slope, observed_slope_se], [h3.get("effect_size"), h3.get("standard_error")], rtol=1e-10, atol=1e-13):
        raise ValueError("Independent balanced-design HC3 identity failed")
    inputs = {
        "H1": (float(np.mean(h1_values)), float(np.std(h1_values, ddof=1) / np.sqrt(n)), bootstrap_d[:, 2], bootstrap_d_se[:, 2]),
        "H2": (float(np.mean(h2_values)), float(np.std(h2_values, ddof=1) / np.sqrt(n)), bootstrap_a, bootstrap_a_se),
        "H3": (float(observed_slope), float(observed_slope_se), bootstrap_slope, bootstrap_slope_se),
    }
    for name, args in inputs.items():
        tests[name]["studentized_bootstrap"] = studentized_interval(*args)
        tests[name]["effect_units"] = "normalized daily hedge turnover" if name == "H2" else ("annualized volatility fraction per unit exposure" if name == "H3" else "annualized volatility fraction")
    simultaneous = simultaneous_intervals(d_means, d_errors, bootstrap_d, bootstrap_d_se, [str(e) for e in EXPOSURES], "five exposure-specific raw volatility effects")
    sensitivity = []
    for i, level in enumerate(EXPOSURES):
        rows = pairs.loc[pairs.exposure == level]
        d = (rows.realized_volatility_short - rows.realized_volatility_long).to_numpy()
        sensitivity.append({"exposure": level, "n_pairs": n, "mean_difference": d_means[i], "standard_error": d_errors[i], "diagnostics": sample_diagnostics(d), "studentized_bootstrap": studentized_interval(d_means[i], d_errors[i], bootstrap_d[:, i], bootstrap_d_se[:, i])})
    convergence = []
    for prefix in (50, 100, 250, 500):
        if prefix > n:
            continue
        subset = pairs.loc[pairs.replication < prefix]
        baseline = subset.loc[subset.exposure == 1]
        record = {"pairs_per_exposure": prefix, "scope": "Fixed prefix, descriptive only; no p-values or stopping decisions"}
        for name, metric in (("H1", "realized_volatility"), ("H2", "hedge_turnover")):
            d = (baseline[metric + "_short"] - baseline[metric + "_long"]).to_numpy()
            mean, se = mean_se(d)
            record[name] = {"effect_size": mean, "standard_error": se, "individual_t_confidence_interval": mean_t_interval(mean, se, len(d))}
        group_means, group_errors = [], []
        for level in EXPOSURES:
            rows = subset.loc[subset.exposure == level]
            mean, se = mean_se((rows.realized_volatility_short - rows.realized_volatility_long).to_numpy())
            group_means.append(mean); group_errors.append(se)
        slope, se = balanced_hc3_from_groups(group_means, group_errors, prefix)
        record["H3"] = {"effect_size": slope, "standard_error": se, "individual_hc3_confidence_interval": stats.t.interval(.95, 5 * prefix - 2, loc=slope, scale=se) if se > np.finfo(float).eps else None}
        convergence.append(record)
    precision = {}
    if old_analysis:
        for name, test in tests.items():
            precision[name] = precision_comparison(old_analysis["tests"][name], test)
    practical = {}
    for name, metric in (("H1", "realized_volatility"), ("H2", "hedge_turnover")):
        short, long = base[metric + "_short"].mean(), base[metric + "_long"].mean()
        practical[name] = {"short_mean": short, "long_mean": long, "absolute_change": short - long, "relative_change_percent": 100 * (short - long) / long if long else None}
    return json_safe({"n_pairs_per_exposure": n, "tests": tests, "practical_effects": practical, "sensitivity": sensitivity, "simultaneous_exposure_intervals": simultaneous, "fixed_prefix_convergence": convergence, "precision_vs_v03": precision, "comparison_note": "Old and new estimates shown separately. No pooling and no selection of the more favorable experiment."})


def analyze_robustness(pairs, design):
    rows = pairs.copy()
    if rows.empty or not rows.exposure.eq(1).all():
        raise ValueError("Robustness requires registered endpoint pairs at exposure=1")
    rows["difference"] = rows.realized_volatility_short - rows.realized_volatility_long
    matrix = rows.pivot(index=["replication", "seed"], columns="scenario", values="difference").sort_index()
    if "baseline" not in matrix or matrix.isna().any().any():
        raise ValueError("Robustness scenarios must all have matched baseline seed pairs")
    labels = sorted(name for name in matrix.columns if name != "baseline")
    if not labels or len(matrix) < 30:
        raise ValueError("Robustness needs alternative scenarios and at least 30 seed blocks")
    matrix = matrix[["baseline"] + labels]
    means, errors = mean_se(matrix.to_numpy())
    shifts = matrix[labels].subtract(matrix.baseline, axis=0).to_numpy()
    shift_means, shift_errors = mean_se(shifts)
    # One row resample covers every scenario, including the shared baseline.
    combined = np.column_stack([matrix.to_numpy(), shifts])
    boot_mean, boot_se = bootstrap_means_matrix(combined, int(design["bootstrap_repetitions"]), np.random.default_rng(design["bootstrap_seed"] + 1))
    width = matrix.shape[1]
    records = []
    for i, label in enumerate(matrix.columns):
        record = {"scenario": label, "n_pairs": len(matrix), "mean_difference": means[i], "standard_error": errors[i], "studentized_bootstrap": studentized_interval(means[i], errors[i], boot_mean[:, i], boot_se[:, i]), "diagnostics": sample_diagnostics(matrix[label].to_numpy())}
        if label != "baseline":
            j = labels.index(label)
            record["paired_shift_from_baseline"] = {"estimate": shift_means[j], "standard_error": shift_errors[j], "studentized_bootstrap": studentized_interval(shift_means[j], shift_errors[j], boot_mean[:, width + j], boot_se[:, width + j])}
        records.append(record)
    simultaneous = simultaneous_intervals(shift_means, shift_errors, boot_mean[:, width:], boot_se[:, width:], labels, "all registered paired robustness shifts from baseline")
    return json_safe({"n_independent_seed_blocks": len(matrix), "scenarios_including_baseline": width, "scope": "Planned follow-up sensitivity, not confidence intervals for calibrated structural parameters", "resampling_unit": "whole seed block shared by all scenarios and their two windows", "scenario_effects": records, "simultaneous_shift_intervals": simultaneous})


def analyze_extension(frame, design, old_analysis=None):
    """Return complete inference only after exact design and pairing audits."""
    output = {"status": "blocked", "scope": "New independent follow-up planned after seeing v0.3; not the original preregistered sample", "issues": [], "primary_tests_use_old_sample": False, "bootstrap_repetitions": design.get("bootstrap_repetitions"), "bootstrap_seed": design.get("bootstrap_seed"), "design_sha256": canonical_hash(design), "n_rows": len(frame)}
    try:
        b = design["bootstrap_repetitions"]
        if isinstance(b, bool) or not isinstance(b, int) or b < 200:
            raise ValueError("Fixed bootstrap budget must be an integer >=200")
        f, planned = audit_frame(frame, design)
        pairs = paired_table(f)
        rep = pairs.loc[pairs.block == "replication"]
        if set(rep.scenario) != {"baseline"}:
            raise ValueError("Primary replication has unexpected scenarios")
        expected_configs = {(1.0, w) for w in WINDOWS} | {(e, w) for e in EXPOSURES for w in (10, 120)}
        observed_configs = set(zip(f.loc[f.block == "replication", "exposure"], f.loc[f.block == "replication", "window"]))
        if observed_configs != expected_configs:
            raise ValueError("Primary replication must preserve the 13 original configurations")
        output["replication"] = analyze_replication(rep, design, old_analysis)
        window_summary = []
        for window, rows in f.loc[(f.block == "replication") & (f.exposure == 1)].groupby("window", sort=True):
            record = {"window": int(window), "n_runs": len(rows), "scope": "Descriptive means and Monte Carlo standard errors; no additional hypothesis tests"}
            for name in ("realized_volatility", "hedge_turnover", "unit_hedge_turnover"):
                mean, se = mean_se(rows[name].to_numpy())
                interval = mean_t_interval(mean, se, len(rows))
                record[name] = {"mean": mean, "mc_standard_error": se, "individual_t_confidence_interval": interval}
            window_summary.append(record)
        output["replication"]["window_summary"] = window_summary
        output["robustness"] = analyze_robustness(pairs.loc[pairs.block == "robustness"], design)
        control = pairs.loc[pairs.block == "control"]
        if control.empty or not control.exposure.eq(0).all():
            raise ValueError("The negative control must contain zero-exposure pairs")
        max_control_difference = float(np.max(np.abs(control.realized_volatility_short - control.realized_volatility_long)))
        hedge_control = control[[name + suffix for name in CORE[1:] for suffix in ("_short", "_long")]].to_numpy()
        passed_control = max_control_difference <= 1e-12 and bool((hedge_control == 0).all())
        output["control"] = {"n_pairs": len(control), "max_absolute_volatility_difference": max_control_difference, "zero_turnover": bool((hedge_control == 0).all()), "passed": passed_control, "scope": "Deterministic implementation control, no hypothesis test; trajectory audit is performed by the execution pipeline"}
        output["descriptive_secondary_metrics"] = [
            {"block": block, "scenario": scenario, "exposure": exposure, "window": window, "n": len(group), **{name: {"mean": group[name].mean(), "sd": group[name].std(ddof=1)} for name in SECONDARY}}
            for (block, scenario, exposure, window), group in f.groupby(["block", "scenario", "exposure", "window"], sort=True)
        ]
        primary = output["replication"]["tests"]
        bootstrap_complete = all(t["studentized_bootstrap"]["status"] == "estimated" for t in primary.values())
        bootstrap_complete &= output["replication"]["simultaneous_exposure_intervals"]["status"] == "estimated"
        bootstrap_complete &= output["robustness"]["simultaneous_shift_intervals"]["status"] == "estimated"
        bootstrap_complete &= all(row["studentized_bootstrap"]["status"] == "estimated" for row in output["replication"]["sensitivity"])
        bootstrap_complete &= all(row["studentized_bootstrap"]["status"] == "estimated" for row in output["robustness"]["scenario_effects"])
        if not passed_control:
            output["issues"].append("Zero-exposure control failed")
        if not bootstrap_complete or any(t.get("p_value") is None for t in primary.values()):
            output["issues"].append("At least one registered test/interval family is not estimable")
        output.update(status="complete_followup" if not output["issues"] else "incomplete_followup", planned_runs=len(planned), counts_by_block=f.groupby("block").size().to_dict(), multiplicity="Holm for three primary tests; max-|t| families separately for five exposure effects and all robustness shifts", limitations=["Monte Carlo precision does not establish empirical market validity.", "Student/HC3 and studentized bootstrap are approximate under heavy tails.", "Intervals condition on the chosen model/calibration; parameter perturbations are sensitivity scenarios, not a fitted-parameter confidence region.", "Separate simultaneous families do not imply simultaneous coverage of every claim in the report.", "Fixed-prefix and bootstrap-progress displays are descriptive; no optional stopping or selection of sample size."])
        shift_family = output["robustness"]["simultaneous_shift_intervals"]
        shifts_excluding_zero = None
        if shift_family["status"] == "estimated":
            shifts_excluding_zero = sum(row["confidence_interval"][0] > 0 or row["confidence_interval"][1] < 0 for row in shift_family["intervals"])
        quick_tests = {}
        for name, test in primary.items():
            factor = 1 if name == "H2" else 100
            estimated = test.get("status") == "estimated"
            conventional_ci = test.get("confidence_interval") if estimated else None
            bootstrap = test["studentized_bootstrap"]
            bootstrap_ci = bootstrap.get("confidence_interval") if estimated and bootstrap["status"] == "estimated" else None
            quick_tests[name] = {
                "status": test.get("status"), "reason": test.get("reason"),
                "bootstrap_status": bootstrap["status"], "bootstrap_reason": bootstrap.get("reason"),
                "effect_size": test.get("effect_size"),
                "reporting_effect": factor * test["effect_size"] if test.get("effect_size") is not None else None,
                "reporting_units": "normalized daily hedge turnover" if name == "H2" else ("volatility percentage points per unit exposure" if name == "H3" else "volatility percentage points"),
                "confidence_interval_t_hc3": conventional_ci,
                "confidence_interval_bootstrap_t": bootstrap_ci,
                "ci_units": test["effect_units"],
                "reporting_confidence_interval_t_hc3": [factor * value for value in conventional_ci] if conventional_ci is not None else None,
                "reporting_confidence_interval_bootstrap_t": [factor * value for value in bootstrap_ci] if bootstrap_ci is not None else None,
                "p_value": test.get("p_value"), "p_value_holm": test.get("p_value_holm"),
                "log_p_value": test.get("log_p_value"), "log_p_value_holm": test.get("log_p_value_holm"),
                "p_value_underflow": test.get("p_value_underflow"), "p_value_holm_underflow": test.get("p_value_holm_underflow"),
                "p_value_display": test.get("p_value_display"), "p_value_holm_display": test.get("p_value_holm_display"),
                "reject_h0_holm": test.get("reject_h0_holm"),
                "relative_change_percent": output["replication"]["practical_effects"].get(name, {}).get("relative_change_percent"),
            }
        output["quick_summary"] = {"status": output["status"], "new_runs": len(f), "counts_by_block": output["counts_by_block"], "pairs_per_exposure": output["replication"]["n_pairs_per_exposure"], "primary_tests": quick_tests, "zero_exposure_control_passed": passed_control, "robustness_shift_family_size": shift_family["family_size"], "robustness_simultaneous_shifts_excluding_zero": shifts_excluding_zero, "precision_vs_v03": output["replication"]["precision_vs_v03"], "interpretation": "New follow-up sample only; simultaneous robustness intervals concern shifts from baseline, not the sign of each scenario effect."}
    except Exception as error:
        output["issues"].append(f"{type(error).__name__}: {error}")
    if "quick_summary" not in output:
        output["quick_summary"] = {"status": output["status"], "new_runs": len(frame), "primary_tests": {}, "zero_exposure_control_passed": None, "robustness_simultaneous_shifts_excluding_zero": None}
    return json_safe(output)


def plot_optional_intervals(axis, x, y, intervals):
    """Retain means but omit unavailable intervals and label those points."""
    x, y = np.asarray(x), np.asarray(y)
    valid = np.array([interval is not None and len(interval) == 2 and np.isfinite(interval).all() for interval in intervals])
    axis.plot(x, y, "o-")
    if valid.any():
        bounds = np.array([interval for interval, keep in zip(intervals, valid) if keep])
        axis.errorbar(x[valid], y[valid], yerr=np.stack([y[valid] - bounds[:, 0], bounds[:, 1] - y[valid]]), fmt="none", capsize=4)
    if (~valid).any():
        axis.scatter(x[~valid], y[~valid], marker="D", facecolors="none", edgecolors="#b35c28", label="CI unavailable")
        axis.legend(fontsize=8)


def make_figures(analysis, output_directory):
    """Plot only completed recorded analyses; no rerunning of the market."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    directory = Path(output_directory)
    directory.mkdir(parents=True, exist_ok=True)
    rep = analysis["replication"]
    effects = rep["simultaneous_exposure_intervals"]["intervals"]
    fig, axis = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = np.array([float(row["label"]) for row in effects]); y = np.array([row["estimate"] for row in effects]) * 100
    interval = np.array([row["confidence_interval"] for row in effects]) * 100
    axis.errorbar(x, y, yerr=np.stack([y - interval[:, 0], interval[:, 1] - y]), fmt="o", capsize=5)
    axis.axhline(0, color="grey", lw=.8); axis.set(xlabel="Option exposure multiplier", ylabel="Short-minus-long volatility, percentage points", title="Follow-up: simultaneous 95% intervals across five exposures")
    fig.savefig(directory / "exposure_simultaneous.png", dpi=160); plt.close(fig)
    robust = analysis["robustness"]["simultaneous_shift_intervals"]["intervals"]
    fig, axis = plt.subplots(figsize=(10, max(5, len(robust) * .32)), layout="constrained")
    y = np.arange(len(robust)); x = np.array([row["estimate"] for row in robust]) * 100
    interval = np.array([row["confidence_interval"] for row in robust]) * 100
    axis.errorbar(x, y, xerr=np.stack([x - interval[:, 0], interval[:, 1] - x]), fmt="o", capsize=4)
    axis.axvline(0, color="grey", lw=.8); axis.set_yticks(y, [row["label"] for row in robust]); axis.invert_yaxis()
    axis.set(xlabel="Change in window effect vs paired baseline, percentage points", title="Robustness: simultaneous 95% intervals for registered shifts")
    fig.savefig(directory / "robustness_shifts_simultaneous.png", dpi=160); plt.close(fig)
    prefixes = rep["fixed_prefix_convergence"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for axis, name in zip(axes, ("H1", "H2", "H3")):
        factor = 1 if name == "H2" else 100
        x = [row["pairs_per_exposure"] for row in prefixes]
        y = np.array([row[name]["effect_size"] for row in prefixes]) * factor
        key = "individual_hc3_confidence_interval" if name == "H3" else "individual_t_confidence_interval"
        intervals = [None if row[name][key] is None else np.asarray(row[name][key]) * factor for row in prefixes]
        plot_optional_intervals(axis, x, y, intervals)
        axis.set(title=name, xlabel="Fixed pairs per exposure")
    fig.suptitle("Descriptive fixed-prefix estimates; approximate individual intervals; no stopping rule")
    fig.savefig(directory / "fixed_prefix_convergence.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    families = [rep["simultaneous_exposure_intervals"], analysis["robustness"]["simultaneous_shift_intervals"]]
    for axis, family, title in zip(axes, families, ("Five exposure effects", "Registered robustness shifts")):
        progress = family["bootstrap_mc_progress"]
        x = [row["draws"] for row in progress]; y = np.array([row["quantile"] for row in progress])
        interval = np.array([row["mc_interval_95"] for row in progress])
        axis.errorbar(x, y, yerr=np.stack([y - interval[:, 0], interval[:, 1] - y]), fmt="o-", capsize=4)
        axis.set(title=title, xlabel="Fixed bootstrap draw prefix", ylabel="95% max-|t| critical quantile")
    fig.suptitle("Bootstrap computation uncertainty only; fixed final resampling budget")
    fig.savefig(directory / "bootstrap_mc_precision.png", dpi=160); plt.close(fig)
    windows = rep["window_summary"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axis, metric, title, factor in zip(axes, ("realized_volatility", "hedge_turnover"), ("Annualized volatility, %", "Normalized daily hedge turnover"), (100, 1)):
        x = [row["window"] for row in windows]; y = np.array([row[metric]["mean"] for row in windows]) * factor
        intervals = [None if row[metric]["individual_t_confidence_interval"] is None else np.asarray(row[metric]["individual_t_confidence_interval"]) * factor for row in windows]
        plot_optional_intervals(axis, x, y, intervals)
        axis.set(title=title, xlabel="Volatility estimation window, trading days"); axis.set_xticks(x)
    fig.suptitle("Follow-up exposure=1: descriptive means, individual 95% intervals")
    fig.savefig(directory / "windows_mean_se.png", dpi=160); plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=ROOT / "configs/extension_design.json")
    parser.add_argument("--runs", type=Path, default=ROOT / "results/extension-v04/runs.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results/extension-v04")
    parser.add_argument("--old-analysis", type=Path, default=ROOT / "results/final/analysis.json")
    args = parser.parse_args(argv)
    design = json.loads(args.design.read_text())
    manifest_path = args.runs.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["specification"]["design"] != design:
        raise ValueError("Execution manifest does not match the requested frozen design")
    old = json.loads(args.old_analysis.read_text()) if args.old_analysis.exists() else None
    previous_hash = design.get("previous_final_analysis_sha256")
    if previous_hash and (old is None or hashlib.sha256(args.old_analysis.read_bytes()).hexdigest() != previous_hash):
        raise ValueError("Original v0.3 analysis does not match the reference frozen in the extension design")
    frame = pd.read_csv(args.runs)
    old_runs = args.old_analysis.parent / "runs.csv"
    if old_runs.exists() and set(frame.seed) & set(pd.read_csv(old_runs, usecols=["seed"]).seed):
        raise ValueError("Follow-up reuses old v0.3 simulation seeds")
    result = analyze_extension(frame, design, old)
    result["input_sha256"] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (args.design, args.runs, manifest_path, Path(__file__))}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    if result["status"] == "complete_followup":
        make_figures(result, args.out / "figures")
    print(json.dumps({"status": result["status"], "issues": result["issues"], "rows": result["n_rows"]}))
    return 0 if result["status"] == "complete_followup" else 2


if __name__ == "__main__":
    sys.exit(main())
