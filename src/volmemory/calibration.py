"""Train-only simulated-moment calibration with separate finalist seeds.

Original implementation assisted by OpenAI tools, 2026-12-08. Methodological
references: https://arxiv.org/abs/2208.14207 (three free Chiarella coefficients)
and https://doi.org/10.1007/978-3-030-77967-2_27 (simulated-moment calibration).
This is a small, transparent random search, not a replication of either paper's
optimizer. No hypothesis about the effect of volatility memory is fitted here.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Callable, Mapping

import numpy as np
from scipy import stats

from .metrics import MOMENT_KEYS, block_bootstrap_moments, return_metrics


OBJECTIVE_KEYS = ("realized_volatility", "excess_kurtosis", "abs_acf_1_5")
PARAMETER_BOUNDS = {
    "kappa": (0.001, 0.15),
    "beta": (0.0, 0.02),
    "noise_sigma": (0.001, 0.03),
}
SCALE_FLOORS = {
    "realized_volatility": 0.01,
    "excess_kurtosis": 0.5,
    "abs_acf_1_5": 0.02,
    "return_acf_1": 0.02,
}
CALIBRATION_SEED_OFFSET = 6_000_000_000_000_000


def _get(config, key, default=None):
    return config.get(key, default) if isinstance(config, Mapping) else getattr(config, key, default)


def _with(config, **changes):
    if is_dataclass(config):
        return replace(config, **changes)
    if isinstance(config, Mapping):
        return dict(config, **changes)
    raise TypeError("Calibration config must be a dataclass or a mapping.")


def _config_dict(config) -> dict:
    if is_dataclass(config):
        return asdict(config)
    if isinstance(config, Mapping):
        return dict(config)
    raise TypeError("Calibration config must be a dataclass or a mapping.")


def _jsonable(value):
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def _extract_metrics(result) -> dict[str, float]:
    if isinstance(result, Mapping):
        values = result.get("metrics", result)
    else:
        values = result.metrics
    selected = {key: float(values[key]) for key in MOMENT_KEYS}
    if not all(np.isfinite(value) for value in selected.values()):
        raise ValueError("Simulation returned an incomplete/nonfinite calibration moment vector.")
    if selected["realized_volatility"] < 0:
        raise ValueError("Simulation returned negative realized volatility.")
    return selected


def _evaluate(config, seeds: list[int], target: dict, scales: dict, runner: Callable) -> dict:
    records, successful = [], []
    for seed in seeds:
        try:
            moments = _extract_metrics(runner(config, seed=seed, record_series=False))
            successful.append(moments)
            records.append({"seed": seed, "valid": True, "metrics": moments})
        except Exception as exc:
            # Keep failures as part of this candidate, never replace their seeds.
            records.append({
                "seed": seed,
                "valid": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "diagnostics": _jsonable(getattr(exc, "diagnostics", None)),
            })
    mean = {
        key: float(np.mean([item[key] for item in successful]))
        for key in MOMENT_KEYS
    } if successful else None
    invalid_count = len(seeds) - len(successful)
    # A finite mean over surviving runs is descriptive only. Any failed run
    # disqualifies this candidate from selection; no survivor-only objective.
    objective = None if invalid_count or mean is None else float(sum(
        ((mean[key] - target[key]) / scales[key]) ** 2 for key in OBJECTIVE_KEYS
    ))
    return {
        "config": _config_dict(config),
        "repetitions": len(seeds),
        "valid_repetitions": len(successful),
        "invalid_repetitions": invalid_count,
        "invalid_fraction": invalid_count / len(seeds),
        "eligible_for_selection": invalid_count == 0,
        "objective": objective,
        "mean_metrics": mean,
        "runs": records,
    }


def _mean_interval(values: np.ndarray, confidence: float = 0.95) -> list[float]:
    if len(values) < 2:
        raise ValueError("An interval across runs requires at least two independent runs.")
    mean = float(values.mean())
    half_width = float(stats.t.ppf((1 + confidence) / 2, len(values) - 1) * stats.sem(values))
    return [mean - half_width, mean + half_width]


def assess_stylized_fact_gate(
    target_moments: Mapping,
    empirical_intervals: Mapping,
    run_metrics: list[Mapping],
    volatility_tolerance: float = 0.25,
    minimum_repetitions: int = 30,
) -> dict:
    """Diagnostic gate, not a test of the project's confirmatory hypotheses.

    Requires acceptable volatility and the prespecified primary fact: positive
    absolute-return autocorrelation. Its cross-run mean's t interval must be
    above zero; its simulated
    95% per-run range must overlap the real-series block-bootstrap interval.
    The intervals are unadjusted diagnostics and do not prove model validity.
    """
    if not 0 < volatility_tolerance < 1:
        raise ValueError("volatility_tolerance must be between zero and one.")
    if minimum_repetitions < 2:
        raise ValueError("minimum_repetitions must be at least two.")
    if len(run_metrics) < 2:
        return {"passed": False, "unresolved": ["Fewer than two valid independent replications."]}
    values = {key: np.asarray([item[key] for item in run_metrics], dtype=float) for key in MOMENT_KEYS}
    if any(not np.all(np.isfinite(array)) for array in values.values()):
        return {"passed": False, "unresolved": ["Nonfinite moment vectors cannot establish reproduction."]}
    empirical_volatility = float(target_moments["realized_volatility"])
    if not np.isfinite(empirical_volatility) or empirical_volatility <= 0:
        raise ValueError("The empirical volatility must be finite and positive.")
    simulated_volatility = float(values["realized_volatility"].mean())
    relative_error = abs(simulated_volatility / empirical_volatility - 1)
    facts = {}
    for key in ("abs_acf_1_5", "excess_kurtosis"):
        mean_interval = _mean_interval(values[key])
        predictive_interval = [float(item) for item in np.quantile(values[key], [0.025, 0.975])]
        empirical_interval = [float(item) for item in empirical_intervals[key]]
        overlap = max(predictive_interval[0], empirical_interval[0]) <= min(predictive_interval[1], empirical_interval[1])
        positive_real = empirical_interval[0] > 0
        positive_simulated = mean_interval[0] > 0
        facts[key] = {
            "observed": float(target_moments[key]),
            "simulated_mean": float(values[key].mean()),
            "empirical_block_bootstrap_interval": empirical_interval,
            "simulated_mean_t_interval": mean_interval,
            "simulated_per_run_95_percent_range": predictive_interval,
            "positive_empirical_interval": positive_real,
            "positive_simulated_mean_interval": positive_simulated,
            "intervals_overlap": overlap,
            "passed": bool(float(target_moments[key]) > 0 and positive_simulated and overlap),
        }
    enough_repetitions = len(run_metrics) >= minimum_repetitions
    volatility_passed = relative_error <= volatility_tolerance
    # Excess kurtosis is diagnostic, never an alternative post-hoc route to pass.
    fact_passed = facts["abs_acf_1_5"]["passed"]
    unresolved = []
    if not enough_repetitions:
        unresolved.append(f"Only {len(run_metrics)} valid runs; diagnostic gate requires {minimum_repetitions}.")
    if not volatility_passed:
        unresolved.append("The relative error in mean annualized volatility exceeds the chosen tolerance.")
    if not fact_passed:
        unresolved.append("The prespecified absolute-return autocorrelation gate remains unresolved.")
    return {
        "passed": bool(enough_repetitions and volatility_passed and fact_passed),
        "interpretation": "Engineering diagnostic only; not a PDF grading threshold or proof of market realism.",
        "scope": "training-series calibration diagnostic; separate-period checks do not imply that the other period was previously untouched",
        "primary_fact": "abs_acf_1_5",
        "excess_kurtosis_role": "descriptive diagnostic and calibration target; cannot substitute for the primary fact",
        "minimum_repetitions": minimum_repetitions,
        "observed_repetitions": len(run_metrics),
        "volatility_relative_error": relative_error,
        "volatility_relative_error_tolerance": volatility_tolerance,
        "volatility_passed": bool(volatility_passed),
        "facts": facts,
        "unresolved": unresolved,
    }


def run_calibration(
    base_config,
    target_returns,
    candidate_count: int = 32,
    repetitions: int = 8,
    finalist_count: int = 3,
    finalist_repetitions: int = 30,
    seed: int = 61001,
    output_dir: str | Path | None = None,
    parameter_bounds: Mapping | None = None,
    bootstrap_repetitions: int = 200,
    bootstrap_block_length: int = 20,
    simulation_runner: Callable | None = None,
    screen_steps: int | None = None,
    screen_burn_in: int | None = None,
) -> dict:
    """Fit only kappa, beta, noise_sigma at window=20 and exposure=1.

    The base point, if inside bounds, is candidate zero. Other candidates use
    independent random parameter draws (log-uniform for positive kappa and
    noise_sigma; uniform for beta). Finalists are reevaluated on fresh seeds at
    >=2500 total steps and >=500 burn-in. Reduced screening is explicitly pilot
    work; no p-values or confirmatory effects are computed here.

    A result can contain a best_config while success is False: this means the
    search completed but the diagnostic reproduction gate is unresolved.
    """
    integer_arguments = {
        "candidate_count": candidate_count, "repetitions": repetitions,
        "finalist_count": finalist_count, "finalist_repetitions": finalist_repetitions,
    }
    for name, value in integer_arguments.items():
        if isinstance(value, bool) or int(value) != value or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    candidate_count, repetitions, finalist_count, finalist_repetitions = (
        int(candidate_count), int(repetitions), int(finalist_count), int(finalist_repetitions)
    )
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= seed < 2**31:
        raise ValueError("seed must be an integer in [0, 2**31).")
    if candidate_count * repetitions >= 500_000 or finalist_count * finalist_repetitions >= 500_000:
        raise ValueError("Calibration seed namespace supports fewer than 500000 runs per stage.")
    if _get(base_config, "window") != 20 or _get(base_config, "exposure") != 1:
        raise ValueError("Calibration is restricted to the preregistered baseline window=20, exposure=1.")
    if _get(base_config, "n_agents", 100) < 100:
        raise ValueError("Calibration baseline must contain at least 100 agents.")
    annualization = float(_get(base_config, "annualization", 252.0))
    target = return_metrics(target_returns, annualization)
    if not all(np.isfinite(value) for value in target.values()) or target["realized_volatility"] <= 0:
        raise ValueError("Real training returns must provide a complete, nondegenerate target moment vector.")
    uncertainty = block_bootstrap_moments(
        target_returns, bootstrap_repetitions, bootstrap_block_length, int(seed), annualization
    )
    scales = {key: max(uncertainty["standard_errors"][key], SCALE_FLOORS[key]) for key in MOMENT_KEYS}
    bounds = dict(PARAMETER_BOUNDS)
    if parameter_bounds is not None:
        unknown = set(parameter_bounds) - set(bounds)
        if unknown:
            raise ValueError(f"Only kappa, beta and noise_sigma may be calibrated; got {sorted(unknown)}.")
        bounds.update(parameter_bounds)
    for key, limits in bounds.items():
        if len(limits) != 2 or not all(np.isfinite(float(value)) for value in limits):
            raise ValueError(f"Invalid finite bounds for {key}.")
        lo, hi = map(float, limits)
        if not lo < hi or lo < 0 or (key != "beta" and lo == 0):
            raise ValueError(f"Invalid ordered bounds for {key}; positive lower bound required except beta.")
        bounds[key] = (lo, hi)
    if simulation_runner is None:
        # Delayed import prevents the market -> metrics dependency from cycling.
        from .market import run_simulation
        simulation_runner = run_simulation

    screen_config = base_config
    if screen_steps is not None:
        screen_config = _with(screen_config, steps=screen_steps)
    if screen_burn_in is not None:
        screen_config = _with(screen_config, burn_in=screen_burn_in)
    finalist_config = _with(
        base_config,
        steps=max(2500, int(_get(base_config, "steps", 2500))),
        burn_in=max(500, int(_get(base_config, "burn_in", 500))),
    )
    rng = np.random.default_rng(int(seed))
    candidate_parameters = []
    base_parameters = {key: float(_get(base_config, key)) for key in bounds}
    base_included = all(bounds[key][0] <= value <= bounds[key][1] for key, value in base_parameters.items())
    if base_included:
        candidate_parameters.append(base_parameters)
    while len(candidate_parameters) < candidate_count:
        point = {}
        for key, (lo, hi) in bounds.items():
            point[key] = float(rng.uniform(lo, hi)) if key == "beta" else float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        candidate_parameters.append(point)
    namespace = CALIBRATION_SEED_OFFSET + int(seed) * 1_000_000
    screen_records = []
    for index, parameters in enumerate(candidate_parameters):
        seeds = [namespace + index * repetitions + repeat for repeat in range(repetitions)]
        record = _evaluate(_with(screen_config, **parameters), seeds, target, scales, simulation_runner)
        record.update(candidate_id=index, parameters=parameters, stage="calibration_screening_only")
        screen_records.append(record)
    eligible = sorted(
        (record for record in screen_records if record["objective"] is not None),
        key=lambda record: record["objective"],
    )[:finalist_count]
    final_records = []
    for rank, screened in enumerate(eligible):
        seeds = [namespace + 500_000 + rank * finalist_repetitions + repeat for repeat in range(finalist_repetitions)]
        record = _evaluate(_with(finalist_config, **screened["parameters"]), seeds, target, scales, simulation_runner)
        record.update(candidate_id=screened["candidate_id"], parameters=screened["parameters"], stage="calibration_finalist_fresh_seeds")
        final_records.append(record)
    valid_finalists = [record for record in final_records if record["objective"] is not None]
    best = min(valid_finalists, key=lambda record: record["objective"]) if valid_finalists else None
    gate = assess_stylized_fact_gate(
        target, uncertainty["intervals"], [run["metrics"] for run in best["runs"]]
    ) if best is not None else {"passed": False, "unresolved": ["No finalist completed every prescribed run with finite moments."]}
    report = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "calibration_gate_passed" if gate["passed"] else "calibration_gate_unresolved",
        "calibration_completed": best is not None,
        "success": bool(gate["passed"]),
        "scope": "train-only calibration, not confirmatory hypothesis analysis",
        "base_config": _config_dict(base_config),
        "best_config": None if best is None else best["config"],
        "best_candidate_id": None if best is None else best["candidate_id"],
        "best_objective": None if best is None else best["objective"],
        "target_sample_size": len(target_returns),
        "uncertainty_notes": [
            "Empirical intervals resample the real training series in circular blocks, with its original sample length.",
            "Simulated per-run ranges and mean intervals use finite independent finalist runs; they have Monte Carlo uncertainty.",
            "If simulated post-burn lengths differ from the real series length, these diagnostic distributions are not directly sample-length matched.",
            "A t interval for a mean across runs is distinct from a predictive range of individual-run moments.",
        ],
        "target_moments": target,
        "target_uncertainty": uncertainty,
        "objective": {
            "definition": "sum_j ((mean_simulated_moment_j - train_moment_j) / scale_j)^2",
            "moment_keys": list(OBJECTIVE_KEYS),
            "diagnostic_only_keys": ["return_acf_1"],
            "scales": scales,
            "scale_floors": SCALE_FLOORS,
            "scale_method": "maximum of real-train circular-block bootstrap standard error and prespecified floor",
            "failure_rule": "any invalid replication disqualifies the candidate; seeds are never replaced",
        },
        "parameter_bounds": bounds,
        "base_point_included": base_included,
        "search": {"method": "bounded_random_search_then_fresh_seed_finalist_ranking", "seed": int(seed)},
        "seed_sets": {
            "screening": [[run["seed"] for run in item["runs"]] for item in screen_records],
            "finalists": [[run["seed"] for run in item["runs"]] for item in final_records],
            "namespace": "reserved calibration seeds >= 6000000000000000; disjoint from protocol pilot/confirmatory seeds",
        },
        "screening": screen_records,
        "finalists": final_records,
        "invalid_candidate_fraction_screening": sum(not item["eligible_for_selection"] for item in screen_records) / len(screen_records),
        "invalid_candidate_fraction_finalists": None if not final_records else sum(not item["eligible_for_selection"] for item in final_records) / len(final_records),
        "stylized_fact_gate": gate,
        "assumptions": [
            "Only kappa, beta, noise_sigma are fitted; impact, agent counts, option exposure and trading rules are fixed.",
            "These coefficients are conditional calibration values, not identified real population shares or true structural parameters.",
            "All fitted comparisons use window=20 and exposure=1; parameters must remain locked across other windows.",
            "Finalists are selected using fresh seeds, so their gate remains a calibration diagnostic; independent validation is still required.",
            "No validation-period data or short-versus-long-window effect enters the objective.",
        ],
        "sources": [
            "https://fred.stlouisfed.org/series/SP500",
            "https://arxiv.org/abs/2208.14207",
            "https://doi.org/10.1007/978-3-030-77967-2_27",
        ],
    }
    report = _jsonable(report)
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "calibration_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if report["best_config"] is not None:
            (destination / "calibrated_config.json").write_text(json.dumps(report["best_config"], indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
