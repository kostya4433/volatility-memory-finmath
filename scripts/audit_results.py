#!/usr/bin/env python3
"""Recalculate recorded final-study results without importing project statistics.

Original verification implementation, AI-assisted by OpenAI tools, 2026-12-09.
NumPy and SciPy are used directly for paired Student tests, HC3 covariance,
Holm adjustment, and the already specified bootstrap diagnostics. HC3 follows
MacKinnon & White (1985), doi:10.1016/0304-4076(85)90158-7; Holm (1979),
Scandinavian Journal of Statistics 6(2), 65-70.

This is a second arithmetic implementation applied to THE SAME recorded
simulation sample. It is not independent research data, a human review, a
fresh market experiment, or proof of the inferential assumptions. No market
module or project statistics module is imported and no simulation is run.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volmemory.provenance import historical_source_hash, historical_source_provenance


EXPOSURES = (0.5, 0.75, 1.0, 1.25, 1.5)
WINDOWS = (10, 20, 40, 60, 120)
METRICS = (
    "realized_volatility", "hedge_turnover", "hedge_turnover_total",
    "excess_kurtosis", "abs_acf_1_5", "return_acf_1",
)
BOOTSTRAP_REPETITIONS = 2000


class AuditFailure(Exception):
    """A check failed; remaining checks must not be reported as passed."""


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_hash(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def plain(value):
    """Strict-JSON conversion, implemented here without project imports."""
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [plain(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def percentile_mean_interval(values: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_REPETITIONS, len(values)))
    means = np.mean(values[indices], axis=1)
    return np.quantile(means, [.025, .975])


def audit(project: Path) -> dict:
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "passed": False,
        "scope": "Independent arithmetic implementation on the same recorded simulation sample; reproducibility verification only.",
        "independent_research_samples": False,
        "human_review": False,
        "new_model_runs": 0,
        "imports_project_statistics": False,
        "counted_rows": None,
        "checks": [],
        "known_limitations": [
            "No new market runs, observations, or independent research replications are created by this audit.",
            "This AI-assisted arithmetic check is not a human review or an external empirical validation.",
            "Per-step trajectories of all final runs are not stored; aggregate metric consistency is checked, not recalculation of every metric from a saved trajectory.",
            "Matching code/configuration hashes documents consistency with the recorded manifest; hashes alone do not prove historical execution or theoretical correctness.",
            "H1 contrasts and H3 residuals are strongly nonnormal. Student/HC3 inference is approximate; Holm does not repair invalid marginal p-values.",
            "Positive bootstrap intervals are diagnostics on the same sample, not independent confirmation or a guarantee of interval coverage.",
            "Intervals are conditional on fixed fitted parameters and the selected model; calibration and specification uncertainty are not propagated.",
            "Exposure-level intervals are individual, not simultaneous; the sensitivity table introduces no extra hypothesis tests.",
        ],
    }

    def require(name: str, condition: bool, details=None):
        record = {"name": name, "passed": bool(condition)}
        if details is not None:
            record["details"] = plain(details)
        report["checks"].append(record)
        if not condition:
            raise AuditFailure(name)

    def close(name: str, computed, recorded, *, probability=False):
        # A nonzero tiny p-value must NOT be declared equal to zero through a
        # loose absolute tolerance. Other values permit decimal CSV rounding.
        equal = np.allclose(computed, recorded, rtol=1e-10, atol=0 if probability else 1e-13)
        require(name, equal, {"computed": computed, "recorded": recorded})

    try:
        final = project / "results/final"
        frame = pd.read_csv(final / "runs.csv")
        analysis = json.loads((final / "analysis.json").read_text(encoding="utf-8"))
        manifest = json.loads((final / "manifest.json").read_text(encoding="utf-8"))
        spec = manifest["specification"]
        report["counted_rows"] = len(frame)
        report["input_sha256"] = {
            name: sha256_file(project / name)
            for name in (
                "results/final/runs.csv", "results/final/analysis.json",
                "results/final/manifest.json", "PROTOCOL.md",
                "configs/baseline.json", "src/volmemory/statistics.py",
                "scripts/audit_results.py",
            )
        }
        expected_configs = {(1.0, w) for w in WINDOWS} | {(e, w) for e in EXPOSURES for w in (10, 120)}
        expected_rows = {(e, w, r) for e, w in expected_configs for r in range(50)}
        require("exact_13_by_50_grid", len(frame) == 650 and set(zip(frame.exposure, frame.window, frame.replication)) == expected_rows)
        require("unique_run_and_configuration_identifiers", not frame.run_id.duplicated().any() and not frame.duplicated(["exposure", "window", "replication"]).any())
        require("all_runs_successful_without_error", frame.status.eq("ok").all() and frame.error.astype("string").fillna("").eq("").all())
        require("fixed_phase_replications_and_run_length", frame.phase.eq("confirmatory").all() and frame.planned_repetitions.eq(50).all() and frame.steps.eq(2500).all() and frame.burn_in.eq(500).all() and frame.n_analysis_steps.eq(2000).all())
        require("same_seed_for_windows_within_block", (frame.groupby(["exposure", "replication"]).seed.nunique() == 1).all())
        blocks = frame[["exposure", "replication", "seed"]].drop_duplicates()
        require("250_distinct_seed_blocks", len(blocks) == 250 and blocks.seed.nunique() == 250)
        identifiers_ok = all(
            row.seed == 1_000_000 + EXPOSURES.index(row.exposure) * 10_000 + row.replication
            and row.run_id == f"confirmatory-e{row.exposure:.2f}-w{row.window:03d}-r{row.replication:04d}"
            for row in frame.itertuples()
        )
        require("exact_prespecified_seed_and_run_id_mapping", identifiers_ok)
        require("all_recorded_metrics_finite", np.isfinite(frame[list(METRICS)].to_numpy()).all())
        require("nonnegative_core_metrics_and_total_turnover_order", (frame[list(METRICS[:3])] >= 0).all().all() and (frame.hedge_turnover <= frame.hedge_turnover_total).all())
        metric_differences = []
        for row in frame.itertuples():
            stored = json.loads(row.metrics_json)
            metric_differences.extend(abs(getattr(row, name) - stored[name]) for name in METRICS)
        require("csv_scalar_metrics_match_embedded_metrics_json", max(metric_differences) < 1e-13, {"maximum_absolute_difference": max(metric_differences)})
        report["counts"] = {
            "configurations": len(expected_configs), "replications_per_configuration": 50,
            "independent_seed_blocks": len(blocks), "H1_pairs": 50, "H2_pairs": 50,
            "H3_pairs": 250, "failed_runs": int((frame.status != "ok").sum()),
        }
        require("baseline_config_matches_manifest", json.loads((project / "configs/baseline.json").read_text()) == spec["base_config"])
        require("baseline_config_hash", canonical_hash(spec["base_config"]) == spec["base_config_sha256"])
        config_hashes_ok = all(
            row.config_sha256 == canonical_hash(spec["base_config"] | {"window": row.window, "exposure": row.exposure})
            for row in frame.itertuples()
        )
        require("all_650_per_configuration_hashes", config_hashes_ok)
        protocol_hash = sha256_file(project / "PROTOCOL.md")
        require("protocol_hash_matches_all_rows_and_manifest", frame.protocol_sha256.eq(protocol_hash).all() and protocol_hash == spec["protocol_sha256"])
        engine_sources = {
            name: historical_source_hash(project, "src/volmemory/" + name)
            for name in ("config.py", "market.py", "black_scholes.py", "metrics.py")
        }
        require("market_engine_hash", canonical_hash(engine_sources) == spec["engine_sha256"],
                {"scope": "Historical bytes verified; only exact documented dtype correction accepted",
                 "market": historical_source_provenance(project, "src/volmemory/market.py")})
        require("evidence_record_hash", canonical_hash(manifest["confirmatory_evidence"]) == spec["confirmation_evidence_sha256"])
        design_columns = ["run_id", "phase", "planned_repetitions", "replication", "seed", "exposure", "window"]
        require("ordered_design_hash", canonical_hash({"runs": frame[design_columns].to_dict("records")}) == spec["design_sha256"])
        require("analysis_uses_only_three_registered_tests", set(analysis["tests"]) == {"H1", "H2", "H3"} and analysis["alpha_familywise"] == .05 and analysis["status"] == "confirmatory" and not analysis["diagnostic_mode"])

        wide = frame.pivot(index=["exposure", "replication", "seed"], columns="window", values=["realized_volatility", "hedge_turnover"]).sort_index()
        contrasts = wide["realized_volatility"][10] - wide["realized_volatility"][120]
        baseline = wide.loc[1.0]
        computed = {}
        diagnostic_vectors = {}
        for hypothesis, metric, seed in (("H1", "realized_volatility", 43117), ("H2", "hedge_turnover", 43118)):
            short, long = baseline[metric][10].to_numpy(), baseline[metric][120].to_numpy()
            differences = short - long
            diagnostic_vectors[hypothesis] = differences
            reference = stats.ttest_rel(short, long, alternative="greater")
            se = differences.std(ddof=1) / np.sqrt(len(differences))
            computed[hypothesis] = {
                "effect_size": float(differences.mean()), "standard_error": float(se),
                "statistic": float(reference.statistic), "p_value": float(reference.pvalue),
                "confidence_interval": stats.t.interval(.95, 49, loc=differences.mean(), scale=se),
                "bootstrap_confidence_interval": percentile_mean_interval(differences, seed),
                "degrees_of_freedom": 49,
            }
        exposure = contrasts.index.get_level_values("exposure").to_numpy()
        y = contrasts.to_numpy()
        x = np.column_stack([np.ones(len(y)), exposure - 1])
        beta = np.linalg.lstsq(x, y, rcond=None)[0]
        inverse = np.linalg.inv(x.T @ x)
        residuals = y - x @ beta
        leverage = (x @ inverse @ x.T).diagonal()
        # Independent HC3 implementation: sum coefficient-influence outer
        # products, rather than calling the project's matrix sandwich helper.
        covariance = np.zeros((2, 2))
        for i in range(len(y)):
            influence = inverse @ x[i] * residuals[i] / (1 - leverage[i])
            covariance += np.outer(influence, influence)
        se = np.sqrt(covariance[1, 1])
        statistic = beta[1] / se
        rng = np.random.default_rng(43119)
        groups = [np.flatnonzero(exposure == level) for level in EXPOSURES]
        centered_exposure = exposure - exposure.mean()
        bootstrap_slopes = []
        for _ in range(BOOTSTRAP_REPETITIONS):
            sampled = np.concatenate([y[rng.choice(indices, size=len(indices), replace=True)] for indices in groups])
            bootstrap_slopes.append(centered_exposure @ sampled / (centered_exposure @ centered_exposure))
        computed["H3"] = {
            "effect_size": float(beta[1]), "standard_error": float(se),
            "statistic": float(statistic), "p_value": float(stats.t.sf(statistic, 248)),
            "confidence_interval": stats.t.interval(.95, 248, loc=beta[1], scale=se),
            "bootstrap_confidence_interval": np.quantile(bootstrap_slopes, [.025, .975]),
            "degrees_of_freedom": 248,
        }
        diagnostic_vectors["H3"] = residuals
        running_max = 0.0
        for rank, hypothesis in enumerate(sorted(computed, key=lambda h: computed[h]["p_value"])):
            running_max = max(running_max, (3 - rank) * computed[hypothesis]["p_value"])
            computed[hypothesis]["p_value_holm"] = min(1.0, running_max)
        for hypothesis, values in computed.items():
            for name, value in values.items():
                close(f"{hypothesis}_{name}", value, analysis["tests"][hypothesis][name], probability=name.startswith("p_value"))
            require(f"{hypothesis}_Holm_decision", analysis["tests"][hypothesis]["reject_h0_holm"] == (values["p_value_holm"] <= .05))
        report["recomputed_hypotheses"] = plain(computed)
        report["bootstrap_reproduction"] = {
            "repetitions": BOOTSTRAP_REPETITIONS,
            "H1_seed": 43117, "H2_seed": 43118, "H3_seed": 43119,
            "unit": "whole independent seed pair; H3 stratified by exposure",
        }

        report["recomputed_diagnostics"] = {}
        for hypothesis, values in diagnostic_vectors.items():
            recorded = analysis["tests"][hypothesis]["residual_diagnostics" if hypothesis == "H3" else "diagnostics"]
            q25, q75 = np.quantile(values, [.25, .75])
            iqr = q75 - q25
            diagnostics = {
                "n": len(values), "skewness": float(stats.skew(values, bias=False)),
                "excess_kurtosis": float(stats.kurtosis(values, fisher=True, bias=False)),
                "extreme_outlier_count_3iqr": int(((values < q25 - 3 * iqr) | (values > q75 + 3 * iqr)).sum()),
            }
            for name, value in diagnostics.items():
                close(f"{hypothesis}_diagnostic_{name}", value, recorded[name])
            diagnostics["shapiro_wilk_p_value"] = float(stats.shapiro(values).pvalue)
            close(f"{hypothesis}_diagnostic_Shapiro_p", diagnostics["shapiro_wilk_p_value"], recorded["shapiro_wilk"]["p_value"], probability=True)
            report["recomputed_diagnostics"][hypothesis] = diagnostics

        sensitivity = analysis["sensitivity_summary"]["levels"]
        require("sensitivity_has_all_five_levels_without_extra_tests", [row["exposure"] for row in sensitivity] == list(EXPOSURES) and all("p_value" not in row and "reject_h0_holm" not in row for row in sensitivity))
        report["recomputed_sensitivity"] = []
        for i, row in enumerate(sensitivity):
            level = row["exposure"]
            values = contrasts.loc[level].to_numpy()
            mean = float(values.mean())
            interval = stats.t.interval(.95, 49, loc=mean, scale=values.std(ddof=1) / np.sqrt(50))
            boot = percentile_mean_interval(values, 43120 + i)
            require(f"exposure_{level}_complete_pair_count", row["n_pairs"] == len(values) == 50 and row["unavailable_pairs"] == 0)
            close(f"exposure_{level}_mean", mean, row["mean_difference"])
            close(f"exposure_{level}_t_interval", interval, row["confidence_interval"])
            close(f"exposure_{level}_bootstrap_interval", boot, row["bootstrap_confidence_interval"])
            report["recomputed_sensitivity"].append({
                "exposure": level, "n_pairs": len(values),
                "mean_percentage_points": 100 * mean,
                "individual_t_interval_percentage_points": 100 * np.asarray(interval),
                "individual_bootstrap_interval_percentage_points": 100 * boot,
                "t_interval_contains_zero": bool(interval[0] <= 0 <= interval[1]),
                "bootstrap_interval_contains_zero": bool(boot[0] <= 0 <= boot[1]),
            })
        report["interpretation_notes"] = [
            "At exposure 0.5 the mean estimate is negative, but both intervals include zero; a negative effect or a sign-change threshold is not established.",
            "At exposure 0.75 both intervals include zero. At 1, 1.25, 1.5 the individual intervals are positive; these are not five multiplicity-adjusted tests.",
            "H3 estimates an average linear trend over the fixed grid, not strict monotonicity; the mean at exposure 1.25 is below the mean at 1.",
            "The baseline bootstrap interval in the sensitivity table uses a different seed from primary H1; their small difference is reproducible bootstrap Monte Carlo variation.",
        ]
        report["passed"] = True
        report["status"] = "all_recorded_checks_passed"
    except Exception as error:
        report["status"] = "audit_failed_or_incomplete"
        report["error"] = f"{type(error).__name__}: {error}"
        report["known_limitations"].append("Execution stopped at this failure; subsequent checks were not completed.")
    report["checks_completed"] = len(report["checks"])
    return plain(report)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, default=Path("results/verification/independent_audit.json"))
    args = parser.parse_args(argv)
    project = args.project.resolve()
    output = args.output if args.output.is_absolute() else project / args.output
    result = audit(project)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "checks_completed": result["checks_completed"], "counted_rows": result["counted_rows"], "output": str(output), "error": result.get("error")}, ensure_ascii=False))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
