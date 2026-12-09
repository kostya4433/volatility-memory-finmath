"""Rebuild scientific figures from saved configurations and experiment records.

Original code prepared with OpenAI tools, 2026-12-09. Replaying a validation
seed for ACF diagnostics adds no new independent replication to the results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy import stats
from volmemory.reporting import plt
from volmemory.config import MarketConfig
from volmemory.market import run_simulation
from volmemory.data import read_sp500, split_sp500
from volmemory.metrics import autocorrelation

OUT = ROOT / "results/figures"
BLUE, TEAL, ORANGE = "#255768", "#278875", "#d27136"


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def decorate(axis, title, xlabel, ylabel):
    axis.set_title(title, fontsize=19, loc="left", pad=15)
    axis.set_xlabel(xlabel, fontsize=16)
    axis.set_ylabel(ylabel, fontsize=16)
    axis.tick_params(labelsize=14)
    axis.grid(alpha=.22)
    axis.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def baseline():
    report = load("results/validation-train-v03/validation_report.json")
    config = MarketConfig.from_dict(report["config"])
    real = split_sp500(read_sp500(ROOT / "data/raw/sp500.csv"))["train"].log_return.dropna().to_numpy()
    model_acf = [[], []]
    for row in report["runs"]:
        if row["status"] != "ok":
            raise ValueError("An incomplete validation cannot produce a complete-run comparison.")
        result = run_simulation(config, row["seed"], record_series=True)
        returns = result.series["returns"][config.burn_in:]
        for j, values in enumerate((returns, np.abs(returns))):
            model_acf[j].append([autocorrelation(values, lag) for lag in range(1, 41)])
    lags = np.arange(1, 41)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for j, values in enumerate((real, np.abs(real))):
        samples = np.asarray(model_acf[j])
        axes[j].plot(lags, [autocorrelation(values, lag) for lag in lags], color=BLUE, lw=2, label="S&P 500, 2017–2022")
        axes[j].plot(lags, samples.mean(axis=0), color=TEAL, lw=2, label="Model: 30 runs")
        axes[j].fill_between(lags, *np.quantile(samples, [.025, .975], axis=0), color=TEAL, alpha=.18, label="95% per-run range")
        axes[j].axhline(0, color="#7b838a", lw=.7)
        decorate(axes[j], "Return autocorrelation" if j == 0 else "Absolute-return autocorrelation", "Lag, trading days", "ACF")
    axes[1].legend(fontsize=11, loc="upper right")
    save(fig, "acf_comparison.png")
    (OUT / "acf_metadata.json").write_text(json.dumps({"scope": "same validation runs replayed for ACF, not additional evidence", "seeds": [r["seed"] for r in report["runs"]], "n_real_returns": len(real), "n_runs": len(report["runs"]), "model_acf_mean": [np.mean(x, axis=0).tolist() for x in model_acf]}, indent=2) + "\n")


def final():
    frame = pd.read_csv(ROOT / "results/final/runs.csv")
    analysis = load("results/final/analysis.json")
    if analysis["status"] != "confirmatory" or not frame.status.eq("ok").all():
        raise ValueError("Final figures require a complete audited experiment.")
    baseline = frame.loc[np.isclose(frame.exposure, 1)]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for axis, key, title, ylabel, factor in zip(axes, ("realized_volatility", "hedge_turnover"), ("Realized volatility", "Daily hedge turnover"), ("Annualized volatility, %", "Fraction of initial option notional"), (100, 1)):
        grouped = baseline.groupby("window")[key].agg(["mean", "std", "count"]).sort_index()
        ci = stats.t.ppf(.975, grouped["count"] - 1) * grouped["std"] / np.sqrt(grouped["count"])
        axis.errorbar(grouped.index, factor * grouped["mean"], yerr=factor * ci, fmt="o-", color=BLUE if key == "realized_volatility" else TEAL, lw=2, capsize=5)
        axis.set_xticks(grouped.index)
        decorate(axis, title, "Estimation window, trading days", ylabel)
    fig.suptitle("Exposure = 1; 50 independent runs per window; individual 95% mean intervals", fontsize=12)
    save(fig, "window_effects.png")
    levels = analysis["sensitivity_summary"]["levels"]
    e = np.array([x["exposure"] for x in levels])
    mean = np.array([x["mean_difference_percentage_points"] for x in levels])
    interval = np.array([x["confidence_interval_percentage_points"] for x in levels])
    fig, axis = plt.subplots(figsize=(11, 4.5), layout="constrained")
    axis.errorbar(e, mean, yerr=np.stack([mean - interval[:, 0], interval[:, 1] - mean]), fmt="o", color=BLUE, capsize=6, markersize=7, label="Paired mean; individual 95% CI")
    fit = analysis["tests"]["H3"]
    xx = np.linspace(.5, 1.5, 100)
    axis.plot(xx, 100 * (fit["intercept"] + fit["effect_size"] * (xx - 1)), color=ORANGE, label="Prespecified linear fit")
    axis.axhline(0, color="#777777", lw=1)
    axis.set_xticks(e)
    decorate(axis, "Short-minus-long volatility contrast", "Option exposure multiplier", "V(10) − V(120), percentage points")
    axis.legend(fontsize=12)
    save(fig, "exposure_effect.png")
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), layout="constrained")
    for axis, key in zip(axes, ("H1", "H2", "H3")):
        test = analysis["tests"][key]
        diag = test["residual_diagnostics"] if key == "H3" else test["diagnostics"]
        qq = diag.get("qq")
        if qq:
            axis.scatter(qq["theoretical_standard_normal"], qq["standardized_sample"], s=18, color=BLUE, alpha=.8)
            limits = [min(qq["theoretical_standard_normal"]), max(qq["theoretical_standard_normal"])]
            axis.plot(limits, limits, color=ORANGE, lw=1)
        decorate(axis, key + (": residuals" if key == "H3" else ": paired differences"), "Normal quantile", "Standardized observation")
    save(fig, "diagnostics.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("baseline", "final", "all"))
    args = parser.parse_args()
    if args.stage in ("baseline", "all"):
        baseline()
    if args.stage in ("final", "all"):
        final()
    print(OUT)


if __name__ == "__main__":
    main()
