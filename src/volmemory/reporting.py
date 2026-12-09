"""Descriptive PNG figures for the real data, simulations and exploratory pilots.

Original implementation assisted by OpenAI tools, 2026-12-08.
Uses Matplotlib's noninteractive Agg backend. Study error bars are sample SDs,
not significance tests or simultaneous confidence intervals. Source data:
https://fred.stlouisfed.org/series/SP500
"""

from __future__ import annotations

from pathlib import Path
import os
import tempfile
from typing import Mapping

_cache_dir = Path(os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "volmemory-matplotlib")))
_cache_dir.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, ScalarFormatter
import numpy as np
import pandas as pd


BLUE = "#315c89"
TEAL = "#208778"
RUST = "#b36d43"
INK = "#243444"
MUTED = "#617080"
GRID = "#e4e9ef"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": GRID,
    "figure.facecolor": "#f8fafc",
    "axes.facecolor": "white",
    "savefig.facecolor": "#f8fafc",
    "lines.linewidth": 1.3,
}


def _style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID, linewidth=0.7)
    axis.set_axisbelow(True)
    axis.tick_params(length=3, width=0.6)
    axis.margins(x=0.01)


def _save(figure, outpath: str | Path) -> Path:
    destination = Path(outpath)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        figure.savefig(destination, format="png", dpi=170, bbox_inches="tight")
    finally:
        plt.close(figure)
    return destination


def _required(frame: pd.DataFrame, columns):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"Plot input is missing columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Cannot plot an empty data frame.")


def plot_data(frame: pd.DataFrame, outpath: str | Path) -> Path:
    """Plot real closing values and observed-day log returns; mark the fixed split."""
    _required(frame, ("date", "close", "log_return"))
    dates = pd.to_datetime(frame["date"], errors="raise")
    prices = np.asarray(frame["close"], dtype=float)
    returns = np.asarray(frame["log_return"], dtype=float)
    if not np.all(np.isfinite(prices)) or np.any(prices <= 0):
        raise ValueError("Data plot requires positive finite closing values.")
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Data plot requires valid chronological dates.")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.7), sharex=True, gridspec_kw={"height_ratios": [1.4, 1]})
        fig.subplots_adjust(top=0.87, bottom=0.13, hspace=0.20)
        fig.suptitle("S&P 500: real data for calibration and validation", x=0.125, y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.125, 0.914, "Daily close from FRED  |  Price index; dividends excluded", color=MUTED)
        axes[0].plot(dates, prices, color=BLUE)
        axes[0].set_ylabel("Closing index value")
        finite_returns = np.isfinite(returns)
        axes[1].plot(dates[finite_returns], returns[finite_returns], color=TEAL, linewidth=0.75)
        axes[1].axhline(0, color=MUTED, linewidth=0.6, alpha=0.55)
        axes[1].set_ylabel("Daily log return")
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        split = pd.Timestamp("2023-01-01")
        if dates.min() < split < dates.max():
            for axis in axes:
                axis.axvspan(split, dates.max(), color=TEAL, alpha=0.055)
                axis.axvline(split, color=MUTED, linestyle="--", linewidth=0.8)
            axes[0].text(0.02, 0.93, "TRAIN: 2017-2022", transform=axes[0].transAxes, color=MUTED, fontsize=9, va="top")
            axes[0].text(0.68, 0.93, "VALIDATION: 2023-2025", transform=axes[0].transAxes, color=TEAL, fontsize=9, va="top", ha="left",
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})
        locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
        axes[1].xaxis.set_major_locator(locator)
        axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        for axis in axes:
            _style_axis(axis)
        fig.text(0.125, 0.035, "Missing holidays are omitted. Returns are calculated between consecutive observed trading days.", color=MUTED, fontsize=9)
        return _save(fig, outpath)


def plot_simulation(
    series: Mapping,
    burn_in: int,
    outpath: str | Path,
    title: str = "Exploratory simulation",
) -> Path:
    """Plot the recorded market price, dealer input sigma and returns, including burn-in."""
    required = {"prices", "returns", "estimated_volatility"}
    if series is None or not required.issubset(series):
        raise ValueError("A recorded simulation series with prices, returns and estimated_volatility is required.")
    prices = np.asarray(series["prices"], dtype=float)
    returns = np.asarray(series["returns"], dtype=float)
    volatility = np.asarray(series["estimated_volatility"], dtype=float)
    if any(array.ndim != 1 for array in (prices, returns, volatility)):
        raise ValueError("Recorded price, return and sigma series must be one-dimensional.")
    steps = len(returns)
    if len(prices) != steps + 1 or len(volatility) != steps or steps < 1:
        raise ValueError("Expected steps+1 prices and steps returns/input sigma values.")
    if isinstance(burn_in, bool) or int(burn_in) != burn_in or not 0 <= burn_in < steps:
        raise ValueError("burn_in must be an integer from zero through steps-1.")
    if any(not np.all(np.isfinite(array)) for array in (prices, returns, volatility)) or np.any(prices <= 0):
        raise ValueError("Recorded simulation values must be finite and prices positive.")
    updates = np.arange(1, steps + 1)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(3, 1, figsize=(11.5, 8), sharex=True, gridspec_kw={"height_ratios": [1.35, 1, 1]})
        fig.subplots_adjust(top=0.88, bottom=0.12, hspace=0.23)
        fig.suptitle(title, x=0.125, y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.125, 0.916, f"Single trajectory  |  {steps:,} updates  |  First {int(burn_in):,} updates excluded from analysis", color=MUTED)
        axes[0].plot(np.arange(steps + 1), prices, color=BLUE)
        axes[0].set_ylabel("Model price")
        axes[1].plot(updates, volatility, color=RUST, linewidth=1)
        axes[1].set_ylabel("Dealer input sigma\n(annualized)")
        axes[1].yaxis.set_major_formatter(PercentFormatter(1))
        axes[2].plot(updates, returns, color=TEAL, linewidth=0.75)
        axes[2].axhline(0, color=MUTED, linewidth=0.6, alpha=0.55)
        axes[2].set_ylabel("Log return")
        axes[2].yaxis.set_major_formatter(PercentFormatter(1))
        axes[2].set_xlabel("Simulation update")
        for axis in axes:
            _style_axis(axis)
            if burn_in:
                axis.axvspan(0, burn_in, color="#7b8795", alpha=0.11)
                axis.axvline(burn_in, color=MUTED, linewidth=0.8, linestyle="--")
        if burn_in:
            axes[0].text(0.015, 0.93, "SHADED: BURN-IN", transform=axes[0].transAxes, fontsize=8, color=MUTED, va="top",
                         bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 2})
        fig.text(0.125, 0.035, "Sigma is the dealer input used before each price update. One trajectory is not a hypothesis test.", color=MUTED, fontsize=9)
        return _save(fig, outpath)


def _empty_panel(axis, message: str):
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes, color=MUTED)
    axis.set_xticks([])
    axis.set_yticks([])


def _mean_sd_plot(axis, frame, group_key, value_key, color, multiplier=1.0):
    available = frame.loc[np.isfinite(frame[value_key]) & np.isfinite(frame[group_key])]
    if available.empty:
        _empty_panel(axis, "No finite successful observations")
        return []
    summary = available.groupby(group_key)[value_key].agg(["mean", "std", "count"]).sort_index()
    x = summary.index.to_numpy(dtype=float)
    mean = summary["mean"].to_numpy() * multiplier
    axis.plot(x, mean, marker="o", markersize=5, color=color, linewidth=1.4)
    has_sd = summary["count"].to_numpy() > 1
    if has_sd.any():
        axis.errorbar(x[has_sd], mean[has_sd], yerr=summary["std"].to_numpy()[has_sd] * abs(multiplier),
                      fmt="none", color=color, capsize=4, elinewidth=1.1)
    axis.set_xticks(x)
    count_text = ", ".join(f"{value:g}: n={int(count)}" for value, count in zip(x, summary["count"]))
    axis.text(0, -0.24, count_text, transform=axis.transAxes, color=MUTED, fontsize=8)
    return list(summary.index)


def plot_study(
    frame: pd.DataFrame,
    outpath: str | Path,
    title: str = "Exploratory pilot",
) -> Path:
    """Plot available run means/SDs and correctly paired short-minus-long contrasts.

    Failed rows stay visible as a count in the figure footer. Incomplete pairs
    are not paired by row order. No significance label or hypothesis verdict is
    generated. The input is the per-run frame returned by run_study.
    """
    _required(frame, ("window", "exposure", "realized_volatility", "hedge_turnover"))
    data = frame.copy()
    for column in ("window", "exposure", "realized_volatility", "hedge_turnover"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    if {"replication", "seed"}.issubset(data.columns) and data.duplicated(["exposure", "window", "replication", "seed"]).any():
        raise ValueError("Duplicate study rows would inflate the plotted replication counts.")
    good_mask = data["status"].eq("ok") if "status" in data else pd.Series(True, index=data.index)
    failures = int((~good_mask).sum())
    good = data.loc[good_mask].copy()
    finite_metadata = np.isfinite(good["window"]) & np.isfinite(good["exposure"])
    invalid_metadata = int((~finite_metadata).sum())
    good = good.loc[finite_metadata]
    baseline = good.loc[np.isclose(good["exposure"], 1.0, rtol=0, atol=1e-12)]
    pairs = pd.DataFrame()
    missing_pair_rows = 0
    if {"replication", "seed"}.issubset(good.columns):
        short = good.loc[good["window"].eq(10) & np.isfinite(good["realized_volatility"])]
        long = good.loc[good["window"].eq(120) & np.isfinite(good["realized_volatility"])]
        pairs = short.merge(long, on=["exposure", "replication", "seed"], suffixes=("_short", "_long"), validate="one_to_one")
        pairs["volatility_difference"] = pairs["realized_volatility_short"] - pairs["realized_volatility_long"]
        missing_pair_rows = len(short) + len(long) - 2 * len(pairs)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(12, 8.6))
        grid = fig.add_gridspec(2, 2, left=0.10, right=0.96, top=0.85, bottom=0.17, hspace=0.73, wspace=0.30)
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
        fig.suptitle(title, x=0.10, y=0.97, ha="left", fontsize=17, fontweight="bold")
        fig.text(0.10, 0.915, "Available-run summaries  |  Descriptive error bars; no confirmatory verdict", color=MUTED)
        axes[0].set_title("A  Realized market volatility at exposure = 1", loc="left", pad=12)
        _mean_sd_plot(axes[0], baseline, "window", "realized_volatility", BLUE)
        axes[0].set_xlabel("Volatility window (trading days)")
        axes[0].set_ylabel("Annualized volatility")
        axes[0].yaxis.set_major_formatter(PercentFormatter(1))
        axes[1].set_title("B  Hedging turnover at exposure = 1", loc="left", pad=12)
        _mean_sd_plot(axes[1], baseline, "window", "hedge_turnover", TEAL)
        axes[1].set_xlabel("Volatility window (trading days)")
        axes[1].set_ylabel("Normalized daily turnover")
        axes[2].set_title("C  Paired volatility difference: 10-day minus 120-day window", loc="left", pad=12)
        if not pairs.empty:
            _mean_sd_plot(axes[2], pairs, "exposure", "volatility_difference", RUST, multiplier=100)
            axes[2].axhline(0, color=MUTED, linewidth=0.8, linestyle="--")
            axes[2].set_xlabel("Dealer option exposure multiplier")
            axes[2].set_ylabel("Volatility difference\n(percentage points)")
            formatter = ScalarFormatter(useOffset=False, useMathText=True)
            formatter.set_powerlimits((-3, 4))
            axes[2].yaxis.set_major_formatter(formatter)
        else:
            _empty_panel(axes[2], "No complete 10-day / 120-day pairs with matching replication and seed")
        for axis in axes:
            _style_axis(axis)
        invalid_metrics = int((~np.isfinite(good[["realized_volatility", "hedge_turnover"]]).all(axis=1)).sum())
        fig.text(0.10, 0.067, "Points: means. Error bars: +/- 1 sample SD across runs (or paired differences); omitted for n=1.", color=MUTED, fontsize=9)
        fig.text(0.10, 0.037,
                 f"Rows: {len(data)} total; {failures} failed; {invalid_metadata} invalid metadata; {invalid_metrics} incomplete metrics. "
                 f"Unmatched short/long rows: {missing_pair_rows}.", color=MUTED, fontsize=8)
        return _save(fig, outpath)


def plot_calibration_comparison(report: Mapping, outpath: str | Path) -> Path:
    """Show all four moments, including the raw-return ACF excluded from fitting.

    Real intervals are the recorded block-bootstrap intervals. Model intervals
    are the 2.5/97.5 percentiles of individual finalist runs, not confidence
    intervals of the simulated mean. A passed partial gate is not displayed as
    an overall validation verdict.
    """
    specifications = (
        ("realized_volatility", "A  Annualized volatility", "Annualized volatility"),
        ("excess_kurtosis", "B  Excess kurtosis", "Fisher excess kurtosis"),
        ("abs_acf_1_5", "C  Absolute-return ACF, lags 1-5", "Mean autocorrelation"),
        ("return_acf_1", "D  Return ACF, lag 1 (not fitted)", "Autocorrelation"),
    )
    targets = report.get("target_moments", {})
    if any(key not in targets or not np.isfinite(float(targets[key])) for key, _, _ in specifications):
        raise ValueError("Calibration comparison requires four finite target moments.")
    candidate_id = report.get("best_candidate_id")
    candidates = [item for item in report.get("finalists", []) if item.get("candidate_id") == candidate_id]
    selected = candidates[0] if candidates else None
    runs = [item["metrics"] for item in selected["runs"] if item.get("valid")] if selected else []
    empirical_intervals = report.get("target_uncertainty", {}).get("intervals", {})
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(11.5, 8))
        fig.subplots_adjust(left=0.11, right=0.96, top=0.84, bottom=0.15, hspace=0.43, wspace=0.33)
        fig.suptitle("Calibration fit: real targets versus simulated moments", x=0.11, y=0.97, ha="left", fontsize=16, fontweight="bold")
        fig.text(0.11, 0.914, f"Selected candidate: {candidate_id}  |  {len(runs)} available finalist runs  |  Calibration, not independent validation", color=MUTED)
        for axis, (key, title, label) in zip(axes.ravel(), specifications):
            observed = float(targets[key])
            simulated = np.asarray([item[key] for item in runs], dtype=float)
            simulated = simulated[np.isfinite(simulated)]
            axis.bar(0, observed, width=0.48, color=BLUE, alpha=0.85)
            real_interval = empirical_intervals.get(key)
            if real_interval is not None and np.all(np.isfinite(real_interval)):
                low, high = map(float, real_interval)
                axis.vlines(0, low, high, color=INK, linewidth=1.3, zorder=4)
                axis.hlines([low, high], -0.07, 0.07, color=INK, linewidth=1.3, zorder=4)
            if simulated.size:
                model_mean = float(simulated.mean())
                axis.bar(1, model_mean, width=0.48, color=TEAL, alpha=0.85)
                if simulated.size >= 2:
                    low, high = np.quantile(simulated, [0.025, 0.975])
                    axis.vlines(1, low, high, color=INK, linewidth=1.3, zorder=4)
                    axis.hlines([low, high], 0.93, 1.07, color=INK, linewidth=1.3, zorder=4)
                axis.text(0.5, 0.97, f"Real: {observed:.4g}\nModel mean: {model_mean:.4g}",
                          transform=axis.transAxes, ha="center", va="top", color=MUTED, fontsize=9,
                          bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2})
            else:
                axis.text(1, 0.5, "No valid finalist", ha="center", transform=axis.get_xaxis_transform(), color=MUTED)
            axis.set_xticks([0, 1], ["Real train", "Model"])
            axis.set_xlim(-0.55, 1.55)
            axis.axhline(0, color=MUTED, linewidth=0.7)
            axis.set_title(title, loc="left", pad=10)
            axis.set_ylabel(label)
            if key == "realized_volatility":
                axis.yaxis.set_major_formatter(PercentFormatter(1))
            _style_axis(axis)
        fig.text(0.11, 0.065, "Real intervals: 95% block bootstrap. Model intervals: 95% range of individual runs; bars show means.", color=MUTED, fontsize=9)
        fig.text(0.11, 0.035, "A partial calibration gate does not establish overall validity. Check distribution tails and return dependence.", color=MUTED, fontsize=9)
        return _save(fig, outpath)
