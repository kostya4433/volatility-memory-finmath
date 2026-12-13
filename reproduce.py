"""Verify the frozen inputs and simulation output, or rerun the analysis."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
SCRIPTS = (
    "01_data", "02_fit_pdv", "03_calibrate", "04_experiments", "05_analyze",
    "07_theory", "09_mechanism", "06_figures", "08_report_numbers",
    "10_attribution", "11_pdv_shift", "12_report_checks", "13_robustness",
)


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_inputs():
    manifest = json.loads((DATA / "metadata.json").read_text(encoding="utf-8"))
    require(set(manifest["series"]) == {"SP500", "VIXCLS"}, "Both indices are required.")
    for name, info in manifest["series"].items():
        digest = hashlib.sha256((DATA / info["file"]).read_bytes()).hexdigest()
        require(digest == info["sha256"], f"Checksum mismatch: {info['file']}")
        print(f"{name}: verified {digest[:12]}", flush=True)


def check_run_table(name, index, expected):
    df = pd.read_csv(RESULTS / f"runs_{name}.csv")
    require(len(df) == expected, f"Unexpected row count in {name}")
    require(not df.duplicated(index).any(), f"Duplicate observations in {name}")
    require(df.failed.eq(0).all(), f"Failed replications in {name}")
    require(np.isfinite(df.vol.to_numpy()).all(), f"Nonfinite volatility in {name}")
    return df


def check_extensions(vol):
    summary = load("robustness")
    branches = pd.read_csv(RESULTS / "branch.csv", index_col="seed")
    np.testing.assert_array_equal(branches.index, vol.index)
    np.testing.assert_allclose(branches[["SHORT","LONG"]], vol[["SHORT","LONG"]])
    d0 = vol.SHORT - vol.LONG
    d1 = branches.SHORT_alternative - branches.LONG_alternative
    for key, d in (("D1_original", d0), ("D1_alternative", d1), ("change", d1-d0)):
        np.testing.assert_allclose(branches[key], d, rtol=0, atol=1e-10)
        cell = summary["branch"][key]
        ci = stats.ttest_1samp(d, 0).confidence_interval()
        np.testing.assert_allclose([d.mean(), *ci], [cell["mean"], cell["low"], cell["high"]])
        require(cell["positive"] == int((d > 1e-10).sum()) and
                cell["ties"] == int((d.abs() <= 1e-10).sum()), "Wrong branch counts")
    events = pd.read_csv(RESULTS / "events.csv")
    with np.load(RESULTS / "returns_main.npz", allow_pickle=False) as archive:
        paths = archive["SHORT"].astype(float)
        windows = np.lib.stride_tricks.sliding_window_view(paths, 12, axis=1)
        mask = (np.abs(windows[:, :, 0]) > .03) & (np.abs(windows[:, :, 1:11]) < .015).all(axis=2)
        i, j = np.nonzero(mask)
        np.testing.assert_array_equal(events.seed, archive["seeds"][i])
        np.testing.assert_array_equal(events.exit_day, j+12)
        np.testing.assert_allclose(events.return_exit_pct, 100*paths[i, j+11])
        require(len(events) == summary["events"]["count"], "Event count mismatch")
        for arm in ("SHORT", "LONG"):
            loss = -100 * archive[arm].astype(float)
            worst = np.partition(loss, -50, axis=1)[:, -50:].mean()
            np.testing.assert_allclose(worst, summary["worst50"][arm])
    bounds = pd.read_csv(RESULTS/"bounds.csv").set_index(["target", "bound"])
    require(len(bounds)==6 and bounds.index.is_unique, "Six distinct kernel fits expected")
    for row in summary["estimation"]["fits"]:
        entry = bounds.loc[(row["target"], row["bound"])]
        np.testing.assert_allclose([entry.alpha1, entry.r2_test], [row["alpha1"], row["r2_test"]])
    fit = load("pdv_fit")
    for label, target in (("VIX", "vix"), ("RV", "rv")):
        np.testing.assert_allclose(bounds.loc[(label,6), "r2_test"], fit[target]["r2_test"], atol=1e-5)
    series = pd.read_csv(RESULTS / "pdv_series.csv", index_col=0, parse_dates=True)
    y = series.vix.loc["2023":].dropna()
    lag = series.vix.shift(1).reindex(y.index)
    r2 = 1 - ((y-lag)**2).sum()/((y-y.mean())**2).sum()
    np.testing.assert_allclose(r2, summary["estimation"]["lag_r2"], atol=1e-6)
    print(f"Checked {len(branches)} equilibrium pairs, {len(events)} events and {len(bounds)} kernel fits.")


def check_results():
    analysis = load("analysis")
    calibration, theory = load("calibration"), load("theory")
    target = load("data_summary")["sigma_star"]
    np.testing.assert_allclose(calibration["target_vol"], 100 * target)
    require(abs(calibration["model_vol"] - 100 * target) < 0.005,
            "The fixed-input calibration missed its stopping tolerance")
    np.testing.assert_allclose(theory["g_crit_baseline"], target * np.sqrt(63/252 * 2 * np.pi))
    np.testing.assert_allclose(calibration["g"], 0.4 * theory["g_crit_baseline"])
    for cell in theory["constant_vol_market"].values():
        np.testing.assert_allclose(cell["vol"]["SHORT"] - cell["vol"]["LONG"], cell["d1"])
    main = check_run_table("main", ["seed", "arm"], 1200)
    for name, factor, n in (
        ("book", "book", 2400), ("window", "window", 600),
        ("leland", "cost_bp", 1000), ("mixed", "share_short", 500),
    ):
        frame = check_run_table(name, ["seed", "arm", factor], n)
        require(frame.groupby([factor, "arm"]).size().eq(100).all(),
                f"Expected 100 runs per cell in {name}")
        if name == "leland":
            # Q = g * market depth. Turnover is in percent of Q * initial spot.
            notional = calibration["g"] * 1000 * 100
            traded = frame.turnover / 100 * notional * 2000
            np.testing.assert_allclose(frame.fees, traded * frame.cost_bp / 20000,
                                       rtol=1e-10, atol=1e-10)
            for (bp, arm), group in frame.groupby(["cost_bp", "arm"]):
                archived = analysis["leland"]["cells"][str(bp)]["fees"][arm]
                np.testing.assert_allclose(group.fees.mean(), archived, rtol=1e-10)
    vol = main.pivot(index="seed", columns="arm", values="vol").sort_index()
    turn = main.pivot(index="seed", columns="arm", values="turnover").sort_index()
    require(set(vol.columns) == {"NONE", "FIXED", "LONG", "SHORT", "PDV", "PDV-RV"},
            "Unexpected main arms")
    np.testing.assert_array_equal(vol.index, np.arange(1_000_000, 1_000_200))
    with np.load(RESULTS / "returns_main.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["seeds"], vol.index)
        for arm in vol.columns:
            paths = archive[arm.replace("-", "_")].astype(float)
            require(paths.shape == (200, 2000), f"Invalid paths in {arm}")
            # Only the stored return paths use float32. Tests use the full-precision CSV.
            np.testing.assert_allclose(paths.std(axis=1, ddof=1) * np.sqrt(252) * 100,
                                       vol[arm], rtol=2e-6)
        event = pd.read_csv(RESULTS / "window_event.csv")
        seed_row = int(np.flatnonzero(archive["seeds"] == 1_000_003)[0])
        path = archive["SHORT"][seed_row].astype(float)
        indices = event["day"].to_numpy(dtype=int) - 1
        np.testing.assert_allclose(path[indices] * 100, event["return_pct"], atol=1e-6)
        for days, field in ((10, "sigma_10_pct"), (120, "sigma_120_same_path_pct")):
            known = np.array([path[j-days:j].std(ddof=1) for j in indices])
            np.testing.assert_allclose(known * np.sqrt(252) * 100, event[field], atol=1e-5)
    diffs = {
        "H1": vol.SHORT - vol.LONG,
        "H2": turn.SHORT - turn.LONG,
        "H3": vol.PDV - vol.SHORT,
    }
    pvalues = []
    for key, d in diffs.items():
        cell = analysis["hypotheses"][key]
        np.testing.assert_allclose(cell["mean"], d.mean(), atol=1e-10)
        nonzero = d[d != 0].to_numpy()
        if key == "H2":
            i, j = np.triu_indices(len(nonzero))
            shift = float(np.median((nonzero[i] + nonzero[j]) / 2))
            np.testing.assert_allclose(shift, cell["wilcoxon"]["effect"], atol=1e-10)
            result = stats.wilcoxon(nonzero, alternative="two-sided", method="asymptotic")
        else:
            result = stats.ttest_1samp(d, 0)
            np.testing.assert_allclose(result.confidence_interval(), cell["t"]["ci"])
        pvalues.append(result.pvalue)
        np.testing.assert_allclose(result.pvalue, cell["p_primary"], rtol=1e-8, atol=0)
        same_sign = max((d > 0).sum(), (d < 0).sum())
        np.testing.assert_allclose(stats.binomtest(int(same_sign), len(nonzero), 0.5).pvalue,
                                   cell["sign"]["p"], atol=0, rtol=1e-8)
        print(f"{key}: mean {d.mean():+.5f} pp, {same_sign}/{len(d)} pairs in the same direction")
    # Check the step-down adjustment independently, including very small tails.
    order = np.argsort(pvalues)
    ranked = np.array(pvalues)[order] * np.arange(len(order), 0, -1)
    adjusted = np.minimum(1, np.maximum.accumulate(ranked))[np.argsort(order)]
    for key, value in zip(diffs, adjusted):
        cell = analysis["hypotheses"][key]
        np.testing.assert_allclose(value, cell["p_holm"], rtol=1e-8, atol=0)
        require(cell["reject"] == (value < analysis["alpha"]), f"Wrong decision for {key}")
    for item in load("mechanism")["arms"].values():
        total, news, rehedge, cross = (item[key]["mean"] for key in
                                       ("var_total", "var_news", "var_rehedge", "var_cov"))
        np.testing.assert_allclose(news + rehedge + cross, total, atol=1e-8, rtol=0)
    attribution = pd.read_csv(RESULTS / "attribution_calibrated.csv")
    shift = pd.read_csv(RESULTS / "pdv_shift.csv")
    for frame in (attribution, shift):
        require(len(frame) == 400 and not frame.duplicated(["seed", "arm"]).any(),
                "Expected two arms per seed for the additional checks")
    np.testing.assert_allclose(attribution.roll + attribution["update"] + attribution.cross_roll_update,
                               attribution.rehedge, atol=1e-8, rtol=0)
    by_arm = attribution.pivot(index="seed", columns="arm", values="volatility")
    for arm in ("SHORT", "LONG"):
        np.testing.assert_allclose(by_arm[arm], vol[arm], atol=1e-9, rtol=0)
    counter = shift.pivot(index="seed", columns="arm", values="vol")
    np.testing.assert_allclose(counter["PDV-RV"], vol["PDV-RV"], atol=1e-9, rtol=0)
    np.testing.assert_allclose((counter["PDV-RV+2"] - counter["PDV-RV"]).mean(),
                               load("pdv_shift")["estimates"]["vol"]["difference"], atol=1e-9)
    np.testing.assert_allclose((by_arm["SHORT"] - by_arm["LONG"]).mean(),
                               load("attribution_calibrated")["estimates"]["volatility"]["difference"],
                               atol=1e-9)
    check_extensions(vol)
    print("All checks passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Regenerate all computed results in place")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    parser.add_argument("--inputs-only", action="store_true", help="Only verify the input checksums")
    args = parser.parse_args()
    verify_inputs()
    if args.inputs_only:
        return
    env = dict(os.environ, VOLMEM_WORKERS=str(args.workers), PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               OMP_NUM_THREADS="1")
    def run(*cmd):
        print("+ python", *cmd, flush=True)
        subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, check=True)
    run("-m", "unittest", "discover", "-s", "tests")
    if args.rebuild:
        for step in SCRIPTS:
            extra = ["--workers", str(args.workers)] if step.startswith(("10_", "11_")) else []
            run(f"scripts/{step}.py", *extra)
    check_results()


if __name__ == "__main__":
    main()
