"""Exploratory checks for the price selection rule, event study, risk and PDV fits."""
from __future__ import annotations

import argparse
import unittest
import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS, ROOT, TRAIN_END, base_params, load_fred, main_arms, sp500_returns, write_json
from runner import run
from volmem import pdv

GENERATED = ROOT / "report" / "generated"


def contrast(d):
    ci = stats.ttest_1samp(d, 0).confidence_interval()
    return dict(mean=float(np.mean(d)), low=float(ci.low), high=float(ci.high),
                positive=int(np.sum(d > 1e-10)), ties=int(np.sum(np.abs(d) <= 1e-10)), n=len(d))


def branch_check(prices, reuse):
    filename = RESULTS / "branch.csv"
    if reuse:
        other = pd.read_csv(filename, index_col="seed")[["SHORT_alternative", "LONG_alternative"]]
    else:
        arms = main_arms(base_params().with_(branch_rule="external"))
        subset = {name: arms[name] for name in ("SHORT", "LONG")}
        rows, _ = run([(int(s), subset, {}, False) for s in prices.index], "alternative branch")
        if rows.failed.sum():
            raise ValueError("An alternative-branch run failed")
        other = rows.pivot(index="seed", columns="arm", values="vol").add_suffix("_alternative")
    if len(other) != len(prices) or not other.index.equals(prices.index):
        raise ValueError("Inconsistent branch samples")
    df = prices[["SHORT", "LONG"]].join(other)
    if not np.isfinite(df.to_numpy()).all():
        raise ValueError("Incomplete price branch outputs")
    df["D1_original"] = df.SHORT - df.LONG
    df["D1_alternative"] = df.SHORT_alternative - df.LONG_alternative
    change = df.D1_alternative - df.D1_original
    # CSV rounding can make two identical paths differ by a few floating-point ulps.
    df["change"] = change.mask(change.abs() <= 1e-10, 0.0)
    df.to_csv(filename)
    return {col: contrast(df[col]) for col in ("D1_original", "D1_alternative", "change")}


def estimates():
    returns = sp500_returns()
    dates = returns.index[249:]
    train = np.asarray(dates <= pd.Timestamp(TRAIN_END))
    vix = load_fred("vixcls_fred.csv", "vix").reindex(dates) / 100
    rv = np.sqrt(252*returns.pow(2).rolling(21).mean().shift(-21)).reindex(dates)
    rv.iloc[np.flatnonzero(train)[-21:]] = np.nan
    fits = []
    original = pdv.BOUNDS[0]
    try:
        for cap in (3., 6., 12.):
            pdv.BOUNDS[0] = (original[0], cap)
            for label, obs in (("VIX", vix), ("RV", rv)):
                fit, pred = pdv.fit_pdv(returns.to_numpy(), obs.to_numpy(), train)
                fits.append(dict(target=label, bound=cap, **fit))
                if cap == 6 and label == "RV":
                    te = ~train & np.isfinite(obs.to_numpy())
                    y = obs.to_numpy()[te]
                    offsets = [pdv.r_squared(y[k::21], pred[te][k::21]) for k in range(21)]
    finally:
        pdv.BOUNDS[0] = original
    pd.DataFrame(fits).to_csv(RESULTS / "bounds.csv", index=False)
    lag = vix.shift(1)
    valid = ~train & vix.notna() & lag.notna()
    return dict(fits=fits, lag_n=int(valid.sum()),
                lag_r2=pdv.r_squared(vix[valid].to_numpy(), lag[valid].to_numpy()),
                lag_rmse=100*np.sqrt(((vix[valid]-lag[valid])**2).mean()),
                offsets=offsets)


def window_events(paths, seeds):
    # A shock, ten small returns, and the next auction. No need for a plotting margin.
    w = np.lib.stride_tricks.sliding_window_view(paths, 12, axis=1)
    mask = (np.abs(w[:, :, 0]) > .03) & (np.abs(w[:, :, 1:11]).max(axis=2) < .015)
    i, j = np.where(mask)
    blocks = w[mask]
    annual = np.sqrt(252) * 100
    before = np.maximum(1, annual*blocks[:, :10].std(axis=1, ddof=1))
    after = np.maximum(1, annual*blocks[:, 1:11].std(axis=1, ddof=1))
    df = pd.DataFrame({"seed": seeds[i], "entry_return_day": j+1, "exit_day": j+12,
                       "volatility_before_pct": before, "volatility_after_pct": after,
                       "drop_pp": before-after, "return_exit_pct": blocks[:, 11]*100})
    df.to_csv(RESULTS / "events.csv", index=False)
    example = pd.read_csv(RESULTS / "window_event.csv").set_index("day")
    case = df.loc[(df.seed == 1_000_003) &
                  (df.entry_return_day >= example.index.min()) &
                  (df.exit_day <= example.index.max())].iloc[0]
    np.testing.assert_allclose(case.volatility_after_pct,
                               example.loc[case.exit_day, "sigma_10_pct"], atol=1e-5)
    return dict(count=len(df), paths=int(df.seed.nunique()), median_drop=float(df.drop_pp.median()),
                positive=int((df.return_exit_pct > 0).sum()), negative=int((df.return_exit_pct < 0).sum()),
                example_drop=float(case.drop_pp), percentile=float(100*np.mean(after <= case.volatility_after_pct)))


def secondary(main):
    with np.load(RESULTS / "returns_main.npz", allow_pickle=False) as archive:
        events = window_events(archive["SHORT"].astype(float), archive["seeds"])
        worst = {a: -100*np.sort(archive[a].astype(float), axis=1)[:, :50].mean(axis=1)
                 for a in ("SHORT", "LONG")}
    tail = {a: float(arr.mean()) for a, arr in worst.items()}
    tail["gap"] = contrast(worst["SHORT"] - worst["LONG"])
    pooled = {}
    for a in ("SHORT", "LONG"):
        rows = main.loc[main.arm == a]
        days = np.rint(2000*(1-rows.share_calm)).astype(int)
        keep = days > 0
        pooled[a] = float(np.sqrt(np.average(rows.vol_storm[keep]**2, weights=days[keep])))
    mixed = pd.read_csv(RESULTS / "runs_mixed.csv").pivot(index="seed", columns="share_short", values="vol")
    prices = main.pivot(index="seed", columns="arm", values="vol")
    reverse = prices.loc[prices.SHORT < prices.LONG]
    if len(reverse) != 1:
        raise ValueError("The exception count changed. Review the discussion in Section 6.2.")
    example = dict(seed=int(reverse.index[0]), short=reverse.SHORT.iloc[0], long=reverse.LONG.iloc[0])
    return dict(events=events, worst50=tail, storm_gap=pooled["SHORT"]-pooled["LONG"],
                exception=example, mix15=float((mixed[.25]-mixed[0]).mean()),
                mix31=float((mixed[.50]-mixed[0]).mean()))


def export(summary):
    GENERATED.mkdir(parents=True, exist_ok=True)
    lines = []
    def put(key, value):
        lines.append(r"\expandafter\def\csname num@rob." + key + r"\endcsname{" + value + "}")
    def fmt(x):
        return r"\ensuremath{" + f"{x:+.3f}" + "}"
    def rows(name, alignment, header, body):
        content = [r"\begin{tabular}{" + alignment + "}", r"\toprule", header+r" \\", r"\midrule"]
        content += [" & ".join(row)+r" \\" for row in body]
        content += [r"\bottomrule", r"\end{tabular}"]
        (GENERATED / f"tab_{name}.tex").write_text("\n".join(content)+"\n", encoding="utf-8")
    b = summary["branch"]
    labels = {"D1_original": "Previous closing price", "D1_alternative": "Today's dealer-free price",
              "change": "Alternative minus baseline"}
    body = []
    for name, label in labels.items():
        cell = b[name]
        body.append([label, fmt(cell["mean"]), "["+fmt(cell["low"])+", "+fmt(cell["high"])+"]",
                     str(cell["positive"]) + " of " + str(cell["n"])])
    rows("auction", "lrrr", r"Selection reference & Mean, pp & Paired 95\% CI & Positive", body)
    put("alternative", f"{b['D1_alternative']['mean']:.2f}")
    put("change", f"{b['change']['mean']:.2f}")
    put("ties", str(b["change"]["ties"]))
    put("tests", str(unittest.defaultTestLoader.discover(str(ROOT / "tests")).countTestCases()))
    put("exception.seed", f"{summary['exception']['seed']:,}".replace(",",r"\,"))
    for arm in ("short", "long"):
        put("exception."+arm, f"{summary['exception'][arm]:.2f}")
    for key in ("mix15", "mix31"):
        put(key, f"{abs(summary[key]):.2f}")
    ev = summary["events"]
    for field in ("count", "positive", "negative", "paths"):
        put(field, f"{ev[field]:,}".replace(",",r"\,"))
    for field in ("percentile", "median_drop", "example_drop"):
        put(field, f"{ev[field]:.2f}")
    for arm in ("SHORT", "LONG"):
        put("tail."+arm, f"{summary['worst50'][arm]:.3f}")
    put("pool", f"{abs(summary['storm_gap']):.2f}")
    f = summary["estimation"]
    table = []
    for cap in (3,6,12):
        pair = [item for item in f["fits"] if item["bound"] == cap]
        table.append([str(cap)] + [f"{x['alpha1']:.2f}" for x in pair] +
                     [f"{x['r2_test']:.3f}" for x in pair])
    rows("caps", "rrrrr", r"Cap & $\alpha_1$, VIX & $\alpha_1$, RV & Test $R^2$, VIX & Test $R^2$, RV", table)
    put("lag", f"{f['lag_r2']:.3f}")
    put("rmse", f"{f['lag_rmse']:.2f}")
    put("offlow", fmt(min(f["offsets"])))
    put("offhigh", fmt(max(f["offsets"])))
    (GENERATED / "robustness.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-branch", action="store_true", help="Read stored alternative outcomes")
    args = parser.parse_args()
    main = pd.read_csv(RESULTS / "runs_main.csv")
    prices = main.pivot(index="seed", columns="arm", values="vol")
    branch = branch_check(prices, args.reuse_branch)
    summary = dict(branch=branch, estimation=estimates(), **secondary(main))
    write_json("robustness.json", summary)
    export(summary)
    print("Paired effect by branch convention", branch)
    print("Window events", summary["events"])


if __name__ == "__main__":
    main()
