import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import (FIGURES, PDV_LAGS, RESULTS, TRAIN_END, base_params, main_arms, read_json,
                    sp500_returns, split)
from volmem.estimators import tspl_weights
from volmem.market import exogenous, simulate
from volmem.metrics import acf

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"LONG": "#1e65a5", "SHORT": "#c75019", "PDV": "#00886d", "PDV-RV": "#7250aa",
       "FIXED": "#666666", "NONE": "#93999e", "DATA": INK}
NAME = {"NONE": "no dealers", "FIXED": r"fixed $\sigma$", "LONG": "long, $w=120$",
        "SHORT": "short, $w=10$", "PDV": "PDV", "PDV-RV": "PDV-RV"}

plt.rcParams.update({
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "font.family": "DejaVu Sans",
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 1.6, "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)


def interval(ax, y, cell, color, horizontal=True):
    lo, hi = cell["ci"]
    if horizontal:
        ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round")
        ax.plot(cell["mean"], y, "o", color=color, ms=5, mec="white", mew=0.8)
    else:
        ax.plot([y, y], [lo, hi], color=color, lw=2, solid_capstyle="round")
        ax.plot(y, cell["mean"], "o", color=color, ms=5, mec="white", mew=0.8)


def paired(ax, x, cell, color):
    ax.plot([x, x], cell["ci"], color=color, lw=2, solid_capstyle="round")
    ax.plot(x, cell["effect"], "o", color=color, ms=5, mec="white", mew=0.8)


def dot_rows(ax, an, key, rows, fmt, title):
    ypos = np.arange(len(rows))[::-1]
    for y, k in zip(ypos, rows):
        interval(ax, y, an[k][key], COL[k])
        ax.text(an[k][key]["ci"][1], y, "  " + format(an[k][key]["mean"], fmt), va="center", ha="left", color=INK)
    ax.set_yticks(ypos, [NAME[k] for k in rows])
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, fontweight="normal")
    ax.grid(axis="y", visible=False)
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + 0.26 * (hi - lo))


def fig_pdv():
    s = pd.read_csv(RESULTS / "pdv_series.csv", index_col=0, parse_dates=True)
    fit = read_json("pdv_fit.json")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.7, 1]})
    a = ax[0]
    a.plot(s.index, 100 * s["vix"], color=INK, lw=0.9, label="VIX")
    a.plot(s.index, 100 * s["pdv_vix"], color=COL["PDV"], lw=1.1, label="PDV, computed from S&P 500 returns")
    a.axvline(pd.Timestamp(TRAIN_END), color=MUTED, lw=0.8, ls="--")
    top = a.get_ylim()[1] * 0.97
    a.text(pd.Timestamp(TRAIN_END), top, " test", color=MUTED, va="top", ha="left")
    a.text(pd.Timestamp(TRAIN_END), top, "train ", color=MUTED, va="top", ha="right")
    a.set_ylabel("volatility, % a year")
    a.set_title("VIX and its path-dependent fit")
    a.set_ylim(top=a.get_ylim()[1] * 1.22)
    a.legend(loc="upper left", ncol=2, columnspacing=1.2)
    b = ax[1]
    wins = (5, 10, 21, 63, 120, 250)
    labels = [f"window {w}" for w in wins] + ["windows 10 + 120", "PDV"]
    vals = [fit["windows"][str(w)]["vix"]["r2_test"] for w in wins]
    vals += [fit["two_windows_vix"]["r2_test"], fit["vix"]["r2_test"]]
    cols = [COL["NONE"]] * 8
    cols[1], cols[4], cols[7] = COL["SHORT"], COL["LONG"], COL["PDV"]
    ypos = np.arange(len(vals))[::-1]
    b.barh(ypos, vals, color=cols, height=0.62)
    for y, v in zip(ypos, vals):
        b.text(max(v, 0.0) + 0.02, y, f"{v:.2f}", va="center", ha="left", color=INK)
    b.set_yticks(ypos, labels)
    b.axvline(0, color=MUTED, lw=0.8)
    b.set_xlim(min(vals) - 0.05, max(vals) + 0.2)
    b.set_xlabel("$R^2$ on the test sample")
    b.set_title("Explaining the VIX out of sample")
    b.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "fig01_pdv_fit")


def fig_kernels():
    fit = read_json("pdv_fit.json")["vix"]
    lags = np.arange(1, PDV_LAGS + 1)
    fig, ax = plt.subplots(figsize=(6.3, 3.05))
    for w, key in ((10, "SHORT"), (120, "LONG")):
        ax.plot(lags, np.minimum(lags / w, 1.0), color=COL[key], label=NAME[key])
    ax.plot(lags, np.cumsum(tspl_weights(fit["alpha2"], fit["delta2"], PDV_LAGS)), color=COL["PDV"],
            label="PDV, activity kernel $K_2$")
    ax.plot(lags, np.cumsum(tspl_weights(fit["alpha1"], fit["delta1"], PDV_LAGS)), color=COL["PDV"], ls="--",
            label="PDV, trend kernel $K_1$")
    rv = read_json("pdv_fit.json")["rv"]
    ax.plot(lags, np.cumsum(tspl_weights(rv["alpha2"], rv["delta2"], PDV_LAGS)),
            color=COL["PDV-RV"], ls=":", label=r"PDV-RV, activity kernel $K_2$")
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 10, 21, 63, 120, 250], ["1", "5", "10", "21", "63", "120", "250"])
    ax.minorticks_off()
    ax.set_xlabel("most recent $n$ trading days")
    ax.set_ylabel("cumulative weight")
    ax.set_title("How far back each estimator looks")
    ax.legend(loc="lower right", fontsize=7.6, labelspacing=0.32, borderpad=0.2, handlelength=1.6,
              frameon=True, edgecolor="white", facecolor="white", framealpha=0.93)
    fig.tight_layout()
    save(fig, "fig02_kernels")


def fig_history(seed=1_000_003):
    arms = main_arms(base_params())
    exo = exogenous(arms["NONE"], seed)
    res = {k: simulate(arms[k], seed, exo, full=True) for k in ("NONE", "LONG", "SHORT")}
    p = arms["NONE"]
    t = np.arange(p.burn + 1, p.burn + p.steps + 1)
    days = t - p.burn
    fig, ax = plt.subplots(4, 1, figsize=(7.2, 6.6), sharex=True)
    ax[0].plot(days, res["NONE"]["x"][t], color=MUTED, lw=1.0)
    ax[0].set_ylabel("optimist share")
    ax[0].set_title(f"Three markets with the same crowd and noise orders (seed {seed:,})")
    for k in ("NONE", "LONG", "SHORT"):
        ax[1].plot(days, np.exp(res[k]["logp"][t]), color=COL[k], lw=1.0, label=NAME[k])
    ax[1].set_ylabel("price")
    ax[1].legend(ncol=3, loc="upper left")
    for k in ("LONG", "SHORT"):
        ax[2].plot(days, 100 * res[k]["sigma_hat"][t, 0], color=COL[k], lw=1.0, label=NAME[k])
        ax[3].plot(days, res[k]["gain"][t], color=COL[k], lw=0.9, label=NAME[k])
    ax[2].set_ylabel(r"dealers' $\hat\sigma$, %")
    ax[2].set_ylim(top=ax[2].get_ylim()[1] * 1.18)
    ax[2].legend(ncol=2, loc="upper left")
    ax[3].axhline(1.0, color=MUTED, lw=0.8, ls="--")
    ax[3].set_ylabel("feedback gain $G_t$")
    ax[3].set_xlabel("day after burn-in")
    fig.tight_layout()
    save(fig, "fig03_history")


def acf_curve(r, lags, absolute=True):
    """Use the same Pearson correlations of overlapping slices as the validation table."""
    v = np.abs(r) if absolute else r
    return np.array([acf(v, lag) for lag in lags])


def fig_validation():
    r = sp500_returns()
    train, _ = split(r)
    npz = np.load(RESULTS / "returns_main.npz")
    n = len(train)
    lags = np.arange(1, 61)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]
    sim = np.array([acf_curve(x[:n].astype(float), lags) for x in npz["FIXED"]])
    a.fill_between(lags, np.quantile(sim, 0.025, axis=0), np.quantile(sim, 0.975, axis=0),
                   color=COL["NONE"], alpha=0.45, lw=0, label="model, 95% of runs")
    a.plot(lags, np.median(sim, axis=0), color=COL["FIXED"], label="model, median")
    a.plot(lags, acf_curve(train.values, lags), color=INK, lw=1.2, label="S&P 500, 2016-2022")
    a.axhline(0, color=MUTED, lw=0.8)
    a.set_xlabel("lag, days")
    a.set_ylabel("autocorrelation of $|r_t|$")
    a.set_title("Volatility clustering (not calibrated)")
    a.legend(loc="upper right")
    b = ax[1]
    z = np.linspace(0.5, 8, 200)

    def ccdf(x):
        s = np.abs((x - x.mean()) / x.std())
        return np.array([np.mean(s > q) for q in z])

    pooled = np.concatenate([(x[:n] - x[:n].mean()) / x[:n].std() for x in npz["FIXED"].astype(float)])
    b.plot(z, [np.mean(np.abs(pooled) > q) for q in z], color=COL["FIXED"], label="model, pooled runs")
    b.plot(z, ccdf(train.values), color=INK, lw=1.2, label="S&P 500, 2016-2022")
    b.plot(z, 2 * stats.norm.sf(z), color=COL["NONE"], ls="--", label="normal")
    b.set_yscale("log")
    b.set_ylim(1e-5, 1)
    b.set_xlabel("size of the move, standard deviations")
    b.set_ylabel("share of days with a larger move")
    b.set_title("Heavy tails (not calibrated)")
    b.legend(loc="upper right")
    fig.tight_layout()
    save(fig, "fig04_validation")


def fig_arms():
    an = read_json("analysis.json")["arms"]
    order = ["NONE", "FIXED", "LONG", "SHORT", "PDV", "PDV-RV"]
    panels = (("vol", "realised volatility $V$, % a year", order),
              ("turnover", "hedging turnover $U$, % of notional a day", order[1:]),
              ("es975", "ES 97.5% of the daily loss, %", order),
              ("kurtosis", "kurtosis of daily returns", order))
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.4))
    for a, (key, title, rows) in zip(ax.ravel(), panels):
        dot_rows(a, an, key, rows, ".2f", title)
    fig.suptitle("Arm means over 200 replications, with the 95% confidence interval of each mean", x=0.01,
                 ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig05_arms")


def fig_differences():
    df = pd.read_csv(RESULTS / "runs_main.csv")
    V = df.pivot(index="seed", columns="arm", values="vol")
    U = df.pivot(index="seed", columns="arm", values="turnover")
    diffs = ((r"H1: $V_{\rm short}-V_{\rm long}$, pp", (V["SHORT"] - V["LONG"]).values, COL["SHORT"]),
             (r"H2: $U_{\rm short}-U_{\rm long}$, pp/day", (U["SHORT"] - U["LONG"]).values, COL["SHORT"]),
             (r"H3: $V_{\rm PDV}-V_{\rm short}$, pp", (V["PDV"] - V["SHORT"]).values, COL["PDV"]))
    fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.2))
    for j, (title, d, c) in enumerate(diffs):
        a = ax[0, j]
        a.hist(d, bins=28, color=c, alpha=0.85, edgecolor="white", linewidth=0.5)
        a.axvline(0, color=INK, lw=0.9)
        a.axvline(d.mean(), color=INK, lw=0.9, ls="--")
        a.set_title(title, fontweight="normal")
        a.set_ylabel("replications" if j == 0 else "")
        b = ax[1, j]
        (osm, osr), (slope, inter, _) = stats.probplot(d, dist="norm")
        b.plot(osm, osr, "o", ms=2.6, color=c, mec="none")
        b.plot(osm, slope * osm + inter, color=INK, lw=0.9)
        b.set_xlabel("normal quantile")
        b.set_ylabel("ordered difference" if j == 0 else "")
    fig.suptitle("Paired differences across 200 seeds: distribution (top) and normal Q-Q plot (bottom)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig06_differences")


def fig_book():
    an = read_json("analysis.json")["book"]
    us = sorted(an["cells"], key=float)
    x = np.array([float(u) for u in us])
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    a = ax[0]
    for k in ("FIXED", "LONG", "SHORT"):
        m = [an["cells"][u]["vol"][k]["mean"] for u in us]
        a.plot(x, m, "-o", color=COL[k], ms=4, mec="white", mew=0.7, label=NAME[k])
    none = np.mean([an["cells"][u]["vol"]["NONE"]["mean"] for u in us])
    a.plot(x, none / (1 - x), color=INK, lw=0.9, ls=":", label="no dealers $\\times\\,1/(1-u)$")
    a.set_xlabel("book size $u=g/g_{\\rm crit}$")
    a.set_ylabel("realised volatility $V$, % a year")
    a.set_title("Volatility against the dealers' book")
    a.legend(loc="upper left")
    b = ax[1]
    b.axhline(0, color=INK, lw=0.9)
    for xi, u in zip(x, us):
        t = an["cells"][u]["D1"]["t"]
        paired(b, xi, t, COL["SHORT"])
        b.text(xi, t["ci"][1], f"{t['effect']:+.2f}", ha="center", va="bottom", color=INK)
    b.set_ylim(top=b.get_ylim()[1] * 1.08)
    b.set_xlabel("book size $u=g/g_{\\rm crit}$")
    b.set_ylabel(r"$D_1=V_{\rm short}-V_{\rm long}$, points")
    b.set_title("The memory effect at each book size")
    fig.tight_layout()
    save(fig, "fig07_book")


def fig_window():
    an = read_json("analysis.json")["window"]["cells"]
    ws = sorted(an, key=int)
    x = np.array([int(w) for w in ws])
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for a, key, lab in zip(ax, ("vol", "turnover", "kurtosis"),
                           ("realised volatility $V$, %", "hedging turnover $U$, % a day", "kurtosis")):
        a.plot(x, [an[w][key]["mean"] for w in ws], color=MUTED, lw=1.0)
        for xi, w in zip(x, ws):
            c = COL["SHORT"] if xi == 10 else COL["LONG"] if xi == 120 else MUTED
            interval(a, xi, an[w][key], c, horizontal=False)
        a.set_xscale("log")
        a.set_xticks(x, [str(v) for v in x])
        a.minorticks_off()
        a.set_xlabel("window $w$, days")
        a.set_title(lab, fontweight="normal")
    fig.suptitle("Sensitivity to the length of the window (100 seeds per value, 95% intervals of the means)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig08_window")


def fig_regimes():
    an = read_json("analysis.json")["arms"]
    order = ["NONE", "FIXED", "LONG", "SHORT", "PDV"]
    panels = (("vol_calm", "RMS return on calm days, % a year", order, ".1f"),
              ("vol_storm", "RMS return on storm days, % a year", order, ".1f"),
              ("sigma_hat_calm", r"dealers' $\hat\sigma$ on calm days, %", order[1:], ".1f"),
              ("gain_calm", "feedback gain $G$ on calm days", order[1:], ".2f"))
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.3))
    for a, (key, title, rows, fmt) in zip(ax.ravel(), panels):
        dot_rows(a, an, key, rows, fmt, title)
    fig.suptitle("Calm days (crowd at an extreme) against storm days (crowd in transit)", x=0.01, ha="left",
                 fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig09_regimes")


def fig_leland_mixed():
    an = read_json("analysis.json")
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8))
    cells = an["leland"]["cells"]
    ks = sorted(cells, key=int)
    # Keep the unequal 10, 10, 30 and 50 bp intervals on a linear cost axis.
    x = np.asarray(ks, dtype=float)
    a = ax[0]
    for k in ("LONG", "SHORT"):
        a.plot(x, [cells[c]["vs_zero"][k]["effect"] for c in ks], "-", color=COL[k], lw=1.0, label=NAME[k])
        for xi, c in zip(x[1:], ks[1:]):
            paired(a, xi, cells[c]["vs_zero"][k], COL[k])
    a.axhline(0, color=INK, lw=0.8)
    a.set_xticks(x, ks)
    a.set_xlabel("round-trip cost $k$, bp")
    a.set_title("$V(k)-V(0)$, pp", fontweight="normal")
    a.legend(loc="lower left")
    b = ax[1]
    b.plot(x, [cells[c]["D1"]["effect"] for c in ks], "-", color=COL["SHORT"], lw=1.0)
    for xi, c in zip(x, ks):
        paired(b, xi, cells[c]["D1"], COL["SHORT"])
    b.axhline(0, color=INK, lw=0.8)
    b.set_xticks(x, ks)
    b.set_xlabel("round-trip cost $k$, bp")
    b.set_title(r"$D_1=V_{\rm short}-V_{\rm long}$, pp", fontweight="normal")
    c3 = ax[2]
    cells = an["mixed"]["cells"]
    ss = sorted(cells, key=float)
    xs = np.array([float(v) for v in ss])
    c3.plot(xs, [0.0] + [cells[v]["vs_all_long"]["effect"] for v in ss[1:]], "-", color=MUTED, lw=1.0)
    c3.plot(0.0, 0.0, "o", color=COL["LONG"], ms=5, mec="white", mew=0.8)
    for xi, v in zip(xs[1:], ss[1:]):
        paired(c3, xi, cells[v]["vs_all_long"], COL["SHORT"] if xi == 1 else MUTED)
    c3.axhline(0, color=INK, lw=0.8)
    c3.set_xticks(xs, [f"{int(100 * v)}%" for v in xs])
    c3.set_xlabel("target share using 10 days")
    c3.set_title(r"$V-V(\mathrm{all\ long})$, pp", fontweight="normal")
    fig.suptitle("Market volatility under trading costs and mixed dealer rules",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig10_leland_mixed")


def fig_pnl():
    an = read_json("analysis.json")["arms"]
    order = ["FIXED", "LONG", "SHORT", "PDV", "PDV-RV"]
    panels = (("iv_minus_rv", "volatility sold minus\nvolatility realised, points"),
              ("pnl_mean", "mean hedged profit\nper call, % of spot"),
              ("pnl_sd", "s.d. of hedged profit\nper call, % of spot"))
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
    ypos = np.arange(len(order))[::-1]
    for a, (key, title) in zip(ax, panels):
        for y, k in zip(ypos, order):
            interval(a, y, an[k][key], COL[k])
        if key != "pnl_sd":
            a.axvline(0, color=INK, lw=0.8)
        a.set_title(title, fontweight="normal")
        a.grid(axis="y", visible=False)
    ax[0].set_yticks(ypos, [NAME[k] for k in order])
    fig.suptitle("The dealers' own account under each estimator (200 replications, 95% intervals of the means)",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig11_dealer_pnl")


def fig_mechanism():
    me = read_json("mechanism.json")["arms"]
    order = ["FIXED", "LONG", "SHORT", "PDV", "PDV-RV"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    dot_rows(ax[0], me, "var_rehedge", order, ".1f", r"Re-hedging, $kE[B^2]$ (annualised pp$^2$)")
    dot_rows(ax[1], me, "amp_rms", order, ".3f", "RMS amplification of the day's orders")
    fig.suptitle("Re-hedging with external orders held fixed and the response to new orders",
                 x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.tight_layout()
    save(fig, "fig12_mechanism")


if __name__ == "__main__":
    for f in (fig_pdv, fig_kernels, fig_history, fig_validation, fig_arms, fig_differences, fig_book,
              fig_window, fig_regimes, fig_leland_mixed, fig_pnl, fig_mechanism):
        f()
        print("done", f.__name__, flush=True)
