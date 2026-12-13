import numpy as np
import pandas as pd

from common import RESULTS, read_json, sp500_returns, split, write_json
from volmem import stats as st
from volmem.metrics import stylized_facts

ALPHA = 0.05
FACTS = ("vol", "kurtosis", "acf_r_1", "acf_abs_1", "acf_abs_5", "acf_abs_20", "leverage")
DESCRIBE = ("vol", "kurtosis", "es975", "var99", "max_abs_r", "acf_r_1", "acf_abs_5", "turnover",
            "gain_mean", "gain_p99", "gain_max", "multi_root_days", "vol_calm", "vol_storm",
            "sigma_hat_mean", "sigma_hat_sd", "sigma_hat_calm", "sigma_hat_storm", "gain_calm", "gain_storm",
            "share_calm", "pnl_mean", "pnl_sd", "iv_minus_rv",
            "wealth_dealer", "wealth_noise", "wealth_crowd", "wealth_fundamentalist")


def wide(df, col, index="seed", arm="arm"):
    return df.pivot(index=index, columns=arm, values=col)


def mean_ci(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    t = st.paired_t(v)
    return {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "ci": t["ci"], "n": int(len(v)),
            "median": float(np.median(v))}


def full_test(d, primary):
    out = {"primary": primary, "t": st.paired_t(d), "wilcoxon": st.wilcoxon_signed(d),
           "sign": st.sign_test(d), "bootstrap_ci_mean": st.bootstrap_ci(d),
           "shapiro": st.shapiro(d), "share_positive": float(np.mean(d > 0)),
           "mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1))}
    out["p_primary"] = out["t"]["p"] if primary == "t" else out["wilcoxon"]["p"]
    return out


def facts_on(returns, n):
    rows = [stylized_facts(r[:n].astype(float)) for r in returns]
    df = pd.DataFrame(rows)
    return {k: {"median": float(df[k].median()), "mean": float(df[k].mean()),
                "lo": float(df[k].quantile(0.025)), "hi": float(df[k].quantile(0.975))} for k in FACTS}


def heston_paths(n_paths, n_days, sigma, seed, kappa=2.0, xi=0.3, rho=-0.7, sub=20):
    rng = np.random.default_rng(seed)
    theta = sigma ** 2
    dt = 1.0 / 252 / sub
    v = np.full(n_paths, theta)
    out = np.zeros((n_paths, n_days))
    for d in range(n_days):
        acc = np.zeros(n_paths)
        for _ in range(sub):
            z1 = rng.standard_normal(n_paths)
            z2 = rho * z1 + np.sqrt(1 - rho ** 2) * rng.standard_normal(n_paths)
            vp = np.maximum(v, 0.0)
            acc += -0.5 * vp * dt + np.sqrt(vp * dt) * z1
            v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp * dt) * z2
        out[:, d] = acc
    return out


def analyse_main(out):
    df = pd.read_csv(RESULTS / "runs_main.csv")
    out["failures_main"] = int(df["failed"].sum())
    out["n_main"] = int(df["seed"].nunique())
    out["max_imbalance"] = float(df["imbalance"].max())
    arms = list(df["arm"].unique())
    out["arms"] = {a: {c: mean_ci(df.loc[df.arm == a, c].dropna()) for c in DESCRIBE} for a in arms}

    V, U = wide(df, "vol"), wide(df, "turnover")
    d1 = (V["SHORT"] - V["LONG"]).values
    d2 = (U["SHORT"] - U["LONG"]).values
    d3 = (V["PDV"] - V["SHORT"]).values
    h = {"H1": full_test(d1, "t"), "H2": full_test(d2, "wilcoxon"), "H3": full_test(d3, "t")}
    adj, rej = st.holm([h[k]["p_primary"] for k in ("H1", "H2", "H3")], ALPHA)
    for k, a, r in zip(("H1", "H2", "H3"), adj, rej):
        h[k]["p_holm"] = float(a)
        h[k]["reject"] = bool(r)
    h["H1"]["relative_pct"] = float(100 * d1.mean() / V["LONG"].mean())
    h["H2"]["relative_pct"] = float(100 * d2.mean() / U["LONG"].mean())
    h["H3"]["relative_pct"] = float(100 * d3.mean() / V["SHORT"].mean())
    out["hypotheses"] = h

    sec = {}
    pairs = {"SHORT-LONG": ("SHORT", "LONG"), "PDV-SHORT": ("PDV", "SHORT"), "PDV-LONG": ("PDV", "LONG"),
             "PDVRV-SHORT": ("PDV-RV", "SHORT"), "PDVRV-LONG": ("PDV-RV", "LONG"), "PDV-PDVRV": ("PDV", "PDV-RV"),
             "SHORT-FIXED": ("SHORT", "FIXED"), "LONG-FIXED": ("LONG", "FIXED"), "PDV-FIXED": ("PDV", "FIXED")}
    for name, (a, b) in pairs.items():
        sec[name] = {}
        for c in ("vol", "kurtosis", "es975", "var99", "max_abs_r", "acf_abs_5", "acf_r_1", "turnover",
                  "vol_calm", "vol_storm", "gain_mean", "gain_calm", "gain_storm", "sigma_hat_mean",
                  "sigma_hat_sd", "sigma_hat_calm", "sigma_hat_storm",
                  "pnl_mean", "pnl_sd", "iv_minus_rv", "multi_root_days"):
            W = wide(df, c)
            d = (W[a] - W[b]).dropna().values
            t = st.paired_t(d)
            sec[name][c] = {"mean": t["effect"], "ci": t["ci"], "p": t["p"], "dz": t["dz"],
                            "share_positive": float(np.mean(d > 0))}
    out["secondary"] = sec

    ratio = (V["FIXED"] / V["NONE"]).values
    out["dealer_effect"] = {"ratio_fixed_over_none": mean_ci(ratio),
                            "diff_fixed_minus_none": st.paired_t((V["FIXED"] - V["NONE"]).values)}
    for a in ("SHORT", "LONG", "PDV", "PDV-RV"):
        out["dealer_effect"][f"ratio_{a}_over_none"] = mean_ci((V[a] / V["NONE"]).values)

    r = sp500_returns()
    train, test = split(r)
    npz = np.load(RESULTS / "returns_main.npz")
    n = len(train)
    val = {"n": n, "data_train": {k: stylized_facts(train.values)[k] for k in FACTS},
           "data_test": {k: stylized_facts(test.values)[k] for k in FACTS}}
    for key in npz.files:
        if key != "seeds":
            val[key] = facts_on(npz[key], n)
    sig = read_json("data_summary.json")["sigma_star"]
    rng = np.random.default_rng(777)
    val["GAUSS"] = facts_on(rng.normal(0, sig / np.sqrt(252), (200, n)), n)
    val["HESTON"] = facts_on(heston_paths(200, n, sig, 778), n)
    out["validation"] = val


def analyse_book(out):
    df = pd.read_csv(RESULTS / "runs_book.csv")
    out["failures_book"] = int(df["failed"].sum())
    res, xs, ys = {}, [], []
    for u, g in df.groupby("book"):
        V, K, E, U = wide(g, "vol"), wide(g, "kurtosis"), wide(g, "es975"), wide(g, "turnover")
        d = (V["SHORT"] - V["LONG"]).values
        xs += [u] * len(d)
        ys += list(d)
        res[f"{u:.1f}"] = {
            "D1": full_test(d, "t"),
            "relative_pct": float(100 * d.mean() / V["LONG"].mean()),
            "vol": {a: mean_ci(V[a].values) for a in V.columns},
            "ratio_fixed_over_none": mean_ci((V["FIXED"] / V["NONE"]).values),
            "d_kurtosis": st.paired_t((K["SHORT"] - K["LONG"]).values),
            "d_es975": st.paired_t((E["SHORT"] - E["LONG"]).values),
            "d_turnover": st.paired_t((U["SHORT"] - U["LONG"]).values),
            "gain_mean": {a: float(g.loc[g.arm == a, "gain_mean"].mean()) for a in ("FIXED", "SHORT", "LONG")},
            "multi_root_days": {a: float(g.loc[g.arm == a, "multi_root_days"].mean()) for a in ("FIXED", "SHORT", "LONG")},
        }
    out["book"] = {"cells": res, "ols": st.ols_hc3(xs, ys), "spearman": st.spearman(xs, ys)}


def analyse_window(out):
    df = pd.read_csv(RESULTS / "runs_window.csv")
    out["failures_window"] = int(df["failed"].sum())
    groups = [g["vol"].values for _, g in df.groupby("window")]
    cells = {str(int(w)): {c: mean_ci(g[c].values) for c in ("vol", "turnover", "kurtosis", "es975", "vol_calm",
                                                              "vol_storm", "sigma_hat_sd", "pnl_sd", "acf_abs_5")}
             for w, g in df.groupby("window")}
    out["window"] = {"cells": cells, "kruskal_vol": st.kruskal(groups),
                     "spearman_vol": st.spearman(df["window"].values, df["vol"].values),
                     "kruskal_turnover": st.kruskal([g["turnover"].values for _, g in df.groupby("window")]),
                     "spearman_turnover": st.spearman(df["window"].values, df["turnover"].values)}


def analyse_leland(out):
    df = pd.read_csv(RESULTS / "runs_leland.csv")
    out["failures_leland"] = int(df["failed"].sum())
    cells = {}
    base = {a: df[(df.arm == a) & (df.cost_bp == 0)].set_index("seed")["vol"] for a in ("SHORT", "LONG")}
    for bp, g in df.groupby("cost_bp"):
        V = wide(g, "vol")
        cells[str(int(bp))] = {
            "vol": {a: mean_ci(V[a].values) for a in V.columns},
            "D1": st.paired_t((V["SHORT"] - V["LONG"]).values),
            "vs_zero": {a: st.paired_t((V[a] - base[a]).values) for a in V.columns},
            "fees": {a: float(g.loc[g.arm == a, "fees"].mean()) for a in V.columns},
            "turnover": {a: float(g.loc[g.arm == a, "turnover"].mean()) for a in V.columns},
            "sigma_hat_mean": {a: float(g.loc[g.arm == a, "sigma_hat_mean"].mean()) for a in V.columns},
        }
    # The same seeds recur across costs. Each contrast above compares matched histories.
    out["leland"] = {"cells": cells}


def analyse_mixed(out):
    df = pd.read_csv(RESULTS / "runs_mixed.csv")
    out["failures_mixed"] = int(df["failed"].sum())
    V = df.pivot(index="seed", columns="share_short", values="vol")
    cells = {f"{s:.2f}": {"vol": mean_ci(V[s].values), "vs_all_long": st.paired_t((V[s] - V[0.0]).values)
                          if s > 0 else None,
                          "turnover": float(df.loc[df.share_short == s, "turnover"].mean())}
             for s in V.columns}
    # Compare shares within seeds. The five rows per seed are dependent observations.
    out["mixed"] = {"cells": cells}


def main():
    out = {"alpha": ALPHA}
    analyse_main(out)
    analyse_book(out)
    analyse_window(out)
    analyse_leland(out)
    analyse_mixed(out)
    write_json("analysis.json", out)
    h = out["hypotheses"]
    for k in ("H1", "H2", "H3"):
        t, w = h[k]["t"], h[k]["wilcoxon"]
        print(f"{k}: mean {t['effect']:+.4f} CI [{t['ci'][0]:+.4f}, {t['ci'][1]:+.4f}] t={t['stat']:.2f} p={t['p']:.2e} "
              f"dz={t['dz']:.2f} | HL {w['effect']:+.4f} CI [{w['ci'][0]:+.4f}, {w['ci'][1]:+.4f}] p={w['p']:.2e} "
              f"rbc={w['rank_biserial']:.2f} | Holm p={h[k]['p_holm']:.2e} reject={h[k]['reject']} "
              f"| Shapiro p={h[k]['shapiro']['p']:.3g} | rel {h[k]['relative_pct']:+.2f}%")
    print("failures:", {k: v for k, v in out.items() if k.startswith("failures")})


if __name__ == "__main__":
    main()
