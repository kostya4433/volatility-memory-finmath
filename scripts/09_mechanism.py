import numpy as np
import pandas as pd
from multiprocessing import Pool

from common import base_params, main_arms, write_json
from runner import WORKERS
from volmem import stats as st
from volmem.market import exogenous, simulate

ARMS = ("FIXED", "LONG", "SHORT", "PDV", "PDV-RV")


def one(seed):
    arms = main_arms(base_params())
    exo = exogenous(arms["FIXED"], seed)
    rows = []
    for name in ARMS:
        p = arms[name]
        res = simulate(p, seed, exo, full=True, decompose=True)
        sl = slice(p.burn + 1, p.burn + p.steps + 1)
        r, B = res["r"][sl], res["r_rehedge"][sl]
        A = r - B
        db = np.diff(res["base"])[p.burn:p.burn + p.steps]
        x = res["x"][sl]
        calm = (x < 0.2) | (x > 0.8)
        k = 252 * 1e4
        s = res["sigma_hat"][sl, 0]
        ds = np.abs(np.diff(res["sigma_hat"][p.burn:p.burn + p.steps + 1, 0]))
        row = {"seed": seed, "arm": name,
               "var_total": k * np.mean(r * r), "var_news": k * np.mean(A * A),
               "var_rehedge": k * np.mean(B * B), "var_cov": k * 2 * np.mean(A * B),
               "amp_rms": float(np.sqrt(np.mean(A * A) / np.mean(db * db))),
               "amp_rms_calm": float(np.sqrt(np.mean(A[calm] ** 2) / np.mean(db[calm] ** 2))),
               "amp_rms_storm": float(np.sqrt(np.mean(A[~calm] ** 2) / np.mean(db[~calm] ** 2))) if (~calm).any() else np.nan,
               "var_rehedge_calm": k * np.mean(np.where(calm, B * B, 0.0)),
               "var_news_calm": k * np.mean(np.where(calm, A * A, 0.0)),
               "var_cov_calm": k * 2 * np.mean(np.where(calm, A * B, 0.0)),
               "corr_AB": float(np.corrcoef(A, B)[0, 1]) if B.std() > 0 else 0.0,
               "gain_sd": float(res["gain"][sl].std()),
               "mean_abs_dsigma": float(100 * ds.mean()),
               "share_sigma_below_10": float(np.mean(s < 0.10)),
               "corr_B_prev_r": float(np.corrcoef(B[1:], r[:-1])[0, 1]) if B.std() > 0 else 0.0}
        rows.append(row)
    return rows


def one_const(seed):
    from common import LIFE, LONG, SHORT, est_roll, sigma_star
    from volmem import bs
    sig, u = sigma_star(), 0.4
    p = base_params(1.0).with_(kappa0=0.0, sig_noise0=sig * (1 - u) / np.sqrt(252),
                               g=u * float(bs.g_crit(sig, LIFE / 252)))
    exo = exogenous(p, seed)
    row = {"seed": seed}
    for name, w in (("SHORT", SHORT), ("LONG", LONG)):
        q = p.with_(estimators=(est_roll(w),))
        res = simulate(q, seed, exo, full=True, decompose=True)
        sl = slice(q.burn + 1, q.burn + q.steps + 1)
        r, B = res["r"][sl], res["r_rehedge"][sl]
        A = r - B
        k = 252 * 1e4
        row.update({f"{name}_total": k * np.mean(r * r), f"{name}_news": k * np.mean(A * A),
                    f"{name}_rehedge": k * np.mean(B * B), f"{name}_cov": k * 2 * np.mean(A * B)})
    return row


def main():
    seeds = [1_000_000 + i for i in range(200)]
    with Pool(WORKERS) as pool:
        rows = [r for chunk in pool.imap_unordered(one, seeds, chunksize=2) for r in chunk]
    df = pd.DataFrame(rows).sort_values(["arm", "seed"])
    cols = [c for c in df.columns if c not in ("seed", "arm")]
    out = {"n": len(seeds), "arms": {}, "short_minus_long": {}, "pdv_minus_short": {}}
    for a in ARMS:
        g = df[df.arm == a]
        out["arms"][a] = {c: {"mean": float(g[c].mean()), "ci": list(st.paired_t(g[c].dropna().values)["ci"])} for c in cols}
    for key, (a, b) in (("short_minus_long", ("SHORT", "LONG")), ("pdv_minus_short", ("PDV", "SHORT"))):
        for c in cols:
            w = df.pivot(index="seed", columns="arm", values=c)
            t = st.paired_t((w[a] - w[b]).dropna().values)
            out[key][c] = {"mean": t["effect"], "ci": list(t["ci"])}
        tot = out[key]["var_total"]["mean"]
        out[key]["shares"] = {c: out[key][c]["mean"] / tot for c in ("var_news", "var_rehedge", "var_cov")}
    with Pool(WORKERS) as pool:
        cv = pd.DataFrame(pool.map(one_const, [8_000_000 + i for i in range(100)], chunksize=2))
    out["constant_vol"] = {"n": len(cv), "u": 0.4}
    for c in ("total", "news", "rehedge", "cov"):
        t = st.paired_t((cv[f"SHORT_{c}"] - cv[f"LONG_{c}"]).values)
        out["constant_vol"][c] = {"short": float(cv[f"SHORT_{c}"].mean()), "long": float(cv[f"LONG_{c}"].mean()),
                                  "diff": t["effect"], "ci": list(t["ci"])}
    write_json("mechanism.json", out)
    print("constant-vol market:", {c: (round(v["short"], 2), round(v["long"], 2), round(v["diff"], 2))
                                   for c, v in out["constant_vol"].items() if isinstance(v, dict)})
    for a in ARMS:
        print(a, {c: round(out["arms"][a][c]["mean"], 3) for c in cols})
    for key in ("short_minus_long", "pdv_minus_short"):
        print(key, {c: round(out[key][c]["mean"], 3) for c in cols}, {k: round(v, 3) for k, v in out[key]["shares"].items()})


if __name__ == "__main__":
    main()
