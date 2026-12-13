# stylized_facts follows facts in Financial Mathematics Seminar 12 (D. Bashminova, HSE FCS).

from __future__ import annotations

import numpy as np

from .market import assign_estimators

ANNUAL = 252


def acf(v, lag):
    v = np.asarray(v, float)
    return float(np.corrcoef(v[lag:], v[:-lag])[0, 1])


def kurtosis(r):
    rc = np.asarray(r, float) - np.mean(r)
    return float(np.mean(rc ** 4) / np.mean(rc ** 2) ** 2)


def stylized_facts(r):
    r = np.asarray(r, float)
    a = np.abs(r)
    return {
        "vol": float(r.std(ddof=1) * np.sqrt(ANNUAL)),
        "kurtosis": kurtosis(r),
        "acf_r_1": acf(r, 1),
        "acf_abs_1": acf(a, 1),
        "acf_abs_5": acf(a, 5),
        "acf_abs_20": acf(a, 20),
        "leverage": float(np.corrcoef(r[:-1], a[1:])[0, 1]),
    }


def var_hist(losses, alpha):
    srt = np.sort(np.asarray(losses, float))
    return float(srt[int(np.ceil(alpha * len(srt))) - 1])


def es_hist(losses, alpha):
    losses = np.asarray(losses, float)
    v = var_hist(losses, alpha)
    return float(losses[losses >= v].mean())


def max_drawdown(logp):
    peak = np.maximum.accumulate(logp)
    return float(np.max(peak - logp))


def summarize(res, p):
    sl = slice(p.burn + 1, p.burn + p.steps + 1)
    r = res["r"][sl]
    x = res["x"][sl]
    out = stylized_facts(r)
    out["vol"] *= 100.0
    loss = -r * 100.0
    out["var99"] = var_hist(loss, 0.99)
    out["es975"] = es_hist(loss, 0.975)
    out["max_abs_r"] = float(np.max(np.abs(r)) * 100.0)
    out["drawdown"] = max_drawdown(res["logp"][sl]) * 100.0
    notional = res["Q"] * p.s0
    out["turnover"] = float(res["turnover"][sl].mean() / notional * 100.0) if notional else 0.0
    g = res["gain"][sl]
    out["gain_mean"] = float(g.mean())
    out["gain_p99"] = float(np.quantile(g, 0.99))
    out["gain_max"] = float(g.max())
    out["share_gain_above_1"] = float(np.mean(g >= 1.0))
    out["multi_root_days"] = int(np.sum(res["nroots"][sl] > 1))
    calm = (x < 0.2) | (x > 0.8)
    out["share_calm"] = float(calm.mean())
    out["vol_calm"] = float(np.sqrt(ANNUAL * np.mean(r[calm] ** 2)) * 100.0) if calm.any() else np.nan
    out["vol_storm"] = float(np.sqrt(ANNUAL * np.mean(r[~calm] ** 2)) * 100.0) if (~calm).any() else np.nan
    s = res["sigma_hat"][sl]
    # Each column is one rule. The realised dealer counts can differ from target shares.
    if s.shape[1] == 1:
        sbar = s[:, 0]
    else:
        counts = np.bincount(assign_estimators(p.n_dealer, p.shares), minlength=s.shape[1])
        sbar = np.average(s, axis=1, weights=counts)
    out["sigma_hat_mean"] = float(sbar.mean() * 100.0)
    out["sigma_hat_sd"] = float(sbar.std(ddof=1) * 100.0)
    out["sigma_hat_calm"] = float(sbar[calm].mean() * 100.0) if calm.any() else np.nan
    out["sigma_hat_storm"] = float(sbar[~calm].mean() * 100.0) if (~calm).any() else np.nan
    out["gain_calm"] = float(g[calm].mean()) if calm.any() else np.nan
    out["gain_storm"] = float(g[~calm].mean()) if (~calm).any() else np.nan
    if len(res["contract_pnl"]):
        out["pnl_mean"] = float(res["contract_pnl"].mean() * 100.0)
        out["pnl_sd"] = float(res["contract_pnl"].std(ddof=1) * 100.0)
        out["iv_minus_rv"] = float((res["contract_sigma"] - res["contract_rv"]).mean() * 100.0)
    else:
        out["pnl_mean"] = out["pnl_sd"] = out["iv_minus_rv"] = np.nan
    for k, w in res["wealth"].items():
        out[f"wealth_{k}"] = float(np.mean(w))
    out["imbalance"] = float(res["imbalance"])
    # The simulation ledger includes warm-up for cash conservation. Use the
    # same retained trades here as in the reported turnover.
    out["fees"] = float(0.5 * p.k_leland * res["turnover"][sl].sum())
    return out
