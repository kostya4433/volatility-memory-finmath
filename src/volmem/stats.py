from __future__ import annotations

import numpy as np
from scipy import stats


def paired_t(d, alpha=0.05):
    d = np.asarray(d, float)
    n = len(d)
    mean, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    if sd == 0.0:
        return {"test": "paired t", "n": n, "effect": mean, "ci": (mean, mean),
                "stat": float("nan"), "df": n - 1, "p": float("nan"), "dz": float("nan")}
    t = mean / se
    p = 2.0 * stats.t.sf(abs(t), n - 1)
    half = stats.t.ppf(1 - alpha / 2, n - 1) * se
    return {"test": "paired t", "n": n, "effect": mean, "ci": (mean - half, mean + half),
            "stat": t, "df": n - 1, "p": p, "dz": mean / sd}


def wilcoxon_signed(d, alpha=0.05):
    d = np.asarray(d, float)
    d = d[d != 0.0]
    n = len(d)
    res = stats.wilcoxon(d, alternative="two-sided", method="approx" if n > 50 else "auto")
    i, j = np.triu_indices(n)
    walsh = np.sort((d[i] + d[j]) / 2.0)
    hl = float(np.median(walsh))
    m = n * (n + 1) / 2
    z = stats.norm.ppf(1 - alpha / 2)
    k = int(np.floor(m / 2 - z * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    k = max(k, 0)
    ci = (float(walsh[k]), float(walsh[len(walsh) - 1 - k]))
    ranks = stats.rankdata(np.abs(d))
    w_plus, w_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    rbc = (w_plus - w_minus) / m
    return {"test": "Wilcoxon signed-rank", "n": n, "effect": hl, "ci": ci,
            "stat": float(res.statistic), "p": float(res.pvalue), "rank_biserial": float(rbc),
            "w_plus": float(w_plus), "w_minus": float(w_minus)}


def sign_test(d):
    d = np.asarray(d, float)
    pos, neg = int(np.sum(d > 0)), int(np.sum(d < 0))
    return {"test": "sign", "n": pos + neg, "positive": pos,
            "p": float(stats.binomtest(pos, pos + neg, 0.5).pvalue)}


def bootstrap_ci(d, func=np.mean, n_boot=10_000, alpha=0.05, seed=20261213):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = func(d[idx], axis=1)
    return (float(np.quantile(boot, alpha / 2)), float(np.quantile(boot, 1 - alpha / 2)))


def shapiro(d):
    w, p = stats.shapiro(np.asarray(d, float))
    return {"W": float(w), "p": float(p), "skew": float(stats.skew(d)),
            "excess_kurtosis": float(stats.kurtosis(d))}


def holm(pvalues, alpha=0.05):
    p = np.asarray(pvalues, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj, adj < alpha


def ols_hc3(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    X = np.column_stack([np.ones_like(x), x])
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    lev = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    meat = X.T @ (X * (resid ** 2 / (1 - lev) ** 2)[:, None])
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(cov))
    n = len(y)
    t = beta / se
    p = 2.0 * stats.t.sf(np.abs(t), n - 2)
    half = stats.t.ppf(0.975, n - 2) * se
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"test": "OLS slope, HC3", "n": n, "intercept": float(beta[0]), "slope": float(beta[1]),
            "se": float(se[1]), "ci": (float(beta[1] - half[1]), float(beta[1] + half[1])),
            "stat": float(t[1]), "df": n - 2, "p": float(p[1]),
            "r2": float(1 - np.sum(resid ** 2) / ss_tot)}


def spearman(x, y, n_boot=5000, seed=20261213):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    res = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    n = len(x)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        boot[b] = stats.spearmanr(x[idx], y[idx]).statistic
    return {"test": "Spearman", "n": n, "effect": float(res.statistic), "p": float(res.pvalue),
            "ci": (float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975)))}


def kruskal(groups, n_boot=5000, seed=0):
    gs = [np.asarray(g, dtype=float) for g in groups]
    res = stats.kruskal(*gs)
    n = sum(len(g) for g in gs)
    k = len(gs)
    eps2 = (res.statistic - k + 1) / (n - k)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for i in range(n_boot):
        h = stats.kruskal(*[rng.choice(g, size=len(g), replace=True) for g in gs]).statistic
        boot[i] = (h - k + 1) / (n - k)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"test": "Kruskal-Wallis", "n": n, "groups": k, "stat": float(res.statistic),
            "df": k - 1, "p": float(res.pvalue), "epsilon2": float(eps2), "ci": [float(lo), float(hi)]}
