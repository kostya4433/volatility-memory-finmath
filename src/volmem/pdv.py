from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .estimators import pdv_feature_series, tspl_weights

STARTS = [(1.06, 0.020, 1.60, 0.052), (0.8, 0.01, 1.2, 0.03), (1.5, 0.05, 2.0, 0.10),
          (2.5, 0.10, 1.0, 0.02), (0.6, 0.005, 2.5, 0.20), (1.2, 0.03, 0.8, 0.01)]
BOUNDS = [(0.2, 6.0), (1.0 / 2520, 1.0), (0.2, 6.0), (1.0 / 2520, 1.0)]


def design(returns, kernel, n_lag):
    w1 = tspl_weights(kernel[0], kernel[1], n_lag)
    w2 = tspl_weights(kernel[2], kernel[3], n_lag)
    r1, sig = pdv_feature_series(returns, w1, w2)
    return np.column_stack([np.ones_like(r1), r1, sig])


def r_squared(y, yhat):
    return float(1.0 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2))


def fit_pdv(returns, target, train_mask, n_lag=250):
    ok = np.isfinite(target)
    tr = train_mask & ok

    def sse(theta):
        X = design(returns, np.exp(theta), n_lag)
        beta, *_ = np.linalg.lstsq(X[tr], target[tr], rcond=None)
        return float(np.sum((target[tr] - X[tr] @ beta) ** 2))

    best = None
    lb = [(np.log(a), np.log(b)) for a, b in BOUNDS]
    for start in STARTS:
        res = minimize(sse, np.log(start), method="L-BFGS-B", bounds=lb)
        if best is None or res.fun < best.fun:
            best = res
    kernel = np.exp(best.x)
    X = design(returns, kernel, n_lag)
    beta, *_ = np.linalg.lstsq(X[tr], target[tr], rcond=None)
    pred = X @ beta
    te = (~train_mask) & ok
    return {
        "beta0": float(beta[0]), "beta1": float(beta[1]), "beta2": float(beta[2]),
        "alpha1": float(kernel[0]), "delta1": float(kernel[1]),
        "alpha2": float(kernel[2]), "delta2": float(kernel[3]),
        "n_lag": int(n_lag), "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "r2_train": r_squared(target[tr], pred[tr]),
        "r2_test": r_squared(target[te], pred[te]) if te.any() else float("nan"),
        "rmse_train": float(np.sqrt(np.mean((target[tr] - pred[tr]) ** 2))),
        "rmse_test": float(np.sqrt(np.mean((target[te] - pred[te]) ** 2))) if te.any() else float("nan"),
    }, pred


def linear_benchmark(x, target, train_mask):
    ok = np.isfinite(target) & np.isfinite(x)
    tr, te = train_mask & ok, (~train_mask) & ok
    X = np.column_stack([np.ones_like(x), x])
    beta, *_ = np.linalg.lstsq(X[tr], target[tr], rcond=None)
    pred = X @ beta
    return {"a": float(beta[0]), "b": float(beta[1]),
            "r2_train": r_squared(target[tr], pred[tr]), "r2_test": r_squared(target[te], pred[te]),
            "rmse_train": float(np.sqrt(np.mean((target[tr] - pred[tr]) ** 2))),
            "rmse_test": float(np.sqrt(np.mean((target[te] - pred[te]) ** 2)))}, pred
