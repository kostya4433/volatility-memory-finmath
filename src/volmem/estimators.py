from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ANNUAL = 252


@dataclass(frozen=True)
class Estimator:

    kind: str = "fixed"
    window: int = 0
    sigma: float = 0.2
    pdv: tuple = ()
    label: str = ""

    def name(self):
        if self.label:
            return self.label
        if self.kind == "rolling":
            return f"w={self.window}"
        return self.kind


def rolling_vol(returns, window):
    return float(np.sqrt(ANNUAL) * np.std(returns[-window:], ddof=1))


def tspl_weights(alpha, delta, n_lag):
    tau = np.arange(n_lag) / ANNUAL
    k = (tau + delta) ** (-alpha)
    return k / k.sum()


def pdv_features(returns, w1, w2):
    last = returns[-len(w1):][::-1]
    r1 = ANNUAL * float(np.dot(w1, last))
    sig = float(np.sqrt(ANNUAL * np.dot(w2, last * last)))
    return r1, sig


def pdv_feature_series(returns, w1, w2):
    n = len(w1)
    win = sliding_window_view(np.asarray(returns, float), n)
    r1 = ANNUAL * win @ w1[::-1]
    sig = np.sqrt(ANNUAL * (win * win) @ w2[::-1])
    return r1, sig


def pdv_vol(returns, params, w1, w2):
    r1, sig = pdv_features(returns, w1, w2)
    return params[0] + params[1] * r1 + params[2] * sig
