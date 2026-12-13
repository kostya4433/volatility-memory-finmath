# Adapted from sentiment and market in Financial Mathematics Seminars 11 and 12 (D. Bashminova, HSE FCS).

from __future__ import annotations

import numpy as np


def sentiment_path(n_days, rng, n_agents=100, eps=0.0005, h=0.8, n0=None):
    N = int(n_agents)
    n = N // 2 if n0 is None else int(n0)
    out = np.empty(n_days + 1, dtype=np.int64)
    out[0] = n
    block = 4096
    expo = rng.standard_exponential(block)
    unif = rng.random(block)
    i = 0
    t = 0.0
    for day in range(1, n_days + 1):
        while True:
            up = (N - n) * (eps + h * n / N)
            dn = n * (eps + h * (N - n) / N)
            tot = up + dn
            if i == block:
                expo = rng.standard_exponential(block)
                unif = rng.random(block)
                i = 0
            t += expo[i] / tot
            if t > day:
                t = float(day)
                i += 1
                break
            n += 1 if unif[i] < up / tot else -1
            i += 1
        out[day] = n
    return out
