# The clearing rule follows market.py and D. Bashminova's Seminar 11.

"""One-day attribution of the re-hedging term for the rolling-window market.

Run with Python from the project root: python scripts/10_attribution.py
By default this uses the full-precision calibration from scripts 01 and 03.
For a separate check using only the rounded parameters printed in the study,
pass --rounded. The observed paths are produced by the original market engine.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volmem.bs import PHI0, atm_call_delta, g_crit
from volmem.estimators import Estimator
from volmem.market import Params, exogenous, simulate


def clear_history(p, result, lag=1):
    """Clear yesterday's external orders against today's rolled book.

    lag=1 freezes the estimate, lag=0 reproduces the B calculation in
    the market engine. Strikes and root selection use the *observed* history.
    No counterfactual price is fed into tomorrow's problem.
    """
    if p.n_dealer != p.life or p.burn < p.life or p.k_leland or len(p.estimators) != 1:
        raise ValueError("This diagnostic requires the homogeneous rolling book at zero cost.")
    n, g = p.life, p.g
    ref = float(atm_call_delta(n / 252, p.sigma_ref))
    ages = np.arange(1, n)
    sqrt_tau = np.sqrt((n - ages) * (1.0 / 252.0))
    k0 = g * PHI0 / n
    out = np.empty(p.steps)
    for i, t in enumerate(range(p.burn + 1, p.burn + p.steps + 1)):
        prev = result["logp"][t-1]
        b = result["base"][t-1]
        s = result["sigma_hat"][t-lag, 0]
        lk = result["logp"][t-ages]
        v = s * sqrt_tau
        half = v * 0.5
        new_delta = float(atm_call_delta(n/252, s))

        def f(price):
            d = (price - lk) / v + half
            return price - b - g * ((ndtr(d).sum() + new_delta) / n - ref)

        lo, hi = b - abs(g) - 1e-9, b + abs(g) + 1e-9
        if k0 * (1 / v).sum() >= 0.98:
            # Same upward-crossing rule and 801-point grid as market.py.
            grid = np.linspace(lo, hi, 801)
            delta = ndtr((grid[:, None] - lk) / v + half).sum(axis=1)
            vals = grid - b - g * ((delta + new_delta) / n - ref)
            up = np.flatnonzero((vals[:-1] <= 0) & (vals[1:] > 0))
            mid = (grid[up] + grid[up + 1]) / 2
            j = up[np.argmin(np.abs(mid - prev))]
            lo, hi = grid[j], grid[j+1]
        out[i] = brentq(f, lo, hi, xtol=1e-13) - prev
    return out


def moments(p, seed, common, verify):
    res = simulate(p, seed, common, full=True, decompose=True)
    sl = slice(p.burn+1, None)
    r = res["r"][sl]
    b = res["r_rehedge"][sl]     # age/roll plus estimate update
    a = r - b                      # external orders, after both changes
    c = clear_history(p, res)      # age/roll at yesterday's estimate
    d = b - c                      # incremental effect of updating the estimate
    if verify:
        np.testing.assert_allclose(clear_history(p, res, lag=0), b, rtol=0, atol=1e-9)
    np.testing.assert_allclose(a + c + d, r, rtol=0, atol=1e-14)
    def m(x):
        return float(252 * 1e4 * np.mean(x))
    terms = dict(total=m(r*r), external=m(a*a), rehedge=m(b*b), cross_external=m(2*a*b),
                 roll=m(c*c), update=m(d*d), cross_roll_update=m(2*c*d))
    residual = terms["rehedge"] - terms["roll"] - terms["update"] - terms["cross_roll_update"]
    if abs(residual) > 1e-9 or abs(m(r*r)-m(a*a)-m(b*b)-m(2*a*b)) > 1e-9:
        raise ArithmeticError("Attribution does not reconcile")
    terms["volatility"] = float(r.std(ddof=1)*np.sqrt(252)*100)
    return terms


def replication(args):
    seed, sigma, scale, verify = args
    p = Params(sigma_ref=sigma, scale=scale, g=0.4*float(g_crit(sigma, 63/252)))
    common = exogenous(p, seed)
    out = []
    for arm, window in (("SHORT", 10), ("LONG", 120)):
        q = p.with_(estimators=(Estimator("rolling", window=window),))
        out.append(dict(seed=seed, arm=arm, **moments(q, seed, common, verify)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs_group = parser.add_mutually_exclusive_group()
    inputs_group.add_argument("--calibrated", dest="calibrated", action="store_true",
                              help="load the calibration files (default)")
    inputs_group.add_argument("--rounded", dest="calibrated", action="store_false",
                              help="use Table 2 values instead of calibration files")
    parser.set_defaults(calibrated=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are needed for a confidence interval")
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    if args.calibrated:
        sigma = json.loads((folder/"data_summary.json").read_text())["sigma_star"]
        scale = json.loads((folder/"calibration.json").read_text())["scale"]
        title = "attribution_calibrated"
    else:
        # Table 2 displays training volatility in percent and c to six decimals.
        sigma, scale = 0.2016, 0.504958
        title = "attribution_rounded"
    inputs = [(args.first_seed+i, sigma, scale, i == 0) for i in range(args.pairs)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, pair in enumerate(pool.map(replication, inputs), 1):
            rows.extend(pair)
            if i % 20 == 0 or i == 1:
                print(f"{i}/{args.pairs} pairs complete", flush=True)
    with (folder/f"{title}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    out = dict(n_pairs=args.pairs, first_seed=args.first_seed, sigma_star=sigma, scale=scale,
               book_ratio=0.4, steps=2000, burn=500, rounded_inputs=not args.calibrated,
               numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
               units="252 * 10000 * uncentred daily cross-products, except volatility in annual percent",
               estimates={})
    crit = student_t.ppf(0.975, args.pairs-1)
    for key in list(rows[0])[2:]:
        short, long = np.array([row[key] for row in rows]).reshape(-1, 2).T
        diff = short - long
        mid = diff.mean()
        margin = crit * diff.std(ddof=1) / np.sqrt(args.pairs)
        out["estimates"][key] = dict(short=short.mean(), long=long.mean(),
                                     difference=mid, paired_ci95=[mid-margin, mid+margin])
    text = json.dumps(out, indent=2, allow_nan=False)
    (folder/f"{title}.json").write_text(text+"\n")
    print(text)


if __name__ == "__main__":
    main()
