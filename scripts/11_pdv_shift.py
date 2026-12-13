# Uses market.py and the PDV-RV fit in 02_fit_pdv.py, based on Guyon and Lekeufack (2023), doi:10.1080/14697688.2023.2221281.

"""Sensitivity of the PDV-RV market to its intercept, with fixed kernel weights.

Run python scripts/11_pdv_shift.py after scripts 01, 02 and 03. Each pair uses
identical external events. The paths diverge endogenously, so the difference
in average estimated volatility need not equal the mechanical two-point shift.
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import scipy
from scipy.stats import t as student_t

from common import RESULTS, base_params, est_pdv, write_json
from volmem.market import exogenous, simulate
from volmem.metrics import summarize

SHIFT = 0.020
OUTCOMES = ("vol", "turnover", "sigma_hat_mean")


def replication(args):
    p, e, seed = args
    shifted = replace(e, pdv=(e.pdv[0] + SHIFT,) + e.pdv[1:], label="PDV-RV+2")
    common = exogenous(p, seed)
    rows = []
    for estimator in (e, shifted):
        spec = p.with_(estimators=(estimator,))
        result = simulate(spec, seed, common)
        summary = summarize(result, spec)
        row = dict(seed=seed, arm=estimator.label, beta0=estimator.pdv[0])
        row.update({name: summary[name] for name in OUTCOMES})
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=200)
    parser.add_argument("--first-seed", type=int, default=1_000_000)
    args = parser.parse_args()
    if args.pairs < 2:
        parser.error("at least two pairs are needed for a confidence interval")
    p, e = base_params(), est_pdv("rv")
    inputs = [(p, e, args.first_seed + i) for i in range(args.pairs)]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, pair in enumerate(pool.map(replication, inputs), 1):
            rows.extend(pair)
            if i % 20 == 0 or i == 1:
                print(f"{i}/{args.pairs} pairs complete", flush=True)
    with (RESULTS/"pdv_shift.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    out = dict(n_pairs=args.pairs, first_seed=args.first_seed, sigma_star=p.sigma_ref,
               scale=p.scale, book_g=p.g, steps=p.steps, burn=p.burn,
               beta0_original=e.pdv[0], beta0_shifted=e.pdv[0]+SHIFT,
               original_pdv=dict(zip(("beta0","beta1","beta2","alpha1","delta1","alpha2","delta2"), e.pdv)),
               numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
               units="vol and sigma_hat_mean in annual %, turnover in % of reference notional per day",
               contrast="shifted minus original, percentage points", estimates={})
    crit = student_t.ppf(0.975, args.pairs-1)
    for name in OUTCOMES:
        baseline, shifted = np.array([row[name] for row in rows]).reshape(-1, 2).T
        diff = shifted - baseline
        if not np.all(np.isfinite(diff)):
            raise ArithmeticError(f"non-finite {name}")
        mid = diff.mean()
        margin = crit * diff.std(ddof=1) / np.sqrt(args.pairs)
        out["estimates"][name] = dict(original=float(baseline.mean()), shifted=float(shifted.mean()),
                                      difference=float(mid), paired_ci95=[float(mid-margin), float(mid+margin)],
                                      negative_pairs=int((diff < 0).sum()))
    write_json("pdv_shift.json", out)
    print(out)


if __name__ == "__main__":
    main()
