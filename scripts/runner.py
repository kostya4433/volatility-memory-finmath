from __future__ import annotations

import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from volmem.market import exogenous, simulate
from volmem.metrics import summarize

# Worker limit
WORKERS = max(1, min(8, int(os.environ.get('VOLMEM_WORKERS', 8)), os.cpu_count() or 2))


def run_seed(task):
    seed, arms, extra, keep = task
    first = next(iter(arms.values()))
    exo = exogenous(first, seed)
    rows, rets = [], {}
    for label, p in arms.items():
        row = {"seed": seed, "arm": label, **extra}
        try:
            res = simulate(p, seed, exo)
            row.update(summarize(res, p))
            row["failed"] = 0
            if keep:
                rets[label] = res["r"][p.burn + 1:].astype(np.float32)
        except Exception as err:
            row["failed"] = 1
            row["error"] = repr(err)[:200]
        rows.append(row)
    return rows, rets


def run(tasks, desc=""):
    rows, rets = [], {}
    with Pool(WORKERS) as pool:
        for i, (rws, rt) in enumerate(pool.imap_unordered(run_seed, tasks, chunksize=2), 1):
            rows.extend(rws)
            for label, arr in rt.items():
                rets.setdefault(label, {})[rws[0]["seed"]] = arr
            if desc and (i % 50 == 0 or i == len(tasks)):
                print(f"  {desc}: {i}/{len(tasks)} seeds", flush=True)
    df = pd.DataFrame(rows).sort_values(["arm", "seed"]).reset_index(drop=True)
    return df, rets
