import sys
import time

import numpy as np

from common import LIFE, LONG, RESULTS, SHORT, base_params, est_fixed, est_roll, main_arms, sigma_star
from runner import run
from volmem import bs

BOOKS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
WINDOWS = (5, 10, 21, 63, 120, 250)
COSTS_BP = (0, 10, 20, 50, 100)
SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


def exp_main():
    arms = main_arms(base_params())
    tasks = [(1_000_000 + i, arms, {}, True) for i in range(200)]
    df, rets = run(tasks, "main")
    df.to_csv(RESULTS / "runs_main.csv", index=False)
    seeds = sorted(next(iter(rets.values())).keys())
    np.savez_compressed(RESULTS / "returns_main.npz", seeds=np.array(seeds),
                        **{k.replace("-", "_"): np.stack([v[s] for s in seeds]) for k, v in rets.items()})


def exp_book():
    p = base_params()
    gc = float(bs.g_crit(sigma_star(), LIFE / 252))
    tasks = []
    for j, u in enumerate(BOOKS):
        q = p.with_(g=u * gc)
        arms = {"NONE": q.with_(g=0.0, estimators=(est_fixed(),)),
                "FIXED": q.with_(estimators=(est_fixed(),)),
                "SHORT": q.with_(estimators=(est_roll(SHORT, "SHORT"),)),
                "LONG": q.with_(estimators=(est_roll(LONG, "LONG"),))}
        tasks += [(2_000_000 + 1000 * j + i, arms, {"book": u}, False) for i in range(100)]
    run(tasks, "book")[0].to_csv(RESULTS / "runs_book.csv", index=False)


def exp_window():
    p = base_params()
    tasks = []
    for j, w in enumerate(WINDOWS):
        arms = {"ROLL": p.with_(estimators=(est_roll(w),))}
        tasks += [(3_000_000 + 1000 * j + i, arms, {"window": w}, False) for i in range(100)]
    run(tasks, "window")[0].to_csv(RESULTS / "runs_window.csv", index=False)


def exp_leland():
    p = base_params()
    arms = {}
    for bp in COSTS_BP:
        k = bp / 10_000.0
        arms[f"SHORT|{bp}"] = p.with_(estimators=(est_roll(SHORT, "SHORT"),), k_leland=k)
        arms[f"LONG|{bp}"] = p.with_(estimators=(est_roll(LONG, "LONG"),), k_leland=k)
    tasks = [(4_000_000 + i, arms, {}, False) for i in range(100)]
    df = run(tasks, "leland")[0]
    df["cost_bp"] = df["arm"].str.split("|").str[1].astype(int)
    df["arm"] = df["arm"].str.split("|").str[0]
    df.to_csv(RESULTS / "runs_leland.csv", index=False)


def exp_mixed():
    p = base_params()
    arms = {f"{s:.2f}": p.with_(estimators=(est_roll(SHORT, "SHORT"), est_roll(LONG, "LONG")),
                                 shares=(s, 1.0 - s)) for s in SHARES}
    tasks = [(5_000_000 + i, arms, {}, False) for i in range(100)]
    df = run(tasks, "mixed")[0]
    df["share_short"] = df["arm"].astype(float)
    df.to_csv(RESULTS / "runs_mixed.csv", index=False)


EXPERIMENTS = {"main": exp_main, "book": exp_book, "window": exp_window,
               "leland": exp_leland, "mixed": exp_mixed}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(EXPERIMENTS)):
        t0 = time.time()
        EXPERIMENTS[name]()
        print(f"{name}: done in {time.time() - t0:.0f} s", flush=True)
