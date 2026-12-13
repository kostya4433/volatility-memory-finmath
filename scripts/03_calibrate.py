import numpy as np

from common import base_params, est_fixed, sigma_star, write_json
from runner import run

N_SEEDS = 200
SEED0 = 9_000_000


def mean_vol(scale):
    p = base_params(scale).with_(estimators=(est_fixed(),))
    tasks = [(SEED0 + i, {"FIXED": p}, {}, False) for i in range(N_SEEDS)]
    df, _ = run(tasks)
    assert df["failed"].sum() == 0
    return float(df["vol"].mean()), float(df["vol"].std(ddof=1) / np.sqrt(len(df)))


def main():
    target = 100.0 * sigma_star()
    trail = []
    c0, c1 = 0.55, 0.65
    v0, s0 = mean_vol(c0)
    trail.append({"scale": c0, "vol": v0, "se": s0})
    v1, s1 = mean_vol(c1)
    trail.append({"scale": c1, "vol": v1, "se": s1})
    for _ in range(8):
        if abs(v1 - target) < 0.005:
            break
        c2 = c1 + (target - v1) * (c1 - c0) / (v1 - v0)
        c0, v0 = c1, v1
        c1 = float(c2)
        v1, s1 = mean_vol(c1)
        trail.append({"scale": c1, "vol": v1, "se": s1})
        print(trail[-1], flush=True)
    p = base_params(c1)
    out = {"scale": c1, "target_vol": target, "model_vol": v1, "model_vol_se": s1,
           "n_seeds": N_SEEDS, "seed0": SEED0, "trail": trail,
           "kappa": c1 * p.kappa0, "sigma_noise": c1 * p.sig_noise0, "g": p.g,
           "g_over_g_crit": 0.4}
    write_json("calibration.json", out)
    print("scale =", round(c1, 5), "model vol =", round(v1, 3), "+-", round(s1, 3), "target =", round(target, 3))


if __name__ == "__main__":
    main()
