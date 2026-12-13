import numpy as np

from common import LIFE, LONG, SHORT, base_params, est_fixed, est_roll, read_json, sigma_star, write_json
from runner import run
from volmem import bs


def lecture_numbers():
    a = (100.0, 100.0, 1.0, 0.2, 0.05)
    out = {"call": float(bs.call_price(*a)), "delta": float(bs.call_delta(*a)), "gamma": float(bs.gamma(*a)),
           "vega": float(bs.vega(*a)), "theta": float(bs.call_theta(*a))}
    out["pde_residual"] = float(bs.call_theta(*a) + 0.05 * 100 * bs.call_delta(*a)
                                + 0.5 * 0.04 * 100 ** 2 * bs.gamma(*a) - 0.05 * bs.call_price(*a))
    out["parity_residual"] = float(bs.call_price(*a) - bs.put_price(*a) - (100 - 100 * np.exp(-0.05)))
    out["crr_500"] = bs.crr_price(100, 100, 1.0, 0.2, 0.05, steps=500)
    out["crr_american_put_500"] = bs.crr_price(100, 100, 1.0, 0.2, 0.05, steps=500, kind="put", american=True)
    out["bs_put"] = float(bs.put_price(*a))
    out["leland"] = {n: float(bs.leland_vol(0.2, 0.002, 1.0 / m)) for n, m in (("weekly", 52), ("daily", 252), ("4x daily", 1008))}
    out["g_crit"] = {n: float(bs.g_crit(0.2, t)) for n, t in (("1y", 1.0), ("6m", 0.5), ("3m", 0.25), ("1m", 1 / 12))}
    return out


def book_gamma(sigma, life=LIFE, n_paths=200_000, seed=5):
    rng = np.random.default_rng(seed)
    dt = 1.0 / 252
    m = np.zeros(n_paths)
    ages, mc = [], []
    for age in range(life):
        tau = (life - age) * dt
        v = sigma * np.sqrt(tau)
        d1 = m / v + 0.5 * v
        ages.append(age)
        mc.append(float(np.mean(bs.npdf(d1) / v)))
        m += sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
    tauL = life * dt
    closed = bs.PHI0 / (sigma * np.sqrt(tauL))
    return {"closed_form": float(closed), "mc_mean": float(np.mean(mc)), "mc_min": float(np.min(mc)),
            "mc_max": float(np.max(mc)), "mc_first_day": mc[0], "mc_last_day": mc[-1],
            "naive_all_atm": float(2 * bs.PHI0 / (sigma * np.sqrt(tauL)))}


def noise_formula(u, n, book=False):
    return u * (2 + u) / ((8 if book else 2) * n * (1 - u) ** 2)


def constant_vol_market():
    sig = sigma_star()
    out = {}
    for u in (0.2, 0.4):
        p = base_params(1.0)
        g = u * float(bs.g_crit(sig, LIFE / 252))
        p = p.with_(kappa0=0.0, sig_noise0=sig * (1 - u) / np.sqrt(252), g=g)
        arms = {"FIXED": p.with_(estimators=(est_fixed(),)),
                "SHORT": p.with_(estimators=(est_roll(SHORT),)),
                "LONG": p.with_(estimators=(est_roll(LONG),))}
        df, _ = run([(8_000_000 + i, arms, {}, False) for i in range(100)])
        V = df.pivot(index="seed", columns="arm", values="vol")
        ratio = (V["SHORT"] ** 2 / V["LONG"] ** 2).values
        pred = (1 + noise_formula(u, SHORT)) / (1 + noise_formula(u, LONG))
        pred_book = (1 + noise_formula(u, SHORT, True)) / (1 + noise_formula(u, LONG, True))
        out[f"{u:.1f}"] = {
            "vol": {a: float(V[a].mean()) for a in V.columns},
            "variance_ratio_short_over_long": float(ratio.mean()),
            "variance_ratio_se": float(ratio.std(ddof=1) / np.sqrt(len(ratio))),
            "predicted_ratio": float(pred),
            "predicted_ratio_book": float(pred_book),
            "d1": float((V["SHORT"] - V["LONG"]).mean()),
            "d1_ci": [float(x) for x in __import__("volmem.stats", fromlist=["paired_t"]).paired_t((V["SHORT"] - V["LONG"]).values)["ci"]],
            "d1_relative_pct": float(100 * (V["SHORT"] - V["LONG"]).mean() / V["LONG"].mean()),
            "gain_mean": {a: float(df.loc[df.arm == a, "gain_mean"].mean()) for a in V.columns},
        }
    return out


def main():
    sig = sigma_star()
    cal = read_json("calibration.json")
    out = {"lecture": lecture_numbers(), "book_gamma": book_gamma(sig),
           "g_crit_baseline": float(bs.g_crit(sig, LIFE / 252)), "g_baseline": cal["g"],
           "psi": cal["g"] * bs.PHI0 / np.sqrt(LIFE / 252),
           "noise_uplift": {f"u={u}": {f"n={n}": noise_formula(u, n) for n in (5, 10, 21, 63, 120, 250)}
                            for u in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)},
           "noise_uplift_book": {f"u={u}": {f"n={n}": noise_formula(u, n, True) for n in (5, 10, 21, 63, 120, 250)}
                                 for u in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)},
           "se_of_estimate": {f"n={n}": 1 / np.sqrt(2 * n) for n in (5, 10, 21, 63, 120, 250)},
           "constant_vol_market": constant_vol_market()}
    write_json("theory.json", out)
    print(out["lecture"])
    print(out["book_gamma"])
    for u, d in out["constant_vol_market"].items():
        print(u, d)


if __name__ == "__main__":
    main()
