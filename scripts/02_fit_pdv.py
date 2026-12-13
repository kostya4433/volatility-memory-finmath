import numpy as np
import pandas as pd

from common import PDV_LAGS, RESULTS, TRAIN_END, load_fred, sp500_returns, write_json
from volmem.pdv import fit_pdv, linear_benchmark, r_squared

WINDOWS = (5, 10, 21, 63, 120, 250)
HORIZON = 21


def main():
    r = sp500_returns()
    vix = load_fred("vixcls_fred.csv", "vix") / 100.0
    dates = r.index[PDV_LAGS - 1:]
    rv = r.values
    train = np.asarray(dates <= pd.Timestamp(TRAIN_END))

    y_vix = vix.reindex(dates).values
    sq = pd.Series(rv ** 2, index=r.index)
    fwd = np.sqrt(252.0 * sq.rolling(HORIZON).mean().shift(-HORIZON)).reindex(dates).values
    last_train = int(np.flatnonzero(train)[-1])
    y_rv_fit = fwd.copy()
    y_rv_fit[max(last_train - HORIZON + 1, 0):last_train + 1] = np.nan

    out = {"windows": {}, "horizon": HORIZON, "first_date": str(dates[0].date()),
           "last_date": str(dates[-1].date())}
    series = pd.DataFrame({"vix": y_vix, "fwd_rv": fwd}, index=dates)

    fit_v, pred_v = fit_pdv(rv, y_vix, train, PDV_LAGS)
    fit_r, pred_r = fit_pdv(rv, y_rv_fit, train, PDV_LAGS)
    te = (~train) & np.isfinite(fwd)
    fit_r["r2_test"] = r_squared(fwd[te], pred_r[te])
    fit_r["rmse_test"] = float(np.sqrt(np.mean((fwd[te] - pred_r[te]) ** 2)))
    out["vix"], out["rv"] = fit_v, fit_r
    series["pdv_vix"], series["pdv_rv"] = pred_v, pred_r

    roll = {}
    for w in WINDOWS:
        s = (np.sqrt(252.0) * r.rolling(w).std(ddof=1)).reindex(dates).values
        roll[w] = s
        series[f"hv{w}"] = s
        bv, _ = linear_benchmark(s, y_vix, train)
        br, _ = linear_benchmark(s, y_rv_fit, train)
        ok = np.isfinite(fwd) & ~train
        raw = {"r2_test": r_squared(fwd[ok], s[ok]),
               "rmse_test": float(np.sqrt(np.mean((fwd[ok] - s[ok]) ** 2)))}
        out["windows"][str(w)] = {"vix": bv, "rv": br, "rv_raw": raw}

    X = np.column_stack([np.ones(len(dates)), roll[10], roll[120]])
    for name, y in (("vix", y_vix), ("rv", y_rv_fit)):
        tr = train & np.isfinite(y)
        beta, *_ = np.linalg.lstsq(X[tr], y[tr], rcond=None)
        full = y_vix if name == "vix" else fwd
        te2 = (~train) & np.isfinite(full)
        out[f"two_windows_{name}"] = {"beta": [float(b) for b in beta],
                                      "r2_train": r_squared(y[tr], X[tr] @ beta),
                                      "r2_test": r_squared(full[te2], X[te2] @ beta)}
    from volmem.estimators import tspl_weights
    for name, f in (("vix", fit_v), ("rv", fit_r)):
        for k, (a, d) in (("k1", (f["alpha1"], f["delta1"])), ("k2", (f["alpha2"], f["delta2"]))):
            w = np.cumsum(tspl_weights(a, d, PDV_LAGS))
            f[f"{k}_weight_5d"], f[f"{k}_weight_10d"], f[f"{k}_weight_63d"], f[f"{k}_weight_120d"] = (
                float(w[4]), float(w[9]), float(w[62]), float(w[119]))
    write_json("pdv_fit.json", out)
    series.to_csv(RESULTS / "pdv_series.csv", float_format="%.6f")

    for name in ("vix", "rv"):
        f = out[name]
        print(name, {k: round(v, 4) for k, v in f.items() if isinstance(v, float)})
    print("window  VIX r2 train/test   fwdRV r2 train/test   fwdRV raw r2 test")
    for w in WINDOWS:
        d = out["windows"][str(w)]
        print(f"{w:5d}   {d['vix']['r2_train']:.3f} / {d['vix']['r2_test']:.3f}       "
              f"{d['rv']['r2_train']:.3f} / {d['rv']['r2_test']:.3f}         {d['rv_raw']['r2_test']:.3f}")
    print("two windows:", out["two_windows_vix"], out["two_windows_rv"])


if __name__ == "__main__":
    main()
