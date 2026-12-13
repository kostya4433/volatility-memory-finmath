import hashlib
import json

import numpy as np

from common import DATA, TRAIN_END, load_fred, split, sp500_returns, write_json
from volmem.metrics import es_hist, stylized_facts, var_hist


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(r):
    out = stylized_facts(r.values)
    out["n"] = int(len(r))
    out["first"] = str(r.index[0].date())
    out["last"] = str(r.index[-1].date())
    loss = -100.0 * r.values
    out["var99"] = var_hist(loss, 0.99)
    out["es975"] = es_hist(loss, 0.975)
    out["max_abs_r"] = float(np.max(np.abs(r.values)) * 100)
    return out


def main():
    r = sp500_returns()
    train, test = split(r)
    vix = load_fred("vixcls_fred.csv", "vix")
    meta = {
        # Snapshot metadata
        "downloaded_utc": "2026-12-13T16:29:14Z",
        "series": {
            "SP500": {"file": "sp500_fred.csv",
                      "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500&cosd=2016-12-12&coed=2026-12-11",
                      "provider": "S&P Dow Jones Indices LLC, retrieved from FRED",
                      "sha256": sha256(DATA / "sp500_fred.csv"),
                      "note": "daily close of the price index, dividends excluded; FRED serves ten years"},
            "VIXCLS": {"file": "vixcls_fred.csv",
                       "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS&cosd=2016-01-01&coed=2026-12-11",
                       "provider": "Chicago Board Options Exchange, retrieved from FRED",
                       "sha256": sha256(DATA / "vixcls_fred.csv"),
                       "note": "daily close of the CBOE Volatility Index, per cent a year"},
        },
        "returns": "log(close_t / close on the previous observed day); holidays dropped, nothing filled",
        "train_end": TRAIN_END,
    }
    (DATA / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    summary = {
        "sigma_star": float(train.std(ddof=1) * np.sqrt(252)),
        "all": describe(r), "train": describe(train), "test": describe(test),
        "vix": {"n": int(len(vix)), "first": str(vix.index[0].date()), "last": str(vix.index[-1].date()),
                "mean_train": float(vix.loc[train.index[0]:TRAIN_END].mean()),
                "mean_test": float(vix.loc[test.index[0]:].mean())},
    }
    write_json("data_summary.json", summary)
    for k in ("train", "test"):
        d = summary[k]
        print(k, d["first"], d["last"], "n =", d["n"],
              {m: round(d[m], 3) for m in ("vol", "kurtosis", "acf_r_1", "acf_abs_1", "acf_abs_5", "acf_abs_20", "leverage", "es975")})
    print("sigma* =", round(summary["sigma_star"], 5))


if __name__ == "__main__":
    main()
