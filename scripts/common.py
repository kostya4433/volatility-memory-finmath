from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from volmem import bs
from volmem.estimators import Estimator
from volmem.market import Params

DATA = ROOT / "data" / "raw"
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
TRAIN_END = "2022-12-31"
PDV_LAGS = 250
LIFE = 63
BASE_BOOK = 0.4
SHORT, LONG = 10, 120


def load_fred(name, column):
    df = pd.read_csv(DATA / name, na_values=["."])
    df.columns = ["date", column]
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna().set_index("date")[column].astype(float)


def sp500_returns():
    px = load_fred("sp500_fred.csv", "close")
    return np.log(px).diff().dropna().rename("r")


def split(series):
    return series.loc[:TRAIN_END], series.loc[pd.Timestamp(TRAIN_END) + pd.Timedelta(days=1):]


def read_json(name):
    return json.loads((RESULTS / name).read_text())


def write_json(name, obj):
    RESULTS.mkdir(exist_ok=True)
    # Strict JSON export
    # A test statistic can be undefined for a constant paired difference.
    # Store null instead of a non-standard JSON NaN token.
    def null_if_undefined(token):
        if token == "NaN":
            return None
        raise ValueError(f"Unexpected infinite value in {name}")

    clean = json.loads(json.dumps(obj, default=float), parse_constant=null_if_undefined)
    (RESULTS / name).write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n")


def sigma_star():
    return read_json("data_summary.json")["sigma_star"]


def base_params(scale=None):
    sig = sigma_star()
    if scale is None:
        scale = read_json("calibration.json")["scale"]
    g = BASE_BOOK * float(bs.g_crit(sig, LIFE / 252))
    return Params(sigma_ref=sig, g=g, scale=scale, life=LIFE)


def est_fixed():
    return Estimator("fixed", sigma=sigma_star(), label="FIXED")


def est_roll(w, label=""):
    return Estimator("rolling", window=w, label=label or f"w={w}")


def est_pdv(which="vix"):
    fit = read_json("pdv_fit.json")[which]
    par = (fit["beta0"], fit["beta1"], fit["beta2"], fit["alpha1"], fit["delta1"],
           fit["alpha2"], fit["delta2"])
    return Estimator("pdv", window=PDV_LAGS, pdv=par, label="PDV" if which == "vix" else "PDV-RV")


def main_arms(p):
    return {
        "NONE": p.with_(g=0.0, estimators=(est_fixed(),)),
        "FIXED": p.with_(estimators=(est_fixed(),)),
        "SHORT": p.with_(estimators=(est_roll(SHORT, "SHORT"),)),
        "LONG": p.with_(estimators=(est_roll(LONG, "LONG"),)),
        "PDV": p.with_(estimators=(est_pdv("vix"),)),
        "PDV-RV": p.with_(estimators=(est_pdv("rv"),)),
    }
