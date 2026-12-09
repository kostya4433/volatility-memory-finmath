"""Vectorised European option valuation and hedge ratios without dividends.

AI-assisted original implementation, OpenAI tools, 2026-12-08.
Method reference: Black and Scholes (1973), https://doi.org/10.1086/260062.
Volatility is an annualised pricing input, not a prescribed market volatility.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr


def _scalar_or_array(value: np.ndarray):
    return float(value) if value.ndim == 0 else value


def call_price_delta(spot, strike, time_to_maturity, volatility,
                     risk_free_rate=0.0):
    """Return (call price, call delta), supporting NumPy broadcasting.

    Maturity is measured in years. At expiry the delta convention is 0, 1/2,
    or 1 for an out-of-, at-, or in-the-money call. At zero volatility the
    deterministic discounted-payoff limit is used. Inputs must be finite;
    spot/strike strictly positive and maturity/volatility nonnegative.
    """
    s, k, tau, sigma, rate = np.broadcast_arrays(
        *[np.asarray(value, dtype=float) for value in
          (spot, strike, time_to_maturity, volatility, risk_free_rate)])
    if not all(np.all(np.isfinite(value)) for value in (s, k, tau, sigma, rate)):
        raise ValueError("Black-Scholes inputs must be finite")
    if np.any(s <= 0) or np.any(k <= 0):
        raise ValueError("Spot and strike must be strictly positive")
    if np.any(tau < 0) or np.any(sigma < 0):
        raise ValueError("Maturity and volatility must be nonnegative")
    discounted_strike = k * np.exp(-rate * tau)
    deterministic_gap = s - discounted_strike
    price = np.maximum(deterministic_gap, 0.0)
    delta = np.where(deterministic_gap > 0, 1.0,
                     np.where(deterministic_gap < 0, 0.0, 0.5))
    active = (tau > 0) & (sigma > 0)
    # Masked flat indexing also works for scalar (zero-dimensional) inputs.
    if np.any(active):
        root_tau = np.sqrt(tau[active])
        scaled_sigma = sigma[active] * root_tau
        d1 = ((np.log(s[active] / k[active]) + rate[active] * tau[active])
              / scaled_sigma + 0.5 * scaled_sigma)
        d2 = d1 - scaled_sigma
        delta = np.array(delta, copy=True)
        price = np.array(price, copy=True)
        delta[active] = ndtr(d1)
        price[active] = (s[active] * delta[active]
                         - discounted_strike[active] * ndtr(d2))
    return _scalar_or_array(price), _scalar_or_array(delta)


def call_price(spot, strike, time_to_maturity, volatility, risk_free_rate=0.0):
    return call_price_delta(spot, strike, time_to_maturity, volatility,
                            risk_free_rate)[0]


def call_delta(spot, strike, time_to_maturity, volatility, risk_free_rate=0.0):
    return call_price_delta(spot, strike, time_to_maturity, volatility,
                            risk_free_rate)[1]


def put_price(spot, strike, time_to_maturity, volatility, risk_free_rate=0.0):
    """European put obtained by exact put-call parity."""
    call = call_price(spot, strike, time_to_maturity, volatility, risk_free_rate)
    value = (np.asarray(call) - np.asarray(spot)
             + np.asarray(strike) * np.exp(-np.asarray(risk_free_rate)
                                           * np.asarray(time_to_maturity)))
    return _scalar_or_array(np.asarray(value))
