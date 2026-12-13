from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
PHI0 = INV_SQRT_2PI


def npdf(x):
    return INV_SQRT_2PI * np.exp(-0.5 * np.square(x))


def d1_d2(S, K, tau, sigma, r=0.0):
    vol = sigma * np.sqrt(tau)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / vol
    return d1, d1 - vol


def call_price(S, K, tau, sigma, r=0.0):
    d1, d2 = d1_d2(S, K, tau, sigma, r)
    return S * ndtr(d1) - K * np.exp(-r * tau) * ndtr(d2)


def put_price(S, K, tau, sigma, r=0.0):
    d1, d2 = d1_d2(S, K, tau, sigma, r)
    return K * np.exp(-r * tau) * ndtr(-d2) - S * ndtr(-d1)


def call_delta(S, K, tau, sigma, r=0.0):
    return ndtr(d1_d2(S, K, tau, sigma, r)[0])


def gamma(S, K, tau, sigma, r=0.0):
    d1 = d1_d2(S, K, tau, sigma, r)[0]
    return npdf(d1) / (S * sigma * np.sqrt(tau))


def vega(S, K, tau, sigma, r=0.0):
    return S * npdf(d1_d2(S, K, tau, sigma, r)[0]) * np.sqrt(tau)


def call_theta(S, K, tau, sigma, r=0.0):
    d1, d2 = d1_d2(S, K, tau, sigma, r)
    return -S * npdf(d1) * sigma / (2.0 * np.sqrt(tau)) - r * K * np.exp(-r * tau) * ndtr(d2)


def atm_call_price(S, tau, sigma):
    return S * (2.0 * ndtr(0.5 * sigma * np.sqrt(tau)) - 1.0)


def atm_call_delta(tau, sigma):
    return ndtr(0.5 * sigma * np.sqrt(tau))


def implied_vol(price, S, K, tau, r=0.0, lo=1e-6, hi=5.0):
    lower = max(S - K * math.exp(-r * tau), 0.0)
    if not (lower < price < S):
        return float("nan")
    return brentq(lambda s: float(call_price(S, K, tau, s, r)) - price, lo, hi, xtol=1e-12)


def crr_price(S, K, tau, sigma, r=0.0, steps=500, kind="call", american=False):
    dt = tau / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    disc = math.exp(-r * dt)
    q = (math.exp(r * dt) - d) / (u - d)
    j = np.arange(steps + 1)
    ST = S * u ** j * d ** (steps - j)
    sign = 1.0 if kind == "call" else -1.0
    V = np.maximum(sign * (ST - K), 0.0)
    for n in range(steps - 1, -1, -1):
        V = disc * (q * V[1:] + (1.0 - q) * V[:-1])
        if american:
            j = np.arange(n + 1)
            Sn = S * u ** j * d ** (n - j)
            V = np.maximum(V, sign * (Sn - K))
    return float(V[0])


def leland_number(sigma, k_roundtrip, dt):
    return math.sqrt(2.0 / math.pi) * k_roundtrip / (sigma * np.sqrt(dt))


def leland_vol(sigma, k_roundtrip, dt, seller=True):
    le = leland_number(sigma, k_roundtrip, dt)
    var = sigma ** 2 * (1.0 + le if seller else 1.0 - le)
    return np.sqrt(np.where(var > 0, var, np.nan))


def g_crit(sigma, tau):
    return sigma * np.sqrt(tau) / PHI0
