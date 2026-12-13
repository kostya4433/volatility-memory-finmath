# The one-option fixed point follows with_dealer in Financial Mathematics Seminar 11 (D. Bashminova, HSE FCS).

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from .bs import INV_SQRT_2PI, PHI0, atm_call_delta, atm_call_price, call_price
from .estimators import ANNUAL, Estimator, pdv_vol, tspl_weights
from .kirman import sentiment_path

GOLDEN = 0.6180339887498949


@dataclass(frozen=True)
class Params:

    n_crowd: int = 100
    n_fund: int = 40
    n_noise: int = 40
    n_dealer: int = 63
    eps: float = 0.0005
    h: float = 0.8
    kappa0: float = 0.353
    sig_noise0: float = 0.0059
    scale: float = 1.0
    depth: float = 1000.0
    g: float = 0.1
    s0: float = 100.0
    life: int = 63
    sigma_ref: float = 0.2
    estimators: tuple = (Estimator("fixed"),)
    shares: tuple = (1.0,)
    k_leland: float = 0.0
    sigma_floor: float = 0.01
    steps: int = 2000
    burn: int = 500
    branch_rule: str = "previous"

    def with_(self, **kw):
        return replace(self, **kw)


def assign_estimators(n_dealer, shares):
    cum = np.cumsum(np.asarray(shares, float))
    cum = cum / cum[-1]
    u = np.mod((np.arange(n_dealer) + 0.5) * GOLDEN, 1.0)
    return np.searchsorted(cum, u, side="right").clip(0, len(shares) - 1)


def exogenous(p: Params, seed: int):
    s_crowd, s_noise, s_het, s_ident = np.random.SeedSequence(seed).spawn(4)
    T = p.steps + p.burn
    n_path = sentiment_path(T, np.random.default_rng(s_crowd), p.n_crowd, p.eps, p.h)
    rng = np.random.default_rng(s_het)
    wf = rng.uniform(0.5, 1.5, p.n_fund)
    wf /= wf.sum()
    bn = rng.uniform(0.5, 1.5, p.n_noise)
    bn /= np.sqrt(np.sum(bn ** 2))
    buyer = rng.integers(0, p.n_noise, p.n_dealer)
    z = np.random.default_rng(s_noise).standard_normal((T + 1, p.n_noise))
    z[0] = 0.0
    return {"n_path": n_path, "wf": wf, "bn": bn, "buyer": buyer, "z": z,
            "ident_seed": s_ident}


def simulate(p: Params, seed: int, exo=None, full=False, decompose=False):
    if p.branch_rule not in ("previous", "external"):
        raise ValueError("branch_rule must be 'previous' or 'external'")
    if exo is None:
        exo = exogenous(p, seed)
    T = p.steps + p.burn
    nD, L = p.n_dealer, p.life
    a = p.depth
    kappa = p.scale * p.kappa0
    sig_n = p.scale * p.sig_noise0
    f = np.log(p.s0)
    Tc = kappa * a / p.n_crowd
    Q = p.g * a
    q = Q / nD
    tauL = L / ANNUAL
    sqrt_tauL = np.sqrt(tauL)
    delta_ref = float(atm_call_delta(tauL, p.sigma_ref))
    supply = Q * delta_ref
    dt = 1.0 / ANNUAL

    n_path = exo["n_path"]
    wf, bn, buyer, z = exo["wf"], exo["bn"], exo["buyer"], exo["z"]
    ident = np.random.default_rng(exo["ident_seed"])

    orders = sig_n * a * bn[None, :] * z
    inv = np.cumsum(orders.sum(axis=1))
    x = n_path / p.n_crowd
    base = f + kappa * (2.0 * x - 1.0) + inv / a

    est_of = assign_estimators(nD, p.shares)
    ests = p.estimators
    kernels = {}
    for j, e in enumerate(ests):
        if e.kind == "pdv":
            kernels[j] = (tspl_weights(e.pdv[3], e.pdv[4], e.window),
                          tspl_weights(e.pdv[5], e.pdv[6], e.window))
    offset = (np.arange(nD) * L) // nD
    logK = np.full(nD, base[0])
    h = np.zeros(nD)
    cash_d = np.zeros(nD)
    ccash = np.zeros(nD)
    issue_sig = np.full(nD, p.sigma_ref)
    issue_day = np.zeros(nD, dtype=np.int64)
    issue_S = np.full(nD, p.s0)
    fees = 0.0

    state = np.where(np.arange(p.n_crowd) < n_path[0], 1.0, -1.0)
    pos_c = Tc * state
    cash_c = np.zeros(p.n_crowd)
    pos_n = np.zeros(p.n_noise)
    cash_n = np.zeros(p.n_noise)
    pos_f = np.zeros(p.n_fund)
    cash_f = np.zeros(p.n_fund)

    logp = np.empty(T + 1)
    r = np.zeros(T + 1)
    gain = np.zeros(T + 1)
    nroots = np.ones(T + 1, dtype=np.int64)
    r_rehedge = np.zeros(T + 1)
    turnover = np.zeros(T + 1)
    sig_log = np.full((T + 1, len(ests)), p.sigma_ref)
    imbalance = 0.0
    c_pnl, c_sig, c_rv, c_day = [], [], [], []

    p_prev = base[0]
    for t in range(T + 1):
        n_ret = t - 1
        sig_e = np.empty(len(ests))
        for j, e in enumerate(ests):
            if e.kind == "rolling" and n_ret >= e.window:
                s = np.sqrt(ANNUAL) * r[t - e.window:t].std(ddof=1)
            elif e.kind == "pdv" and n_ret >= e.window:
                w1, w2 = kernels[j]
                s = pdv_vol(r[t - e.window:t], e.pdv, w1, w2)
            elif e.kind == "fixed":
                s = e.sigma
            else:
                s = p.sigma_ref
            sig_e[j] = max(s, p.sigma_floor)
        sig_log[t] = sig_e
        sig_h = sig_e
        if p.k_leland > 0.0:
            le = np.sqrt(2.0 / np.pi) * p.k_leland / (sig_e * np.sqrt(dt))
            sig_h = sig_e * np.sqrt(1.0 + le)
        sig = sig_h[est_of]

        m = np.mod(offset - t, L)
        roll = m == 0
        alive = ~roll
        vol = sig[alive] * np.sqrt(m[alive] * dt)
        lk = logK[alive]
        half = 0.5 * vol
        const = float(atm_call_delta(tauL, sig[roll]).sum()) if roll.any() else 0.0
        coef = p.g / nD

        def G(pp):
            d1 = (pp - lk) / vol + half
            return coef * float((INV_SQRT_2PI * np.exp(-0.5 * d1 * d1) / vol).sum())

        g_sup = coef * PHI0 * float((1.0 / vol).sum())

        def clear(b, start):

            def F(pp):
                return pp - b - p.g * ((ndtr((pp - lk) / vol + half).sum() + const) / nD - delta_ref)

            lo = b - abs(p.g) - 1e-9
            hi = b + abs(p.g) + 1e-9
            if g_sup < 0.98:
                pp = start
                for _ in range(40):
                    step = F(pp) / (1.0 - G(pp))
                    pp -= step
                    if abs(step) < 1e-12:
                        if lo <= pp <= hi:
                            return pp, 1
                        break
                return brentq(F, lo, hi, xtol=1e-13), 1
            grid = np.linspace(lo, hi, 801)
            d1g = (grid[:, None] - lk[None, :]) / vol[None, :] + half[None, :]
            Fg = grid - b - p.g * ((ndtr(d1g).sum(axis=1) + const) / nD - delta_ref)
            up = np.flatnonzero((Fg[:-1] <= 0.0) & (Fg[1:] > 0.0))
            mid = 0.5 * (grid[up] + grid[up + 1])
            reference = b if p.branch_rule == "external" else p_prev
            i = up[np.argmin(np.abs(mid - reference))]
            return brentq(F, grid[i], grid[i + 1], xtol=1e-13), len(up)

        pt, nroots[t] = clear(base[t], p_prev + (base[t] - base[t - 1] if t > 0 else 0.0))
        if decompose and t > 0:
            r_rehedge[t] = clear(base[t - 1], p_prev)[0] - p_prev
        logp[t] = pt
        gain[t] = G(pt)
        S = np.exp(pt)
        if t > 0:
            r[t] = pt - p_prev

        h_new = np.empty(nD)
        h_new[alive] = q * ndtr((pt - lk) / vol + half)
        h_new[roll] = q * atm_call_delta(tauL, sig[roll])
        if t == 0:
            h[:] = h_new
            ccash[:] = -h_new * S
            issue_S[:] = S
            logK[:] = pt
            pos_f = a * wf * (f - pt)
        else:
            for k in np.flatnonzero(roll):
                payoff = q * max(S - np.exp(logK[k]), 0.0)
                pnl = ccash[k] + h[k] * S - payoff
                if issue_day[k] >= p.burn:
                    life_r = r[t - L + 1:t + 1]
                    c_pnl.append(pnl / (q * issue_S[k]) if q != 0 else 0.0)
                    c_sig.append(issue_sig[k])
                    c_rv.append(np.sqrt(ANNUAL * np.mean(life_r ** 2)))
                    c_day.append(t)
                prem = q * float(atm_call_price(S, tauL, sig[k]))
                cash_d[k] += prem - payoff
                cash_n[buyer[k]] += payoff - prem
                logK[k] = pt
                issue_sig[k] = sig[k]
                issue_day[k] = t
                issue_S[k] = S
                ccash[k] = prem - h_new[k] * S
            dh = h_new - h
            trade = np.abs(dh) * S
            turnover[t] = trade.sum()
            cash_d -= dh * S
            ccash[alive] -= dh[alive] * S
            if p.k_leland > 0.0:
                cost = 0.5 * p.k_leland * trade
                cash_d -= cost
                # Attribute the fee on the net stock trade to the contract held
                # after clearing. On a roll, only the replacement bears this fee.
                ccash -= cost
                fees += cost.sum()
            h = h_new
            dn = int(n_path[t] - n_path[t - 1])
            if dn != 0:
                side = -1.0 if dn > 0 else 1.0
                who = ident.choice(np.flatnonzero(state == side), size=abs(dn), replace=False)
                state[who] = -side
                new_c = Tc * state
                cash_c -= (new_c - pos_c) * S
                pos_c = new_c
            pos_n = pos_n + orders[t]
            cash_n -= orders[t] * S
            new_f = a * wf * (f - pt)
            cash_f -= (new_f - pos_f) * S
            pos_f = new_f
        total = pos_c.sum() + pos_n.sum() + pos_f.sum() + h.sum()
        imbalance = max(imbalance, abs(total - supply))
        p_prev = pt

    S_T = np.exp(logp[-1])
    m_end = np.mod(offset - T, L)
    m_end = np.where(m_end == 0, L, m_end)
    opt = q * call_price(S_T, np.exp(logK), m_end * dt, p.sigma_ref)
    out = {
        "logp": logp, "r": r, "x": x, "gain": gain, "nroots": nroots,
        "turnover": turnover, "sigma_hat": sig_log, "base": base, "r_rehedge": r_rehedge,
        "imbalance": imbalance, "fees": fees, "Q": Q, "q": q,
        "contract_pnl": np.array(c_pnl), "contract_sigma": np.array(c_sig),
        "contract_rv": np.array(c_rv), "contract_day": np.array(c_day),
        "wealth": {
            "crowd": cash_c + pos_c * S_T,
            "fundamentalist": cash_f + pos_f * S_T,
            "noise": cash_n + pos_n * S_T,
            "dealer": cash_d + h * S_T - opt,
        },
        "cash_total": float(cash_c.sum() + cash_f.sum() + cash_n.sum() + cash_d.sum()),
    }
    out["wealth"]["noise"] = out["wealth"]["noise"] + np.bincount(buyer, weights=opt, minlength=p.n_noise)
    if not full:
        out.pop("base")
    if not decompose:
        out.pop("r_rehedge")
    return out
