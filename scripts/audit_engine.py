"""Independent numerical audit; does not change the frozen v0.3 engine.

AI-assisted original implementation, OpenAI tools, 2026-12-09.
The reference uses scalar math.erfc, absolute expiry dates, scalar cash ledgers,
and explicit sample-moment formulas. It does NOT call production market,
Black-Scholes, or metrics functions. The comparison layer calls them as the
system under test. Normal shocks follow the declared PCG64 seed contract.
References: https://doi.org/10.1086/260062;
https://doi.org/10.1080/14697688.2016.1267391.
This verifies implementation of the stated rules, not their economic validity.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def reference_call(spot, strike, days, sigma, rate, annualization):
    """Independent scalar formula; normal CDF is math.erfc, not scipy.ndtr."""
    tau = days / annualization
    discount_strike = strike * math.exp(-rate * tau)
    if tau == 0 or sigma == 0:
        gap = spot - discount_strike
        return max(gap, 0.0), float(gap > 0) + 0.5 * float(gap == 0)
    v = sigma * math.sqrt(tau)
    d1 = (math.log(spot) - math.log(strike)
          + (rate + sigma * sigma / 2) * tau) / v
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))
    return (spot * cdf(d1) - discount_strike * cdf(d1 - v), cdf(d1))


def reference_moments(values, annualization=252.0):
    """Scalar sample SD, bias-corrected Fisher kurtosis and biased ACF."""
    x = [float(v) for v in values]
    n = len(x)
    if n < 7 or not all(math.isfinite(v) for v in x):
        raise ValueError("Reference moments require at least seven finite values")
    average = math.fsum(x) / n
    m2 = math.fsum((v - average) ** 2 for v in x) / n
    m4 = math.fsum((v - average) ** 4 for v in x) / n

    def acf(z, lag):
        center = math.fsum(z) / len(z)
        z = [v - center for v in z]
        denominator = math.fsum(v * v for v in z)
        return (math.fsum(z[i] * z[i + lag] for i in range(len(z) - lag))
                / denominator if denominator else float("nan"))

    return {
        "realized_volatility": math.sqrt(annualization * n * m2 / (n - 1)),
        "excess_kurtosis": ((n - 1) / ((n - 2) * (n - 3))
                            * ((n + 1) * (m4 / m2 ** 2 - 3) + 6)
                            if m2 else float("nan")),
        "abs_acf_1_5": math.fsum(acf([abs(v) for v in x], lag)
                                  for lag in range(1, 6)) / 5,
        "return_acf_1": acf(x, 1),
    }


def reference_simulation(cfg, seed):
    """Scalar reference with expiry timestamps, not remaining-day decrements.

    Price evolves multiplicatively rather than through the engine's stored
    log-price. Cash and reserve movements are applied individually. This code
    receives a configuration object only; it calls no production calculation.
    """
    nf, nm, nn, nh = cfg.n_fundamental, cfg.n_momentum, cfg.n_noise, cfg.n_hedgers
    n = nf + nm + nn + nh
    rng = np.random.default_rng(seed)
    weights = list(rng.uniform(1 - cfg.heterogeneity, 1 + cfg.heterogeneity, n))
    shocks = rng.standard_normal((cfg.steps, nn))
    common = np.random.default_rng(seed ^ 77110033).standard_normal(cfg.steps)
    fw = [v / math.fsum(weights[:nf]) for v in weights[:nf]] if nf else []
    mw = ([v / math.fsum(weights[nf:nf + nm]) for v in weights[nf:nf + nm]]
          if nm else [])
    raw_nw = weights[nf + nm:nf + nm + nn]
    nw = ([v / math.sqrt(math.fsum(x * x for x in raw_nw)) for v in raw_nw]
          if nn else [])
    holdings, cash = [0.0] * n, [cfg.initial_cash] * n
    reserve_h = reserve_cash = 0.0
    expected_cash = n * cfg.initial_cash
    price = cfg.initial_price
    returns = []
    # Absolute calendar: next expiry is t + full maturity on a renewal date.
    expiry = [cfg.maturity_days - (i * cfg.maturity_days // nh) for i in range(nh)]
    initial_expiry = list(expiry)
    strikes = [price] * nh
    signal, uncertainty = 0.0, cfg.initial_sigma ** 2 / cfg.annualization
    q = cfg.contract_size * cfg.exposure
    active = bool(q and nh)
    annualization = cfg.annualization
    turnover = turnover_total = 0.0
    series = {key: [] for key in (
        "returns", "option_premiums", "option_settlements", "hedge_orders",
        "estimated_volatility", "noise_correlation", "perceived_variance",
        "option_remaining_days", "option_strikes", "option_events",
        "intermediate_prices", "base_execution_prices", "hedge_execution_prices")}
    series.update(prices=[price], cash=[list(cash)], stock_holdings=[list(holdings)],
                  reserve_cash=[reserve_cash], reserve_stock=[reserve_h],
                  expected_total_cash=[expected_cash])
    for t in range(cfg.steps):
        if t < cfg.window:
            sigma = cfg.initial_sigma
        else:
            past = returns[-cfg.window:]
            mean = math.fsum(past) / len(past)
            sigma = max(cfg.sigma_floor, math.sqrt(annualization
                        * math.fsum((v - mean) ** 2 for v in past) / (len(past) - 1)))
        rho = 0.0
        if cfg.correlation_strength:
            z = cfg.correlation_slope * (uncertainty / cfg.correlation_threshold - 1)
            logistic = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
            rho = cfg.correlation_strength / (nn - 1) * logistic
        events, premiums, payoffs = [False] * nh, [0.0] * nh, [0.0] * nh
        if active:
            for i in range(nh):
                dealer, customer = nf + nm + nn + i, nf + nm + i % nn
                if t == expiry[i]:
                    payoffs[i] = q * max(price - strikes[i], 0)
                    cash[dealer] -= payoffs[i]
                    cash[customer] += payoffs[i]
                    expiry[i], strikes[i], events[i] = t + cfg.maturity_days, price, True
                if t == 0:
                    events[i] = True
                if events[i]:
                    premiums[i] = q * reference_call(price, strikes[i], expiry[i] - t,
                                                     sigma, cfg.risk_free_rate, annualization)[0]
                    cash[dealer] += premiums[i]
                    cash[customer] -= premiums[i]
        orders = [0.0] * n
        for i in range(nf):
            orders[i] = (cfg.kappa * (math.log(cfg.initial_price) + cfg.fundamental_drift * t
                                      - math.log(price)) / cfg.price_impact * fw[i])
        for i in range(nm):
            orders[nf + i] = cfg.beta * math.tanh(signal / cfg.momentum_scale) / cfg.price_impact * mw[i]
        for i in range(nn):
            innovation = math.sqrt(1 - rho) * shocks[t, i] + math.sqrt(rho) * common[t]
            orders[nf + nm + i] = cfg.noise_sigma / cfg.price_impact * nw[i] * innovation
        base = math.fsum(orders)
        intermediate = price * math.exp(cfg.price_impact * base) if cfg.two_stage else price
        hedge = []
        for i in range(nh):
            dealer, order = nf + nm + nn + i, 0.0
            if active and (t % cfg.hedge_every == 0 or events[i]):
                delta = reference_call(intermediate, strikes[i], expiry[i] - t,
                                       sigma, cfg.risk_free_rate, annualization)[1]
                order = q * delta - holdings[dealer]
            orders[dealer] = order
            hedge.append(order)
        r = cfg.price_impact * math.fsum(orders)
        next_price = price * math.exp(r)
        base_execution = (math.sqrt(price * intermediate) if cfg.two_stage
                          else math.sqrt(price * next_price))
        hedge_execution = (math.sqrt(intermediate * next_price) if cfg.two_stage
                           else base_execution)
        for i, qty in enumerate(orders):
            execution = hedge_execution if i >= nf + nm + nn else base_execution
            holdings[i] += qty
            cash[i] -= execution * qty
            reserve_h -= qty
            reserve_cash += execution * qty
        interest = math.exp(cfg.risk_free_rate / annualization)
        cash = [v * interest for v in cash]
        reserve_cash *= interest
        expected_cash *= interest
        if t >= cfg.burn_in:
            turnover_total += math.fsum(abs(qty) * hedge_execution for qty in hedge)
            turnover += math.fsum(abs(qty) * hedge_execution
                                  for i, qty in enumerate(hedge) if not events[i])
        observations = {
            "returns": r, "option_premiums": premiums, "option_settlements": payoffs,
            "hedge_orders": hedge, "estimated_volatility": sigma,
            "noise_correlation": rho, "perceived_variance": uncertainty,
            "option_remaining_days": ([e - t for e in expiry] if active else initial_expiry),
            "option_strikes": list(strikes), "option_events": events,
            "intermediate_prices": intermediate, "base_execution_prices": base_execution,
            "hedge_execution_prices": hedge_execution,
        }
        for key, value in observations.items():
            series[key].append(value)
        series["prices"].append(next_price)
        series["cash"].append(list(cash))
        series["stock_holdings"].append(list(holdings))
        series["reserve_cash"].append(reserve_cash)
        series["reserve_stock"].append(reserve_h)
        series["expected_total_cash"].append(expected_cash)
        returns.append(r)
        signal = (1 - cfg.momentum_alpha) * signal + cfg.momentum_alpha * r
        uncertainty = cfg.uncertainty_memory * uncertainty + (1 - cfg.uncertainty_memory) * r * r
        price = next_price
    terminal_payoffs = [0.0] * nh
    terminal_events = [False] * nh
    if active:
        for i in range(nh):
            if expiry[i] == cfg.steps:
                terminal_events[i] = True
                terminal_payoffs[i] = q * max(price - strikes[i], 0)
                cash[nf + nm + nn + i] -= terminal_payoffs[i]
                cash[nf + nm + i % nn] += terminal_payoffs[i]
        series["cash"][-1] = list(cash)
    series["terminal_option_settlements"] = terminal_payoffs
    series["terminal_option_events"] = terminal_events
    metrics = reference_moments(returns[cfg.burn_in:], annualization)
    denominator = (cfg.steps - cfg.burn_in) * nh * q * cfg.initial_price
    metrics["hedge_turnover"] = turnover / denominator if denominator else 0.0
    metrics["hedge_turnover_total"] = turnover_total / denominator if denominator else 0.0
    return {"series": {k: np.asarray(v) for k, v in series.items()}, "metrics": metrics}


def _error(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a.astype(float) - b.astype(float)))) if a.size else 0.0


def compare_reference(cfg, seed):
    from volmemory.market import run_simulation
    actual = run_simulation(cfg, seed, record_series=True)
    expected = reference_simulation(cfg, seed)
    bounds = {}
    exact = {"option_remaining_days", "option_events", "terminal_option_events"}
    for key, value in expected["series"].items():
        observed = actual.series[key]
        if key in exact:
            np.testing.assert_array_equal(observed, value, err_msg=key)
        else:
            # Tight enough to expose a different target/order/calendar, while
            # accommodating independent multiplication vs log accumulation.
            np.testing.assert_allclose(observed, value, rtol=2e-12, atol=2e-10,
                                       equal_nan=False, err_msg=key)
        bounds[key] = _error(observed, value)
    metric_bounds = {}
    for key, value in expected["metrics"].items():
        np.testing.assert_allclose(actual.metrics[key], value, atol=2e-10, rtol=2e-9,
                                   equal_nan=True, err_msg=key)
        metric_bounds[key] = abs(actual.metrics[key] - value)
    cash_sum = actual.series["cash"].sum(axis=1) + actual.series["reserve_cash"]
    cash_expected = (cfg.n_agents * cfg.initial_cash
                     * np.exp(cfg.risk_free_rate * np.arange(cfg.steps + 1) / cfg.annualization))
    stock_sum = actual.series["stock_holdings"].sum(axis=1) + actual.series["reserve_stock"]
    np.testing.assert_allclose(cash_sum, cash_expected, rtol=2e-12, atol=1e-6)
    np.testing.assert_allclose(stock_sum, 0.0, rtol=0, atol=1e-9)
    return {"seed": seed, "config": cfg.to_dict(), "max_absolute_errors": bounds,
            "metric_absolute_errors": metric_bounds,
            "conservation_max_absolute_errors": {
                "cash_including_interest": _error(cash_sum, cash_expected),
                "stock": float(np.max(np.abs(stock_sum)))},
            "observed_domain": {
                "price_range": [float(actual.series["prices"].min()), float(actual.series["prices"].max())],
                "sigma_range": [float(actual.series["estimated_volatility"].min()), float(actual.series["estimated_volatility"].max())],
                "max_absolute_log_return": float(np.max(np.abs(actual.series["returns"]))),
                "remaining_days_range": [int(actual.series["option_remaining_days"].min()), int(actual.series["option_remaining_days"].max())]}}


def check_greeks_and_prices():
    from scipy.integrate import quad
    from volmemory.black_scholes import call_price_delta, put_price
    max_price, max_delta, max_gamma, max_gamma_scaled = 0.0, 0.0, 0.0, 0.0
    count = 0
    for spot in (70.0, 100.0, 140.0):
        for tau in (1 / 252, 63 / 252, 2.0):
            for sigma in (1e-4, .01, .1, .2, .5, 1.0, 2.0):
                for rate in (-.03, 0.0, .05):
                    price, delta = call_price_delta(spot, 100, tau, sigma, rate)
                    expected_price, expected_delta = reference_call(spot, 100, tau * 252,
                                                                    sigma, rate, 252)
                    np.testing.assert_allclose([price, delta], [expected_price, expected_delta],
                                               atol=2e-12, rtol=2e-10)
                    discount = 100 * math.exp(-rate * tau)
                    if not -2e-12 <= price <= spot + 2e-12 or not 0 <= delta <= 1:
                        raise AssertionError("Call price/delta bounds failed")
                    if price < max(spot - discount, 0) - 2e-12:
                        raise AssertionError("Call lower bound failed")
                    max_price = max(max_price, abs(price - expected_price))
                    max_delta = max(max_delta, abs(delta - expected_delta))
                    # A central delta derivative checks gamma; avoid a bump
                    # larger than a tiny distribution's transition scale.
                    d1 = (math.log(spot / 100) + (rate + sigma*sigma/2)*tau)/(sigma*math.sqrt(tau))
                    analytic_gamma = math.exp(-d1*d1/2)/(math.sqrt(2*math.pi)*spot*sigma*math.sqrt(tau))
                    bump = min(1e-3, spot*sigma*math.sqrt(tau)*1e-3)
                    numeric_gamma = (call_price_delta(spot+bump,100,tau,sigma,rate)[1]
                                     -call_price_delta(spot-bump,100,tau,sigma,rate)[1])/(2*bump)
                    np.testing.assert_allclose(numeric_gamma, analytic_gamma, atol=2e-7, rtol=3e-6)
                    max_gamma = max(max_gamma, abs(numeric_gamma - analytic_gamma))
                    max_gamma_scaled = max(max_gamma_scaled, abs(numeric_gamma - analytic_gamma)/(1+abs(analytic_gamma)))
                    # Put parity is not an independent price oracle; merely
                    # tolerate documented machine-epsilon cancellation here.
                    if put_price(spot,100,tau,sigma,rate) < -2e-12:
                        raise AssertionError("Materially negative put")
                    count += 1
    integration = []
    for spot,tau,sigma,rate in ((70,.25,.3,.01),(100,.25,.2,-.03),(140,2,.4,.05),(100,1/252,.2,0)):
        z0=(math.log(100/spot)-(rate-sigma*sigma/2)*tau)/(sigma*math.sqrt(tau))
        integrand=lambda z: math.exp(-rate*tau)*(spot*math.exp((rate-sigma*sigma/2)*tau+sigma*math.sqrt(tau)*z)-100)*math.exp(-z*z/2)/math.sqrt(2*math.pi)
        expected, integration_error=quad(integrand,max(z0,-12),12,epsabs=1e-11,epsrel=1e-11)
        observed=call_price_delta(spot,100,tau,sigma,rate)[0]
        np.testing.assert_allclose(observed,expected,rtol=2e-10,atol=2e-10)
        integration.append({"spot":spot,"tau":tau,"sigma":sigma,"rate":rate,
                            "absolute_error":abs(observed-expected),"quadrature_error_estimate":integration_error})
    return {"formula_grid_cases":count,
            "tested_domain":{"spot_values":[70,100,140],"strike":100,
                             "maturity_years":[1/252,63/252,2],
                             "annual_volatility_values":[1e-4,.01,.1,.2,.5,1,2],
                             "annual_rate_values":[-.03,0,.05]},
            "max_price_absolute_error":max_price,
            "max_delta_absolute_error":max_delta,"max_gamma_absolute_error":max_gamma,
            "max_gamma_error_divided_by_one_plus_absolute_gamma":max_gamma_scaled,
            "independent_payoff_integrals":integration}


def check_invariances(cfg, seed):
    from volmemory.market import run_simulation
    base = replace(cfg, steps=180, burn_in=130, window=20)
    original = run_simulation(base,seed,True)
    errors = {}
    for multiplier in (1e-6,1e6):
        scaled=run_simulation(replace(base, initial_price=base.initial_price*multiplier,
                                     initial_cash=base.initial_cash*multiplier),seed,True)
        for key in ("prices","cash","reserve_cash","option_premiums","option_settlements"):
            np.testing.assert_allclose(scaled.series[key]/multiplier, original.series[key],
                                       rtol=1e-10,atol=3e-8,err_msg=f"scale {multiplier} {key}")
        for key in original.metrics:
            np.testing.assert_allclose(scaled.metrics[key],original.metrics[key],atol=2e-10,rtol=2e-9)
        errors[str(multiplier)]={"price_error_rescaled":_error(scaled.series["prices"]/multiplier,original.series["prices"]),
                                 "cash_error_rescaled":_error(scaled.series["cash"]/multiplier,original.series["cash"]),
                                 "return_error":_error(scaled.series["returns"],original.series["returns"])}
    extended=run_simulation(replace(base,steps=211),seed,True)
    for key in ("prices","returns","estimated_volatility","noise_correlation","hedge_orders"):
        np.testing.assert_array_equal(original.series[key],extended.series[key][:len(original.series[key])])
    # Horizon cash intentionally differs if the shorter run cash-settles a
    # terminal expiry instead of rolling it over; do not test wrong identity.
    zero=run_simulation(replace(base,exposure=0,window=10),seed,True)
    zero_long=run_simulation(replace(base,exposure=0,window=120),seed,True)
    np.testing.assert_array_equal(zero.series["prices"],zero_long.series["prices"])
    # Every sigma and public uncertainty value is reconstructed from prices
    # available strictly before that day's first price update.
    u=base.initial_sigma**2/base.annualization
    for t in range(base.steps):
        np.testing.assert_allclose(original.series["perceived_variance"][t],u,atol=1e-15,rtol=1e-12)
        if t>=base.window:
            known=np.diff(np.log(original.series["prices"][t-base.window:t+1]))
            expected=reference_moments(known,base.annualization)["realized_volatility"]
            np.testing.assert_allclose(original.series["estimated_volatility"][t],max(base.sigma_floor,expected),atol=2e-12,rtol=2e-10)
        u=base.uncertainty_memory*u+(1-base.uncertainty_memory)*original.series["returns"][t]**2
    return {"scaling":errors,"future_horizon_prefix_exact":True,"zero_exposure_window_placebo_exact":True,
            "lagged_sigma_reconstructed_from_prices":True,"lagged_uncertainty_reconstructed":True}


def documented_limitations(cfg):
    from volmemory.black_scholes import call_price_delta, put_price
    from volmemory.market import run_simulation
    result=[]
    for args in ((100,100,1,.2,-1000),(100,100,1e-30,1e-310,0)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                output=call_price_delta(*args)
                value=[float(x) if math.isfinite(float(x)) else str(float(x)) for x in output]
            except Exception as error:
                value={"exception":type(error).__name__,"message":str(error)}
        result.append({"issue":"Extreme finite BS inputs can return nonfinite outputs",
                       "input":list(args),"observed":value,"warnings":[str(w.message) for w in caught],
                       "affects_tested_operating_domain":False})
    result.append({"issue":"Put parity loses tiny positive tail value through cancellation",
                   "input":[100,1,.01,.01,.03],"observed":put_price(100,1,.01,.01,.03),
                   "affects_current_call_hedging":False})
    for fields in ({"risk_free_rate":200000.},{"initial_sigma":1e308}):
        try:
            run_simulation(replace(cfg,steps=160,burn_in=130,**fields),82509999)
            outcome={"exception":None}
        except Exception as error:
            outcome={"exception":type(error).__name__,"has_simulation_diagnostics":bool(getattr(error,"diagnostics",{}))}
        result.append({"issue":"Some pre-loop numerical failures lack SimulationError diagnostics",
                       "input_overrides":fields,"observed":outcome,"affects_tested_operating_domain":False})
    result.append({"issue":"XOR-derived RNG namespaces can overlap for seeds a and a^77110033",
                   "recommendation":"Use domain-separated SeedSequence streams in a future declared engine version; do not mutate frozen v0.3 outputs."})
    path=ROOT/"results/final/runs.csv"
    if path.exists():
        with path.open() as handle:
            seeds={int(row["seed"]) for row in csv.DictReader(handle)}
        collisions=sorted(seeds & {seed^77110033 for seed in seeds})
        if collisions:
            raise AssertionError(f"Frozen study has RNG namespace collisions: {collisions}")
        result[-1]["frozen_study_seed_namespace_collisions"]=collisions
        result[-1]["frozen_study_distinct_seeds"]=len(seeds)
    result.append({"issue":"Changing agent counts shifts the idiosyncratic RNG stream",
                   "recommendation":"For a hedge ablation with common randomness, retain dealer accounts and set exposure=0 rather than deleting agents."})
    return result


def build_audit(config_path=ROOT/"configs/baseline.json"):
    from volmemory.config import MarketConfig
    base=MarketConfig.from_dict(json.loads(Path(config_path).read_text()))
    cases=[]
    for exposure in (.5,1.5):
        for window in (10,120):
            cases.append((f"corner_e{exposure}_w{window}",replace(base,steps=320,burn_in=130,exposure=exposure,window=window)))
    cases += [
        ("baseline_e1_w20",replace(base,steps=320,burn_in=130)),
        ("one_day_shared_buyers_positive_rate",replace(base,n_fundamental=3,n_momentum=2,n_noise=2,n_hedgers=5,correlation_strength=.8,steps=65,burn_in=20,window=7,maturity_days=1,hedge_every=3,risk_free_rate=.03)),
        ("legacy_terminal_negative_rate",replace(base,n_fundamental=3,n_momentum=2,n_noise=2,n_hedgers=5,correlation_strength=0,two_stage=False,steps=63,burn_in=20,window=7,maturity_days=7,hedge_every=3,risk_free_rate=-.03)),
        ("no_fundamental_or_trend",replace(base,n_fundamental=0,n_momentum=0,n_noise=2,n_hedgers=3,correlation_strength=1,steps=80,burn_in=20,window=7,maturity_days=2,hedge_every=4)),
    ]
    report={"schema_version":1,"audit_version":"0.4-reference","created_at_utc":datetime.now(timezone.utc).isoformat(),
            "scope":"Independent engineering audit of unchanged v0.3 engine; not additional hypothesis tests",
            "status":"running","checks":{},"failures":[]}
    files=["src/volmemory/market.py","src/volmemory/black_scholes.py","src/volmemory/metrics.py","src/volmemory/config.py","scripts/audit_engine.py"]
    report["input_sha256"]={file:hashlib.sha256((ROOT/file).read_bytes()).hexdigest() for file in files}
    report["config_path"]=str(Path(config_path).resolve())
    report["config_sha256"]=hashlib.sha256(Path(config_path).read_bytes()).hexdigest()
    for i,(name,cfg) in enumerate(cases):
        try:report["checks"][name]=compare_reference(cfg,82501000+i)
        except Exception as error:report["failures"].append({"check":name,"exception":type(error).__name__,"message":str(error)})
    for name,check in (("pricing_and_greeks",check_greeks_and_prices),
                       ("invariances_and_causality",lambda:check_invariances(base,82502000)),
                       ("documented_numerical_limitations",lambda:documented_limitations(base))):
        try:report["checks"][name]=check()
        except Exception as error:report["failures"].append({"check":name,"exception":type(error).__name__,"message":str(error)})
    trajectory_checks=[value for value in report["checks"].values()
                       if isinstance(value,dict) and "max_absolute_errors" in value]
    report["summary"]={
        "trajectory_cases_passed":len(trajectory_checks),
        "trajectory_cases_planned":len(cases),
        "max_absolute_trajectory_errors":{
            key:max((value["max_absolute_errors"][key] for value in trajectory_checks),default=None)
            for key in ("prices","returns","cash","stock_holdings","option_premiums",
                        "option_settlements","hedge_orders","estimated_volatility","option_remaining_days")},
        "current_engine_modified":False,
        "interpretation":"Numerical agreement with a separate implementation of the stated rules; economic assumptions and inference remain separate questions."}
    report["status"]="passed_with_documented_limitations" if not report["failures"] else "failed"
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"configs/baseline.json")
    parser.add_argument("--out",type=Path,default=ROOT/"results/verification/engine_reference_v04.json")
    args=parser.parse_args()
    report=build_audit(args.config)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"status":report["status"],"checks":len(report["checks"]),"failures":report["failures"],"output":str(args.out)},ensure_ascii=False))
    return 1 if report["failures"] else 0


if __name__=="__main__":
    raise SystemExit(main())
