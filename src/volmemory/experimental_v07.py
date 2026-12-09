"""v0.7 dealer quote timing around the versioned causal market rules.

AI-assisted implementation, OpenAI tools, 2026-12-09.
Only the hedge decision quote changes between timing modes. Execution,
contracts and cash rules retain their v0.5 order; post_background is identical.
Both existing engines received the documented integer-strike dtype correction.
Donor returns are from a common no-impact path; only completed returns enter
sigma and correlation. No current/future donor return enters today's decision.
Gamma gain describes one explicit stage, not a crash or stability threshold.
References: https://doi.org/10.1111/1467-9965.00036;
https://doi.org/10.1002/sim.8086. New intervention design: research/precision-protocol-v07.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from numbers import Integral
from typing import Any

import numpy as np
from scipy.special import expit

from .black_scholes import call_price_delta
from .config import MarketConfig
from .market import SimulationError, SimulationResult, equicorrelated_innovations
from .metrics import return_metrics


@dataclass(frozen=True)
class TimingIntervention:
    """Explicit interventions; fixed sigma is config.initial_sigma.

    hedge_impact only switches the dealer contribution to price, never the
    contracts, targets, trades, or cash/reserve accounting. donor sources use
    one external return tape with the same initial conditions and calendar.
    """
    hedge_impact: int = 1
    sigma_mode: str = "rolling"
    sigma_source: str = "own"
    correlation_source: str = "own"
    hedge_quote: str = "post_background"

    def __post_init__(self):
        self.validate()

    def validate(self):
        if isinstance(self.hedge_impact, bool) or self.hedge_impact not in (0, 1):
            raise ValueError("hedge_impact must be 0 or 1")
        if self.sigma_mode not in ("rolling", "fixed"):
            raise ValueError("sigma_mode must be rolling or fixed")
        if self.sigma_source not in ("own", "donor"):
            raise ValueError("sigma_source must be own or donor")
        if self.hedge_quote not in ("start", "post_background"):
            raise ValueError("hedge_quote must be start or post_background")
        if self.correlation_source not in ("own", "donor"):
            raise ValueError("correlation_source must be own or donor")


def run_timing(config: MarketConfig, seed: int,
                  intervention: TimingIntervention | None = None,
                  donor_returns=None,
                  record_series: bool = True) -> SimulationResult:
    """Simulate one independent market path; ``steps`` includes burn-in.

    The seed generates fixed individual coefficients and then all agent-time
    noise shocks in advance. Branches for expiry, exposure, or the volatility
    window never consume randomness; hence the same seed permits causal
    comparisons without accidentally changing exogenous shocks.
    """
    config.validate()
    if not config.two_stage:
        raise ValueError("Timing experiment requires two_stage=True; only observed quote may change")
    intervention = intervention or TimingIntervention()
    if not isinstance(intervention, TimingIntervention):
        raise TypeError("intervention must be a TimingIntervention")
    intervention.validate()
    needs_donor = (intervention.correlation_source == "donor" or
                   (intervention.sigma_mode == "rolling" and
                    intervention.sigma_source == "donor"))
    donor = None
    if needs_donor:
        if donor_returns is None:
            raise ValueError("Donor history modes require donor_returns")
        donor = np.array(donor_returns, dtype=float, copy=True)
        if donor.ndim != 1 or len(donor) < config.steps:
            raise ValueError("donor_returns must be one-dimensional with >= steps entries")
        if not np.all(np.isfinite(donor[:config.steps])):
            raise ValueError("donor_returns must be finite over the simulation horizon")
        donor.setflags(write=False)
    if isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    cfg = config
    rng = np.random.default_rng(int(seed))
    nf, nm, nn, nh = (cfg.n_fundamental, cfg.n_momentum,
                      cfg.n_noise, cfg.n_hedgers)
    n = cfg.n_agents
    f_slice = slice(0, nf)
    m_slice = slice(nf, nf + nm)
    noise_slice = slice(nf + nm, nf + nm + nn)
    hedge_slice = slice(nf + nm + nn, n)
    hedge_indices = np.arange(nf + nm + nn, n)
    customer_indices = (nf + nm + np.arange(nh) % nn
                        if nh else np.empty(0, dtype=int))
    weights = rng.uniform(1 - cfg.heterogeneity, 1 + cfg.heterogeneity, n)
    fund_weights = weights[f_slice] / weights[f_slice].sum() if nf else np.empty(0)
    momentum_weights = (weights[m_slice] / weights[m_slice].sum()
                        if nm else np.empty(0))
    noise_weights = (weights[noise_slice] / np.linalg.norm(weights[noise_slice])
                     if nn else np.empty(0))
    noise_shocks = rng.standard_normal((cfg.steps, nn))
    # A separate, pre-generated stream preserves the legacy idiosyncratic
    # shocks and supplies identical external innovations across paired windows.
    common_noise = np.random.default_rng(int(seed) ^ 77110033).standard_normal(cfg.steps)
    perceived_variance = cfg.initial_sigma ** 2 / cfg.annualization
    tape_hash = hashlib.sha256()
    for tape_part in (weights, noise_shocks, common_noise):
        tape_hash.update(np.ascontiguousarray(tape_part).tobytes())
    base_returns = np.empty(cfg.steps)
    hedge_returns = np.empty(cfg.steps)
    raw_hedge_returns = np.empty(cfg.steps)
    dealer_holdings = np.zeros(cfg.steps + 1)
    rebalance_units = np.zeros(cfg.steps)
    rebalance_dollars = np.zeros(cfg.steps)
    total_units = np.zeros(cfg.steps)
    total_dollars = np.zeros(cfg.steps)
    gamma_gain = np.zeros(cfg.steps)
    potential_gamma_gain = np.zeros(cfg.steps)
    aggregate_vanna = np.zeros(cfg.steps)
    d2_positive_fraction = np.zeros(cfg.steps)

    stocks = np.zeros(n)
    cash = np.full(n, cfg.initial_cash, dtype=float)
    reserve_stock = 0.0
    reserve_cash = 0.0
    initial_total_cash = n * cfg.initial_cash
    expected_cash = float(initial_total_cash)
    log_initial = math.log(cfg.initial_price)
    log_price = log_initial
    signal = 0.0
    option_quantity = cfg.contract_size * cfg.exposure
    active_options = bool(nh and option_quantity > 0)
    strikes = np.full(nh, cfg.initial_price, dtype=float)
    phases = (np.floor(np.arange(nh) * cfg.maturity_days / nh).astype(int)
              if nh else np.empty(0, dtype=int))
    remaining = cfg.maturity_days - phases
    prices = np.empty(cfg.steps + 1)
    prices[0] = cfg.initial_price
    returns = np.empty(cfg.steps)
    estimated_vol = np.empty(cfg.steps)
    hedge_observed_prices = np.empty(cfg.steps)
    instantaneous_background_gamma_gain = np.zeros(cfg.steps)
    noise_correlations = np.zeros(cfg.steps)
    perceived_variances = np.empty(cfg.steps)
    annual_root = math.sqrt(cfg.annualization)
    nominal_option_notional = nh * option_quantity * cfg.initial_price
    turnover_rebalance = 0.0
    turnover_total = 0.0
    premium_total = 0.0
    settlement_total = 0.0
    issuances = 0
    settlements = 0
    sigma_floor_hits = 0
    max_cash_error = 0.0
    max_stock_error = 0.0
    interest_factor = math.exp(cfg.risk_free_rate / cfg.annualization)

    series: dict[str, np.ndarray] | None = None
    if record_series:
        series = {
            "prices": prices,
            "hedge_observed_prices": hedge_observed_prices,
            "instantaneous_background_gamma_gain": instantaneous_background_gamma_gain,
            "base_returns": base_returns,
            "hedge_returns": hedge_returns,
            "raw_hedge_returns": raw_hedge_returns,
            "dealer_holdings": dealer_holdings,
            "rebalance_units": rebalance_units,
            "rebalance_dollars": rebalance_dollars,
            "total_units": total_units,
            "total_dollars": total_dollars,
            "gamma_gain": gamma_gain,
            "potential_gamma_gain": potential_gamma_gain,
            "aggregate_vanna": aggregate_vanna,
            "d2_positive_fraction": d2_positive_fraction,
            "noise_correlations": noise_correlations,
            "returns": returns,
            "estimated_volatility": estimated_vol,
            "hedge_orders": np.zeros((cfg.steps, nh)),
            "option_events": np.zeros((cfg.steps, nh), dtype=bool),
            "option_premiums": np.zeros((cfg.steps, nh)),
            "option_settlements": np.zeros((cfg.steps, nh)),
            "option_strikes": np.empty((cfg.steps, nh)),
            "option_remaining_days": np.empty((cfg.steps, nh), dtype=int),
            "execution_prices": np.empty(cfg.steps),
            "base_execution_prices": np.empty(cfg.steps),
            "hedge_execution_prices": np.empty(cfg.steps),
            "intermediate_prices": np.empty(cfg.steps),
            "noise_correlation": noise_correlations,
            "perceived_variance": perceived_variances,
            "base_cash_conservation_error": np.zeros(cfg.steps),
            "base_stock_conservation_error": np.zeros(cfg.steps),
            "aggregate_orders": np.empty(cfg.steps),
            "fundamental_orders": np.empty(cfg.steps),
            "momentum_orders": np.empty(cfg.steps),
            "noise_orders": np.empty(cfg.steps),
            "cash_conservation_error": np.zeros(cfg.steps + 1),
            "stock_conservation_error": np.zeros(cfg.steps + 1),
            "expected_total_cash": np.empty(cfg.steps + 1),
            "cash": np.empty((cfg.steps + 1, n)),
            "stock_holdings": np.empty((cfg.steps + 1, n)),
            "reserve_cash": np.empty(cfg.steps + 1),
            "reserve_stock": np.empty(cfg.steps + 1),
        }
        series["cash"][0] = cash
        series["stock_holdings"][0] = stocks
        series["expected_total_cash"][0] = expected_cash
        series["reserve_cash"][0] = reserve_cash
        series["reserve_stock"][0] = reserve_stock

    def fail(reason: str, step: int, **extra: Any) -> None:
        raise SimulationError(reason, {
            "reason": reason, "step": int(step), "seed": int(seed),
            "config": cfg.to_dict(), **extra,
        })

    for t in range(cfg.steps):
        spot = prices[t]
        perceived_variances[t] = perceived_variance
        if cfg.correlation_strength > 0:
            noise_correlations[t] = (cfg.correlation_strength / (nn - 1)
                                     * expit(cfg.correlation_slope *
                                             (perceived_variance /
                                              cfg.correlation_threshold - 1)))
        if intervention.sigma_mode == "fixed" or t < cfg.window:
            sigma = cfg.initial_sigma
        else:
            history = returns if intervention.sigma_source == "own" else donor
            sigma_raw = float(np.std(history[t - cfg.window:t], ddof=1)) * annual_root
            sigma = max(cfg.sigma_floor, sigma_raw)
            sigma_floor_hits += int(sigma_raw < cfg.sigma_floor)
        estimated_vol[t] = sigma
        option_events = np.zeros(nh, dtype=bool)
        premiums = np.zeros(nh)
        payoffs = np.zeros(nh)

        if active_options:
            matured = (remaining == 0) if t else np.zeros(nh, dtype=bool)
            if np.any(matured):
                payoffs[matured] = option_quantity * np.maximum(
                    spot - strikes[matured], 0.0)
                cash[hedge_indices[matured]] -= payoffs[matured]
                # add.at handles several hedgers sharing the same customer.
                np.add.at(cash, customer_indices[matured], payoffs[matured])
                settlements += int(matured.sum())
                settlement_total += float(payoffs.sum())
                remaining[matured] = cfg.maturity_days
                strikes[matured] = spot
            option_events = np.ones(nh, dtype=bool) if t == 0 else matured
            option_prices, deltas = call_price_delta(
                spot, strikes, remaining / cfg.annualization, sigma,
                cfg.risk_free_rate)
            premiums[option_events] = option_quantity * option_prices[option_events]
            cash[hedge_indices[option_events]] += premiums[option_events]
            np.add.at(cash, customer_indices[option_events], -premiums[option_events])
            issuances += int(option_events.sum())
            premium_total += float(premiums.sum())
        else:
            deltas = np.zeros(nh)

        orders = np.zeros(n)
        fundamental_log_price = log_initial + cfg.fundamental_drift * t
        if nf:
            orders[f_slice] = (cfg.kappa * (fundamental_log_price - log_price)
                               / cfg.price_impact) * fund_weights
        if nm:
            orders[m_slice] = (cfg.beta * math.tanh(signal / cfg.momentum_scale)
                               / cfg.price_impact) * momentum_weights
        if nn:
            innovations = noise_shocks[t]
            if cfg.correlation_strength > 0:
                innovations = equicorrelated_innovations(
                    innovations, common_noise[t], float(noise_correlations[t]))
            orders[noise_slice] = (cfg.noise_sigma / cfg.price_impact
                                   * noise_weights * innovations)
        base_order = float(orders.sum())
        base_log_return = cfg.price_impact * base_order
        intermediate_price = spot
        intermediate_log_price = log_price
        base_execution_price = spot
        if cfg.two_stage:
            if not math.isfinite(base_log_return):
                fail("Nonfinite first-stage log return", t)
            if abs(base_log_return) > cfg.max_abs_log_return:
                fail("Numerical log-return safety limit exceeded; no clipping applied",
                     t, stage="non_dealers", log_return=base_log_return)
            intermediate_log_price = log_price + base_log_return
            try:
                intermediate_price = (spot if base_log_return == 0
                                      else math.exp(intermediate_log_price))
                base_execution_price = math.exp(log_price + 0.5 * base_log_return)
            except OverflowError:
                fail("First-stage price exponent overflow; no clipping applied", t)
            if (not math.isfinite(intermediate_price) or intermediate_price <= 0
                    or not math.isfinite(base_execution_price)
                    or base_execution_price <= 0):
                fail("Nonfinite or underflowed first-stage price", t)
            # Stage one actually executes before dealers observe its price.
            stocks[:nf + nm + nn] += orders[:nf + nm + nn]
            cash[:nf + nm + nn] -= orders[:nf + nm + nn] * base_execution_price
            reserve_stock -= base_order
            reserve_cash += base_order * base_execution_price
            if series is not None:
                series["base_cash_conservation_error"][t] = (
                    math.fsum([*cash, reserve_cash]) - expected_cash)
                series["base_stock_conservation_error"][t] = math.fsum([*stocks, reserve_stock])
        hedge_observed_prices[t] = (intermediate_price if intervention.hedge_quote == "post_background" else spot)
        if active_options:
            rebalance = np.full(nh, t % cfg.hedge_every == 0) | option_events
            if cfg.two_stage and intervention.hedge_quote == "post_background":
                _, deltas = call_price_delta(
                    intermediate_price, strikes, remaining / cfg.annualization,
                    sigma, cfg.risk_free_rate)
            targets = option_quantity * deltas
            hedge_order = np.where(rebalance, targets - stocks[hedge_slice], 0.0)
            orders[hedge_slice] = hedge_order
        else:
            hedge_order = np.zeros(nh)
        aggregate_order = float(orders.sum())
        # Preserve the frozen engine's summation and multiplication order at eta=1.
        # At eta=0 never subtract hedge impact from an already rounded total.
        log_return = (cfg.price_impact * aggregate_order
                      if intervention.hedge_impact == 1 else base_log_return)
        base_returns[t] = base_log_return
        raw_hedge_returns[t] = cfg.price_impact * float(hedge_order.sum())
        hedge_returns[t] = intervention.hedge_impact * raw_hedge_returns[t]
        if not math.isfinite(log_return) or not np.all(np.isfinite(orders)):
            fail("Nonfinite submitted order or log return", t)
        if abs(log_return) > cfg.max_abs_log_return:
            fail("Numerical log-return safety limit exceeded; no clipping applied",
                 t, log_return=log_return,
                 safety_limit=cfg.max_abs_log_return)
        next_log_price = log_price + log_return
        try:
            next_price = spot if log_return == 0 else math.exp(next_log_price)
            if cfg.two_stage:
                hedge_log_return = hedge_returns[t]
                if abs(hedge_log_return) > cfg.max_abs_log_return:
                    fail("Numerical log-return safety limit exceeded; no clipping applied",
                         t, stage="hedgers", log_return=hedge_log_return)
                execution_price = math.exp(intermediate_log_price + 0.5 * hedge_log_return)
            else:
                execution_price = math.exp(log_price + 0.5 * log_return)
                base_execution_price = execution_price
        except OverflowError:
            fail("Price exponent overflow; no clipping applied", t,
                 log_price=next_log_price)
        if (not math.isfinite(next_price) or next_price <= 0
                or not math.isfinite(execution_price) or execution_price <= 0):
            fail("Nonfinite or underflowed price", t, log_price=next_log_price)

        if cfg.two_stage:
            stocks[hedge_slice] += hedge_order
            cash[hedge_slice] -= hedge_order * execution_price
            reserve_stock -= float(hedge_order.sum())
            reserve_cash += float(hedge_order.sum()) * execution_price
        else:
            stocks += orders
            cash -= orders * execution_price
            reserve_stock -= aggregate_order
            reserve_cash += aggregate_order * execution_price
        if interest_factor != 1.0:
            cash *= interest_factor
            reserve_cash *= interest_factor
            expected_cash *= interest_factor
        if not (np.all(np.isfinite(cash)) and np.all(np.isfinite(stocks))
                and math.isfinite(reserve_cash) and math.isfinite(reserve_stock)
                and math.isfinite(expected_cash)):
            fail("Nonfinite account balance", t)
        cash_error = math.fsum([*cash, reserve_cash]) - expected_cash
        stock_error = math.fsum([*stocks, reserve_stock])
        max_cash_error = max(max_cash_error, abs(cash_error))
        max_stock_error = max(max_stock_error, abs(stock_error))
        cash_scale = max(1.0, math.fsum(abs(float(x)) for x in cash)
                         + abs(reserve_cash))
        stock_scale = max(1.0, float(np.abs(stocks).sum()) + abs(reserve_stock))
        if abs(cash_error) > 1e-10 * cash_scale:
            fail("Cash conservation failure", t, error=cash_error, scale=cash_scale)
        if abs(stock_error) > 1e-10 * stock_scale:
            fail("Stock conservation failure", t, error=stock_error, scale=stock_scale)

        dealer_holdings[t + 1] = float(stocks[hedge_slice].sum())
        absolute_hedge = np.abs(hedge_order)
        total_units[t] = float(absolute_hedge.sum())
        rebalance_units[t] = float(absolute_hedge[~option_events].sum())
        total_dollars[t] = float((absolute_hedge * execution_price).sum())
        rebalance_dollars[t] = float((absolute_hedge * execution_price)[~option_events].sum())
        if active_options:
            # Diagnostic of one explicit hedge stage, NOT a global stability threshold.
            # These calculations do not alter orders, balances, or RNG state.
            # gamma_gain remains the Greek with respect to the observed quote.
            # For start, the decision is fixed when the background price moves.
            quote = hedge_observed_prices[t]
            tau = remaining / cfg.annualization
            root_tau = np.sqrt(tau)
            d1 = ((math.log(quote) - np.log(strikes) + cfg.risk_free_rate * tau)
                  / (sigma * root_tau) + 0.5 * sigma * root_tau)
            d2 = d1 - sigma * root_tau
            density = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
            potential_gamma_gain[t] = (cfg.price_impact * option_quantity
                                       * float((density / (sigma * root_tau)).sum()))
            gamma_gain[t] = (intervention.hedge_impact * cfg.price_impact * option_quantity
                             * float((density / (sigma * root_tau))[rebalance].sum()))
            instantaneous_background_gamma_gain[t] = (gamma_gain[t] if intervention.hedge_quote == "post_background" else 0.0)
            aggregate_vanna[t] = option_quantity * float((-density * d2 / sigma).sum())
            d2_positive_fraction[t] = float(np.mean(d2 > 0))
            if not all(math.isfinite(value) for value in (
                    potential_gamma_gain[t], gamma_gain[t], aggregate_vanna[t])):
                fail("Nonfinite v0.5 Greek diagnostic", t, sigma=sigma, quote=quote)
        if t >= cfg.burn_in:
            hedge_dollar_turnover = np.abs(hedge_order) * execution_price
            turnover_total += float(hedge_dollar_turnover.sum())
            turnover_rebalance += float(hedge_dollar_turnover[~option_events].sum())
        returns[t] = log_return
        prices[t + 1] = next_price
        log_price = next_log_price
        signal = (1 - cfg.momentum_alpha) * signal + cfg.momentum_alpha * log_return
        variance_return = (log_return if intervention.correlation_source == "own"
                           else float(donor[t]))
        perceived_variance = (cfg.uncertainty_memory * perceived_variance
                              + (1 - cfg.uncertainty_memory) * variance_return ** 2)

        if series is not None:
            series["hedge_orders"][t] = hedge_order
            series["option_events"][t] = option_events
            series["option_premiums"][t] = premiums
            series["option_settlements"][t] = payoffs
            series["option_strikes"][t] = strikes
            series["option_remaining_days"][t] = remaining
            series["execution_prices"][t] = execution_price
            series["base_execution_prices"][t] = base_execution_price
            series["hedge_execution_prices"][t] = execution_price
            series["intermediate_prices"][t] = intermediate_price
            series["aggregate_orders"][t] = aggregate_order
            series["fundamental_orders"][t] = float(orders[f_slice].sum())
            series["momentum_orders"][t] = float(orders[m_slice].sum())
            series["noise_orders"][t] = float(orders[noise_slice].sum())
            series["cash_conservation_error"][t + 1] = cash_error
            series["stock_conservation_error"][t + 1] = stock_error
            series["expected_total_cash"][t + 1] = expected_cash
            series["cash"][t + 1] = cash
            series["stock_holdings"][t + 1] = stocks
            series["reserve_cash"][t + 1] = reserve_cash
            series["reserve_stock"][t + 1] = reserve_stock
        if active_options:
            remaining -= 1

    # A contract expiring exactly at the simulation boundary is still paid.
    # No new contract is sold after the horizon, and stock is not liquidated.
    terminal_payoffs = np.zeros(nh)
    terminal_matured = (remaining == 0) if active_options else np.zeros(nh, dtype=bool)
    if np.any(terminal_matured):
        terminal_payoffs[terminal_matured] = option_quantity * np.maximum(
            prices[-1] - strikes[terminal_matured], 0.0)
        cash[hedge_indices[terminal_matured]] -= terminal_payoffs[terminal_matured]
        np.add.at(cash, customer_indices[terminal_matured], terminal_payoffs[terminal_matured])
        settlements += int(terminal_matured.sum())
        settlement_total += float(terminal_payoffs.sum())
        cash_error = math.fsum([*cash, reserve_cash]) - expected_cash
        max_cash_error = max(max_cash_error, abs(cash_error))
        if not np.all(np.isfinite(cash)):
            fail("Nonfinite terminal settlement balance", cfg.steps)
        cash_scale = max(1.0, math.fsum(abs(float(x)) for x in cash)
                         + abs(reserve_cash))
        if abs(cash_error) > 1e-10 * cash_scale:
            fail("Terminal cash conservation failure", cfg.steps, error=cash_error)
        if series is not None:
            series["cash"][-1] = cash
            series["cash_conservation_error"][-1] = cash_error
    if series is not None:
        series["terminal_option_settlements"] = terminal_payoffs
        series["terminal_option_events"] = terminal_matured

    observed_returns = returns[cfg.burn_in:]
    metrics = return_metrics(observed_returns, annualization=cfg.annualization)
    denominator = cfg.analysis_steps * nominal_option_notional
    metrics.update({
        "hedge_turnover": turnover_rebalance / denominator if denominator else 0.0,
        "hedge_turnover_total": turnover_total / denominator if denominator else 0.0,
    })
    start = cfg.burn_in
    b, h = base_returns[start:], hedge_returns[start:]
    var_b, var_h = float(np.var(b, ddof=1)), float(np.var(h, ddof=1))
    covariance = float(np.dot(b - b.mean(), h - h.mean()) / (len(b) - 1))
    variance_reconstructed = var_b + var_h + 2 * covariance
    variance_actual = float(np.var(observed_returns, ddof=1))
    telescope_expected = (intervention.hedge_impact * cfg.price_impact
                          * (dealer_holdings[-1] - dealer_holdings[start]))
    if series is not None:
        series["inverse_sigma"] = 1.0 / estimated_vol
    diagnostics = {
        "engine_version": "0.7-timing",
        "hedge_quote": intervention.hedge_quote,
        "gamma_gain_argument": "observed hedge quote; not necessarily contemporaneous background price",
        "instantaneous_background_gamma_mean": float(instantaneous_background_gamma_gain[start:].mean()),
        "intervention": asdict(intervention),
        "random_tape_sha256": tape_hash.hexdigest(),
        "donor_history_used": needs_donor,
        "return_component_max_error": float(np.max(np.abs(returns - base_returns - hedge_returns))),
        "variance_base": var_b,
        "variance_hedge": var_h,
        "covariance_base_hedge": covariance,
        "variance_reconstructed": variance_reconstructed,
        "variance_actual": variance_actual,
        "variance_decomposition_error": variance_actual - variance_reconstructed,
        "hedge_telescoping_sum": float(h.sum()),
        "hedge_telescoping_expected": float(telescope_expected),
        "hedge_telescoping_error": float(h.sum() - telescope_expected),
        "gamma_gain_is_local_explicit_stage_diagnostic": True,
        "seed": int(seed), "n_agents": n,
        "total_steps": cfg.steps, "burn_in": cfg.burn_in,
        "analysis_steps": cfg.analysis_steps,
        "nominal_option_notional": nominal_option_notional,
        "mean_estimated_volatility": float(estimated_vol[cfg.burn_in:].mean()),
        "two_stage": cfg.two_stage,
        "mean_noise_correlation": float(noise_correlations[cfg.burn_in:].mean()),
        "max_noise_correlation": float(noise_correlations.max()),
        "sigma_floor_hits": sigma_floor_hits,
        "max_abs_return": float(np.max(np.abs(returns))),
        "min_price": float(prices.min()), "max_price": float(prices.max()),
        "max_abs_cash_conservation_error": max_cash_error,
        "max_abs_stock_conservation_error": max_stock_error,
        "option_issuances": issuances, "option_settlements": settlements,
        "terminal_option_settlements": int(terminal_matured.sum()),
        "terminal_option_settlement_cash": float(terminal_payoffs.sum()),
        "total_option_premiums": premium_total,
        "total_option_settlement_cash": settlement_total,
        "final_cash": cash.tolist(), "final_stock_holdings": stocks.tolist(),
        "final_reserve_cash": reserve_cash, "final_reserve_stock": reserve_stock,
        "expected_total_cash": expected_cash,
        "final_option_strikes": strikes.tolist(),
        "final_option_remaining_days": remaining.tolist(),
        "option_customer_indices": customer_indices.tolist(),
        "option_hedger_indices": hedge_indices.tolist(),
        "option_quantity_per_hedger": option_quantity if active_options else 0.0,
        "agent_types": (["fundamental"] * nf + ["momentum"] * nm
                        + ["noise"] * nn + ["hedger"] * nh),
        "numeric_safety_limit_is_not_a_market_stability_measure": True,
    }
    return SimulationResult(metrics=metrics, diagnostics=diagnostics, series=series)
