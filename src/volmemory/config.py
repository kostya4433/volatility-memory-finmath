"""Configuration for an original, deliberately simplified agent-based market.

AI-assisted original implementation, OpenAI tools, 2026-12-08; revised 2026-12-09.
Method references: https://arxiv.org/abs/1807.11751 (heterogeneous
trading rules; the present model is NOT an exact replication),
https://doi.org/10.2307/2171927 (rolling variance estimation),
https://doi.org/10.1080/14697688.2016.1267391 (correlated trading signals).
Parameter values are hypotheses/calibration inputs, not empirical findings.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from math import isfinite
from numbers import Integral, Real
from typing import Any, Mapping


@dataclass(frozen=True)
class MarketConfig:
    n_fundamental: int = 30
    n_momentum: int = 30
    n_noise: int = 20
    n_hedgers: int = 20
    steps: int = 2500
    burn_in: int = 500
    window: int = 20
    exposure: float = 1.0
    initial_price: float = 100.0
    initial_cash: float = 100000.0
    contract_size: float = 0.25
    maturity_days: int = 63
    hedge_every: int = 1
    price_impact: float = 0.01
    kappa: float = 0.03
    beta: float = 0.006
    noise_sigma: float = 0.009
    momentum_alpha: float = 2.0 / 21.0
    momentum_scale: float = 0.01
    heterogeneity: float = 0.2
    fundamental_drift: float = 0.0
    risk_free_rate: float = 0.0
    annualization: float = 252.0
    sigma_floor: float = 1e-4
    initial_sigma: float = 0.20
    max_abs_log_return: float = 20.0
    two_stage: bool = False
    correlation_strength: float = 0.0
    uncertainty_memory: float = 0.8712
    correlation_slope: float = 3.95
    correlation_threshold: float = 0.0001475

    def __post_init__(self) -> None:
        self.validate()

    @property
    def n_agents(self) -> int:
        return (self.n_fundamental + self.n_momentum + self.n_noise
                + self.n_hedgers)

    @property
    def analysis_steps(self) -> int:
        """Number of transitions retained after discarding burn-in."""
        return self.steps - self.burn_in

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "MarketConfig":
        if not isinstance(values, Mapping):
            raise TypeError("MarketConfig.from_dict expects a mapping")
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return cls(**dict(values))

    def validate(self, production: bool = False) -> None:
        """Validate numerics; optionally enforce the assignment's minimum scale.

        Debugging permits fewer than 100 agents. Production does not. ``steps``
        counts all transitions, including ``burn_in``; production uses at
        least 1000 total transitions. The project baseline retains 2000 after
        its 500-step burn-in, a stricter design choice. Replication counts are checked
        by the experiment runner, not by an individual market configuration.
        """
        count_names = ("n_fundamental", "n_momentum", "n_noise", "n_hedgers")
        positive_int_names = ("steps", "window", "maturity_days", "hedge_every")
        for name in count_names + positive_int_names + ("burn_in",):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")
            minimum = 1 if name in positive_int_names else 0
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
        if self.window < 2:
            raise ValueError("window must be >= 2 for sample volatility")
        if self.burn_in <= self.window:
            raise ValueError("burn_in must exceed window")
        if self.analysis_steps < 7:
            raise ValueError("At least seven post-burn-in returns are required")
        if self.n_agents == 0:
            raise ValueError("At least one agent is required")
        if self.n_hedgers and not self.n_noise:
            raise ValueError("Option hedgers require noise-agent counterparties")
        if not isinstance(self.two_stage, bool):
            raise ValueError("two_stage must be a boolean")

        integer_names = set(count_names + positive_int_names + ("burn_in",))
        for field in fields(self):
            if field.name in integer_names or field.name == "two_stage":
                continue
            value = getattr(self, field.name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value)):
                raise ValueError(f"{field.name} must be a finite real number")
        for name in ("initial_price", "contract_size", "price_impact",
                     "momentum_scale", "annualization", "sigma_floor",
                     "initial_sigma", "max_abs_log_return",
                     "correlation_slope", "correlation_threshold"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be strictly positive")
        for name in ("exposure", "initial_cash", "kappa", "beta", "noise_sigma",
                     "correlation_strength"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if not 0 < self.momentum_alpha <= 1:
            raise ValueError("momentum_alpha must be in (0, 1]")
        if not 0 <= self.heterogeneity < 1:
            raise ValueError("heterogeneity must be in [0, 1)")
        if self.initial_sigma < self.sigma_floor:
            raise ValueError("initial_sigma must not be below sigma_floor")
        if not 0 <= self.uncertainty_memory < 1:
            raise ValueError("uncertainty_memory must be in [0, 1)")
        if self.correlation_strength > 0:
            if self.n_noise < 2:
                raise ValueError("Correlated noise requires at least two noise agents")
            if self.correlation_strength > self.n_noise - 1:
                raise ValueError("correlation_strength must not exceed n_noise - 1")
        if production:
            if self.n_agents < 100:
                raise ValueError("Production configurations require >= 100 agents")
            present = [getattr(self, name) for name in count_names
                       if getattr(self, name) > 0]
            if len(present) < 3 or self.n_hedgers == 0:
                raise ValueError("Production requires >= 3 types including hedgers")
            if any(count / self.n_agents < 0.1 for count in present):
                raise ValueError("Every present production type must hold >= 10%")
            if self.steps < 1000:
                raise ValueError("Production requires >= 1000 total steps")
