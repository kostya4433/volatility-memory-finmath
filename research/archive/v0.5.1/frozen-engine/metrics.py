"""Explicit return moments and uncertainty estimates for calibration.

Original implementation assisted by OpenAI tools, 2026-12-08.
Moment conventions: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kurtosis.html
Financial stylized facts: Cont (2001), https://doi.org/10.1080/713665670
Circular block bootstrap: Politis and Romano (1992), Exploring the Limits of
Bootstrap, pp. 263-270; author's bibliography:
https://mathweb.ucsd.edu/~politis/DPpublication.html
"""

from __future__ import annotations

import numpy as np
from scipy import stats


MOMENT_KEYS = ("realized_volatility", "excess_kurtosis", "abs_acf_1_5", "return_acf_1")


def _returns(values, minimum: int = 7) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or len(array) < minimum:
        raise ValueError(f"Expected a one-dimensional series of at least {minimum} returns.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Return moments require finite returns; remove missing observations explicitly.")
    return array


def autocorrelation(values, lag: int = 1) -> float:
    """Biased sample ACF: centered lag product sum / centered square sum.

    Uses one full-sample mean and denominator for every lag. A constant series
    has undefined autocorrelation and returns NaN, never an invented zero.
    """
    if isinstance(lag, bool) or int(lag) != lag or lag < 1:
        raise ValueError("lag must be a positive integer.")
    lag = int(lag)
    array = _returns(values, lag + 2)
    centered = array - array.mean()
    denominator = np.dot(centered, centered)
    if denominator == 0:
        return float("nan")
    return float(np.dot(centered[:-lag], centered[lag:]) / denominator)


def return_metrics(returns, annualization: float = 252.0) -> dict[str, float]:
    """Compute four fixed moments from at least seven finite log returns.

    Volatility is sample SD (ddof=1) times sqrt(annualization). Kurtosis is
    bias-corrected Fisher excess kurtosis. abs_acf_1_5 is the arithmetic mean
    of the absolute-return ACF at lags 1, 2, 3, 4, 5. Constant returns have
    zero volatility and undefined kurtosis/ACFs (NaN); calibration must reject
    such an output as an incomplete moment vector.
    """
    array = _returns(returns)
    if not np.isfinite(annualization) or annualization <= 0:
        raise ValueError("annualization must be finite and positive.")
    constant = np.all(array == array[0])
    return {
        "realized_volatility": float(np.std(array, ddof=1) * np.sqrt(annualization)),
        "excess_kurtosis": float("nan") if constant else float(stats.kurtosis(array, fisher=True, bias=False)),
        "abs_acf_1_5": float(np.mean([autocorrelation(np.abs(array), lag) for lag in range(1, 6)])),
        "return_acf_1": autocorrelation(array, 1),
    }


def block_bootstrap_moments(
    returns,
    repetitions: int = 200,
    block_length: int = 20,
    seed: int = 61001,
    annualization: float = 252.0,
    confidence: float = 0.95,
) -> dict:
    """Circular moving-block bootstrap of a single real return series.

    Blocks preserve short-range dependence within resamples. Its intervals
    describe uncertainty of empirical calibration targets, not independent
    replications of an agent simulation. Undefined resampled moments are
    counted explicitly; a moment with fewer than two valid draws raises.
    """
    array = _returns(returns)
    if isinstance(repetitions, bool) or int(repetitions) != repetitions or repetitions < 2:
        raise ValueError("repetitions must be an integer of at least two.")
    if isinstance(block_length, bool) or int(block_length) != block_length or not 1 <= block_length <= len(array):
        raise ValueError("block_length must be an integer between one and the sample length.")
    if not 0 < confidence < 1:
        raise ValueError("confidence must lie strictly between zero and one.")
    repetitions, block_length = int(repetitions), int(block_length)
    rng = np.random.default_rng(seed)
    draws = {key: [] for key in MOMENT_KEYS}
    number_of_blocks = int(np.ceil(len(array) / block_length))
    offsets = np.arange(block_length)
    for _ in range(repetitions):
        starts = rng.integers(0, len(array), size=number_of_blocks)
        indices = ((starts[:, None] + offsets[None, :]) % len(array)).ravel()[: len(array)]
        moments = return_metrics(array[indices], annualization)
        for key in MOMENT_KEYS:
            draws[key].append(moments[key])
    lower, upper = (1 - confidence) / 2, (1 + confidence) / 2
    standard_errors, intervals, valid_counts = {}, {}, {}
    for key, values in draws.items():
        values = np.asarray(values, dtype=float)
        finite = values[np.isfinite(values)]
        valid_counts[key] = int(len(finite))
        if len(finite) < 2:
            raise ValueError(f"Cannot bootstrap {key}: fewer than two finite resampled values.")
        standard_errors[key] = float(np.std(finite, ddof=1))
        intervals[key] = [float(value) for value in np.quantile(finite, [lower, upper])]
    return {
        "method": "circular_moving_block_bootstrap",
        "moments": return_metrics(array, annualization),
        "standard_errors": standard_errors,
        "intervals": intervals,
        "valid_counts": valid_counts,
        "undefined_counts": {key: repetitions - count for key, count in valid_counts.items()},
        "repetitions": repetitions,
        "block_length": block_length,
        "confidence": confidence,
        "seed": int(seed),
    }
