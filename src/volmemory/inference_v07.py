"""Finite seed-block inference for the frozen v0.7 protocol.

No market simulation and no outcome-dependent allocation occur here. All
columns of a row share one resampled block index. Original AI-assisted code.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

PRIMARY_D = ('D00', 'D01', 'D10', 'D11')
PRIMARY_NAMES = ('S0', 'S1', 'R0', 'R1', 'I')
PRIMARY_MATRIX = np.array([[-1., 0., 1., 0.], [0., -1., 0., 1.],
                           [-1., 1., 0., 0.], [0., 0., -1., 1.],
                           [1., -1., -1., 1.]])
TIMING_D = ('D_post_background_donor', 'D_post_background_own',
            'D_start_donor', 'D_start_own')
TIMING_NAMES = ('T_own', 'T_donor', 'T_interaction')
TIMING_MATRIX = np.array([[0., -1., 0., 1.], [-1., 0., 1., 0.],
                          [1., -1., -1., 1.]])


def finite_blocks(values, names):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[1] != len(names) or len(values) < 2:
        raise ValueError('Expected at least two complete blocks and one column per name')
    if not names or len(set(names)) != len(names) or not np.isfinite(values).all():
        raise ValueError('Finite complete blocks and unique nonempty names required')
    return values


def sample_moments(values):
    n = len(values)
    means = values.mean(axis=0)
    constant = np.all(values == values[0], axis=0)
    # Exactly constant observations can acquire rounding noise in np.std.
    sd = values.std(axis=0, ddof=1)
    sd[constant] = 0.
    means[constant] = values[0, constant]
    se = sd / np.sqrt(n)
    if ((se <= 0) & ~constant).any() or not np.isfinite(se).all():
        raise ArithmeticError('Numerically singular observed variance')
    return means, sd, se, constant


def quantile_mc_band(draws, probability=.95, confidence=.95):
    """Binomial order-statistic interval for the conditional bootstrap quantile.

    Ranks are one-based: lower=Binom.ppf(alpha/2), upper=Binom.ppf(1-alpha/2)+1.
    This describes finite-B error conditional on the observed blocks, not a
    scientific confidence interval. Ties make its usual coverage conservative.
    """
    draws = np.sort(np.asarray(draws, dtype=float))
    if draws.ndim != 1 or len(draws) < 2 or not np.isfinite(draws).all():
        raise ValueError('Finite one-dimensional bootstrap statistics required')
    if not 0 < probability < 1 or not 0 < confidence < 1:
        raise ValueError('Invalid quantile probability or Monte Carlo confidence')
    alpha = 1 - confidence
    lower_rank = int(stats.binom.ppf(alpha / 2, len(draws), probability))
    upper_rank = int(stats.binom.ppf(1 - alpha / 2, len(draws), probability)) + 1
    if lower_rank < 1 or upper_rank > len(draws):
        raise ValueError('Insufficient bootstrap repetitions for finite quantile MC bounds')
    return {'interval': [float(draws[lower_rank - 1]), float(draws[upper_rank - 1])],
            'confidence': confidence, 'probability': probability,
            'order_statistic_ranks_one_based': [lower_rank, upper_rank],
            'scope': 'Finite-B uncertainty conditional on these observed seed blocks',
            'method': 'binomial_order_statistics'}


def joint_intervals(blocks, names, repetitions=50000, seed=7100990001,
                    confidence=.95, chunk_size=128):
    """Centered studentized single-step max-|t| intervals, no covariance inverse.

    Constant observed columns have a technical degenerate interval, no t
    inference. A zero resampled SE in any nonconstant column stops the entire
    procedure: no deleted draws, ridge, clipping, or resampling until success.
    """
    values = finite_blocks(blocks, names)
    if (isinstance(repetitions, bool) or not isinstance(repetitions, (int, np.integer))
            or repetitions < 2 or isinstance(chunk_size, bool)
            or not isinstance(chunk_size, (int, np.integer)) or chunk_size < 1):
        raise ValueError('Positive integer chunk size and B>=2 required')
    if not 0 < confidence < 1:
        raise ValueError('Confidence must lie strictly between zero and one')
    n = len(values)
    means, sd, se, constant = sample_moments(values)
    varying = ~constant
    rng = np.random.Generator(np.random.PCG64(seed))
    max_statistics = np.empty(repetitions)
    for begin in range(0, repetitions, chunk_size):
        size = min(chunk_size, repetitions - begin)
        indices = rng.integers(0, n, size=(size, n))
        # Always draw the same full block indices, including constant columns.
        sampled = values[indices][:, :, varying]
        if varying.any():
            sampled_se = sampled.std(axis=1, ddof=1) / np.sqrt(n)
            if (sampled_se <= 0).any() or not np.isfinite(sampled_se).all():
                raise ArithmeticError('Singular/nonfinite bootstrap SE; zero draws discarded')
            t = (sampled.mean(axis=1) - means[varying]) / sampled_se
            if not np.isfinite(t).all():
                raise ArithmeticError('Nonfinite studentized bootstrap statistic')
            max_statistics[begin:begin + size] = np.abs(t).max(axis=1)
        else:
            max_statistics[begin:begin + size] = 0.
    critical = float(np.quantile(max_statistics, confidence, method='higher'))
    mc = quantile_mc_band(max_statistics, confidence)
    qlow, qhigh = mc['interval']
    estimates = {}
    for k, name in enumerate(names):
        interval = [float(means[k] - critical * se[k]), float(means[k] + critical * se[k])]
        estimates[name] = {
            'estimate': float(means[k]), 'sample_standard_deviation': float(sd[k]),
            'standard_error': float(se[k]), 'interval': interval,
            'estimate_percentage_points': float(100 * means[k]),
            'standard_error_percentage_points': float(100 * se[k]),
            'interval_percentage_points': [100 * value for value in interval],
            'halfwidth_percentage_points': float(100 * critical * se[k]),
            'lower_endpoint_mc_band_percentage_points':
                [float(100 * (means[k] - qhigh * se[k])), float(100 * (means[k] - qlow * se[k]))],
            'upper_endpoint_mc_band_percentage_points':
                [float(100 * (means[k] + qlow * se[k])), float(100 * (means[k] + qhigh * se[k]))],
            'status': 'constant_observed_no_t_inference' if constant[k] else 'ok',
            'interval_scope': f'simultaneous_family_of_{len(names)}',
            'excludes_zero': None if constant[k] else bool(interval[0] > 0 or interval[1] < 0)}
    return {'n_seed_blocks': n, 'family': list(names), 'confidence': confidence,
            'bootstrap_repetitions': repetitions, 'bootstrap_seed': int(seed),
            'bit_generator': 'PCG64', 'quantile_method': 'higher',
            'method': 'centered_studentized_single_step_block_max_abs_t',
            'simultaneous_critical_value': critical, 'critical_value_mc_band': mc,
            'singular_draws_dropped': 0, 'estimates': estimates,
            'interpretation': 'Approximate simultaneous intervals within this family only; no equivalence claim.'}


def descriptive_t_intervals(blocks, names, confidence=.95):
    values = finite_blocks(blocks, names)
    if not 0 < confidence < 1:
        raise ValueError('Invalid confidence')
    means, sd, se, constant = sample_moments(values)
    critical = float(stats.t.ppf((1 + confidence) / 2, len(values) - 1))
    output = {}
    for k, name in enumerate(names):
        interval = [float(means[k] - critical * se[k]), float(means[k] + critical * se[k])]
        output[name] = {'estimate': float(means[k]), 'sample_standard_deviation': float(sd[k]),
                       'standard_error': float(se[k]), 'interval': interval,
                       'estimate_percentage_points': float(100 * means[k]),
                       'standard_error_percentage_points': float(100 * se[k]),
                       'interval_percentage_points': [100 * x for x in interval],
                       'status': 'constant_observed_no_t_inference' if constant[k] else 'ok',
                       'interval_scope': 'individual_descriptive_t_not_joint',
                       'confidence': confidence, 'degrees_of_freedom': len(values) - 1}
    return output


def prefix_precision(blocks, names, prefixes=(100, 200, 400, 800)):
    values = finite_blocks(blocks, names)
    result = []
    for n in prefixes:
        if n > len(values):
            continue
        if n < 2:
            raise ValueError('A prefix must contain at least two blocks')
        mean, sd, se, constant = sample_moments(values[:n])
        for k, name in enumerate(names):
            result.append({'n_seed_blocks': n, 'contrast': name,
                           'estimate_percentage_points': float(100 * mean[k]),
                           'standard_error_percentage_points': float(100 * se[k]),
                           'sample_standard_deviation_percentage_points': float(100 * sd[k]),
                           'status': 'constant_observed_no_t_inference' if constant[k] else 'ok',
                           'scope': 'descriptive_fixed_prefix_no_optional_stopping'})
    return result


def contrast_blocks(d_blocks, study='precision'):
    if study == 'precision':
        names, matrix = PRIMARY_D, PRIMARY_MATRIX
    elif study == 'timing':
        names, matrix = TIMING_D, TIMING_MATRIX
    else:
        raise ValueError('Unknown study')
    d = finite_blocks(d_blocks, names)
    c = d @ matrix.T
    if study == 'precision':
        errors = [np.max(np.abs(c[:, 4] - (c[:, 1] - c[:, 0]))),
                  np.max(np.abs(c[:, 4] - (c[:, 3] - c[:, 2])))]
    else:
        errors = [np.max(np.abs(c[:, 2] - (c[:, 0] - c[:, 1])))]
    if max(errors) > 2e-12:
        raise ArithmeticError('Block interaction identity failed')
    return c, {'contrast_matrix_rank': int(np.linalg.matrix_rank(matrix)),
               'maximum_interaction_identity_error': float(max(errors)),
               'covariance_inverse_used': False}
