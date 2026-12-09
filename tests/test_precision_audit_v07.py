"""Corruption tests for the independent auditor, without running any market."""
import copy
import importlib.util
import math
from pathlib import Path
from functools import partial, update_wrapper
import unittest

import numpy as np
from scipy import stats


MODULE = Path(__file__).resolve().parents[1] / 'scripts/audit_precision_research_v07.py'
spec = importlib.util.spec_from_file_location('independent_precision_audit', MODULE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
CASE = unittest.TestCase()


def parameter_cases(names, values):
    def decorate(function):
        function.cases = (names.split(','), values)
        return function
    return decorate


def load_tests(loader, tests, pattern):
    suite = unittest.TestSuite()
    for name, function in sorted(globals().items()):
        if not name.startswith('test_') or not callable(function):
            continue
        if hasattr(function, 'cases'):
            names, rows = function.cases
            for row in rows:
                values = row if len(names) > 1 else (row,)
                bound = update_wrapper(partial(function, **dict(zip(names, values))), function)
                suite.addTest(unittest.FunctionTestCase(bound, description=name + ': ' + str(row)))
        else:
            suite.addTest(unittest.FunctionTestCase(function))
    return suite


def tiny_tasks(kind='precision'):
    design = {'repetitions': 2, 'seed_base': audit.SEED[kind], 'base_config': {'window': 20}}
    return audit.expected_tasks(kind, design)


def valid_rows(tasks):
    rows = []
    for t in tasks:
        row = {k: str(v) for k, v in t.items() if k != 'config'}
        row.update(status='ok', block_control_status='ok', error='', block_control_error='',
                   random_tape_sha256='a' * 64, trajectory_sha256='b' * 64)
        row['realized_volatility'] = str(.2 + .001 * t['a'] + .002 * t['b'] + .00001 * t['window'])
        rows.append(row)
    return rows


@parameter_cases('kind,per_block', [('precision', 12), ('timing', 9)])
def test_fixed_seed_blocks_require_every_branch_once(kind, per_block):
    tasks = tiny_tasks(kind)
    rows = valid_rows(tasks)
    _, blocks = audit.validate_rows(rows, tasks)
    assert len(tasks) == 2 * per_block
    assert set(blocks) == {0, 1}
    assert {int(r['seed']) for r in rows} == {audit.SEED[kind], audit.SEED[kind] + 1}
    for corrupt in (rows[:-1], [*rows[:-1], rows[0]]):
        with CASE.assertRaises(AssertionError):
            audit.validate_rows(corrupt, tasks)


@parameter_cases('field,value', [('seed', '123'), ('sigma_mode', 'fixed'),
                                        ('task_sha256', 'f' * 64), ('random_tape_sha256', 'c' * 64),
                                        ('status', 'failed'), ('block_control_status', 'failed'),
                                        ('error', 'retained numerical failure')])
def test_relabeling_broken_pairing_and_failed_rows_are_never_filtered(field, value):
    tasks = tiny_tasks()
    rows = valid_rows(tasks)
    rows[1][field] = value
    with CASE.assertRaises(AssertionError):
        audit.validate_rows(rows, tasks)


def test_effects_use_within_seed_pairs_and_preserve_rank_three_identity():
    tasks = tiny_tasks()
    rows = valid_rows(tasks)
    for row in rows:
        # A nonlinear response produces nonzero interactions; an enormous
        # block effect should cancel before any averaging.
        a, b, w, rep = [int(row[k]) for k in ('a', 'b', 'window', 'replication')]
        row['realized_volatility'] = str(10 * rep + .2 + (10 / w) * (.01 * a + .02 * b + .03 * a * b))
    _, blocks = audit.validate_rows(rows[::-1], tasks)
    d, contrasts = audit.effects_from_rows('precision', blocks)
    np.testing.assert_allclose(d[0], d[1], atol=2e-15)
    np.testing.assert_allclose(contrasts[:, 4], contrasts[:, 1] - contrasts[:, 0], atol=2e-15)
    np.testing.assert_allclose(contrasts[:, 4], contrasts[:, 3] - contrasts[:, 2], atol=2e-15)
    assert contrasts[0, 4] > 0


def test_max_t_matches_literal_whole_block_studentized_draws():
    rng = np.random.default_rng(92)
    x = rng.normal(size=(27, 3)) + np.array([4., -2., 8.])
    # Collinear columns deliberately make the family covariance singular.
    x[:, 2] = x[:, 0] - x[:, 1]
    repetitions, seed = 1200, 163
    result = audit.direct_max_t(x, repetitions, seed)
    rng = np.random.Generator(np.random.PCG64(seed))
    draws = []
    for _ in range(repetitions):
        sample = x[rng.integers(0, len(x), len(x))]
        numerator = sample.mean(axis=0) - x.mean(axis=0)
        denominator = sample.std(axis=0, ddof=1) / math.sqrt(len(x))
        draws.append(np.max(np.abs(numerator / denominator)))
    np.testing.assert_allclose(result['max_t'], draws, atol=3e-14, rtol=3e-14)
    expected_q = np.quantile(draws, .95, method='higher')
    np.testing.assert_allclose(result['q'], expected_q, atol=2e-14, rtol=0)
    ranks = [int(stats.binom.ppf(.025, repetitions, .95)), int(stats.binom.ppf(.975, repetitions, .95)) + 1]
    assert result['q_ranks'] == ranks
    np.testing.assert_allclose(result['q_band'], np.sort(draws)[np.array(ranks) - 1], atol=2e-14)
    # This is sensitive to centering. Raw, uncentered bootstrap means would
    # give a very different critical value with these deliberately large means.
    assert result['q'] < 4


def test_exact_constants_are_degenerate_and_singular_draws_are_not_dropped():
    result = audit.direct_max_t(np.full((30, 2), .1), 200, 8)
    np.testing.assert_array_equal(result['se'], [0., 0.])
    np.testing.assert_array_equal(result['interval'], [[.1, .1], [.1, .1]])
    assert result['q'] == 0
    with CASE.assertRaisesRegex(AssertionError, 'zero bootstrap SE'):
        audit.direct_max_t(np.array([[0.], [1.]]), 200, 1)


def consistent_path(quote):
    steps = 80
    cfg = dict(steps=steps, burn_in=10, price_impact=.01, n_hedgers=2,
               contract_size=.5, exposure=1., initial_price=100., annualization=252.,
               n_fundamental=2, n_momentum=1, n_noise=1, initial_cash=100., risk_free_rate=.02)
    time = np.arange(steps)
    holdings = .5 + .1 * np.sin(np.arange(steps + 1) / 5)
    base = .006 * np.sin(time * 1.7) + .002 * np.cos(time / 4)
    hedge = .01 * np.diff(holdings)
    r = base + hedge
    prices = np.exp(np.r_[math.log(100.), math.log(100.) + np.cumsum(r)])
    data = {key: np.zeros(steps) for key in audit.PATH}
    data.update(prices=prices, returns=r, base_returns=base, hedge_returns=hedge,
                dealer_holdings=holdings, estimated_volatility=np.full(steps, .2),
                noise_correlations=np.full(steps, .3), gamma_gain=np.full(steps, .04),
                potential_gamma_gain=np.full(steps, .04), aggregate_vanna=np.sin(time),
                d2_positive_fraction=np.full(steps, .6),
                rebalance_units=np.abs(np.diff(holdings)), total_units=np.abs(np.diff(holdings)),
                rebalance_dollars=prices[:-1] * np.abs(np.diff(holdings)),
                total_dollars=prices[:-1] * np.abs(np.diff(holdings)))
    cash = 600 * np.exp(.02 * np.arange(steps + 1) / 252)
    data.update(aggregate_cash=cash.copy(), expected_total_cash=cash.copy(),
                aggregate_stock=np.zeros(steps + 1), absolute_cash_scale=cash.copy(),
                absolute_stock_scale=np.ones(steps + 1))
    data['hedge_observed_prices'] = prices[:-1].copy() if quote == 'start' else np.exp(np.log(prices[:-1]) + base)
    data['instantaneous_background_gamma_gain'] = np.zeros(steps) if quote == 'start' else data['gamma_gain'].copy()
    return cfg, data


@parameter_cases('quote', ['start', 'post_background'])
def test_saved_path_math_and_new_quote_fields_are_independently_checked(quote):
    cfg, data = consistent_path(quote)
    result = audit.path_evidence(data, cfg, 1., quote)
    np.testing.assert_allclose(result['realized_volatility'], np.std(data['returns'][10:], ddof=1) * np.sqrt(252))
    assert result['variance_identity_error'] < 1e-14
    assert result['telescoping_error'] < 1e-14
    np.testing.assert_allclose(result['mean_instantaneous_background_gamma_gain'], 0 if quote == 'start' else .04)
    # Each corruption leaves every other saved array and published scalar alone.
    for key in ('hedge_observed_prices', 'instantaneous_background_gamma_gain', 'returns',
                'dealer_holdings', 'aggregate_cash', 'aggregate_stock', 'expected_total_cash'):
        broken = copy.deepcopy(data)
        broken[key][17] += .1
        with CASE.assertRaises(AssertionError):
            audit.path_evidence(broken, cfg, 1., quote)
    for key in ('hedge_observed_prices', 'instantaneous_background_gamma_gain'):
        broken = copy.deepcopy(data)
        broken[key][3] = np.nan
        with CASE.assertRaisesRegex(AssertionError, 'Nonfinite/wrong shape'):
            audit.path_evidence(broken, cfg, 1., quote)
        broken[key] = broken[key][:-1]
        with CASE.assertRaisesRegex(AssertionError, 'Nonfinite/wrong shape'):
            audit.path_evidence(broken, cfg, 1., quote)


def test_old_diagnostic_manifest_cannot_relabel_path_or_hash():
    original = dict(run_id='validation-c50-w020-r000', seed='940100000', replication='0',
                    status='ok', error='', trajectory_file='paths/example.npz', trajectory_sha256='a' * 64)
    meta = {**original, 'trajectory_file': 'results/old/' + original['trajectory_file']}
    audit.bind_old_path(meta, original, 'results/old', audit.Audit())
    for key in ('run_id', 'seed', 'replication', 'trajectory_file', 'trajectory_sha256'):
        broken = {**meta, key: 'corrupted'}
        with CASE.assertRaises(AssertionError):
            audit.bind_old_path(broken, original, 'results/old', audit.Audit())


def test_report_preserves_each_failed_section():
    report = audit.Audit()
    report.section('first', lambda: audit.require(False, 'bad ledger'))
    report.section('second', lambda: audit.require(False, 'missing seed'))
    assert len(report.failures) == 2
    assert not report.sections['first']['passed']
    assert not report.sections['second']['passed']


if __name__ == '__main__':
    unittest.main()
