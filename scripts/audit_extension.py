"""Read every saved follow-up path and independently recalculate its metrics.

Original verification implementation, AI-assisted with OpenAI tools, 2026-12-09.
Uses NumPy/SciPy directly, not the runner's metric helper or production metrics.
This verifies arithmetic and stored evidence, not economic realism or coverage.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                  ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError('Run the verification without Python -O; assertions must remain enabled')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/extension-v04')
    args = parser.parse_args()
    out = args.out
    manifest = json.loads((out / 'manifest.json').read_text())['specification']
    design = manifest['design']
    assert sha(ROOT / 'configs/extension_design.json') == manifest['design_sha256']
    assert sha(ROOT / 'research/extension-protocol-v04.md') == manifest['protocol_sha256']
    assert sha(ROOT / 'scripts/run_extension.py') == manifest['runner_sha256']
    assert sha(ROOT / 'results/final/analysis.json') == design['previous_final_analysis_sha256']
    source_hashes = {n: sha(ROOT / 'src/volmemory' / n)
                    for n in ('config.py', 'market.py', 'black_scholes.py', 'metrics.py')}
    assert canonical(source_hashes) == manifest['engine_sha256']
    planned = {}
    for group in design['groups']:
        for rep in range(group['repetitions']):
            for setting in group['configurations']:
                key = (group['block'], group['scenario'], group['seed_base'] + rep,
                       setting['exposure'], setting['window'])
                assert key not in planned
                planned[key] = {**design['base_config'], **group['overrides'], **setting}
    frame = pd.read_csv(out / 'runs.csv')
    keys = ['block', 'scenario', 'seed', 'exposure', 'window']
    assert len(frame) == len(planned) == manifest['planned_runs']
    assert not frame.duplicated(keys).any()
    assert set(map(tuple, frame[keys].to_numpy())) == set(planned)
    assert (frame.status == 'ok').all(), 'Failed runs prevent a complete audit'
    max_errors = {}
    floor_hits = 0
    control_paths = {}
    for i, row in enumerate(frame.itertuples(index=False), 1):
        key = (row.block, row.scenario, row.seed, row.exposure, row.window)
        cfg = planned[key]
        assert canonical(cfg) == row.config_sha256
        path_file = out / row.trajectory_file
        assert sha(path_file) == row.trajectory_sha256, row.run_id
        with np.load(path_file, allow_pickle=False) as p:
            r, prices = p['log_returns'], p['prices']
            n = cfg['steps'] - cfg['burn_in']
            assert r.shape == (n,) and prices.shape == (n+1,)
            assert np.all(prices > 0) and np.isfinite(r).all()
            for name in ('rebalance_dollars', 'total_dollars', 'rebalance_units'):
                assert p[name].shape == (n,), (row.run_id, name, 'shape')
                assert np.isfinite(p[name]).all() and (p[name] >= 0).all(), (row.run_id, name)
            assert (p['rebalance_dollars'] <= p['total_dollars'] + 1e-12).all()
            assert np.allclose(np.diff(np.log(prices)), r, rtol=0, atol=2e-12)
            q = cfg['n_hedgers'] * cfg['contract_size'] * cfg['exposure']
            denom = n*q*cfg['initial_price']
            z, absolute = r - r.mean(), np.abs(r)
            a = absolute - absolute.mean()
            acf = [np.dot(a[:-lag], a[lag:]) / np.dot(a, a) for lag in range(1,6)]
            threshold = np.percentile(absolute, 99)
            expected = dict(realized_volatility=np.std(r, ddof=1)*np.sqrt(cfg['annualization']),
                    hedge_turnover=p['rebalance_dollars'].sum()/denom if denom else 0.,
                    hedge_turnover_total=p['total_dollars'].sum()/denom if denom else 0.,
                    unit_hedge_turnover=p['rebalance_units'].mean()/q if q else 0.,
                    tail_q99=threshold, tail_expected_shortfall_99=absolute[absolute>=threshold].mean(),
                    max_drawdown=np.max(1-prices/np.maximum.accumulate(prices)),
                    excess_kurtosis=stats.kurtosis(r, fisher=True, bias=False),
                    abs_acf_1_5=np.mean(acf), return_acf_1=np.dot(z[:-1], z[1:])/np.dot(z,z))
            for metric, value in expected.items():
                actual = getattr(row, metric)
                assert np.isclose(value, actual, rtol=2e-10, atol=2e-12), (row.run_id, metric)
                max_errors[metric] = max(max_errors.get(metric, 0), abs(float(value)-actual))
            if row.block == 'control':
                if row.seed in control_paths:
                    assert np.array_equal(prices, control_paths[row.seed]), 'Zero-exposure control failed'
                else:
                    control_paths[row.seed] = prices.copy()
                assert row.hedge_turnover == row.hedge_turnover_total == 0
                for name in ('rebalance_dollars', 'total_dollars', 'rebalance_units'):
                    assert not np.any(p[name]), ('Nonzero turnover in zero-exposure control', row.run_id)
        floor_hits += int(row.sigma_floor_hits)
        if i % 1000 == 0:
            print(f'Independently checked {i}/{len(frame)} saved paths', flush=True)
    report = dict(passed=True, created_at_utc=datetime.now(timezone.utc).isoformat(),
                  paths_checked=len(frame), metrics_per_path=len(max_errors), metric_comparisons=len(frame)*len(max_errors),
                  zero_exposure_pairs_checked=len(control_paths),
                  all_recorded_source_and_path_hashes_match=True,
                  max_absolute_metric_errors=max_errors, total_sigma_floor_hits=floor_hits,
                  note='Independent arithmetic on the same saved paths, not new research observations or proof of model realism.')
    (out / 'path_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
