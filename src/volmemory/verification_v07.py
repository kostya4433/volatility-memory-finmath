"""Compact aggregate-ledger evidence, independent of price/model decisions.

The full NxT ledger need not be duplicated in every NPZ. We retain separately
summed system balances, their absolute scales and the expected-cash series.
This verifies aggregate conservation, not each individual agent's transaction.
AI-assisted implementation, OpenAI tools.
"""
import numpy as np

LEDGER_KEYS=('aggregate_cash','aggregate_stock','expected_total_cash',
             'absolute_cash_scale','absolute_stock_scale')


def aggregate_ledger_series(series):
    cash=np.asarray(series['cash']);stock=np.asarray(series['stock_holdings'])
    reserve_cash=np.asarray(series['reserve_cash']);reserve_stock=np.asarray(series['reserve_stock'])
    return {'aggregate_cash':cash.sum(axis=1)+reserve_cash,
            'aggregate_stock':stock.sum(axis=1)+reserve_stock,
            'expected_total_cash':np.asarray(series['expected_total_cash']).copy(),
            'absolute_cash_scale':np.maximum(1.,np.abs(cash).sum(axis=1)+np.abs(reserve_cash)),
            'absolute_stock_scale':np.maximum(1.,np.abs(stock).sum(axis=1)+np.abs(reserve_stock))}


def audit_aggregate_ledger(path,cfg):
    arrays={name:np.asarray(path[name],dtype=float) for name in LEDGER_KEYS}
    for key,values in arrays.items():
        if values.shape!=(cfg['steps']+1,) or not np.isfinite(values).all():
            raise ValueError('Invalid compact aggregate ledger: '+key)
    if np.min(arrays['absolute_cash_scale'])<1 or np.min(arrays['absolute_stock_scale'])<1:
        raise ValueError('Invalid aggregate ledger absolute scales')
    cash_error=np.abs(arrays['aggregate_cash']-arrays['expected_total_cash'])
    stock_error=np.abs(arrays['aggregate_stock'])
    n_agents=sum(cfg[name] for name in ('n_fundamental','n_momentum','n_noise','n_hedgers'))
    expected=n_agents*cfg['initial_cash']*np.exp(cfg['risk_free_rate']*np.arange(cfg['steps']+1)/cfg['annualization'])
    formula_error=np.abs(arrays['expected_total_cash']-expected)/np.maximum(1.,np.abs(expected))
    values={'aggregate_cash_error':float(cash_error.max()),
            'aggregate_stock_error':float(stock_error.max()),
            'aggregate_cash_relative_error':float(np.max(cash_error/arrays['absolute_cash_scale'])),
            'aggregate_stock_relative_error':float(np.max(stock_error/arrays['absolute_stock_scale'])),
            'expected_cash_formula_relative_error':float(formula_error.max())}
    if max(values['aggregate_cash_relative_error'],values['aggregate_stock_relative_error'])>1e-10:
        raise ArithmeticError('Aggregate cash/stock conservation failed')
    if values['expected_cash_formula_relative_error']>2e-12:
        raise ArithmeticError('Expected cash differs from contractual interest formula')
    return values
