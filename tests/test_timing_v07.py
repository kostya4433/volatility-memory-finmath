"""Engineering and analytical checks for a single changed information rule.

No assertions select a favorable economic direction. OpenAI tools assisted.
"""
from dataclasses import replace
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
from volmemory.black_scholes import call_delta
from volmemory.config import MarketConfig
from volmemory.experimental_v05 import MechanismIntervention,run_mechanism
from volmemory.experimental_v07 import TimingIntervention,run_timing

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_timing_v07 as runner


def small(**overrides):
    values=dict(n_fundamental=3,n_momentum=3,n_noise=3,n_hedgers=4,steps=180,
                burn_in=130,window=10,maturity_days=9,two_stage=True,
                correlation_strength=.8,contract_size=.05)
    return MarketConfig(**(values|overrides))


class TimingV07Tests(unittest.TestCase):
    def test_default_post_background_is_exact_v05_for_own_and_donor(self):
        cfg=MarketConfig.from_dict(json.loads((ROOT/'configs/baseline.json').read_text()))
        donor=run_mechanism(cfg,82507301,MechanismIntervention(hedge_impact=0)).series['returns']
        for rho in ('own','donor'):
            for window in (10,120):
                mode=MechanismIntervention(correlation_source=rho)
                old=run_mechanism(replace(cfg,window=window),82507301,mode,donor)
                new=run_timing(replace(cfg,window=window),82507301,TimingIntervention(correlation_source=rho),donor)
                self.assertEqual(old.metrics,new.metrics)
                for key in old.series:
                    np.testing.assert_array_equal(old.series[key],new.series[key],err_msg=key)
                for key,value in old.diagnostics.items():
                    if key not in ('engine_version','intervention'):
                        self.assertEqual(value,new.diagnostics[key],key)
                np.testing.assert_array_equal(new.series['hedge_observed_prices'],new.series['intermediate_prices'])
                np.testing.assert_array_equal(new.series['instantaneous_background_gamma_gain'],new.series['gamma_gain'])

    def test_target_delta_uses_only_declared_quote_and_contracts(self):
        cfg=small(hedge_every=3,risk_free_rate=.03)
        for quote in ('start','post_background'):
            result=run_timing(cfg,82507302,TimingIntervention(hedge_quote=quote))
            s=result.series
            expected_spot=s['prices'][:-1] if quote=='start' else s['intermediate_prices']
            np.testing.assert_array_equal(s['hedge_observed_prices'],expected_spot)
            for t in (0,1,7,23,130,179):
                delta=call_delta(expected_spot[t],s['option_strikes'][t],s['option_remaining_days'][t]/cfg.annualization,
                                 s['estimated_volatility'][t],cfg.risk_free_rate)
                target=cfg.contract_size*cfg.exposure*delta
                rebalance=(t%cfg.hedge_every==0)|s['option_events'][t]
                desired=np.where(rebalance,target-s['stock_holdings'][t,-cfg.n_hedgers:],0.0)
                np.testing.assert_array_equal(s['hedge_orders'][t],desired)
            if quote=='start':
                np.testing.assert_array_equal(s['instantaneous_background_gamma_gain'],0.0)
                self.assertGreater(s['gamma_gain'].sum(),0)
            b,h=s['base_returns'],s['hedge_returns']
            np.testing.assert_allclose(s['hedge_execution_prices'],s['intermediate_prices']*np.exp(.5*h),rtol=3e-15)
            np.testing.assert_allclose(s['base_execution_prices'],s['prices'][:-1]*np.exp(.5*b),rtol=3e-15)

    def test_eta_zero_timing_prices_equal_but_orders_need_not_equal(self):
        cfg=small()
        donor=run_timing(cfg,82507303,TimingIntervention(hedge_impact=0)).series['returns']
        for rho in ('own','donor'):
            first=run_timing(cfg,82507303,TimingIntervention(hedge_impact=0,correlation_source=rho,hedge_quote='start'),donor)
            second=run_timing(cfg,82507303,TimingIntervention(hedge_impact=0,correlation_source=rho),donor)
            for key in ('prices','returns','base_returns','noise_correlations'):
                np.testing.assert_array_equal(first.series[key],second.series[key])
            self.assertFalse(np.array_equal(first.series['hedge_orders'],second.series['hedge_orders']))

    def test_zero_exposure_eliminates_window_and_timing_price_effect(self):
        cfg=small(exposure=0)
        paths=[run_timing(replace(cfg,window=w),82507304,TimingIntervention(hedge_quote=q))
               for w in (10,120) for q in ('start','post_background')]
        for result in paths[1:]: np.testing.assert_array_equal(result.series['prices'],paths[0].series['prices'])

    def test_fixed_sigma_window_identity_in_both_timing_rules(self):
        cfg=small()
        for quote in ('start','post_background'):
            mode=TimingIntervention(hedge_quote=quote,sigma_mode='fixed')
            first=run_timing(cfg,82507305,mode)
            second=run_timing(replace(cfg,window=120),82507305,mode)
            for key in first.series: np.testing.assert_array_equal(first.series[key],second.series[key],err_msg=key)

    def test_future_donor_cannot_change_past_target_or_price(self):
        cfg=small()
        history=np.linspace(-.025,.02,cfg.steps);altered=history.copy();cut=80;altered[cut:]=.07
        for quote in ('start','post_background'):
            mode=TimingIntervention(hedge_quote=quote,correlation_source='donor')
            first=run_timing(cfg,82507306,mode,history);second=run_timing(cfg,82507306,mode,altered)
            for key in ('returns','estimated_volatility','noise_correlations','hedge_orders'):
                np.testing.assert_array_equal(first.series[key][:cut+1],second.series[key][:cut+1])

    def test_balances_and_telescoping_for_start_with_donor_and_interest(self):
        cfg=small(risk_free_rate=.03)
        donor=run_timing(cfg,82507307,TimingIntervention(hedge_impact=0)).series['returns']
        result=run_timing(cfg,82507307,TimingIntervention(hedge_quote='start',correlation_source='donor'),donor)
        s=result.series
        expected=cfg.n_agents*cfg.initial_cash*np.exp(cfg.risk_free_rate*np.arange(cfg.steps+1)/cfg.annualization)
        np.testing.assert_allclose(s['cash'].sum(axis=1)+s['reserve_cash'],expected,rtol=2e-12,atol=1e-8)
        np.testing.assert_allclose(s['stock_holdings'].sum(axis=1)+s['reserve_stock'],0,atol=1e-12)
        np.testing.assert_allclose(s['returns'],s['base_returns']+s['hedge_returns'],rtol=0,atol=1e-15)
        np.testing.assert_allclose(s['hedge_returns'],cfg.price_impact*np.diff(s['dealer_holdings']),rtol=0,atol=1e-15)
        compact=runner.compact_series(s)
        runner.path_metrics(compact,cfg.to_dict(),1)
        runner.audit_aggregate_ledger(compact,cfg.to_dict())
        corrupted={key:value.copy() for key,value in compact.items()}
        corrupted['aggregate_cash'][7]+=100
        with self.assertRaisesRegex(ArithmeticError,'conservation'):
            runner.audit_aggregate_ledger(corrupted,cfg.to_dict())

    def test_invalid_quote_or_changed_execution_rejected(self):
        with self.assertRaises(ValueError): TimingIntervention(hedge_quote='future')
        with self.assertRaisesRegex(ValueError,'two_stage'):
            run_timing(small(two_stage=False),82507308)

    def test_joint_impact_quantity_scaling_preserves_prices_and_relative_turnover(self):
        cfg=small()
        scaled=replace(cfg,price_impact=2*cfg.price_impact,contract_size=cfg.contract_size/2)
        for quote in ('start','post_background'):
            mode=TimingIntervention(hedge_quote=quote)
            first=run_timing(cfg,82507309,mode)
            second=run_timing(scaled,82507309,mode)
            for key in ('prices','returns','base_returns','hedge_returns','estimated_volatility','noise_correlations'):
                np.testing.assert_array_equal(first.series[key],second.series[key],err_msg=key)
            for key in ('hedge_turnover','hedge_turnover_total'):
                self.assertEqual(first.metrics[key],second.metrics[key])
            np.testing.assert_array_equal(first.series['dealer_holdings']/2,second.series['dealer_holdings'])

    def test_fixed_coordinates_and_checkpoint_integrity(self):
        design=json.loads((ROOT/'configs/timing_v07.json').read_text())
        tasks=runner.make_tasks(design)
        self.assertEqual(len(tasks),3600)
        self.assertEqual({t['seed'] for t in tasks},set(range(7200000000,7200000400)))
        self.assertEqual(len({t['run_id'] for t in tasks}),3600)
        self.assertTrue(all(t['sigma_mode']=='own' for t in tasks))
        # A tiny engineering block uses separate seeds and is never production evidence.
        smoke=dict(design,repetitions=2,planned_runs=18,seed_base=82507320,
                   base_config=small().to_dict())
        small_tasks=runner.make_tasks(smoke)
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);(out/'blocks').mkdir()
            block=runner.execute_block((small_tasks[:9],str(out)))
            self.assertEqual(len(block['rows']),9)
            self.assertTrue(all(r['status']=='ok' for r in block['rows']))
            block['specification_sha256']='engineering-test'
            runner.atomic_json(out/'blocks/r0000.json',block)
            complete,rows=runner.read_checkpoints(out,small_tasks,'engineering-test')
            self.assertEqual(complete,{0});self.assertEqual(len(rows),9)
            (out/rows[0]['trajectory_file']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'trajectory hash mismatch'):
                runner.read_checkpoints(out,small_tasks,'engineering-test')


if __name__=='__main__': unittest.main()
