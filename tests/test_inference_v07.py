"""Independent numerical references and failure guards for v0.7 inference.

No production simulation seeds are used. Original AI-assisted implementation.
"""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy import stats

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'scripts'))
from volmemory.inference_v07 import (joint_intervals, descriptive_t_intervals,
    quantile_mc_band, prefix_precision, contrast_blocks, PRIMARY_NAMES, TIMING_NAMES)
import analyze_precision_v07 as analysis
import run_precision_v07 as primary
import run_timing_v07 as timing


class NumericalInferenceTests(unittest.TestCase):
    def test_literal_seed_resampling_and_binomial_quantile(self):
        rng=np.random.default_rng(746123)
        values=rng.standard_normal((37,3))*[.01,.003,.008]+[.0001,-.002,.0007]
        # An algebraically dependent column exercises singular covariance without inversion.
        values=np.column_stack((values,values[:,0]-values[:,1]))
        names=['a','b','c','a_minus_b'];n=len(values);B=701;seed=7300990101
        result=joint_intervals(values,names,B,seed,chunk_size=31)
        rng=np.random.Generator(np.random.PCG64(seed))
        reference=[]
        mean=np.mean(values,axis=0);se=np.std(values,axis=0,ddof=1)/np.sqrt(n)
        for _ in range(B):
            sample=values[rng.integers(0,n,size=n)]
            student=(sample.mean(axis=0)-mean)/(sample.std(axis=0,ddof=1)/np.sqrt(n))
            reference.append(max(abs(student)))
        q=np.quantile(reference,.95,method='higher')
        self.assertAlmostEqual(result['simultaneous_critical_value'],q,places=13)
        ranks=[int(stats.binom.ppf(.025,B,.95)),int(stats.binom.ppf(.975,B,.95))+1]
        band=np.sort(reference)[np.array(ranks)-1]
        np.testing.assert_allclose(result['critical_value_mc_band']['interval'],band,rtol=2e-14,atol=2e-14)
        self.assertEqual(result['critical_value_mc_band']['order_statistic_ranks_one_based'],ranks)
        for k,name in enumerate(names):
            item=result['estimates'][name]
            np.testing.assert_allclose(item['interval'],mean[k]+np.array([-1,1])*q*se[k],rtol=2e-14,atol=2e-14)
            np.testing.assert_allclose(item['lower_endpoint_mc_band_percentage_points'],
                                       100*(mean[k]-band[::-1]*se[k]),rtol=2e-14,atol=2e-14)
        # Changing batch size must not change the stream or scientific output.
        another=joint_intervals(values,names,B,seed,chunk_size=128)
        self.assertEqual(result,another)

    def test_constants_singular_draws_and_invalid_inputs(self):
        result=joint_intervals(np.full((20,2),.03),['a','b'],500,374)
        self.assertEqual(result['simultaneous_critical_value'],0.)
        for item in result['estimates'].values():
            self.assertEqual(item['interval'],[.03,.03])
            self.assertIsNone(item['excludes_zero'])
            self.assertEqual(item['status'],'constant_observed_no_t_inference')
        # At n=2 this seeded bootstrap necessarily includes a constant draw.
        with self.assertRaisesRegex(ArithmeticError,'Singular'):
            joint_intervals([[0.],[1.]],['x'],500,374)
        with self.assertRaises(ValueError):joint_intervals([[1.],[np.nan]],['x'])
        with self.assertRaises(ValueError):joint_intervals(np.ones((10,2)),['x','x'])
        with self.assertRaises(ValueError):quantile_mc_band([1.,2.])

    def test_contrasts_and_individual_intervals(self):
        # Compute the scientific contrasts directly, independently of matrices.
        d=np.random.default_rng(441).normal(size=(47,4))*.01
        c,info=contrast_blocks(d)
        expected=np.column_stack((d[:,2]-d[:,0],d[:,3]-d[:,1],d[:,1]-d[:,0],
                                  d[:,3]-d[:,2],d[:,3]-d[:,2]-d[:,1]+d[:,0]))
        np.testing.assert_allclose(c,expected,rtol=1e-14,atol=1e-16)
        self.assertEqual(info['contrast_matrix_rank'],3)
        tc,info=contrast_blocks(d,'timing')
        expected=np.column_stack((d[:,3]-d[:,1],d[:,2]-d[:,0],
                                   (d[:,3]-d[:,1])-(d[:,2]-d[:,0])))
        np.testing.assert_allclose(tc,expected,rtol=1e-14,atol=1e-16)
        self.assertEqual(info['contrast_matrix_rank'],2)
        result=descriptive_t_intervals(d,['a','b','c','d'])
        reference=stats.t.interval(.95,df=46,loc=d[:,0].mean(),scale=stats.sem(d[:,0]))
        np.testing.assert_allclose(result['a']['interval'],reference,rtol=1e-14)
        prefix=prefix_precision(np.tile(c,(20,1)),PRIMARY_NAMES)
        self.assertEqual(sorted({item['n_seed_blocks'] for item in prefix}),[100,200,400,800])
        expected=100*np.std(np.tile(c,(20,1))[:200,1],ddof=1)/np.sqrt(200)
        observed=next(x['standard_error_percentage_points'] for x in prefix
                      if x['n_seed_blocks']==200 and x['contrast']=='S1')
        self.assertAlmostEqual(expected,observed,14)


def synthetic_rows(study):
    runner=primary if study=='precision' else timing
    design=json.loads((ROOT/f'configs/{study}_v07.json').read_text())
    design.update(repetitions=4,seed_base=83608000,planned_runs=4*design['planned_runs_per_block'])
    rows=[]
    for task in runner.make_tasks(design):
        row={key:task[key] for key in runner.IDENTIFIERS}
        row.update({name:0. for name in runner.METRICS+runner.DIAGNOSTIC_METRICS+primary.LEDGER_METRICS})
        rep=task['replication']
        # Explicit coordinates produce distinct, easily checked window contrasts.
        if study=='precision':cell=2*max(task['a'],0)+max(task['b'],0)
        else:cell=2*(task['hedge_quote']=='start')+max(task['b'],0)
        row['realized_volatility']=.2+(.001*(cell+1)*(rep+1) if task['window']==10 else 0.)
        row.update(status='ok',error='',block_control_status='ok',block_control_error='',
                   engine_metric_max_abs_error=0.,elapsed_seconds=.001,sigma_floor_hits=0,
                   mean_instantaneous_background_gamma_gain=0.,
                   zero_impact_price_error=0.,fixed_sigma_price_error=0.,fixed_sigma_holdings_error=0.,
                   trajectory_file=f'paths/{task["run_id"]}.npz',trajectory_sha256='0'*64,
                   random_tape_sha256=hashlib.sha256(str(rep).encode()).hexdigest())
        rows.append(row)
    return design,rows


class CompleteDesignTests(unittest.TestCase):
    def test_complete_primary_and_timing_coordinates_and_failure_guards(self):
        for study in ('precision','timing'):
            design,rows=synthetic_rows(study)
            d,c,_=analysis.build_blocks(rows,design,study)
            np.testing.assert_allclose(d,np.outer(np.arange(1,5),np.arange(1,5))*.001,atol=1e-16)
            for mutation in ('missing','duplicate','failed','tape','metric','ledger','coordinate','path'):
                changed=copy.deepcopy(rows)
                if mutation=='missing':changed.pop()
                elif mutation=='duplicate':changed[-1]=changed[0]
                elif mutation=='failed':changed[3]['status']='failed'
                elif mutation=='tape':changed[3]['random_tape_sha256']='a'*64
                elif mutation=='metric':changed[3]['realized_volatility']=float('nan')
                elif mutation=='ledger':changed[3]['aggregate_cash_relative_error']=1e-5
                elif mutation=='coordinate':changed[3]['seed']+=1
                elif mutation=='path':changed[3]['trajectory_file']='../unexpected.npz'
                with self.subTest(study=study,mutation=mutation):
                    with self.assertRaises(ValueError):analysis.build_blocks(changed,design,study)

    def test_production_manifest_hash_and_commit_guards(self):
        design=json.loads((ROOT/'configs/precision_v07.json').read_text())
        spec=primary.specification(design,primary.make_tasks(design))
        manifest={'specification':spec}
        with tempfile.TemporaryDirectory() as folder:
            result=analysis.verify_manifest(manifest,design,[None]*9600,folder)
            self.assertTrue(result['verified'])
            for key in ('protocol_sha256','task_design_sha256','runner_sha256'):
                changed=copy.deepcopy(manifest);changed['specification'][key]='0'*64
                with self.subTest(key=key):
                    with self.assertRaises(ValueError):analysis.verify_manifest(changed,design,[None]*9600,folder)

    def test_short_timing_path_recheck_catches_edited_quote(self):
        design=json.loads((ROOT/'configs/timing_v07.json').read_text())
        design.update(repetitions=2,planned_runs=18,seed_base=83608050)
        design['base_config'].update(steps=260,burn_in=130)
        tasks=timing.make_tasks(design)[:9]
        with tempfile.TemporaryDirectory() as folder:
            block=timing.execute_block((tasks,folder))
            self.assertTrue(all(row['status']=='ok' for row in block['rows']))
            result=analysis.audit_saved_paths(block['rows'],design,folder,'timing')
            self.assertEqual(result['paths_checked'],9)
            row=block['rows'][1];path=Path(folder)/row['trajectory_file']
            with np.load(path) as data:arrays={key:data[key].copy() for key in data.files}
            arrays['hedge_observed_prices'][133]*=1.001
            np.savez_compressed(path,**arrays)
            row['trajectory_sha256']=timing.file_hash(path)
            with self.assertRaisesRegex(ArithmeticError,'Timing quote'):
                analysis.audit_saved_paths(block['rows'],design,folder,'timing')


if __name__=='__main__':unittest.main()
