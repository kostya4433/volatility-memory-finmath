"""Integer-price regression and exact archived-float compatibility evidence.

These are engineering checks, not new independent economic observations.
AI-assisted implementation, OpenAI tools.
"""
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import numpy as np
from volmemory.config import MarketConfig
from volmemory.market import run_simulation
from volmemory.experimental_v05 import run_mechanism
from volmemory.provenance import historical_source_hash

ROOT=Path(__file__).resolve().parents[1]
ARCHIVE=ROOT/'research/archive/v0.5.1/frozen-engine'


def archived(name):
    module_name='volmemory._archived_v051_'+name.removesuffix('.py')
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec=importlib.util.spec_from_file_location(module_name,ARCHIVE/name)
    module=importlib.util.module_from_spec(spec)
    sys.modules[module_name]=module
    spec.loader.exec_module(module)
    return module


def exact_parity(left,right):
    if left.metrics!=right.metrics or left.diagnostics!=right.diagnostics:
        raise AssertionError('Metrics or diagnostics changed')
    if set(left.series)!=set(right.series):
        raise AssertionError('Recorded series keys changed')
    h=hashlib.sha256()
    for key in sorted(left.series):
        np.testing.assert_array_equal(left.series[key],right.series[key],err_msg=key)
        h.update(key.encode());h.update(np.asarray(right.series[key]).tobytes())
    return h.hexdigest()


def compatibility_evidence():
    cfg=MarketConfig.from_dict(json.loads((ROOT/'configs/baseline.json').read_text()))
    results=[]
    for name,current,old_func in [('market.py',run_simulation,'run_simulation'),
                                  ('experimental_v05.py',run_mechanism,'run_mechanism')]:
        old=getattr(archived(name),old_func)
        for seed in (82507001,82507002,82507003):
            previous=old(cfg,seed,record_series=True)
            corrected=current(cfg,seed,record_series=True)
            fingerprint=exact_parity(previous,corrected)
            results.append({'engine':name,'seed':seed,'steps':cfg.steps,
                            'all_metrics_diagnostics_series_exact':True,
                            'series_fingerprint_sha256':fingerprint})
    return results


class IntegerPriceV07Tests(unittest.TestCase):
    def test_integer_and_float_initial_price_are_exactly_equivalent(self):
        baseline=MarketConfig.from_dict(json.loads((ROOT/'configs/baseline.json').read_text()))
        for function in (run_simulation,run_mechanism):
            for initial in (1,100):
                with self.subTest(engine=function.__name__,initial=initial):
                    cfg=replace(baseline,steps=180,burn_in=130,window=10,initial_price=initial)
                    integral=function(cfg,82507201,record_series=True)
                    floating=function(replace(cfg,initial_price=float(initial)),82507201,record_series=True)
                    exact_parity(integral,floating)
                    self.assertGreater(np.min(integral.series['option_strikes']),0)
                    self.assertTrue(np.any(integral.series['option_strikes']%1!=0))

    def test_three_full_float_paths_match_archived_bytes_for_both_engines(self):
        self.assertEqual(len(compatibility_evidence()),6)

    def test_historical_verifier_rejects_changes_beyond_declared_dtype_edit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            for relative in ['src/volmemory/market.py','research/dtype-fix-v07.json',
                             'research/archive/v0.5.1/frozen-engine/market.py']:
                target=root/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(ROOT/relative,target)
            source=root/'src/volmemory/market.py'
            historical_source_hash(root,'src/volmemory/market.py')
            source.write_bytes(source.read_bytes()+b'\n# unrelated edit\n')
            record=json.loads((root/'research/dtype-fix-v07.json').read_text())
            record['sources']['src/volmemory/market.py']['after_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
            (root/'research/dtype-fix-v07.json').write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError,'beyond the single'):
                historical_source_hash(root,'src/volmemory/market.py')


if __name__=='__main__': unittest.main()
