"""Independent primary-test arithmetic, including scaled tail integration.

Original verification code, AI-assisted with OpenAI tools, 2026-12-09.
Does not import project statistics or the extension analyzer. Reuses the same
recorded observations; not an additional experiment or independent evidence.
"""
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import integrate, stats

ROOT = Path(__file__).resolve().parents[1]


def log_tail_by_integration(statistic, df):
    if statistic <= 0:
        return float(np.log(stats.t.sf(statistic, df)))
    at_start = stats.t.logpdf(statistic, df)
    value, error = integrate.quad(lambda shift: np.exp(stats.t.logpdf(statistic + shift, df)-at_start),
                                  0, np.inf, epsabs=1e-12, epsrel=1e-12, limit=200)
    if value <= 0 or error > 1e-8 * value:
        raise ArithmeticError('Tail quadrature failed to meet the independent accuracy check')
    return float(at_start + np.log(value))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='Write only the audit JSON here; leave the saved scientific outputs unchanged')
    args = parser.parse_args(argv)
    source = ROOT / 'results/extension-v04'
    destination = args.out or source / 'primary_arithmetic_check.json'
    original = json.loads((source / 'analysis.json').read_text())
    if original['status'] != 'complete_followup':
        raise ValueError('Incomplete primary analysis')
    frame = pd.read_csv(source / 'runs.csv')
    frame = frame[(frame.block == 'replication') & frame.window.isin([10,120])]
    if frame.duplicated(['exposure','seed','window']).any() or not (frame.status=='ok').all():
        raise ValueError('Invalid paired primary sample')
    paired = frame.pivot(index=['exposure','seed'], columns='window', values=['realized_volatility','hedge_turnover'])
    if paired.isna().any().any():
        raise ValueError('Unpaired observation')
    calculated = {}
    for name,metric in [('H1','realized_volatility'),('H2','hedge_turnover')]:
        short, long = paired.loc[1., (metric,10)], paired.loc[1., (metric,120)]
        differences = (short-long).to_numpy()
        effect = math.fsum(differences)/len(differences)
        variance = math.fsum((float(v)-effect)**2 for v in differences)/(len(differences)-1)
        se = math.sqrt(variance/len(differences))
        calculated[name] = dict(effect_size=effect, standard_error=se,
                               statistic=effect/se, degrees_of_freedom=len(differences)-1)
    d = (paired['realized_volatility'][10]-paired['realized_volatility'][120]).to_numpy()
    e = paired.index.get_level_values('exposure').to_numpy()
    x = e-e.mean()
    denominator = x@x
    effect = float(x@d/denominator)
    residual = d-d.mean()-effect*x
    leverage = 1/len(x)+x*x/denominator
    # Slope influence, no inversion of a design covariance matrix.
    se = float(np.sqrt(np.sum((x*residual/(1-leverage))**2))/denominator)
    calculated['H3'] = dict(effect_size=effect, standard_error=se,
                            statistic=effect/se, degrees_of_freedom=len(d)-2)
    for name, values in calculated.items():
        values['log_p_value'] = log_tail_by_integration(values['statistic'],values['degrees_of_freedom'])
        actual = original['replication']['tests'][name]
        for field in ('effect_size','standard_error','statistic','degrees_of_freedom'):
            if not np.isclose(values[field],actual[field],rtol=2e-10,atol=2e-12):
                raise ArithmeticError(f'{name}/{field} mismatch')
        if not np.isclose(values['log_p_value'],actual['log_p_value'],rtol=1e-10,atol=2e-10):
            raise ArithmeticError(f'{name}/log-tail mismatch')
    ordered = sorted(calculated, key=lambda key:calculated[key]['log_p_value'])
    running = -float('inf')
    for rank,name in enumerate(ordered):
        running = max(running,calculated[name]['log_p_value']+np.log(3-rank))
        adjusted = min(0.,running)
        calculated[name]['log_p_value_holm']=float(adjusted)
        if not np.isclose(adjusted,original['replication']['tests'][name]['log_p_value_holm'],rtol=1e-10,atol=2e-10):
            raise ArithmeticError(f'{name}/log Holm mismatch')
    result=dict(passed=True, primary_tests_checked=3, rows=len(frame),
                method='Scalar paired moments; direct HC3 slope influence; independently scaled Student-tail quadrature; log-space Holm',
                results=calculated,scope='Arithmetic verification on the same recorded observations; not new independent research data')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main()
