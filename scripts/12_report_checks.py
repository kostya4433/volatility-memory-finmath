"""Verify matched runs and produce the TeX tables for the supplementary checks."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from common import RESULTS, ROOT, bs, read_json
from volmem.market import assign_estimators

OUT = ROOT / "report" / "generated"
OUT.mkdir(exist_ok=True, parents=True)
tex = []

def fmt(x, digits=2, sign=False):
    v = f"{x:+.{digits}f}" if sign else f"{x:.{digits}f}"
    return v.replace('-', r'\ensuremath{-}').replace('+', r'\ensuremath{+}')

def put(key, x, digits=2):
    text = x if isinstance(x, str) else fmt(x, digits)
    tex.append(r"\expandafter\def\csname num@" + key + r"\endcsname{" + text + "}")

def table(key, header, rows, align='lrrrr'):
    parts = [r'\begin{tabular}{@{}' + align + r'@{}}', r'\toprule', header + r' \\', r'\midrule']
    parts += [' & '.join(row) + r' \\' for row in rows]
    parts += [r'\bottomrule', r'\end{tabular}']
    (OUT / f'tab_{key}.tex').write_text('\n'.join(parts)+'\n', encoding='utf-8')

def interval(lo, hi, sign=True, nd=2):
    return '[' + fmt(lo, nd, sign) + ', ' + fmt(hi, nd, sign) + ']'

def window_event():
    """Illustrate a drop-out of an old return in the history used in Figure 4."""
    import importlib
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from common import FIGURES, base_params, main_arms
    from volmem.market import simulate
    from volmem.estimators import rolling_vol
    freeze = importlib.import_module("10_attribution").clear_history
    seed = 1_000_003
    p = main_arms(base_params())["SHORT"]
    path = simulate(p, seed, full=True, decompose=True)
    roll = freeze(p, path)
    r = path['r']
    sig = path['sigma_hat'][:,0]*100
    i = next(i for i in range(p.burn+1,len(r)-16)
             if abs(r[i]) > .03 and abs(r[i+1:i+11]).max()<.015)
    t = i+11
    s0 = p.burn
    a = 100*(r[t]-path["r_rehedge"][t])
    c = 100*roll[t-s0-1]
    d = 100*path["r_rehedge"][t]-c
    np.testing.assert_allclose(a+c+d,100*r[t],atol=1e-10)
    dates = np.arange(i-4, i+17)
    day = dates-s0
    slow = [100*rolling_vol(r[:j],120) for j in dates]
    update = path["r_rehedge"][dates]*100-100*roll[dates-s0-1]
    for name,val in [('day',i-s0),('first',i+1-s0),('last',i+10-s0),('exit',t-s0)]:
        put('case.'+name,val,0)
    for name,val in [('move',r[i]*100),('new',r[t-1]*100),('before',sig[t-1]),('after',sig[t]),
                     ('longold',slow[t-i+3]),('longnew',slow[t-i+4]),('external',a),
                     ('roll',c),('update',d),('return',100*r[t])]:
        put('case.'+name,val,2)
    fig,axes = plt.subplots(3,1,figsize=(7.1,4.95),sharex=True)
    fg='#18374b'
    orange='#c04e18'
    blue='#1e65a5'
    for ax in axes:
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8, colors=fg, pad=4)
        ax.grid(axis='y',color='#d9e2e8',lw=.5)
        ax.spines[:].set_visible(False)
        ax.axvspan(i+0.5-s0,t-.5-s0,color='#e7f2ef',zorder=-2)
        ax.axvline(t-s0,lw=.9,color=orange,ls='--',zorder=1)
        ax.set_xlim(day[0]-.6,day[-1]+.6)
        ax.axhline(0,color='#96a7b3',lw=.7)
    def title(ax, s):
        ax.set_title(s,loc='left',pad=5,fontsize=9.0,fontweight='bold',color=fg)
    title(axes[0],'Stock return, %')
    axes[0].bar(day,100*r[dates],width=.63,color=[orange if j in (i,t) else fg for j in dates])
    axes[0].text((i+t)/2-s0, 3.45, f'Day {i-s0} remains in the estimate', color='#00625e',
                 fontsize=8,ha='center',va='center')
    title(axes[1],'Volatility estimated from the same returns, % per year')
    axes[1].plot(day,sig[dates],color=orange,marker='o',ms=3,lw=1.5)
    axes[1].plot(day,slow,color=blue,lw=1.4)
    for y,lab,col in [(sig[dates][-1],'10 days',orange),(slow[-1],'120 days',blue)]:
        axes[1].text(day[-1]+.75,y+(3.8 if lab=='10 days' else -3.8),lab,color=col,ha='left',va='center',fontsize=8,clip_on=False)
    title(axes[2],'Price change from the input revision alone, %')
    axes[2].bar(day,update,width=.63,color=[orange if j==t else '#006d65' for j in dates])
    axes[2].set_xticks([i-s0+j for j in [-4,-2,0,2,4,6,8,11,14,16]])
    axes[2].set_xlabel('Trading day after burn-in',fontsize=8.5,color=fg)
    fig.subplots_adjust(left=.055,right=.88,top=.95,bottom=.10,hspace=.50)
    FIGURES.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','png'):
        fig.savefig(FIGURES / ('fig13_window_event.'+ext),bbox_inches='tight',dpi=180)
    plt.close(fig)
    df = pd.DataFrame({'day':day, 'return_pct':r[dates]*100, 'sigma_10_pct':sig[dates],
                     'sigma_120_same_path_pct':slow, 'update_component_pct':update})
    df.to_csv(RESULTS/'window_event.csv',index=False)



def main():
    window_event()
    cal = read_json('calibration.json')
    put('scale.exact', cal['scale'], 6)
    put('qty.total', cal['g'] * 1000, 3)
    put('qty.each', cal['g'] * 1000 / 63, 3)
    for K, name in [(95,'lo'), (105,'hi')]:
        for idx, s in enumerate([.2,.3], 1):
            put(f'example.{name}{idx}', float(bs.call_delta(100, K, .25, s)), 3)
    put('counts', ', '.join(str(int(sum(assign_estimators(63, (x,1-x))==0))) for x in [.0,.25,.5,.75,1.]))
    baseline = pd.read_csv(RESULTS / 'runs_main.csv').set_index(['seed','arm']).sort_index()
    attr = pd.read_csv(RESULTS / 'attribution_calibrated.csv').set_index(['seed','arm']).sort_index()
    shift = pd.read_csv(RESULTS / 'pdv_shift.csv').set_index(['seed','arm']).sort_index()
    assert len(baseline) == 1200 and len(attr) == len(shift) == 400
    assert not baseline.index.duplicated().any() and baseline.failed.sum() == 0
    np.testing.assert_allclose(attr.volatility, baseline.loc[attr.index,'vol'], rtol=0,atol=1e-8)
    np.testing.assert_allclose(attr.total, attr.external + attr.rehedge + attr.cross_external, atol=1e-9, rtol=0)
    np.testing.assert_allclose(attr.rehedge, attr['update'] + attr.roll + attr.cross_roll_update, atol=1e-9, rtol=0)
    rv = shift.xs('PDV-RV',level='arm')
    for key in ['vol','turnover','sigma_hat_mean']:
        np.testing.assert_allclose(rv[key],baseline.xs('PDV-RV',level='arm')[key], rtol=0,atol=1e-8)
    for tag, file, frame, contrasts, headers, labels in [
        ('split', 'attribution_calibrated.json', attr, ('SHORT','LONG'),
         'Component & SHORT & LONG & Difference & Pairwise 95\\% CI',
         [('roll',r'Ageing and roll, $kE[C^2]$'),('update',r'Input revision, $kE[J^2]$'),
          ('cross_roll_update',r'Interaction, $2kE[CJ]$'),('rehedge',r'Combined, $kE[B^2]$')]),
        ('shift','pdv_shift.json',shift,('PDV-RV+2','PDV-RV'),
         'Measure & Original & Shifted & Change & Pairwise 95\\% CI',
         [('sigma_hat_mean',r'Mean dealer input, \%'),('vol',r'Market volatility, \%'),('turnover',r'Daily turnover, \%')])]:
        data = read_json(file)
        rows = []
        for key,label in labels:
            a = frame.xs(contrasts[0],level='arm')[key]
            b = frame.xs(contrasts[1],level='arm')[key]
            d = a - b
            assert len(d)==200 and np.all(np.isfinite(d))
            ci=stats.ttest_1samp(d,0).confidence_interval()
            src=data['estimates'][key]
            np.testing.assert_allclose([d.mean(),*ci],[src['difference'],*src['paired_ci95']],rtol=0,atol=1e-8)
            avgs = [a.mean(),b.mean()] if tag=='split' else [b.mean(),a.mean()]
            rows.append([label, *[fmt(v) for v in avgs],fmt(d.mean(),sign=True),interval(*ci)])
            put(f'aux.{key}.delta',d.mean())
            put(f'aux.{key}.abs',abs(d.mean()))
            put(f'aux.{key}.lo',ci.low)
            put(f'aux.{key}.hi',ci.high)
            put(f'aux.{key}.consistent',max(sum(d>0),sum(d<0)),0)
        table(tag,headers,rows)
    put('intercept.old',data['beta0_original'],4)
    put('intercept.new',data['beta0_shifted'],4)
    diffs = baseline.xs('SHORT',level='arm')-baseline.xs('LONG',level='arm')
    exact=stats.binomtest(int((diffs.turnover>0).sum()),len(diffs),.5)
    put('h2.poslower', 100 * exact.proportion_ci().low,1)
    ext = []
    for key, label, prec in [('var99',r'99\% value at risk',2), ('es975',r'97.5\% expected shortfall',2),
        ('kurtosis','Kurtosis',2),('acf_r_1',r'Lag 1 correlation of $r$',3),
        ('acf_abs_5',r'Lag 5 correlation of $|r|$',3), ('pnl_mean',r'Mean profit per call',2),
        ('pnl_sd',r'Profit standard deviation',2)]:
        a = baseline.xs('SHORT',level='arm')[key]
        b = baseline.xs('LONG',level='arm')[key]
        ci = stats.ttest_1samp(a-b,0.).confidence_interval()
        ext.append([label, fmt(a.mean(),prec),fmt(b.mean(),prec),fmt((a-b).mean(),prec,True),interval(*ci,nd=prec)])
    table('secondary',r'Outcome & SHORT & LONG & Difference & Pairwise 95\% CI',ext)
    (OUT / 'supplement.tex').write_text('\n'.join(tex)+'\n',encoding='utf-8')
    print('Supplementary tables verified on 200 matched scenarios.')

if __name__ == '__main__':
    main()
