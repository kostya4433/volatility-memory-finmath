"""Typeset slide equations from explicit LaTeX source; no economic computation.

Matplotlib's mathtext parser covers the small subset used here. Both vector SVG
and high-resolution transparent PNG are retained, with their original source.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'presentation' / 'math-v07'
FORMULAS = {
    'delta_before': (r'\Delta = 0{,}50', '#8274A6'),
    'delta_after': (r'\Delta = 0{,}60', '#102D69'),
    'hedge': (r'H=q\Delta', '#102D69'),
    'delta': (r'\Delta=\Phi(d_1),\qquad H=q\Delta', '#FFFFFF'),
    'd1': (r'd_1=\frac{\ln(S/K)+(r_f+\sigma^2/2)\tau}{\sigma\sqrt{\tau}}', '#FFFFFF'),
    'rolling': (r'\widehat{\sigma}_t(w)=\sqrt{252}\,\mathrm{sd}(r_{t-w+1},\ldots,r_t)', '#102D69'),
    'return': (r'r_t=\ln(S_t/S_{t-1})', '#102D69'),
    'window_difference': (r'D_{ab}=V_{10,ab}-V_{120,ab}', '#102D69'),
    'S0': (r'S_0=D_{10}-D_{00}', '#102D69'),
    'S1': (r'S_1=D_{11}-D_{01}', '#102D69'),
    'R0': (r'R_0=D_{01}-D_{00}', '#102D69'),
    'R1': (r'R_1=D_{11}-D_{10}', '#102D69'),
    'interaction': (r'I=S_1-S_0=R_1-R_0', '#102D69'),
    'decomposition': (r'r_t=r_t^{\mathrm{background}}+r_t^{\mathrm{hedge}}', '#102D69'),
    'gate': (r'|\overline{m}-m_{\mathrm{data}}|+t\,\mathrm{MCSE}\leq 2s_m', '#102D69'),
    'acf_gate': (r'|\overline{\mathrm{ACF}(r)}|+t\,\mathrm{MCSE}\leq 0.10', '#102D69'),
    'timing': (r'T=D_{\mathrm{start}}-D_{\mathrm{post}}', '#102D69'),
    'horizon': (r'V_h=\sqrt{252/h}\,\mathrm{sd}\!\left(\sum_{j=1}^{h}r_j\right)', '#102D69'),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'mathtext.fontset': 'stix', 'svg.fonttype': 'path'})
    records = {}
    for name, (source, color) in FORMULAS.items():
        fig = plt.figure(figsize=(12, 1.8))
        fig.text(.01, .5, '$' + source + '$', fontsize=40, color=color,
                 va='center', ha='left')
        for extension in ['svg', 'png']:
            fig.savefig(OUT / (name + '.' + extension), transparent=True,
                        bbox_inches='tight', pad_inches=.025, dpi=240)
        plt.close(fig)
        records[name] = {'latex': source, 'color': color,
                         'renderer': 'Matplotlib mathtext / STIX'}
    (OUT / 'sources.json').write_text(json.dumps(records, ensure_ascii=False,
                                                indent=2) + '\n')


if __name__ == '__main__':
    main()
