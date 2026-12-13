# Sources for the implementation

The project follows the notation of D. A. Bashminova, *Financial Mathematics*,
HSE Faculty of Computer Science (2026). Three routines adapt course examples.
The table lists the source of each method and the role of each script.

| Location | Method or role | Source |
|---|---|---|
| `src/volmem/kirman.py` | Continuous-time transitions between optimists and pessimists | Adapted from the sentiment and market routines in Seminars 11–12. See also [Kirman (1993)](https://doi.org/10.2307/2118498). |
| `src/volmem/market.py` | Market clearing, the rolling call book and cash ledgers | The one-option fixed point follows Seminar 11’s `with_dealer`. The current solver evaluates aggregate demand from staggered positions. |
| `src/volmem/metrics.py` | Return moments, empirical loss quantiles, expected shortfall and hedge turnover | The stylised facts routine follows Seminar 12’s `facts`. The risk measures follow Lecture 10. |
| `src/volmem/bs.py` | Price and sensitivity formulas, binomial tree and volatility adjustment for costs | Lectures 4 and 6–10, [Black and Scholes (1973)](https://doi.org/10.1086/260062) and [Leland (1985)](https://doi.org/10.1111/j.1540-6261.1985.tb02383.x). |
| `src/volmem/estimators.py`, `pdv.py`, `scripts/02_fit_pdv.py` | Rolling standard deviations and two fitted power-law kernels | Lecture 8 and equations in [Guyon and Lekeufack (2023)](https://doi.org/10.1080/14697688.2023.2221281). The implementation uses log returns and a 250-day truncation. |
| `scripts/01_data.py`, `03_calibrate.py` | S&P 500 log returns, VIX alignment and scale selection | FRED series [SP500](https://fred.stlouisfed.org/series/SP500) and [VIXCLS](https://fred.stlouisfed.org/series/VIXCLS), with retrieval details and file digests in [the input manifest](../data/raw/metadata.json). |
| `src/volmem/stats.py`, `scripts/05_analyze.py` | Paired tests, rank and sign checks, multiple comparisons, robustness and benchmarks | SciPy statistical functions, [Holm (1979)](https://www.jstor.org/stable/4615733) and [Heston (1993)](https://doi.org/10.1093/rfs/6.2.327). |
| `scripts/04_experiments.py`, `07_theory.py`, `09_mechanism.py` | Experimental grids, analytical benchmarks and the split into external orders and re-hedging | The model equations and experiment design in the report. |
| `scripts/10_attribution.py`, `11_pdv_shift.py` | One-day attribution and the fixed-kernel intercept shift | Additional exploratory checks based on the same market-clearing equation and fitted PDV-RV parameters. |
| `scripts/06_figures.py`, `08_report_numbers.py`, `12_report_checks.py` | Graphs, tables, numeric macros and supplementary checks | Computed results under `results/`. |
| `scripts/13_robustness.py` | Alternative clearing reference, window exits, tail losses and sensitivity of fitted kernels | Baseline equations from Sections 4–5 and the exploratory comparisons in Appendix B. |
| `scripts/check_documents.py` | Match the published PDF estimates to the numerical outputs | Text extraction with pypdfium2 and the paired results in `results/`. |
