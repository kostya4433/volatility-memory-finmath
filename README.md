# Short vs. Long Volatility Memory

**Delta Hedging and Market Stability in an Agent-Based Market**

Artyom Varlamov and Konstantin Gladchenko

Financial Mathematics, HSE Faculty of Computer Science, December 2026

[Report (PDF)](report/report.pdf) | [LaTeX source](report/report.tex) | [English slides](presentation/3_slides_en.pdf) | [Russian slides](presentation/3_slides_ru.pdf)

Do shorter volatility windows make the stock more volatile when dealers
hedge their calls? In a market with 63 dealers and 180 other agents, we run
six versions of the auction on the same crowd paths and noise orders.
Across 200 matched scenarios,
annualised volatility averages **22.12%** under the 10-day rule and **20.79%**
under the 120-day rule. The paired gap is **1.33 percentage points**
(95% CI 1.25 to 1.40). Mean daily hedge turnover rises by 18.6%.

These estimates describe the simulated auction at the baseline level of dealer
exposure. Sections 6.4 and 6.8–6.10 of the report show how the effect depends
on book size and the revision of existing hedges.

| Resource | What it contains |
|---|---|
| [Study design](docs/STUDY_DESIGN.md) | Paired comparisons, version history and exploratory checks |
| [Model](src/volmem/) and [experiments](scripts/) | Market clearing, dealer accounts and numerical analysis |
| [Input data](data/raw/) and [results](results/) | Frozen closes, input hashes, histories and fitted parameters |
| [Tests](tests/test_volmem.py) and [verification script](reproduce.py) | Model invariants and independent checks of archived results |
| [Implementation sources](docs/SOURCES.md) | Course examples, research papers and market data |

## Project history

The prototype let outside traders move the price before dealers rebalanced
their hedges. In the final model, all orders clear together. Both versions use
10-day and 120-day windows. The [study design](docs/STUDY_DESIGN.md) explains
how the auction changes the turnover measure and the third hypothesis.

| Date (2026) | Stage | Project records |
|---|---|---|
| 8 Dec | First simulator | [Dated prototype notes](https://github.com/kostya4433/volatility-memory-finmath/blob/0970426a4a4205d8e94fb75643091b9d39d889da/STATUS.md) on 100 agents and the initial calibration, first committed on 9 December |
| 9 Dec | Model and calibration | [Initial parameters](https://github.com/kostya4433/volatility-memory-finmath/blob/0970426a4a4205d8e94fb75643091b9d39d889da/configs/default.json), [revised protocol record](https://github.com/kostya4433/volatility-memory-finmath/blob/fe67adffc0867f783856a07862a2371a7b8d839f/protocol_record_v03.json) and [calibrated parameters](https://github.com/kostya4433/volatility-memory-finmath/blob/aa85f239cc30799611f73bc7f6a009fe0d691780/configs/baseline.json) |
| 9 Dec | Window comparisons | [First 650 runs](https://github.com/kostya4433/volatility-memory-finmath/tree/06b5a9202f1bf7fadd2b4cf64ad09c643286a170/results/final) and [follow-up results](https://github.com/kostya4433/volatility-memory-finmath/blob/4664c47a9d29ef350f9d38fa06012b497aef9eb3/results/extension-v04/primary_arithmetic_check.json) |
| 9 Dec | Feedback and timing | [Mechanism experiments](https://github.com/kostya4433/volatility-memory-finmath/tree/3ef4641e569d56da8d7f69471422d82affb5335d/results/mechanism-v05) and [hedge timing checks](https://github.com/kostya4433/volatility-memory-finmath/tree/a5cb9a7b27a9367d2104853c35b042db00bd2e9a/results/timing-v07) |
| 10 Dec | Price-impact prototype | [Two-stage model settings](https://github.com/kostya4433/volatility-memory-finmath/blob/92948fa48eb99fc5ab8c1a23c6f87a6b00ec16cc/configs/extension_design.json) and [prototype release notes](https://github.com/kostya4433/volatility-memory-finmath/blob/92948fa48eb99fc5ab8c1a23c6f87a6b00ec16cc/STATUS.md) |
| 13 Dec | Daily clearing auction | [Auction model](src/volmem/market.py), [paired experiments](scripts/04_experiments.py) and [report](report/report.pdf) for 243 agents and 200 scenarios |

The 10-day rule yields higher average volatility and turnover in both models.
The current report uses only the auction simulations. The commands below
reproduce this version.

## Run the checks

Use Python 3.12. The included results were computed with CPython 3.12.16 on
macOS and the versions in `requirements.txt`. From the repository root, run
the following commands.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python scripts/check_documents.py
```

On Windows, use `py -3.12 -m venv .venv` and activate via
`.venv\Scripts\Activate.ps1`. The Python commands are unchanged.

The default command verifies the two input checksums, runs the test suite,
checks the experimental cells and matches the archived returns to reported
volatilities. It independently checks the main paired estimates, Holm adjustment, sign counts,
return decomposition, alternative auction, window exits and estimator checks.
It leaves the stored results intact. To check inputs alone, use `python reproduce.py --inputs-only`.

The document check reads the published PDFs. It compares the estimates and
confidence intervals for H1–H3 with the stored calculations. It also checks
the FIXED-to-no-dealer volatility ratios in the main and book-size samples
and the effect of changing the equilibrium rule. GitHub Actions runs both checks.

## Rebuild from the frozen inputs

```sh
python reproduce.py --rebuild --workers 5
cd report
tectonic report.tex
cd ..
python scripts/check_documents.py
```

The Python step overwrites the computed files in `results/`, `report/figures/` and
`report/generated/`. Use a working copy to retain the original outputs.
The worker count can range from 1 to 8. The simulation requires no network
access once the Python dependencies are installed. Tectonic may need to
retrieve its TeX bundle on the first run.

The full run uses 200 calibration seeds and 200 independent main seeds. Each main
seed supplies the same crowd path and noise orders to all six arms. Each replication retains
2,000 daily returns after a 500-day burn-in. A full rebuild can take several
minutes. Small floating-point differences can arise across optimisation libraries
and processor architectures.

## Map of the calculations

The stages below are in dependency order. Each file in the first column runs as
`python scripts/<file>.py`.

| Script | Purpose | Main outputs |
|---|---|---|
| `01_data` | Read the frozen closes, compute log returns and split the sample | `data_summary.json`, data manifest |
| `02_fit_pdv` | Fit the VIX and forward realised-volatility models and rolling benchmarks | `pdv_fit.json`, `pdv_series.csv` |
| `03_calibrate` | Match FIXED volatility to training S&P 500 volatility | `calibration.json` |
| `04_experiments` | Run the main comparison and four sensitivity studies | `runs_*.csv`, `returns_main.npz` |
| `05_analyze` | Test H1–H3, apply Holm adjustment, summarise diagnostics and sensitivities | `analysis.json` |
| `07_theory` | Evaluate analytical approximations and the market without a crowd | `theory.json` |
| `09_mechanism` | Hold external orders fixed to separate re-hedging and order responses | `mechanism.json` |
| `06_figures` | Plot model fits, paths, comparisons and diagnostics | `report/figures/*.pdf` and `*.png` |
| `08_report_numbers` | Write numeric macros and table fragments | `report/generated/*.tex` |
| `10_attribution` | Split re-hedging into a roll at yesterday’s estimate and today’s estimate update | `attribution_calibrated.csv` and `.json` |
| `11_pdv_shift` | Increase PDV-RV’s intercept by 0.020 while holding the six other coefficients fixed | `pdv_shift.csv` and `.json` |
| `12_report_checks` | Check the paired controls, write supplementary tables and illustrate a return leaving the window | `report/generated/`, `window_event.csv`, `fig13_window_event.pdf` |
| `13_robustness` | Vary the equilibrium reference and fit bounds, examine all qualifying window exits, and compare loss definitions | `branch.csv`, `bounds.csv`, `events.csv`, `robustness.json` |

The core implementation is in `src/volmem/`. The solver and ledgers are in
`market.py`, crowd dynamics in `kirman.py`, option pricing in `bs.py`,
volatility features and fits in `estimators.py` and `pdv.py`, and the outcome
definitions and tests in `metrics.py` and `stats.py`. The [source map](docs/SOURCES.md)
lists the methods and references for each module.

## Market data

`data/raw/metadata.json` records the retrieval time, source URLs and SHA-256
digests. The bundled CSVs come from [FRED SP500](https://fred.stlouisfed.org/series/SP500)
(S&P Dow Jones Indices LLC) and [FRED VIXCLS](https://fred.stlouisfed.org/series/VIXCLS)
(Cboe). The S&P 500 price series starts on 12 December 2016 and ends on 11 December
2026. The last VIX close in this snapshot is 10 December 2026. Missing observations
are excluded, with no interpolation. FRED’s rolling history and publication lags
can change the observations available from the live URLs.

The training period ends on 30 December 2022 and the test period begins on
3 January 2023. There are 1,523 and 990 observed S&P 500 log returns. After
the 250-return lookback and target alignment, the VIX fit uses 1,274 training
and 989 test days. The forward 21-day target uses 1,253 and 969. The last 21
training targets are excluded so their paths cannot overlap the test period.

## Reading the results

- `runs_main.csv` stores six rows per seed. `vol` is the annualised sample
  standard deviation of daily log returns in percent. `turnover` is average
  daily hedge trading as a percent of reference notional. The denominator
  uses the fixed price of 100 times the number of contracts outstanding.
- The paired contrasts are SHORT minus LONG for volatility (H1) and turnover
  (H2), and PDV minus SHORT for volatility (H3). The primary H2 statistic uses
  the Hodges–Lehmann shift. The percentage increase in turnover uses arm means.
  The signed-rank p-value uses the normal approximation at 200 pairs. The
  separate exact sign test provides a check under asymmetry.
- `returns_main.npz` stores the 200 seed IDs and six arrays with 2,000 daily
  returns per row in single precision. The PDV-RV array is named `PDV_RV`.
  Main tests use the full-precision summaries in the CSV.
- `runs_book.csv` and `runs_window.csv` use fresh sets of 100 seeds at each
  setting. Cost and dealer-mix grids instead hold the 100 seeds fixed across
  values. The target shares of short-memory dealers map to 0, 15, 31, 47 and
  63 dealers in the 63-dealer portfolio. The daily mean volatility input
  weights each rule by its actual number of dealers.
- `fees` reports stock-trading costs in cash units over the same 2,000 days
  used for turnover. The full simulation ledger retains the warm-up trades
  for cash conservation. Terminal wealth and the maximum share imbalance
  describe the full simulation, including warm-up.
- Conditional calm/storm volatility is annualised root mean square return.
  In the decomposition, legacy fields beginning with `var_` store annualised
  uncentred second moments. The cross term `var_cov` is twice the annualised
  mean product. These terms reconcile to the annualised mean squared return.
- The supplementary experiments are exploratory. Script 10 holds the realised
  history fixed when changing the estimate at a single auction. The optional
  `--rounded` switch uses the values in Table 2 (training volatility of
  20.16% and scale of 0.504958) and writes separate files.
  Script 11 reruns the entire path after changing the intercept, so realised
  volatility and the new estimate can both respond to the intervention.
- The window illustration uses the SHORT path for seed 1,000,003. Both input
  series use that same path and exclude the current return. The 120-day line
  in this illustration is a recalculation on the SHORT history.
- The threshold estimate of 97.5% expected shortfall includes the observation
  at the historical quantile, so a path without ties contributes 51 losses.
  Section 6.13 also gives the average of exactly the 50 largest losses per path.
- Appendix B compares both equilibrium rules on the main seeds. Changes within
  1e-10 percentage points of zero count as ties.

## Tracing a figure or table

Script 06 writes all figures except the window illustration, which script 12
produces. File numbers follow the calculation order. Their order in the PDF
differs.

| Report figure | File stem in [report/figures](report/figures/) |
|---|---|
| 1–4 | `fig04_validation`, `fig02_kernels`, `fig01_pdv_fit`, `fig03_history` |
| 5–8 | `fig05_arms`, `fig06_differences`, `fig07_book`, `fig08_window` |
| 9–12 | `fig10_leland_mixed`, `fig09_regimes`, `fig12_mechanism`, `fig13_window_event` |

The dealer profit chart (`fig11_dealer_pnl`) is an additional diagnostic.
Scripts 08, 12 and 13 write the numerical macros and result tables to
[report/generated](report/generated/). The model parameters and replication
sequence are typeset directly in [report.tex](report/report.tex).
