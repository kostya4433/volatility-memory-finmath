# Study design and version history

This retrospective summary links the two-stage prototype to the December 2026
auction study. The project files did not include a separately timestamped
hypothesis file or its digest for the auction. The earlier protocol establishes
the design of the prototype only.

## What changed in the auction

The [prototype estimates](https://github.com/kostya4433/volatility-memory-finmath/blob/92948fa48eb99fc5ab8c1a23c6f87a6b00ec16cc/results/extension-v04/primary_arithmetic_check.json#L6-L31)
show higher volatility and turnover under the 10-day rule than under the
120-day rule. Those findings motivated the directions of H1 and H2 in the
auction. The key modelling question was whether the ordering of the windows
would survive a change in how dealers and other traders interact.

| Design choice | Price-impact prototype, 10 Dec | Daily auction, 13 Dec |
|---|---|---|
| Stock price | Outside orders move the price first. Dealer hedges then move it again. | Dealer demand depends on the trial price. The clearing price balances all orders at once. |
| H1 and H2 sample | 500 independent pairs in the follow-up at baseline exposure | 200 independent pairs at baseline exposure, drawn from the six-arm comparison |
| H1 on volatility | One-sided paired t-test | Two-sided paired t-test |
| H2 on turnover | Excludes the dealer's opening, expiry and replacement days. One-sided paired t-test on the mean. | Includes the net stock trade on a replacement day. Two-sided signed-rank test on the location shift. |
| H3 | Does a larger option position widen the volatility gap? | Does the VIX-fitted rule reduce volatility relative to the 10-day rule? |

Section 6.4 of the current report revisits book size as a sensitivity analysis.
The [prototype design](https://github.com/kostya4433/volatility-memory-finmath/blob/92948fa48eb99fc5ab8c1a23c6f87a6b00ec16cc/configs/extension_design.json#L76-L102)
specifies the window lengths and number of pairs for the earlier simulations.
Each version has its own calibration and seed design, so subtracting the two
estimates would mix several changes.
The [auction implementation](../src/volmem/market.py) and
[experiment script](../scripts/04_experiments.py) define the current runs.

## Main comparisons

Within each of 200 scenarios, the six markets share the same crowd path and
noise orders. Fundamentalists respond to the price that clears each market.
A scenario supplies one paired difference for each test. Each history has
500 burn-in days and 2,000 retained trading days. The two windows are 10 trading
days (SHORT) and 120 days (LONG). PDV is the return-based fit to contemporaneous
VIX. The fit to forward realised volatility, PDV-RV, is a secondary comparison.

| Question | Predicted direction | Primary estimator and two-sided test |
|---|---|---|
| H1. Does a shorter window change annualised volatility? | SHORT above LONG | Mean paired difference in percentage points, paired t-test |
| H2. Does it change daily gross hedge turnover? | SHORT above LONG | Hodges–Lehmann shift in points of reference notional, Wilcoxon signed-rank test |
| H3. Does the fitted rule change annualised volatility? | PDV below SHORT | Mean paired difference in percentage points, paired t-test |

The null is zero mean difference for H1 and H3 and zero location shift under
symmetry for H2. Holm adjustment controls the family-wise error rate at 5%.
Intervals are pointwise. Section 3 gives the economic arguments. Section 6.2
reports the tests, and Section 6.3 checks their sensitivity to the assumptions.

## Other analyses

The original small-book prediction was a non-positive SHORT minus LONG gap at
the lowest exposure. Section 6.4 reports the result even though the estimated
gap was positive. The mechanism decomposition, the intercept change, the window
exit analysis and the alternative equilibrium and kernel checks are exploratory.
Their results do not change the three-test family.

For the seed ranges, replication order and numerical checks see Appendix A of
the [report](../report/report.pdf). The [implementation sources](SOURCES.md)
identify the reference for each group of scripts.
