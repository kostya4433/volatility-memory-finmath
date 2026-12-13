# Study design and version history

This is a retrospective summary of the design recorded in the supplied report
dated 13 December 2026. The original, separately timestamped hypothesis file and
its digest were not available with the project files. This note cannot establish
when the hypotheses were first recorded.

The [10 December prototype](https://github.com/kostya4433/volatility-memory-finmath/tree/92948fa48eb99fc5ab8c1a23c6f87a6b00ec16cc)
uses a different price-impact model. It suggested the expected directions of H1
and H2. The current auction clears aggregate demand at a common price. Its
calibration, seeds and outcomes belong to the current model.

## Main comparisons

Within each of 200 scenarios, all six arms receive the same external orders.
A scenario supplies one paired difference for each test. Each history has
500 burn-in days and 2,000 retained trading days. The two windows are 10 trading
days (SHORT) and 120 days (LONG). PDV is the return-based fit to contemporaneous
VIX. The fit to forward realised volatility, PDV-RV, is a secondary comparison.

| Question | Predicted direction | Primary estimator and two-sided test |
|---|---|---|
| H1. Does a shorter window change annualised volatility? | SHORT above LONG | Mean paired difference in percentage points, paired t-test |
| H2. Does it change daily gross hedge turnover? | SHORT above LONG | Hodges–Lehmann shift in points of initial notional, Wilcoxon signed-rank test |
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
