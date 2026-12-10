# Defence guide: English presentation v09

**Konstantin Gladchenko and Artem Varlamov**

The **12 main slides take 600 seconds**, with a **1,050-word script** and time for pauses. Ten appendix slides answer more detailed questions. The scientific results are unchanged. Read titles silently and say “percentage points” for “pp”.

The order gives the three original hypotheses, their tests and the five-value sensitivity analysis a place in the main talk. The notes in the PowerPoint also retain the full technical qualifications from v08.

## 1. Volatility memory and delta hedging

**20 seconds: 0:00 to 0:20**

We compare dealers estimating risk from ten days with those using one hundred and twenty. Their hedge trades can move market prices. We test this feedback in an artificial market calibrated to the S&P 500.

## 2. Delta hedging turns risk into stock trades

**55 seconds: 0:20 to 1:15**

Imagine a dealer has sold ten call options, each on one share. Delta measures how the value of one call responds to a small stock-price change. With delta of zero point five, the dealer holds five shares. If delta rises to zero point six, the target becomes six shares, so the dealer buys one more.

The order equals the target holding minus the current holding. In our model, buying pushes the price upwards. A risk estimate therefore creates trades that affect the market. The example uses an illustrative contract size.

## 3. 10 and 120 days give different risk estimates

**45 seconds: 1:15 to 2:00**

Both lines use the same historical returns. The short window reacts faster and fluctuates more. The long window is smoother and retains old information longer. Neither estimate is always higher.

We distinguish sigma, the dealer's input before trading, from V, the realised volatility of the resulting market. Changing sigma changes the hedge and can therefore change V. Here memory means the number of completed daily returns used in the estimate. We make no claim of mathematical long memory.

## 4. 100 agents, two price changes per day

**50 seconds: 2:00 to 2:50**

There are thirty fundamental traders, thirty trend followers, twenty noise traders and twenty option dealers. Fundamental traders react to a reference value. Trend traders follow past moves. Noise orders contain partly shared random signals.

Each day, background orders change the price first. Dealers then observe that intermediate price and adjust their hedges once. Hedge orders produce the final price. An outside reserve takes the other side of trades. Risk estimates use completed past days only.

Each run contains two thousand five hundred days. We discard the first five hundred before measuring the results.

## 5. Three predictions to test

**45 seconds: 2:50 to 3:35**

Our three predictions concern market volatility, ordinary hedge turnover and the change in the volatility effect as option exposure increases. We fixed their directions and tests before the corresponding experiment.

For H1 and H2, we use paired t tests. H3 uses a regression across five exposure levels. We apply Holm correction to the three tests at a five-percent significance level.

Within a pair, both windows receive the same external random inputs. One independent pair gives one observation of the difference. Days within a simulation are dependent observations.

## 6. We calibrate the baseline to the S&P 500

**50 seconds: 3:35 to 4:25**

We use daily S&P 500 prices from FRED. Returns from 2017 to 2022 provide the calibration targets: volatility, tail heaviness and the clustering of large moves.

We adjust three parameters: the strength of fundamental demand, trend following and noise orders. Calibration uses a twenty-day window. We then freeze the parameters before comparing ten and one hundred and twenty days. The window effect is not the calibration target.

The later period, 2023 to 2025, was already examined during development. We treat it as a diagnostic sample rather than an untouched test set.

## 7. In the baseline: higher volatility and turnover

**65 seconds: 4:25 to 5:30**

The baseline comparison uses five hundred independent pairs. With the short window, annualised volatility rises from about twenty point one four to twenty point three three percent. The difference is zero point one nine two percentage points. Its individual ninety-five-percent interval runs from zero point one four seven to zero point two three nine.

Ordinary hedge turnover rises by eight point four six percent relative to the long window. Its absolute increase is about zero point five three five percentage points of initial option notional per day. Its individual ninety-five-percent interval is positive.

We exclude each dealer's opening and roll trades. All three original directional tests pass the Holm correction. These results concern the chosen model.

## 8. H3: the effect at five option exposures

**65 seconds: 5:30 to 6:35**

H3 also provides the required sensitivity analysis. We vary the option position across five exposure levels, from half to one and a half times the baseline. Each has five hundred independent window pairs.

The linear slope is positive, about zero point three four percentage points of volatility per unit of exposure. We estimate it with HC3 regression and apply the same Holm correction. Its individual interval excludes zero.

The five plotted intervals are simultaneous. At the smallest exposure, the interval includes zero. A positive average slope does not establish a crisis threshold or a positive effect at every exposure.

## 9. Controls check the logic and accounting

**40 seconds: 6:35 to 7:15**

We check whether the implementation behaves as intended. When hedge trades have no price impact, changing the window gives identical prices. With a fixed shared volatility input, prices and total hedge inventory agree.

We also verify cash and stock accounting, including the outside reserve, and independently recalculate metrics from saved paths. These checks support the numerical implementation. To assess realism, we must compare the model's return patterns with market data.

## 10. The model misses some features of returns

**60 seconds: 7:15 to 8:15**

This comparison uses model and historical samples of the same length. The vertical bars show the central ninety-five-percent range of individual model histories. They do not measure uncertainty about the average model value.

Typical volatility is close to the data, and the model reproduces clustering qualitatively. However, the return tails are too light and short-run clustering is too weak. The simulated market also has no order book, transaction fees or capital limits.

Our findings therefore describe a mechanism under these assumptions. Accurate simulation arithmetic alone cannot establish that the model accurately represents a real market.

## 11. Order correlation amplifies the effect in this model

**55 seconds: 8:15 to 9:10**

An additional experiment asks which feedback channel matters. For a control history, we simulate a market where hedge trades have no price impact. We substitute that past into one signal at a time. The tested market keeps its own current price and contracts.

Restoring its own history for noise-order correlation increases the window difference by about zero point one nine three percentage points. Restoring it for the dealer's estimate gives an uncertain additional effect. The other signal uses own history in each comparison.

These are two members of a simultaneous family of five, based on eight hundred new independent blocks. They qualify the baseline result rather than replace H1 to H3.

## 12. The window effect depends on feedback rules

**50 seconds: 9:10 to 10:00**

In the baseline, the short window raises realised volatility and ordinary hedge turnover. The average volatility difference also increases with option exposure. We report effect sizes and intervals alongside the tests.

The broader result depends on the market's feedback rules. Additional checks also show sensitivity to the price used for hedging. Calibration remains imperfect, so we cannot recommend one best window for every real market.

The report contains the complete parameters and daily algorithm. The appendix slides provide the detailed checks and sources for questions.

## Questions to prepare

**Why a paired comparison?** Both windows share the same external shocks within each seed pair. We estimate the difference for that pair, then analyse differences across independent pairs. The two paths inside a pair are dependent.

**Why three tests of two kinds?** H1 and H2 compare mean paired differences using directional t tests. H3 estimates the average exposure slope with HC3 regression. Holm correction controls the original family of three tests at α = 0.05. The tests have approximate sampling assumptions. We also examine distributions and report bootstrap intervals.

**What does the hedge-turnover number measure?** Ordinary absolute rebalancing value, averaged over all 2,000 days after warm-up and divided by initial aggregate option notional. A dealer’s opening or roll trade is excluded, while ordinary trades by other dealers on that day remain. The relative increase is 8.46%. The absolute increase is about 0.535 percentage points of initial notional per day, with individual 95% CI [0.525, 0.545].

**What do the different intervals cover?** H1, H2 and the H3 slope have individual effect intervals. The five exposure points share simultaneous intervals. The later mechanism contrasts form a separate family of five. Timing has another family of three. No single 95% simultaneous claim covers the whole project.

**What was calibrated?** Three demand coefficients: fundamental demand, trend following and noise-order scale. The mean return, initial volatility and trend-signal scale also come from the training data. Agent numbers, scenario option exposure and price impact are modelling choices. Calibration does not optimise the difference between windows.

**What if an interval includes zero?** The data and procedure do not establish the sign. This does not demonstrate a zero effect or equivalence. In the exposure graph, the lowest position has such an interval.

**Why is correlation in the model?** Noise orders share part of their random signal, with correlation depending on previous uncertainty. This is a declared behavioural assumption. The tested estimation window enters the dealer’s volatility calculation, not the noise-correlation rule directly.

**Why are additional results different from the baseline?** They use separate experiments and interventions. We do not pool the old 500 pairs, the new 800 mechanism blocks or the separate 400 timing blocks. The supplementary comparisons explain sensitivity of the baseline finding.

**What did each participant do?** Describe only work actually completed and understood. Show the relevant change or check and its result. The repository documents the use of OpenAI tools. This guide does not establish personal contribution or replace the signed contribution statement.

## Appendix navigation

| Slide | Use it for |
| --- | --- |
| 13 | Two feedback channels can change the window effect |
| 14 | We change the history used by each channel |
| 15 | The price used for hedging changes the result |
| 16 | Four combinations separate the history sources |
| 17 | All five conditional comparisons |
| 18 | Three comparisons of the hedge price rule |
| 19 | The difference is positive at all three horizons |
| 20 | Two formulas: estimate risk and calculate the hedge |
| 21 | We keep all ten calibrations in the comparison |
| 22 | Sources and limits of the study |

## Rehearsal

Each participant should explain one daily trading cycle without reading and trace one displayed result to its saved analysis and the relevant code. Rehearse the full talk with a timer and agree the speaking split. Use appendix slides only when the question needs them.

Sources and numerical context: [report](report.md), [H1–H3 analysis](../results/extension-v04/analysis.json), [mechanism](../results/precision-v07/analysis.json), [timing](../results/timing-v07/analysis.json). OpenAI tools assisted with this script.
