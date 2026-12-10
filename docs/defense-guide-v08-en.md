# Defence guide: English presentation

**Konstantin Gladchenko and Artem Varlamov** · Presentation v08 · 10 December 2026

The 13 main slides have a **600-second schedule** and a **1,057-word spoken script**, including short pauses and pointing to figures. The script below uses the completed v07 results; it introduces no new hypotheses, estimates or experiments. Read the slide titles silently. Say “percentage points” aloud instead of “pp”. Use the backup slides for questions, rather than adding them to the ten-minute talk.

## 1. Volatility memory and delta hedging

**20 seconds · 0:00–0:20**

We ask what happens when option dealers estimate risk from ten past trading days instead of one hundred and twenty. Their hedge trades can change market prices. This lets a risk estimate affect the risk it is measuring.

## 2. Delta hedging turns risk into stock trades

**50 seconds · 0:20–1:10**

Imagine a dealer has sold ten call options, each on one share. A delta of zero point five means the dealer needs five shares to offset the options’ sensitivity to a small price change. If delta rises to zero point six, the target becomes six shares. The dealer buys one more.

In our model, that purchase pushes the price upwards. Many similar trades can therefore affect the market. This is a simple illustration; the simulated contracts use a different size.

## 3. 10 and 120 days give different risk estimates

**40 seconds · 1:10–1:50**

The short window reacts faster and is more variable. The long window smooths recent changes. Neither estimate is always higher.

We must distinguish two quantities. Sigma is the dealer’s estimate, used before the hedge trade. Realised volatility, V, is the outcome measured from the resulting market path. Changing sigma can change trades and therefore V.

Here, “memory” simply means the number of past observations in the window. It does not mean mathematical long memory.

## 4. 100 agents, two price changes per day

**45 seconds · 1:50–2:35**

Our market has thirty fundamental traders, thirty trend followers, twenty noise traders and twenty option dealers. Fundamental traders react to a reference value; trend followers react to past price movements.

First, these background traders move the price. Dealers then see that intermediate price and adjust their hedges once. Their trades produce the final price.

The volatility estimate uses only completed past days. Each run has two thousand five hundred steps; we discard the first five hundred. There is no order book or bankruptcy mechanism.

## 5. Three predictions to test

**35 seconds · 2:35–3:10**

We test three original predictions. First, the short window raises market volatility. Second, it raises turnover from regular hedge adjustments. Third, the volatility difference grows, on average, with the size of the option position.

We compare two market paths with the same underlying random shocks. Only the planned settings change. This paired design makes the comparison clearer. These are predictions to test, not results guaranteed by the model.

## 6. We calibrate the baseline to the S&P 500

**40 seconds · 3:10–3:50**

We use daily S&P 500 prices from FRED. We fit three background-demand parameters using returns from 2017 to 2022. The targets are volatility, tail heaviness and the clustering of large price changes.

Calibration uses a twenty-day window. We then freeze the parameters before comparing ten and one hundred and twenty days. We do not select parameters to maximise the window effect. The later period was already examined during development, so it is not an untouched test set.

## 7. In the baseline: higher volatility and turnover

**55 seconds · 3:50–4:45**

In five hundred matched pairs, annualised volatility rises from about twenty point one four percent to twenty point three three percent. The difference is zero point one nine two **percentage points**. We subtract the two percentages.

Regular hedge turnover rises by eight point four six **percent relative to** the long window. Trades associated with opening or renewing an option are excluded from this measure.

The average slope across five option-position sizes is also positive. All three original tests are supported after adjusting for multiple testing. These are results for our baseline model; they do not yet explain the mechanism.

## 8. Two feedback channels can change the window effect

**45 seconds · 4:45–5:30**

Price changes feed back into two signals. One is sigma, the dealer’s volatility estimate. The other is rho, the correlation between noise traders’ orders.

Higher rho means those orders tend to move together and cancel each other less. It does not mean each individual trader receives a larger random shock. The traders do not explicitly communicate or copy one another.

A hedge trade can therefore change tomorrow’s dealer estimate and tomorrow’s background order correlation. We need to examine both routes.

## 9. We change the history used by each channel

**50 seconds · 5:30–6:20**

We create a reference market where hedge trades have no price impact. We call its history the donor history.

For each signal, we choose either the market’s own past or this reference past. This gives four combinations. We compare both windows within each combination, using matched random shocks.

The dealer still uses its own market price and contracts. A donor volatility estimate still has either a ten-day or a one-hundred-and-twenty-day window. We change the source of feedback; we do not remove the difference between the two estimation rules.

## 10. Order correlation amplifies the effect in this model

**65 seconds · 6:20–7:25**

We ran eight hundred new independent blocks. Each contains twelve related market paths, including controls. So there are nine thousand six hundred paths, but only eight hundred independent blocks for inference.

With the dealer’s own estimate, letting order correlation respond to the market’s own history increases the window difference by about zero point one nine three percentage points. Its interval is positive.

The separate change from using the dealer’s own estimate is about zero point zero two five percentage points, but its interval allows both signs. That does not prove no effect. The intervals account for all five planned comparisons, not only the two shown.

## 11. The model misses some features of returns

**50 seconds · 7:25–8:15**

A precise simulation result can still come from an incomplete market model. Here, simulated and historical series have equal lengths. The vertical bars show variation across individual simulated histories, not uncertainty about their average.

For 2017 to 2022, the model gets the typical volatility level reasonably close, but clustering and several tail measures are weaker. Some features are closer in the later period, while others still differ.

More simulation runs improve measurement of our model. They do not automatically make the model more realistic.

## 12. The price used for hedging changes the result

**65 seconds · 8:15–9:20**

In a separate experiment with four hundred new blocks, we change only the price used to choose the hedge: the start-of-day price instead of the intermediate price. Trade execution stays the same.

With the market’s own order correlation, the average window difference falls from about zero point one six two to zero point zero two zero percentage points. The paired change is minus zero point one four two percentage points, and its interval is negative.

This shows sensitivity to the information available when the dealer decides. It does not prove a zero window effect, and it is not a test of a smaller simulation time step.

## 13. The window effect depends on feedback rules

**40 seconds · 9:20–10:00**

Our baseline supports the three original predictions. The new experiments show that the window effect interacts with background order correlation, and changes substantially when the dealer uses a different price for its hedge decision.

Our conclusion is conditional: these rules produce this mechanism in this model. We have not found a universally best window for real markets. The useful result is a reproducible explanation, together with clear evidence of where it stops applying.

---

## Questions and short answers

**What is the difference between sigma and realised volatility?**

Sigma is an input to the dealer’s decision, calculated from recent completed returns. Realised volatility V is an output calculated from the simulated market history. They can differ. The window effect compares two values of V, not just two values of sigma.

**What exactly is rho? Is it herding?**

Rho is the correlation between the random signals driving noise traders’ orders. It depends on past market uncertainty. It is a simplified mechanism for orders moving together. We do not model people observing and copying each other’s decisions.

**Why use an agent-based model if Black–Scholes already gives delta?**

Black–Scholes supplies the dealer’s decision rule. The agent-based model lets the resulting trades affect prices and future decisions. Applying the same hedge to a fixed historical price series would not capture that feedback.

**Why choose 10 and 120 days?**

They are contrasting short and long windows chosen for the experiment. We do not claim they are optimal, or that all real dealers use them. Other windows were examined in the earlier sensitivity analysis. See the report for their scope.

**Are 0.192 percentage points and 0.192 percent the same?**

No. An increase from 20% to 21% is one percentage point, but a five-percent relative increase. Our H1 difference is about 0.192 percentage points, roughly 0.95% relative to the long-window volatility. The 8.46% turnover increase is a relative change in a different quantity.

**What does “hedge turnover” include?**

H2 measures ordinary hedge adjustments, valued at their execution prices and divided by initial total option notional and all 2,000 observed days. It excludes a dealer’s trade when its option opens or rolls over; ordinary trades by other dealers that day remain included. Total turnover is recorded separately. It is neither profit nor hedging error.

**Why are 9,600 paths not 9,600 independent observations?**

The twelve paths inside a block share random shocks. They are deliberately related so that differences are informative. Blocks use separate shocks. We resample whole blocks and use 800 as the independent sample size. Trading days inside a path are not independent experimental repetitions either.

**Why exactly 800 blocks?**

The number was fixed using an earlier 200-block pilot to target an interval half-width of about 0.05 percentage points. We did not add runs until results became significant. The old 200 and new 800 blocks were not pooled. The precision target is not a threshold for economic importance.

**How should we interpret the confidence intervals?**

They describe uncertainty about mean effects from simulation randomness, conditional on the fixed model. The primary intervals are jointly adjusted for five comparisons; the timing experiment has a separate family of three. Across repeated experiments, the joint procedure aims to cover all effects in its family about 95% of the time. This is approximate coverage, not a 95% probability that the model is true. No overall 95% guarantee across both families is claimed. They do not cover every source of model or calibration uncertainty.

**If an interval includes zero, does that mean there is no effect?**

No. It means this analysis does not determine the sign precisely enough. It is not evidence that the effect equals zero or that two strategies are practically equivalent. See backup slides 16 and 17.

**Can we say that order correlation explains a percentage of the total effect?**

No. The channels interact, so each comparison depends on which other feedback is enabled. These are conditional changes, not separate shares adding up to one hundred percent. Also, a positive average exposure slope does not prove strict monotonicity at every exposure. See backup slides 14–16.

**Why is the timing baseline 0.162 rather than the earlier 0.192?**

It is estimated from a different set of 400 independent blocks. The timing effect compares the two decision prices within those same blocks. Subtracting estimates from separate experiments would mix the intervention with simulation variation.

**Does the timing change reduce market volatility by 0.142 percentage points?**

That is not what this contrast measures. It reduces the *difference between the two windows* by that amount. This could involve changes in both market volatility levels. We changed a decision rule, not the numerical time step. See backup slide 17.

**Does the calibration failure invalidate the project?**

It limits claims about real markets. The model captures some features, but not enough to treat its effects as estimates for the S&P 500. None of ten saved candidates passed our extra engineering filter; that filter is not a course requirement and does not rule out every possible calibration. See backup slide 21.

**What did the implementation checks establish?**

They checked information timing, contracts, hedge trades, accounting identities with the external reserve, expected control results and saved-path metrics. All 13,200 new paths completed without failures. Correct implementation does not prove that the model is realistic. See backup slide 20.

**Did you use AI, and what did each team member do?**

OpenAI tools assisted with code, research notes, text and presentation work; this is disclosed in the project. Each participant should describe only work they actually performed. This guide does not invent a division of labour, independent checks by the authors or personal contributions.

## Rehearsal and sources

Use the schedule as a target, not a promise about reading speed. Rehearse once aloud with the actual slides. Pause on the hedge example, the two meanings of volatility and the two effect plots. If time is tight, do not read every interval endpoint; point to it and explain its sign and meaning. Keep the distinctions and limitations.

Both speakers should be able to explain slides 2, 3, 8, 10 and 12 without reading. Decide the speaking split yourselves; it need not imply the same split of research work. Backup slides 14–22 support questions, not extra main-talk claims.

Scientific sources of the numbers: [original H1–H3](../results/extension-v04/analysis.json), [800-block mechanism experiment](../results/precision-v07/analysis.json), [400-block timing experiment](../results/timing-v07/analysis.json), [matched-length empirical diagnostics](../results/adequacy-v07/analysis.json), [full report and literature](report.md). The [Russian cheatsheet](defense-cheatsheet-v08-ru.md) gives formula meanings and number pronunciation. This preparation document was drafted with OpenAI tools and requires the presenters’ own rehearsal and understanding.
