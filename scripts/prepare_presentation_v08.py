"""Prepare the English presentation text; no scientific values are recalculated."""
from pathlib import Path
import json
import re
import hashlib

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / 'docs/presentation-content-v07.json'
OUT = ROOT / 'docs/presentation-content-v08-en.json'
TITLES = [
'Volatility memory and delta hedging',
'Delta hedging turns risk into stock trades',
'10 and 120 days give different risk estimates',
'100 agents, two price changes per day',
'Three predictions to test',
'We calibrate the baseline to the S&P 500',
'In the baseline: higher volatility and turnover',
'Two feedback channels can change the window effect',
'We change the history used by each channel',
'Order correlation amplifies the effect in this model',
'The model misses some features of returns',
'The price used for hedging changes the result',
'The window effect depends on feedback rules',
'H3: the effect at five option exposures',
'Four combinations separate the history sources',
'All five conditional comparisons',
'Three comparisons of the hedge price rule',
'The difference is positive at all three horizons',
'Two formulas: estimate risk and calculate the hedge',
'Controls check the logic and accounting',
'We keep all ten calibrations in the comparison',
'Sources and limits of the study',
]
NOTES = [
"Our question is simple. What changes if an option dealer estimates risk using ten days of returns instead of one hundred and twenty? The estimate changes the hedge, and hedge trades can change market prices. We study this feedback in a controlled artificial market.",
"Suppose a dealer sells ten call options, each on one share. Delta measures how much the value of one call changes when the stock price changes. With delta of 0.50, the dealer holds five shares. If delta rises to 0.60, the dealer needs six shares and buys one more. That purchase can push the price up. This is a simple example, not a simulation result. It explains how a risk measure creates actual trades.",
"Here both estimates use exactly the same S&P 500 price history. The short window reacts faster to recent changes and moves around more. The long window is smoother but keeps old information for longer. The short estimate is not always higher. In this project, memory means the number of past daily returns in a rolling window. It does not mean long memory in the technical time-series sense.",
"Our market has one hundred agents in four groups. Fundamental traders respond to value. Trend traders follow recent price moves. Noise traders receive partly common random signals. Dealers hedge the calls they have sold. Each day has two stages. First, background orders change the price. Dealers then see that intermediate price and adjust their hedges once. Hedge trades produce the final price. The volatility estimate uses completed past days only. An outside reserve takes the other side of trades.",
"We set three predictions before the extended experiment. First, the short window raises realised market volatility. Second, it raises hedge turnover. Third, the volatility difference grows with option exposure. Exposure e is a multiplier of the number of calls sold; one is the baseline. We compare the two windows under the same parameters and random inputs. For turnover, we exclude each dealer's own option opening and roll trades, while keeping ordinary rebalancing trades.",
"We use daily S&P 500 prices from FRED, without dividends. The training period is 2017 to 2022 and contains 1,509 returns. We match volatility, tail heaviness, and clustering of large returns. We vary the strength of fundamental demand, trend following, and noise orders. Calibration uses a twenty-day window and baseline exposure. We then fix the parameters for the window comparisons. The later period, 2023 to 2025, was already inspected during development, so it is not an untouched test set.",
"In the baseline replication, the short window raises annualised volatility from about 20.14 to 20.33 percent. The difference is 0.192 percentage points. This is a difference between two percentage levels, not a 0.192 percent relative increase. Hedge turnover rises by 8.46 percent relative to the long window. The average slope across five exposure levels is also positive. All three directional tests are supported after the Holm correction. These results describe our chosen model. They do not yet tell us which feedback channel drives the effect. For a dealer opening or rolling its option, that dealer's hedge trades are excluded; ordinary trades by other dealers on the same day remain. Average daily turnover uses all 2,000 days and the initial option notional.",
"Past returns affect the next trades through two channels. The first is the dealer's volatility estimate and hedge. The second is the correlation of noise-trader orders. When many noise traders place orders in the same direction, their orders cancel each other less. This is a specific rule for noise traders, not a measure of agreement across the whole market. We therefore cannot automatically attribute the full window effect to the delta formula.",
"We change the source of past returns for each channel. It can use its own market history or one shared control history. In the control market, dealers still trade, but their hedges have no price impact. The tested market keeps its own current price and option contracts. Two choices for each of two channels give four combinations. Each combination is run with both windows. We use 800 independent blocks. Runs inside one block share the same random inputs and are not independent observations.",
"These are two comparisons from one family of five. We change one history source while the other channel uses its own history. Restoring own history for noise-order correlation increases the ten-minus-one-hundred-and-twenty-day volatility difference by about 0.193 percentage points. The joint interval is positive. Restoring own history for the dealer's estimate gives 0.025 percentage points, but its interval includes both signs. The direction is uncertain; this does not prove a zero effect. These are conditional comparisons within our model, not shares of real-market volatility.",
"We also check what the model fails to reproduce. Each model path and the historical sample contain 1,509 returns. The bars show the central ninety-five percent range of individual model paths, not a confidence interval for their mean. Typical volatility is close to the data. However, the model has weaker tails and weaker short-run clustering of large returns. More precise simulation estimates do not remove this mismatch with the real market.",
"In a separate experiment, we change only the price used by the dealer to calculate the hedge. It is either the price after background trades or the price at the start of the day. Trade execution is unchanged. With own history for noise-order correlation, the mean window difference falls from 0.162 to 0.020 percentage points. The paired change is minus 0.142, and its joint interval is negative. This shows sensitivity to a model rule. It does not prove that the effect is zero at the start-of-day price or that the time step has converged.",
"In the baseline model, the short window raises market volatility and hedge turnover. The controlled experiment shows amplification through the correlation of noise-trader orders. The result also depends strongly on the price seen by the dealer, and the model misses some real return patterns. Our conclusion is about a mechanism under fixed rules. This experiment does not identify one best window for every real market.",
"Each exposure level has 500 independent pairs of windows. The five plotted intervals are simultaneous; the slope interval is a separate individual bootstrap-t interval. The positive average linear slope does not establish a threshold or strict monotonicity at every exposure. The original H3 test uses HC3 regression and the Holm correction for the original three hypotheses.",
"D is annualised market volatility with a ten-day window minus volatility with a one-hundred-and-twenty-day window, in percentage points. The first index selects the history for the dealer's volatility estimate, sigma; the second selects the history for noise-order correlation, rho. Zero means control history; one means own history. The four D intervals are individual descriptive t intervals. S0 and S1 change the sigma history source. R0 and R1 change the rho source. I is the interaction. The five contrasts are linked, with rank three; we do not invert a singular covariance matrix.",
"This is the full primary family of five contrasts, based on 800 independent blocks and 50,000 resamples of whole blocks. The intervals are simultaneous ninety-five percent max-t intervals. S0 is slightly negative; R0 and R1 are positive. S1 and the interaction include both signs. The maximum half-width is 0.0476 percentage points, below the planned target of 0.05. The simulation budget was fixed before these results. We did not add runs until significance. No practical-equivalence margin was specified, so no equivalence claim is made. These new 800 blocks are analysed separately from the previous 200; the samples are not pooled.",
"The timing experiment uses 400 new independent blocks. T means the window effect with the start-of-day quote minus the effect with the post-background quote. Sigma always uses own history. We report the change under own rho history, the change under control rho history, and their difference. These three simultaneous intervals form a separate family from the five primary contrasts. Execution and the rest of the trading rules are unchanged. This tests the information given to the dealer, not a smaller numerical time step. We do not claim simultaneous 95% coverage across all research families.",
"We reuse the original 500 pairs without any new market simulations. We add log returns within non-overlapping periods of one, five, or twenty-one days, then annualise consistently. There are 2,000, 400, and 95 sums per path. For twenty-one days, the last five returns are left out. The three intervals form one descriptive simultaneous family, based on 20,000 resamples. All three estimated differences are positive. The original daily H1 remains the primary result; we did not replace it with a preferred horizon. This descriptive reanalysis is not a new independent replication of H1.",
"Delta is the call's sensitivity to the stock price. The hedge is H equals q times delta, where q is the number of calls sold. S is the stock price, K the strike, r_f the risk-free rate, and tau the remaining maturity in years. Phi is the standard normal cumulative distribution function. The input volatility is the sample standard deviation of w completed log returns, multiplied by the square root of 252. Here t is the last completed close before the new simulation step, so no future return is used. Using a Black–Scholes hedge rule does not make simulated log returns normally distributed.",
"The main experiment has 800 blocks and 9,600 paths; timing has 400 blocks and 3,600 paths. All 13,200 saved paths were checked. With hedge price impact switched off, the two windows give identical prices. With the same fixed volatility input, prices and total hedge inventory agree. We check return decomposition and cash and stock totals, including the outside reserve and the interest rule. Metrics and inference are independently recalculated from saved results. These are implementation checks, not proof that the artificial market is realistic.",
"We show every one of the ten calibration candidates chosen in advance. Each window effect has its own descriptive ninety-five percent interval. Each candidate uses forty training runs, forty validation runs, and forty window pairs. None passes the additional engineering accuracy gate. This is not a grading criterion and does not prove that a suitable calibration cannot exist elsewhere. The table is a finite sensitivity check, not a confidence region over all model parameters.",
"The literature motivates the hedge formula, rolling estimates, noise-order correlation, feedback, and simulation inference. It does not prove the sign of the ten-versus-one-hundred-and-twenty-day comparison in advance. Our experiment tests that combination of rules. Parameters are fixed, return tails and dependence are imperfectly reproduced, and there is no order book, transaction fee, or capital limit. Code sources and the use of OpenAI tools are disclosed in the repository and report. The precision of a conditional model result should not be confused with real-market validity.",
]
# Exact strings preserve the existing editable objects and slide geometry.
PAIRS = r'''
Финансовая математика|||Financial Mathematics
Финансовая математика\nИсследовательский проект|||Financial Mathematics\nResearch project
Память волатильности\nи дельта-хеджирование|||Volatility memory\nand delta hedging
Как окно оценки меняет рынок?|||How does the estimation window change the market?
Константин Гладченко     Артем Варламов|||Konstantin Gladchenko     Artem Varlamov
Москва, 2026|||Moscow, 2026
Дилер продал call и держит акции, чтобы компенсировать изменение цены опциона|||A dealer sells calls and holds shares to offset changes in the option value
Black–Scholes (1973). Числовой пример условный, не результат симуляции|||Black–Scholes (1973). Illustrative example, not a simulation result
10 call по одной акции|||10 calls, one share each
Дельта показывает, как меняется стоимость\nодного call при изменении цены акции|||Delta measures how the value of one call\nchanges with the stock price
До движения цены|||Before the price move
После роста цены|||After the price rise
5 акций|||5 shares
6 акций|||6 shares
Купить ещё 1 акцию|||Buy 1 more share
Покупка сама влияет на цену.\nТак возникает обратная связь|||The purchase also affects the price.\nThis creates feedback
Одинаковая история доходностей S&P 500. Меняем только длину окна|||The same S&P 500 return history; only the window length changes
FRED SP500, 2022. Оценка на начало дня, только прошлые доходности. Иллюстрация оценивателя|||FRED SP500, 2022. Start-of-day estimates use past returns only. An estimator illustration
Короткое окно|||Short window
Быстрее реагирует\nна недавние движения,\nно сильнее колеблется|||Reacts faster to\nrecent changes,\nbut is less stable
Длинное окно|||Long window
Сглаживает оценку,\nно дольше сохраняет\nстарую информацию|||Gives a smoother estimate,\nbut keeps old information\nfor longer
Оценка годовой волатильности, %|||Estimated annualised volatility, %
Январь|||January
Июль|||July
Декабрь|||December
10 дней|||10 days
120 дней|||120 days
Внутри одного дня сначала торгует фон рынка, затем дилеры корректируют хедж|||Background traders act first; dealers then adjust their hedges
Базовая ABM: 2 500 дней, 500 дней разогрева. Окно использует только завершённые дни|||Baseline ABM: 2,500 days, including 500 warm-up days. Estimates use completed days only
Фундаментальные|||Fundamental traders
Возврат к стоимости|||Trade towards value
Трендовые|||Trend traders
Продолжение движения|||Follow recent price moves
Шумовые|||Noise traders
Частично общие сигналы|||Partly shared random signals
Дилеры|||Dealers
Хедж проданных call|||Hedge the calls they sell
Фоновые\nзаявки|||Background\norders
Цена S*|||Price S*
Сделка\nдельта-хеджа|||Delta-hedge\ntrade
Итоговая\nцена S|||Final\nprice S
Одна реакция дилера в день. Внешний резерв принимает встречные сделки|||One hedge adjustment per day. An outside reserve takes the other side of trades
Сравнение окон 10 и 120 дней при одинаковых параметрах и внешних случайных сигналах|||Compare 10 and 120 days with the same parameters and shared random inputs
Гипотезы зафиксированы до расширенной серии. e — множитель объёма проданных опционов|||Predictions fixed before the extended experiment. e scales the number of calls sold
Короткое окно повышает\nволатильность рынка|||The short window raises\nmarket volatility
Колебания реализованной\nдоходности|||Variability of realised\nmarket returns
Короткое окно увеличивает\nоборот хеджирования|||The short window raises\nhedge turnover
Обычные перестройки хеджа\nбез открытия и перевыпуска|||Ordinary hedge rebalancing;\nexclude each dealer's rolls
При большей экспозиции\nразница волатильности растёт|||The volatility difference grows\nwith option exposure
Средний линейный эффект\nпо пяти значениям e|||Average linear effect\nacross five values of e
Калибровка использует реальные дневные доходности. Правила хеджирования затем сравниваем отдельно|||Use real daily returns to set the baseline, then compare the hedging windows
FRED SP500. 64 набора параметров, 3 финалиста. Период 2023–2025 уже использовался при разработке|||FRED SP500. 64 parameter sets, 3 finalists. The 2023–2025 period was already used in development
1 509 доходностей|||1,509 returns
Какие свойства сравниваем|||What we match
Уровень волатильности\nТяжесть хвостов доходностей\nКластеризация колебаний|||Volatility level\nTail heaviness (excess kurtosis)\nClustering of large moves
Что подбираем|||What we adjust
Силу фундаментального спроса\nСилу следования тренду\nМасштаб шумовых заявок|||Strength of fundamental demand\nStrength of trend following\nSize of noise orders
Во всех сравниваемых окнах параметры рынка остаются одинаковыми|||Market parameters stay fixed across the window comparisons
H1 и H2: 500 пар при e = 1. H3: 2 500 пар по пяти уровням экспозиции|||H1 and H2: 500 pairs at e = 1. H3: 2,500 pairs across five exposure levels
v0.4. H1/H2: парные t-тесты. H3: регрессия HC3. Поправка Holm на три гипотезы|||v0.4. H1/H2: paired t tests. H3: HC3 regression. Holm correction for the three hypotheses
Годовая волатильность|||Annualised volatility
10 дней: 20,33%      120 дней: 20,14%|||10 days: 20.33%      120 days: 20.14%
+0,192 п.п.|||+0.192 pp
95% интервал: [0,147; 0,239] п.п.|||Individual 95% CI: [0.147, 0.239] pp
Средняя разница положительна,\nеё 95% интервал не включает ноль|||The average difference is positive;\nits 95% interval excludes zero
H2  Оборот хеджа|||H2  Hedge turnover
к окну 120 дней;\nобычные перестройки|||relative to 120 days;\nordinary rebalancing
H3  Наклон по экспозиции|||H3  Exposure slope
п.п. на единицу e\n95% ДИ [0,289; 0,392]|||pp per unit of e\n95% CI [0.289, 0.392]
В обоих каналах прошлые доходности влияют на последующие заявки|||In both channels, past returns affect later orders
Координация шумовых заявок мотивирована Schmitt–Westerhoff (2017)|||Noise-order correlation is motivated by Schmitt–Westerhoff (2017)
История\nдоходностей|||Past\nreturns
Оценка риска дилера\nи его хедж|||Volatility estimate\nand dealer hedge
Согласованность\nшумовых заявок|||Correlation of\nnoise-trader orders
Новая\nцена|||New\nprice
Когда заявки чаще направлены в одну сторону, они хуже компенсируют друг друга|||When more noise orders point in the same direction, they cancel each other less
Для каждого канала выбираем собственную историю или общую контрольную траекторию|||Each channel uses either its own market history or a shared control path
800 независимых сценариев. Контрольная история: влияние сделок хеджа на цену отключено, торговля продолжается|||800 independent blocks. In the control history, hedge trades continue but have no price impact
Контрольная история|||Control history
Цена без влияния хеджирующих заявок|||Price without the impact of hedge orders
Собственная история|||Own history
Цена исследуемого рынка|||Price of the market being tested
Для каждого канала выбираем\nодин источник истории|||Choose one history source\nfor each channel
Оценка волатильности дилера|||Dealer's volatility estimate
Координация шумовых заявок|||Correlation of noise-trader orders
Текущая цена, контракты и торговые правила остаются собственными. История всегда прошлая|||The current price, contracts and trading rules stay local. Both sources use past information
Меняем источник истории одного канала; другой канал использует собственную историю|||Change one channel's history source; the other channel keeps its own history
800 сценариев. Показаны 2 из 5 сравнений с одновременными 95% интервалами; вся семья — в резерве|||800 blocks. Two of five comparisons, with simultaneous 95% CIs for the full family. All five are in the appendix
Координация заявок|||Noise-order correlation
Оценка дилера|||Dealer's estimate
Изменение разницы «10 − 120», п.п. годовой волатильности|||Change in short − long difference, pp of annualised volatility
Координация:\nэффект\nположителен|||Order correlation:\npositive effect
Оценка дилера:\nзнак не\nопределён|||Dealer's estimate:\ndirection uncertain
Это условные сравнения внутри модели, а не доли причин рыночной волатильности|||These are conditional model comparisons, not shares of real-market volatility
Одинаковая длина: 1 509 доходностей S&P 500 и каждой из 500 модельных историй|||Equal length: 1,509 S&P 500 returns and 1,509 returns in each of 500 model paths
FRED, 2017–2022. Модель: медиана и центральные 95% отдельных историй; это не доверительный интервал среднего|||FRED, 2017–2022. Model median and central 95% range of individual paths, not a CI for the mean
Волатильность|||Volatility
% годовых|||Annualised, %
Модель|||Model
Данные|||Data
Тяжесть хвостов|||Tail heaviness
эксцесс|||excess kurtosis
Кластеризация|||Volatility clustering
ACF |r|, средняя по лагам 1–5|||ACF of |r|, mean over lags 1–5
Модель недооценивает тяжесть хвостов и краткосрочную кластеризацию|||The model understates tail heaviness and short-run volatility clustering
Центральные 95% модельных историй|||Central 95% range of model paths
Медиана модели|||Model median
Историческая выборка|||Historical sample
Отдельный эксперимент: меняем наблюдаемую дилером цену. Исполнение сделки остаётся прежним|||Separate experiment: change the price seen by the dealer; keep execution unchanged
400 сценариев. Две точки — описательные средние; интервал парного изменения совместный для семьи из 3 сравнений|||400 blocks. Two descriptive means; the paired-change CI belongs to a separate simultaneous family of three
После фоновых заявок|||After background orders
В начале дня|||At the start of the day
п.п. разницы «10 − 120 дней»|||pp in the 10 − 120 day difference
Парное изменение: -0,142 п.п.|||Paired change: −0.142 pp
95% интервал [-0,207; -0,076]|||95% CI [−0.207, −0.076]
Величина эффекта зависит от правила модели. Нулевой эффект при цене начала дня не доказан|||The effect depends on this rule. A zero effect at the start-of-day price has not been established
Короткое окно может усиливать\nколебания через хедж\nи координацию заявок|||In this model, a short window can amplify\nprice moves through hedging\nand noise-order correlation
Но результат чувствителен к цене, которую видит дилер,\nа модель неполно воспроизводит реальные доходности|||The result is sensitive to the price seen by the dealer,\nand the model misses some real return patterns
Универсальное «лучшее окно» по этому эксперименту выбрать нельзя|||This experiment does not identify one best window for all markets
Резерв · Пять уровней объёма опционов; по 500 независимых пар окон на каждый|||Appendix · Five option exposure levels, with 500 independent window pairs at each
v0.4. На графике совместные 95% интервалы для пяти уровней. Интервал наклона — отдельный bootstrap-t|||v0.4. Simultaneous 95% CIs for five exposure levels. The slope has a separate individual bootstrap-t CI
Разница «10 − 120 дней», п.п.|||10 − 120 day volatility difference, pp
e — множитель количества опционов|||e scales the number of options
Средний наклон|||Average slope
п.п. на +1 к e\n95% [0,289; 0,392]|||pp per +1 in e\n95% CI [0.289, 0.392]
Положительный тренд\nне доказывает строгую\nмонотонность или порог|||A positive average trend\ndoes not prove a threshold\nor strict monotonicity
HC3, Holm: 3 гипотезы.\nВывод приближённый|||HC3, Holm: 3 hypotheses.\nApproximate inference
Ноль|||Zero
Средняя разница окон|||Mean window difference
У каждого канала есть своя или общая внешняя история|||Each channel uses its own history or the same external control history
800 независимых сценариев. D в п.п. годовой волатильности, отдельные 95% t-интервалы. Пять контрастов образуют общую семью|||800 blocks. D in pp of annualised volatility, with individual 95% t CIs. The five contrasts form one joint family
Первый индекс относится к σ, второй к ρ.\n0 означает внешнюю историю, 1 собственную|||First index: σ. Second: ρ.\n0 = control history; 1 = own history
Разности эффекта окна|||Differences in the window effect
Взаимодействие связано с остальными\nконтрастами. Ранг системы равен трём|||The interaction is linked to the other\ncontrasts. The system has rank three
Одна общая поправка для пяти контрастов, 50 000 перевыборок целых сценариев|||One simultaneous family of five contrasts; 50,000 resamples of whole blocks
Интервалы условны относительно фиксированной модели. Нулевой эффект и экономическая эквивалентность не установлены|||CIs are conditional on this fixed model. Zero effect and practical equivalence have not been established
S₀  своя σ, внешняя ρ|||S₀  own σ, control ρ
S₁  своя σ, своя ρ|||S₁  own σ, own ρ
R₀  своя ρ, внешняя σ|||R₀  own ρ, control σ
R₁  своя ρ, своя σ|||R₁  own ρ, own σ
I  взаимодействие|||I  interaction
Изменение разницы 10 − 120 дней, п.п. годовой волатильности|||Change in the 10 − 120 day difference, pp of annualised volatility
Максимальная полуширина 0,0476 п.п. при плане 0,05 п.п.|||Maximum CI half-width: 0.0476 pp; planned target: 0.05 pp
Сравниваем хедж по цене начала дня с хеджем после фоновых сделок|||Compare the start-of-day hedge quote with the quote after background trades
400 независимых сценариев. Отдельная семья трёх одновременных 95% интервалов. Оценка σ всегда собственная|||400 independent blocks. A separate family of three simultaneous 95% CIs. σ always uses own history
Своя ρ|||Own-history ρ
Внешняя ρ|||Control-history ρ
Разница этих изменений|||Difference between\nthese changes
Изменение эффекта короткого окна, п.п. годовой волатильности|||Change in the short-window effect, pp of annualised volatility
Меняется доступная дилеру цена. Торговые правила и исполнение остаются прежними|||Only the price seen by the dealer changes. Trading rules and execution stay the same
Те же 500 старых пар. Доходности складываем в неперекрывающиеся периоды|||Reuse the same 500 original pairs; add returns over non-overlapping periods
Описательная семья трёх 95% интервалов, 20 000 перевыборок. Дневная H1 сохранена. Новых симуляций здесь нет|||Descriptive family of three simultaneous 95% CIs, 20,000 resamples. Daily H1 is unchanged. No new simulations
1 день|||1 day
5 дней|||5 days
21 день|||21 days
Разница окон 10 − 120 дней, п.п. годовой волатильности|||10 − 120 day difference, pp of annualised volatility
На путь: 2 000, 400 и 95 сумм.\nПри 21 дне последние 5 доходностей отброшены|||Per path: 2,000, 400 and 95 sums.\nAt 21 days, the last 5 returns are left out
Дилер применяет формулу Black–Scholes к прошлой оценке риска|||The dealer uses Black–Scholes with an estimate based on past returns
Black–Scholes (1973), Foster–Nelson (1996). Здесь формула задаёт торговое правило внутри агентного рынка|||Black–Scholes (1973), Foster–Nelson (1996). The formula defines a trading rule inside the agent-based market
Дельта call и запас акций|||Call delta and stock hedge
Δ показывает чувствительность call к цене акции.\nq задаёт количество проданных опционов|||Δ is the call's sensitivity to the stock price.\nq is the number of calls sold
Входная волатильность|||Input volatility estimate
t — последнее закрытие перед новым шагом.\nБерём w завершённых доходностей|||t is the last completed close before the new step.\nUse w completed returns
Формула хеджа не гарантирует нормальность логарифмических доходностей|||The hedge formula does not make simulated log returns normally distributed
13 200 траекторий: повторяем метрики и проверяем учёт денег и акций|||13,200 paths: recalculate metrics and check cash and stock accounting
800 основных и 400 вторичных сценариев. Сценарий объединяет зависимые ветви. Проверки реализации не подтверждают адекватность рынка|||800 primary and 400 timing blocks. Branches within a block are dependent. Code checks do not prove market realism
Все 13 200 путей\nпрошли повторный пересчёт|||All 13,200 paths\npassed recalculation checks
Отдельный аудит подтвердил числовые результаты обоих опытов|||An independent audit confirmed the numerical results of both experiments
Все заранее выбранные кандидаты. У каждой оценки отдельный описательный 95% интервал|||Every preselected candidate; each effect has an individual descriptive 95% CI
Калибровочный ансамбль v0.5. По 40 train, 40 validation и 40 пар окон. Это конечная проверка чувствительности|||v0.5 calibration ensemble. 40 train runs, 40 validation runs and 40 window pairs each. A finite sensitivity check
* 50 — базовая калибровка|||* 50 is the baseline calibration
Правило допуска|||Accuracy gate
Дополнительно требуем отсутствие сбоев|||We also require no failed runs
0 из 10|||0 of 10
прошли validation-фильтр.\nЭто не перебор всех возможных калибровок|||passed the validation gate.\nOnly these ten candidates were tested
Источники обосновывают правила и методы. Знак результата определяет эксперимент|||Sources motivate the rules and methods; the experiment determines the sign of the effect
Полные ссылки и DOI указаны в заметках. Помощь ИИ от OpenAI раскрыта в отчёте и репозитории|||Full links and DOIs are in the notes. The report and repository disclose the use of OpenAI tools
Пределы вывода|||Limits of the conclusion
Память означает конечное окно\nиз 10 или 120 наблюдений|||Memory is a finite window\nof 10 or 120 observations
Параметры фиксированы.\nМодель недооценивает хвосты\nи часть зависимости доходностей|||Parameters are fixed.\nThe model understates tails\nand some return dependence
Нет стакана, комиссий\nи лимитов капитала|||No order book, fees\nor capital limits
Статистическая точность описывает условную модель. Универсальное лучшее окно не установлено|||Statistical precision is conditional on the model. A universal best window has not been established
Источник σ / ρ|||σ / ρ history
ρ внешняя|||ρ control
ρ своя|||ρ own
σ внешняя|||σ control
σ своя|||σ own
Проверка|||Check
Что должно совпасть|||What should agree
Влияние хеджа на цену выключено|||Hedge price impact switched off
Цены окон 10 и 120 дней|||Prices under the 10- and 120-day windows
Одинаковая постоянная σ|||The same fixed σ
Цены и суммарный запас хеджа|||Prices and total hedge inventory
Деньги и акции|||Cash and stock
Суммы агентов вместе с внешним резервом|||Agent totals plus the outside reserve
Повторный расчёт|||Independent recalculation
Метрики траекторий и сохранённые таблицы|||Path metrics and saved tables
Эффект, п.п.|||Effect, pp
Отдельный 95% ДИ|||Individual 95% CI
да / да|||yes / yes
да / нет|||yes / no
нет / да|||no / yes
нет / нет|||no / no
Источник|||Source
Для чего нужен|||Role in the study
Дельта call|||Call delta
Скользящая оценка риска|||Rolling volatility estimate
Обратная связь хеджирования|||Hedging feedback
Планирование симуляций|||Simulation design
Совместные интервалы|||Simultaneous intervals
НИУ ВШЭ|||HSE University
ФКН|||Faculty of Computer Science
'''
LOCATORS = {
'model':'Four agent groups, two price stages, delta hedging and position accounting',
'bs':'call_delta; Black–Scholes (1973)',
'data':'Provenance of the frozen CSV; the rolling-window figure uses the same history',
'initial_protocol':'H1–H3, calibration and units of analysis',
'v04':'replication.tests; replication.practical_effects; simultaneous_exposure_intervals',
'v04_protocol':'Fixed budget 10,560; independent exposure groups and paired windows',
'mechanism':'descriptive_D; primary_C; n_seed_blocks; path_audit',
'mechanism_protocol':'Own and control history sources, three original contrasts and two controls',
'calibration':'candidates; train_gate_passed_ids; validation_gate_passed_ids; effect_ranges',
'calibration_protocol':'40 training runs, 40 validation runs and 40 pairs; engineering accuracy gate',
'audit':'Independent statistical recalculation from saved CSV results',
'engine_reference':'Scalar reference for the baseline engine; not a separate implementation of the new interventions',
'report':'Sections 6–10',
'research_report':'Literature, project formulas and interpretation of the interventions',
'rolling_literature':'Foster–Nelson (1996): rolling variance estimators, not the sign of the market effect',
'feedback_literature':'Buis et al. (2024): gamma positioning in an ABM; we do not replicate their order book',
'correlation_literature':'Schmitt–Westerhoff (2017): correlation of individual normal noise orders',
'calibration_literature':'Grazzini–Richiardi (2015): conditions for agent-based model estimation',
'attribution':'Code provenance and disclosure of assistance from OpenAI tools',
'memory_illustration':'volatility_memory_illustration.rows',
}

def main():
    c = json.loads(OLD.read_text())
    c.update(schema_version='presentation-content-v08-en', language='en',
             authors=['Konstantin Gladchenko', 'Artem Varlamov'],
             scope='English presentation of frozen v0.7 results. No new simulations or inference.',
             new_market_simulations=0, new_hypothesis_tests=0,
             source_content_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),
             table_dimensions={'15': [[3, 3]], '20': [[5, 2]], '21': [[11, 4]], '22': [[7, 2]]})
    translations = {}
    for line in PAIRS.strip().splitlines():
        ru, en = line.split('|||', 1)
        ru, en = ru.replace(r'\n', '\n'), en.replace(r'\n', '\n')
        if ru in translations and translations[ru] != en:
            raise ValueError(f'Conflicting translation: {ru}')
        translations[ru] = en
    assert len(TITLES) == len(NOTES) == len(c['slides']) == 22
    for s, title, notes in zip(c['slides'], TITLES, NOTES):
        translations[s['title']] = title
        s['title'] = title
        s['speaker_notes'] = notes
    # The cover deliberately uses a two-line display title.
    translations['Память волатильности\nи дельта-хеджирование'] = 'Volatility memory\nand delta hedging'
    for key, locator in LOCATORS.items():
        c['sources'][key]['locator'] = locator
    mem = c['sources']['memory_illustration']
    mem['definition'] = 'sigma_t(w)=sqrt(252)*sd(r[t-w:t], ddof=1); the current return r_t is excluded; 2021 history supplies initial windows'
    mem['interpretation'] = 'One fixed FRED SP500 history: an estimator illustration, not an agent-based experiment or an estimate of the window effect.'
    c['translations'] = translations
    c['formatting'] = {'decimal_separator': '.', 'interval_style': '[lower, upper]',
      'volatility_difference_unit': 'percentage points (pp)',
      'notes_convention': 't is the last completed close before a new step',
      'main_duration_seconds': 600}
    assert sum(s['duration_seconds'] for s in c['slides']) == 600
    for s in c['slides']:
        assert not re.search('[А-Яа-яЁё]', s['title'] + s['speaker_notes'])
    OUT.write_text(json.dumps(c, ensure_ascii=False, indent=2) + '\n')
    review = ['English slide content — v0.8', 'Frozen v0.7 evidence; no new tests or simulations.', '']
    for s in c['slides']:
        review += [f"Slide {s['number']:02d}: {s['title']}", f"Duration: {s['duration_seconds']} seconds", s['speaker_notes'], 'Sources: ' + ', '.join(s['source_ids']), '']
    (ROOT / 'build').mkdir(exist_ok=True)
    (ROOT / 'build/presentation-v08-english-notes.txt').write_text('\n'.join(review))
    print(json.dumps({'output': str(OUT), 'slides': 22, 'translations': len(translations),
      'main_words': sum(len(s['speaker_notes'].split()) for s in c['slides'][:13]), 'seconds': 600}))

if __name__ == '__main__':
    main()
