#!/usr/bin/env python3
"""Prepare a shorter defence narrative from frozen v0.8 presentation evidence.

OpenAI tools assisted with the English/Russian explanation and this generator.
This changes the order and explanation only. It runs no simulation or inference.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'docs/presentation-content-v08-en.json'
ORDER = [1, 2, 3, 4, 5, 6, 7, 14, 20, 11, 10, 13, 8, 9, 12, 15, 16, 17, 18, 19, 21, 22]
DURATIONS = [20, 55, 45, 50, 45, 50, 65, 65, 40, 60, 55, 50]
SPEECH = [
"""We compare dealers estimating risk from ten days with those using one hundred and twenty. Their hedge trades can move market prices. We test this feedback in an artificial market calibrated to the S&P 500.""",
"""Imagine a dealer has sold ten call options, each on one share. Delta measures how the value of one call responds to a small stock-price change. With delta of zero point five, the dealer holds five shares. If delta rises to zero point six, the target becomes six shares, so the dealer buys one more.

The order equals the target holding minus the current holding. In our model, buying pushes the price upwards. A risk estimate therefore creates trades that affect the market. The example uses an illustrative contract size.""",
"""Both lines use the same historical returns. The short window reacts faster and fluctuates more. The long window is smoother and retains old information longer. Neither estimate is always higher.

We distinguish sigma, the dealer's input before trading, from V, the realised volatility of the resulting market. Changing sigma changes the hedge and can therefore change V. Here memory means the number of completed daily returns used in the estimate. We make no claim of mathematical long memory.""",
"""There are thirty fundamental traders, thirty trend followers, twenty noise traders and twenty option dealers. Fundamental traders react to a reference value. Trend traders follow past moves. Noise orders contain partly shared random signals.

Each day, background orders change the price first. Dealers then observe that intermediate price and adjust their hedges once. Hedge orders produce the final price. An outside reserve takes the other side of trades. Risk estimates use completed past days only.

Each run contains two thousand five hundred days. We discard the first five hundred before measuring the results.""",
"""Our three predictions concern market volatility, ordinary hedge turnover and the change in the volatility effect as option exposure increases. We fixed their directions and tests before the corresponding experiment.

For H1 and H2, we use paired t tests. H3 uses a regression across five exposure levels. We apply Holm correction to the three tests at a five-percent significance level.

Within a pair, both windows receive the same external random inputs. One independent pair gives one observation of the difference. Days within a simulation are dependent observations.""",
"""We use daily S&P 500 prices from FRED. Returns from 2017 to 2022 provide the calibration targets: volatility, tail heaviness and the clustering of large moves.

We adjust three parameters: the strength of fundamental demand, trend following and noise orders. Calibration uses a twenty-day window. We then freeze the parameters before comparing ten and one hundred and twenty days. The window effect is not the calibration target.

The later period, 2023 to 2025, was already examined during development. We treat it as a diagnostic sample rather than an untouched test set.""",
"""The baseline comparison uses five hundred independent pairs. With the short window, annualised volatility rises from about twenty point one four to twenty point three three percent. The difference is zero point one nine two percentage points. Its individual ninety-five-percent interval runs from zero point one four seven to zero point two three nine.

Ordinary hedge turnover rises by eight point four six percent relative to the long window. Its absolute increase is about zero point five three five percentage points of initial option notional per day. Its individual ninety-five-percent interval is positive.

We exclude each dealer's opening and roll trades. All three original directional tests pass the Holm correction. These results concern the chosen model.""",
"""H3 also provides the required sensitivity analysis. We vary the option position across five exposure levels, from half to one and a half times the baseline. Each has five hundred independent window pairs.

The linear slope is positive, about zero point three four percentage points of volatility per unit of exposure. We estimate it with HC3 regression and apply the same Holm correction. Its individual interval excludes zero.

The five plotted intervals are simultaneous. At the smallest exposure, the interval includes zero. A positive average slope does not establish a crisis threshold or a positive effect at every exposure.""",
"""We check whether the implementation behaves as intended. When hedge trades have no price impact, changing the window gives identical prices. With a fixed shared volatility input, prices and total hedge inventory agree.

We also verify cash and stock accounting, including the outside reserve, and independently recalculate metrics from saved paths. These checks support the numerical implementation. To assess realism, we must compare the model's return patterns with market data.""",
"""This comparison uses model and historical samples of the same length. The vertical bars show the central ninety-five-percent range of individual model histories. They do not measure uncertainty about the average model value.

Typical volatility is close to the data, and the model reproduces clustering qualitatively. However, the return tails are too light and short-run clustering is too weak. The simulated market also has no order book, transaction fees or capital limits.

Our findings therefore describe a mechanism under these assumptions. Accurate simulation arithmetic alone cannot establish that the model accurately represents a real market.""",
"""An additional experiment asks which feedback channel matters. For a control history, we simulate a market where hedge trades have no price impact. We substitute that past into one signal at a time. The tested market keeps its own current price and contracts.

Restoring its own history for noise-order correlation increases the window difference by about zero point one nine three percentage points. Restoring it for the dealer's estimate gives an uncertain additional effect. The other signal uses own history in each comparison.

These are two members of a simultaneous family of five, based on eight hundred new independent blocks. They qualify the baseline result rather than replace H1 to H3.""",
"""In the baseline, the short window raises realised volatility and ordinary hedge turnover. The average volatility difference also increases with option exposure. We report effect sizes and intervals alongside the tests.

The broader result depends on the market's feedback rules. Additional checks also show sensitivity to the price used for hedging. Calibration remains imperfect, so we cannot recommend one best window for every real market.

The report contains the complete parameters and daily algorithm. The appendix slides provide the detailed checks and sources for questions.""",
]


def word_count(text):
    return len(re.findall(r"\S+", text))


def clock(seconds):
    return f'{seconds // 60}:{seconds % 60:02d}'


def prepare():
    original = json.loads(SOURCE.read_text())
    content = deepcopy(original)
    content.update(schema_version='presentation-content-v09-en', main_slide_count=12,
                   backup_slide_count=10, main_duration_seconds=600,
                   scope='Simpler defence narrative and rubric coverage using frozen scientific results. No new simulations or inference.',
                   source_content_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                   source_content_path='docs/presentation-content-v08-en.json',
                   source_slide_order=ORDER, new_market_simulations=0, new_hypothesis_tests=0)
    slides = []
    for number, old_number in enumerate(ORDER, 1):
        old = original['slides'][old_number - 1]
        slide = deepcopy(old)
        slide.update(number=number, old_source_number=old_number,
                     kind='main' if number <= 12 else 'backup',
                     duration_seconds=DURATIONS[number - 1] if number <= 12 else 0,
                     technical_notes_preserved=old['speaker_notes'])
        if number <= 12:
            slide['spoken_text'] = SPEECH[number - 1]
            slide['speaker_notes'] = slide['spoken_text'] + '\n\nAdditional detail for questions:\n' + old['speaker_notes']
        slide['spoken_word_count'] = word_count(slide['spoken_text']) if number <= 12 else 0
        slides.append(slide)
    content['slides'] = slides
    inverse = {old: number for number, old in enumerate(ORDER, 1)}
    content['table_dimensions'] = {str(inverse[int(old)]): dims for old, dims in original['table_dimensions'].items()}
    content['formatting']['main_duration_seconds'] = 600
    content['formatting']['notes_policy'] = 'speaker_notes contains spoken_text followed by the exact original technical note. Append the unchanged source_ids once when building native notes.'
    content['main_script_word_count'] = sum(slide['spoken_word_count'] for slide in slides)
    content['editorial_checks'] = {
        'three_original_hypotheses_in_main': True,
        'sensitivity_at_five_exposures_in_main': True,
        'controls_in_main': True,
        'calibration_limitations_in_main': True,
        'original_technical_notes_preserved_verbatim': True,
        'original_source_ids_preserved': True,
        'interpretation': 'Ordering and explanation changes preserve every original slide and its scientific context. More complex methods remain available in the appendix.'}
    assert sorted(ORDER) == list(range(1, 23))
    assert sum(DURATIONS) == 600
    assert len(SPEECH) == 12
    assert 950 <= content['main_script_word_count'] <= 1250
    for slide in slides:
        old = original['slides'][slide['old_source_number'] - 1]
        assert slide['technical_notes_preserved'] == old['speaker_notes']
        assert slide['source_ids'] == old['source_ids']
    (ROOT / 'docs/presentation-content-v09-en.json').write_text(json.dumps(content, ensure_ascii=False, indent=2) + '\n')
    write_guide(content)
    write_cheatsheet(content)
    print(json.dumps({'slides': len(slides), 'main': 12, 'backup': 10, 'seconds': 600,
                      'spoken_words': content['main_script_word_count'],
                      'preserved_technical_notes': 22, 'new_simulations': 0}))


def write_guide(content):
    lines = ['# Defence guide: English presentation v09', '',
             '**Konstantin Gladchenko and Artem Varlamov**', '',
             f"The **12 main slides take 600 seconds**, with a **{content['main_script_word_count']:,}-word script** and time for pauses. Ten appendix slides answer more detailed questions. The scientific results are unchanged. Read titles silently and say “percentage points” for “pp”.", '',
             'The order gives the three original hypotheses, their tests and the five-value sensitivity analysis a place in the main talk. The notes in the PowerPoint also retain the full technical qualifications from v08.', '']
    elapsed = 0
    for slide in content['slides'][:12]:
        end = elapsed + slide['duration_seconds']
        lines += [f"## {slide['number']}. {slide['title']}", '',
                  f"**{slide['duration_seconds']} seconds: {clock(elapsed)} to {clock(end)}**", '',
                  slide['spoken_text'], '']
        elapsed = end
    lines += ['## Questions to prepare', '',
              '**Why a paired comparison?** Both windows share the same external shocks within each seed pair. We estimate the difference for that pair, then analyse differences across independent pairs. The two paths inside a pair are dependent.', '',
              '**Why three tests of two kinds?** H1 and H2 compare mean paired differences using directional t tests. H3 estimates the average exposure slope with HC3 regression. Holm correction controls the original family of three tests at α = 0.05. The tests have approximate sampling assumptions. We also examine distributions and report bootstrap intervals.', '',
              '**What does the hedge-turnover number measure?** Ordinary absolute rebalancing value, averaged over all 2,000 days after warm-up and divided by initial aggregate option notional. A dealer’s opening or roll trade is excluded, while ordinary trades by other dealers on that day remain. The relative increase is 8.46%. The absolute increase is about 0.535 percentage points of initial notional per day, with individual 95% CI [0.525, 0.545].', '',
              '**What do the different intervals cover?** H1, H2 and the H3 slope have individual effect intervals. The five exposure points share simultaneous intervals. The later mechanism contrasts form a separate family of five. Timing has another family of three. No single 95% simultaneous claim covers the whole project.', '',
              '**What was calibrated?** Three demand coefficients: fundamental demand, trend following and noise-order scale. The mean return, initial volatility and trend-signal scale also come from the training data. Agent numbers, scenario option exposure and price impact are modelling choices. Calibration does not optimise the difference between windows.', '',
              '**What if an interval includes zero?** The data and procedure do not establish the sign. This does not demonstrate a zero effect or equivalence. In the exposure graph, the lowest position has such an interval.', '',
              '**Why is correlation in the model?** Noise orders share part of their random signal, with correlation depending on previous uncertainty. This is a declared behavioural assumption. The tested estimation window enters the dealer’s volatility calculation, not the noise-correlation rule directly.', '',
              '**Why are additional results different from the baseline?** They use separate experiments and interventions. We do not pool the old 500 pairs, the new 800 mechanism blocks or the separate 400 timing blocks. The supplementary comparisons explain sensitivity of the baseline finding.', '',
              '**What did each participant do?** Describe only work actually completed and understood. Show the relevant change or check and its result. The repository documents the use of OpenAI tools. This guide does not establish personal contribution or replace the signed contribution statement.', '',
              '## Appendix navigation', '', '| Slide | Use it for |', '| --- | --- |']
    for slide in content['slides'][12:]:
        lines.append(f"| {slide['number']} | {slide['title']} |")
    lines += ['', '## Rehearsal', '',
              'Each participant should explain one daily trading cycle without reading and trace one displayed result to its saved analysis and the relevant code. Rehearse the full talk with a timer and agree the speaking split. Use appendix slides only when the question needs them.', '',
              'Sources and numerical context: [report](report.md), [H1–H3 analysis](../results/extension-v04/analysis.json), [mechanism](../results/precision-v07/analysis.json), [timing](../results/timing-v07/analysis.json). OpenAI tools assisted with this script.']
    (ROOT / 'docs/defense-guide-v09-en.md').write_text('\n'.join(lines) + '\n')


def write_cheatsheet(content):
    lines = ['# Технический минимум для защиты', '',
             '**Константин Гладченко, Артем Варламов. Версия v09.**', '',
             'Основной рассказ: **12 слайдов, 10 минут**. Ещё 10 слайдов остаются для вопросов. [Английский сценарий](defense-guide-v09-en.md) соответствует новому порядку. Новых моделей, симуляций и статистических тестов в этой версии нет.', '',
             '## Пять вещей, которые нужно понимать', '',
             '| Что | Объяснение | Где посмотреть в коде |', '| --- | --- | --- |',
             '| Оценка риска | Дилер считает стандартное отклонение последних завершённых доходностей за 10 или 120 дней и переводит его в годовые единицы. | `src/volmemory/market.py`, `run_simulation`, блок исторической волатильности |',
             '| Дельта и сделка | Black–Scholes даёт дельту. Нужный запас актива равен объёму проданных call, умноженному на дельту. Сделка равна нужному запасу минус текущий. | `src/volmemory/black_scholes.py`, `call_price_delta`; `market.py`, `targets` и `hedge_order` |',
             '| Новая цена | Сначала торгуют обычные участники, затем дилеры видят промежуточную цену и меняют хедж. Оба потока заявок воздействуют на цену. | `src/volmemory/market.py`, `two_stage`, расчёт `base_log_return` и `hedge_log_return` |',
             '| Проверка окон | Два рынка получают одинаковые внешние случайные воздействия. Независимая пара даёт одно наблюдение разности итогов. | `src/volmemory/experiments.py`, `build_design`; `scripts/analyze_extension.py`, H1–H3 и Holm |',
             '| Калибровка | По S&P 500 подбираются три коэффициента спроса, чтобы свойства модельных доходностей приблизились к реальным. | `src/volmemory/calibration.py`, `_evaluate` и `run_calibration`; `configs/baseline.json` |', '',
             '## Формулы и пример', '',
             '$$', r'\widehat\sigma_{t,w}=\sqrt{252}\,\operatorname{sd}(r_{t-w+1},\ldots,r_t),', '$$', '',
             'Здесь t — последний завершённый день перед новым шагом. Используется выборочное стандартное отклонение с делителем w−1. Текущее внутридневное движение не попадает в оценку.', '',
             '$$', r'h^*=q\Delta,\qquad Q=h^*-h,\qquad D=V_{10}-V_{120}.', '$$', '',
             'Продали 10 call при дельте 0,5: нужен запас 5 акций. При дельте 0,6 нужен запас 6 акций, поэтому сделка — покупка одной акции. Это иллюстрация, а не размер контракта в симуляции.', '',
             '**σ — вход в решение дилера. V — итоговая волатильность рынка за 2000 дней после разогрева.** Короткая оценка σ не обязана всегда быть выше длинной. Меняется реакция сделок, а затем динамика рынка.', '',
             '## Что показать в основном рассказе', '',
             '| Слайды | Смысл |', '| --- | --- |',
             '| 1–4 | Вопрос, простой хедж, окна оценки и торговый день со 100 агентами. |',
             '| 5–6 | Три исходные гипотезы, два вида тестов, независимые пары, Holm и калибровка. |',
             '| 7 | H1: +0,192 п.п. волатильности, индивидуальный 95% ДИ [0,147; 0,239]. H2: +8,46% относительно длинного окна. |',
             '| 8 | H3 и чувствительность по пяти экспозициям. Средний наклон +0,340 п.п. на единицу e, индивидуальный ДИ [0,289; 0,392]. У пяти точек интервалы совместные. |',
             '| 9 | Проверки правильности реализации: выключение воздействия хеджа, фиксированная σ, балансы денег и актива. |',
             '| 10 | Кластеризация воспроизводится качественно, но хвосты и краткосрочная зависимость слабее реальных. |',
             '| 11–12 | Дополнительное объяснение механизма и условный вывод. Подробные вмешательства остаются в резерве. |', '',
             'H2 в абсолютных единицах: +0,535 п.п. начального опционного номинала в среднем за день, индивидуальный ДИ [0,525; 0,545]. В метрику входят обычные перестройки. Сделка дилера при открытии или перевыпуске его опциона исключается, обычные сделки других дилеров в тот же день остаются. Делитель включает все 2000 дней после разогрева и начальный совокупный номинал.', '',
             '## Шесть коротких ответов', '',
             '**Почему парный тест?** Внутри пары одинаковые внешние случайные воздействия. Сравниваем итог двух окон, затем анализируем независимые пары. Дни одного запуска нельзя выдавать за независимые повторы.', '',
             '**Какие тесты?** H1/H2 — односторонние парные t-тесты. H3 — регрессия со стандартными ошибками HC3. Для трёх исходных гипотез Holm при α=0,05. Распределения не идеально нормальны, поэтому выводы приближённые и дополнены bootstrap-интервалами.', '',
             '**Как понять интервалы?** Положительный эффект с положительным интервалом поддерживает направление. Ноль внутри интервала означает неопределённость знака, а не доказанное отсутствие эффекта. Разные семьи интервалов не образуют одну общую гарантию 95%.', '',
             '**Почему пять значений экспозиции?** Это требуемая проверка чувствительности. Меняется размер опционной позиции, остальные параметры сохраняются. Положительный средний наклон не означает строгий рост на каждом уровне или порог кризиса.', '',
             '**Что означает контрольная история на слайде 11?** Это прошлые доходности дополнительного рынка, где хедж продолжает торговаться, но не воздействует на цену. При подстановке прошлого исследуемый рынок сохраняет собственную текущую цену и контракты. При каждом сравнении второй канал использует собственную историю.', '',
             '**Почему результат условный?** Корреляция шумовых заявок задана как поведенческое правило. В модель не входят стакан, комиссии и лимиты капитала. Калибровка неполна. Найденный эффект нельзя автоматически переносить на все реальные рынки.', '',
             '## Подготовка участников', '',
             'Выберите каждому одну реальную задачу. Например, один участник проверяет вычисление волатильности и знак заявки дилера на понятном примере. Другой прослеживает H1 от сохранённых результатов до доверительного интервала и графика чувствительности. Каждый должен уметь показать, что проверял и какой результат получил.', '',
             'Сохраните фактические проверки или доработки и опишите свой вклад по результату. Распределите основной рассказ так, чтобы выступили оба, затем проведите одну репетицию на 10 минут и обменяйтесь вопросами. Этот план не утверждает, что задачи уже выполнены. Подписи и описание личного вклада заполняют участники.', '',
             'В репозитории раскрыта помощь ИИ от OpenAI. Подготовка к защите состоит в понимании, собственной проверке и объяснении материалов, а не в заучивании всех дополнительных статистических методов.', '',
             'Источники чисел: [H1–H3](../results/extension-v04/analysis.json), [механизм](../results/precision-v07/analysis.json), [отчёт](report.md). Шпаргалка подготовлена с помощью ИИ от OpenAI.']
    (ROOT / 'docs/defense-cheatsheet-v09-ru.md').write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    prepare()
