"""Integrate the frozen original study and the independent follow-up report.

Original text and implementation, AI-assisted with OpenAI tools, 2026-12-09.
All numerical statements are read from recorded analyses and verification files.
"""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / name).read_text())


def num(x, digits=3):
    return f'{x:.{digits}f}'.replace('.', ',')


def interval(values, factor=100, digits=3):
    return '[' + '; '.join(num(v*factor,digits) for v in values) + ']'


def pvalue(x):
    return f'{x:.2g}' if x >= 1e-4 else f'{x:.2e}'


SCENARIO_NAMES = {
    'baseline':'База', 'kappa_low':'κ −20%', 'kappa_high':'κ +20%',
    'beta_low':'β −20%', 'beta_high':'β +20%',
    'noise_sigma_low':'Шум −20%', 'noise_sigma_high':'Шум +20%',
    'maturity_21':'Срок 21 день', 'maturity_126':'Срок 126 дней',
    'weekly_hedge':'Хедж каждые 5 дней', 'uncorrelated_noise':'Без корреляции заявок',
    'background_memory_075':'Фоновая память 0,75', 'background_memory_095':'Фоновая память 0,95',
    'long_burn':'Прогрев 1500 шагов', 'long_horizon':'5000 наблюдений',
    'zero_drift':'Нулевой дрейф', 'initial_sigma_low':'Начальная sigma ×0,5',
    'initial_sigma_high':'Начальная sigma ×2',
    'calibration_46':'Финалист калибровки 46', 'calibration_4':'Финалист калибровки 4',
}


def main():
    a = load('results/extension-v04/analysis.json')
    audit = load('results/extension-v04/path_audit.json')
    reference = load('results/extension-v04/reference_path_audit.json')
    engine = load('results/verification/engine_reference_v04.json')
    calibration = load('results/extension-v04/calibration_audit.json')
    if (a['status'] != 'complete_followup' or not audit['passed']
            or not reference['passed'] or engine['failures']):
        raise ValueError('A complete analysis and successful path audit are required')
    rep, robust = a['replication'], a['robustness']
    tests = rep['tests']
    rows = []
    for key, t in tests.items():
        factor = 1 if key == 'H2' else 100
        digits = 5 if key == 'H2' else 3
        shown_p = t.get('p_value_holm_display', pvalue(t['p_value_holm']))
        rows.append(f"| {key} | {num(t['effect_size']*factor,digits)} | {interval(t['confidence_interval'],factor,digits)} | {interval(t['studentized_bootstrap']['confidence_interval'],factor,digits)} | {num(t['statistic'],2)} | {shown_p} |")
    exposures = rep['simultaneous_exposure_intervals']['intervals']
    exposure_rows = [f"| {num(float(v['label']),2)} | {num(100*v['estimate'])} | {interval(v['confidence_interval'])} |" for v in exposures]
    shifts = {v['label']:v for v in robust['simultaneous_shift_intervals']['intervals']}
    robustness_rows = []
    for s in robust['scenario_effects']:
        name = s['scenario']
        shift = shifts.get(name)
        shift_text = '—' if shift is None else interval(shift['confidence_interval'])
        robustness_rows.append(f"| {SCENARIO_NAMES.get(name,name)} | {num(100*s['mean_difference'])} | {interval(s['studentized_bootstrap']['confidence_interval'])} | {shift_text} |")
    significant_shifts = [SCENARIO_NAMES.get(k,k) for k,v in shifts.items() if v['confidence_interval'][0]>0 or v['confidence_interval'][1]<0]
    positive = [SCENARIO_NAMES.get(s['scenario'],s['scenario']) for s in robust['scenario_effects'] if s['studentized_bootstrap']['confidence_interval'][0]>0]
    negative = [SCENARIO_NAMES.get(s['scenario'],s['scenario']) for s in robust['scenario_effects'] if s['studentized_bootstrap']['confidence_interval'][1]<0]
    uncertain = [SCENARIO_NAMES.get(s['scenario'],s['scenario']) for s in robust['scenario_effects'] if s['studentized_bootstrap']['confidence_interval'][0]<=0<=s['studentized_bootstrap']['confidence_interval'][1]]
    h1, h2 = rep['practical_effects']['H1'], rep['practical_effects']['H2']
    precision = rep['precision_vs_v03']['H1']
    h1_ci = tests['H1']['studentized_bootstrap']['confidence_interval']
    h1_support = 'положительный' if h1_ci[0]>0 else ('отрицательный' if h1_ci[1]<0 else 'неубедительный по знаку')
    rejected = ', '.join(k for k,t in tests.items() if t['reject_h0_holm']) or 'ни одной'
    ranking_rows = [f"| {c['candidate_id']} | {num(c['observed_loss'])} | {num(100*c['rank_frequencies'][0],2)}% |" for c in calibration['monte_carlo_ranking']['candidates']]
    section = f"""# 7. Независимое расширение: точность и устойчивость

Первоначальные 650 запусков и результаты раздела 6 сохранены без изменений. После их просмотра сформирован дополнительный план: {a['n_rows']} новых запусков, включая 6500 для повторения прежних 13 конфигураций, 4000 для чувствительности и 60 для отрицательного контроля. План и новые seeds зафиксированы коммитом 9f311c3 до этих вычислений. Это последующее исследование, а не утверждение, что вся работа была спланирована до знакомства с результатами. Новые наблюдения не объединяются со старыми ради более удобного p-value.

### Более точная оценка того же эффекта

В новом основном ансамбле на каждую конфигурацию приходится {rep['n_pairs_per_exposure']} повторов. Единица статистического анализа остаётся независимой seed-парой. В H1/H2 по 500 пар; в H3 — 2500 пар, независимых между пятью экспозициями. H1/H2 рассчитаны парными t-тестами, H3 — прежней регрессией с HC3; Holm применяется к трём новым тестам при α=0,05. Дополнительные studentized bootstrap-интервалы используют {a['bootstrap_repetitions']} пересэмплирований целых пар; в H3 сохраняются страты экспозиции.

Morris, White и Crowther [13] предлагают явно разделять исследуемую величину, механизм генерации, метод и Monte Carlo-ошибку. Их обзор симуляционных работ показывает, что последнюю нередко не сообщают. Мы поэтому приводим SE и сравниваем точность двух ансамблей. Hesterberg [14] разбирает работу bootstrap на асимметричных выборках и показывает ограничения простого percentile-интервала; studentized-подход учитывает изменение стандартной ошибки внутри пересэмплирования. Ни этот метод, ни больший бюджет не дают гарантии точного покрытия при любой форме распределения.

| Гипотеза | Эффект | 95% t/HC3 интервал | 95% bootstrap-t интервал | t / HC3 t | p Holm |
|---|---:|---|---|---:|---:|
{chr(10).join(rows)}

Единицы H1 — процентные пункты годовой волатильности; H2 — доля начального опционного номинала в день; H3 — процентные пункты на единицу экспозиции. В новом ансамбле волатильность составляет {num(100*h1['short_mean'])}% при окне 10 дней и {num(100*h1['long_mean'])}% при окне 120. Относительное изменение — {num(h1['relative_change_percent'],2)}%. Денежный оборот меняется на {num(h2['relative_change_percent'],2)}% относительно длинного окна. Это величина эффекта, а не только утверждение о статистической значимости.

Стандартная ошибка H1 уменьшилась с {num(100*precision['old_standard_error'])} до {num(100*precision['new_standard_error'])} п.п., то есть в {num(precision['old_to_new_standard_error_ratio'],2)} раза. Изменение самой точечной оценки тоже показано: прежний результат не заменён новым задним числом. Рисунок 6 отражает оценки на заранее выбранных префиксах; по ним не выбиралось время остановки.

![Рисунок 6. Оценки на первых 50, 100, 250 и 500 новых парах на уровень экспозиции. Полосы — приближённые индивидуальные интервалы; график описательный, итоговый размер зафиксирован заранее.](../results/extension-v04/figures/fixed_prefix_convergence.png)

### Совместная проверка пяти экспозиций

Прежние точечные интервалы дополнены совместными bootstrap max-|t*| интервалами для пяти средних контрастов D(e). Единица пересэмплирования сохраняет пару окон; ансамбли разных экспозиций независимы. Уровень семейства — приблизительно 95%, условно относительно выбранной модели. Это более строгая постановка, чем пять отдельных интервалов.

| Экспозиция | Средняя разность, п.п. | Совместный 95% интервал, п.п. |
|---|---:|---|
{chr(10).join(exposure_rows)}

![Рисунок 7. Контраст волатильности окон 10 и 120 дней на пяти экспозициях; 500 новых пар на каждый уровень. Все пять интервалов принадлежат одному совместному семейству.](../results/extension-v04/figures/exposure_simultaneous.png)

### Чувствительность к калибровке и устройству рынка

Двадцать сценариев используют по 100 общих seed-блоков. Для каждого показан собственный D_s; отдельно вычислен сдвиг Δ_s=D_s−D_base на тех же случайных инновациях. Совместные интервалы относятся к 19 сдвигам как к отдельному семейству. Это позволяет отличить изменение результата из-за сценария от случайного различия между ансамблями. У двух семейств интервалов нет общей 95%-й гарантии на все утверждения вместе.

| Сценарий | D_s, п.п. | Точечный bootstrap-t интервал D_s | Совместный интервал Δ_s, п.п. |
|---|---:|---|---|
{chr(10).join(robustness_rows)}

Точечный интервал D_s выше нуля в {len(positive)} сценариях; ниже нуля в {len(negative)}; включает ноль в {len(uncertain)}. Эти числа описательные: точечные интервалы не превращаются в дополнительные скорректированные тесты. Сценарии с неясным знаком: {', '.join(uncertain) or 'нет'}. Отрицательные интервалы: {', '.join(negative) or 'нет'}. Совместный интервал изменения относительно базы исключает ноль для: {', '.join(significant_shifts) or 'ни одного сценария'}. Отсутствие такого исключения не доказывает равенство эффектов или их практическую устойчивость: совместные интервалы широкие, а бюджет сценарной проверки меньше основного. Изменение размера эффекта и смена его знака — разные утверждения.

Два альтернативных набора параметров были финалистами исходной калибровки; ни один не выбран по результату сравнения окон. Изменения ±20% и начальных условий также являются сценариями, а не доверительной областью истинных параметров. При удлинении горизонта денежный оборот зависит от роста S_t/S_0, поэтому дополнительно сохранён оборот в единицах базового актива. Исходная H2 не переопределяется. Квантили |r|, среднее верхнего 1% абсолютных доходностей и максимальная просадка доступны как описательные показатели; последнее среднее не следует называть ожидаемым убытком длинной позиции.

### Независимая проверка вычислений

Все {audit['paths_checked']} сохранённых траекторий прочитаны повторно. Для каждой отдельными NumPy/SciPy-формулами пересчитаны {audit['metrics_per_path']} метрик — всего {audit['metric_comparisons']} сверок. Проверены контрольные суммы, состав дизайна, отсутствие дублирующихся записей дизайна, длины и допустимость массивов, соответствие доходностей ценам. Отрицательный контроль без опционной экспозиции дал точное совпадение цен двух окон в {audit['zero_exposure_pairs_checked']} парах и нулевой оборот. Число срабатываний нижней границы sigma во всех новых запусках: {audit['total_sigma_floor_hits']}.

Кроме пересчёта агрегатов, отдельная скалярная реализация воспроизводит сделки и календари погашения. Она использует иной порядок арифметики и math.erfc для нормального распределения. Ею повторно проверены 44 заранее выбранные траектории расширения: оба окна первого seed базового ансамбля, всех сценариев и контроля. Это перепроверка тех же наблюдений, не 44 новые независимые рыночные реализации. Проверки выявляют ошибки кода; экономическая обоснованность предпосылок требует отдельного обсуждения.

### Что остаётся неопределённым в калибровке

В исходном поиске близкие значения функции потерь получены при существенно разных κ и β. Дополнительный аудит пересэмплирует 30 векторов моментов внутри каждого из трёх финалистов независимо: их исходные seeds не совпадают. Поправка к ошибочной рабочей формулировке о парности опубликована коммитом 53ada7a до этого расчёта. Ранговые частоты такого bootstrap показывают только Monte Carlo-неопределённость выбранных кандидатов при фиксированных целях и весах; это не вероятность истинности модели.

| Финалист | Исходная функция потерь | Доля bootstrap-выборок с минимальными потерями |
|---|---:|---:|
{chr(10).join(ranking_rows)}

Также неопределённость эмпирических целей повторно оценена круговым блочным bootstrap с длинами блока 10, 20 и 60 и 2000 повторами на вариант. Полные числа и происхождение данных находятся в research/calibration-audit-v04.md и results/extension-v04/calibration_audit.json. Модель по новым весам не перенастраивалась. Недооценка тяжёлых хвостов и завышенная волатильность периода 2023–2025 не исчезают благодаря большему числу прогонов.

# 8. Выводы после дополнительной проверки

В исходном эксперименте на 50 парах и в независимом расширении на 500 парах проверяется один и тот же условный механизм. Новая оценка H1 составляет {num(100*tests['H1']['effect_size'])} п.п. с studentized bootstrap-интервалом {interval(tests['H1']['studentized_bootstrap']['confidence_interval'])}; знак эффекта в базовой конфигурации — {h1_support}. Изменение денежного оборота равно {num(h2['relative_change_percent'],2)}% относительно длинного окна. В новом ансамбле после Holm нулевые гипотезы отвергаются для {rejected}. Результаты всех трёх тестов, включая величину эффекта и неопределённость, приведены выше; интерпретация не сводится к p-value.

Расширение уменьшает Monte Carlo-ошибку и проверяет зависимость вывода от 19 изменений условий. Оно не оценивает весь класс возможных рынков. Совместный анализ экспозиций и сценариев показывает, где знак или величина эффекта остаются неопределёнными. Нельзя объявлять более длинное окно универсально лучшей торговой стратегией либо отождествлять небольшой прирост волатильности с кризисом.

Конкретные ограничения сохраняются: условный размер коротких call, постоянное ценовое воздействие, внешний резерв ликвидности, отсутствие ограничений капитала и книги заявок, слабое воспроизведение тяжёлых хвостов, зависимость результата от калибровки. Интервалы условны относительно фиксированной спецификации. Следующий исследовательский шаг — оценка полного распределения калибровочных параметров и проверка другого класса исполнения, а не дальнейшее увеличение числа прогонов ради меньшего p-value.

"""
    original = (ROOT / 'docs/archive/report-v03.md').read_text()
    head = original.split('# 7. Выводы')[0]
    head = head.replace('# 6. Результаты и статистический анализ', '# 6. Первоначальные результаты: 650 запусков')
    introduction = ('\n\nВерсия v0.4 сохраняет первоначальный эксперимент и добавляет независимое расширение на 10560 запусков. '
                    'Раздел 6 показывает исходные результаты, раздел 7 — уточнение оценок и проверки устойчивости, раздел 8 — итоговую интерпретацию.\n\n')
    head = head.replace('---page---\n\n# 2. ', introduction + '---page---\n\n# 2. ', 1)
    tail = '# 9. Список источников' + original.split('# 8. Список источников',1)[1]
    extra_refs = ('[13] Morris, T. P.; White, I. R.; Crowther, M. J. (2019). Using simulation studies to evaluate statistical methods. Statistics in Medicine, 38(11), 2074–2102. [DOI](https://doi.org/10.1002/sim.8086).\n\n'
                  '[14] Hesterberg, T. C. (2015). What Teachers Should Know About the Bootstrap: Resampling in the Undergraduate Statistics Curriculum. The American Statistician, 69(4), 371–386. [DOI](https://doi.org/10.1080/00031305.2015.1089789).\n\n')
    tail = tail.replace('# Приложение.', extra_refs + '# Приложение.', 1)
    tail = tail.split('# Приложение.', 1)[0] + """---page---

# Приложение. Воспроизводимость и происхождение материалов

Код, конфигурации и результаты находятся в закрытом репозитории; преподавателю требуется предоставить доступ. Исходный протокол и план расширения сохранены отдельно. Базовые параметры — configs/baseline.json, результаты двух экспериментов — results/final и results/extension-v04. Исходный ряд FRED и все новые NPZ-траектории хранятся локально; метаданные содержат адреса, seeds и контрольные суммы.

Отчёт собирается scripts/write_extension_report.py и scripts/build_pdf.py, анализ расширения — scripts/analyze_extension.py. Установленная среда записана в environment.json. Правила повторного запуска и проверки находятся в README.md. Исходный отчёт и слайды сохранены в deliverables/archive/v0.3; ни новые данные, ни новые выводы не записаны поверх первоначального эксперимента.

Код и часть текста подготовлены с помощью ИИ от OpenAI. Источники методов и использование генерации отмечены в модулях и SOURCE_NOTES.md. Участники должны проверить и объяснить реализацию, указать фактический вклад в отдельном подписанном заявлении. Индивидуальная работа и подписи автоматически не приписывались.
"""
    (ROOT / 'docs/report.md').write_text(head + section + tail)
    (ROOT / 'docs/extension-results.md').write_text(section.rstrip() + '\n')
    print(ROOT / 'docs/report.md')


if __name__ == '__main__':
    main()
