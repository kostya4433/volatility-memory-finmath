"""Build 13 defense slides and complete speaking notes from finished v0.4 evidence.

Original implementation, AI-assisted by OpenAI tools, 2026-12-09.
ReportLab layout/fonts reuse build_slides.py. No simulation, fit, statistical
test, or substitute result is performed. Missing/failed evidence is an error.
The new follow-up was planned after v0.3 and is not relabeled preregistration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import sys

from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from build_slides import (Slides, EvidenceError, read_evidence, fonts, number,
                          fmt, pct, escaped, verdict, INK, MUTED, ACCENT,
                          RULE, PALE, PAGE, CONTENT, ROOT)

BADGE = "ИСХОДНЫЙ ЭКСПЕРИМЕНТ И НЕЗАВИСИМАЯ ПРОВЕРКА"
FIGURES = ("windows_mean_se", "exposure_simultaneous", "fixed_prefix_convergence",
           "robustness_shifts_simultaneous", "bootstrap_mc_precision")
FILES = {
    "extension": "results/extension-v04/analysis.json",
    "design": "configs/extension_design.json",
    "calibration_audit": "results/extension-v04/calibration_audit.json",
    "path_audit": "results/extension-v04/path_audit.json",
    "reference_audit": "results/extension-v04/reference_path_audit.json",
}
SCENARIOS = {
    "baseline": "Базовый сценарий", "kappa_low": "κ -20%", "kappa_high": "κ +20%",
    "beta_low": "β -20%", "beta_high": "β +20%", "noise_sigma_low": "σN -20%",
    "noise_sigma_high": "σN +20%", "maturity_21": "Срок 21 день", "maturity_126": "Срок 126 дней",
    "weekly_hedge": "Хедж раз в 5 дней", "uncorrelated_noise": "Без общего сигнала",
    "background_memory_075": "Фоновая память 0,75", "background_memory_095": "Фоновая память 0,95",
    "long_burn": "Прогрев 1500 шагов", "long_horizon": "5000 наблюдений",
    "zero_drift": "Нулевой дрейф", "initial_sigma_low": "Начальная σ ×0,5",
    "initial_sigma_high": "Начальная σ ×2", "calibration_46": "Финалист 46", "calibration_4": "Финалист 4",
}
FOCUS_SCENARIOS = ("calibration_46", "calibration_4", "initial_sigma_low", "initial_sigma_high", "long_burn", "long_horizon")


def ci(values, scale=1, digits=3):
    if not isinstance(values, list) or len(values) != 2 or number(values[0], "lower") > number(values[1], "upper"):
        raise EvidenceError("Invalid confidence interval")
    return f"[{fmt(scale * values[0], digits)}; {fmt(scale * values[1], digits)}]"


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def pdisplay(test):
    """Never print underflowed p=0; use the analyzer's verified display field."""
    value = number(test["p_value_holm"], "Holm p-value")
    if value > 0:
        return fmt(value)
    display = test.get("p_value_holm_display")
    if display is not None:
        require(isinstance(display, str) and display.strip() not in {"", "0", "0.0"}, "Invalid p-value display")
        return display
    require(value > 0, "Underflowed p-value requires a verified display/log bound from analysis")
    return fmt(value)


def pstatement(test, markup=False):
    value = pdisplay(test)
    label = "p<sub>Holm</sub>" if markup else "p Holm"
    operator = " " if value.startswith(("<", ">")) else " = "
    return label + operator + (escaped(value) if markup else value)


def load_extension(root: Path):
    e = read_evidence(root)
    for key, name in FILES.items():
        path = root / name
        require(path.is_file(), f"Required finished input is missing: {path}")
        e[key] = json.loads(path.read_text(encoding="utf-8"))
    a, d = e["extension"], e["design"]
    require(a.get("status") == "complete_followup" and not a.get("issues"), "Follow-up analysis is not complete")
    require(a.get("primary_tests_use_old_sample") is False, "Original and new samples must remain separate")
    require(a.get("n_rows") == a.get("planned_runs") == 10560, "Expected the complete fixed 10560-run extension")
    require(a.get("counts_by_block") == {"replication": 6500, "robustness": 4000, "control": 60}, "Unexpected block counts")
    require(d["base_config"] == e["config"], "Extension baseline changed")
    encoded = json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    require(hashlib.sha256(encoded).hexdigest() == a["design_sha256"], "Design hash mismatch")
    with (root / "results/extension-v04/runs.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    require(len(rows) == 10560 and len({r["run_id"] for r in rows}) == 10560, "Missing/duplicate saved runs")
    require(all(r["status"] == "ok" and not r["error"] for r in rows), "Failed runs must not be hidden")
    rep, robust = a["replication"], a["robustness"]
    require(rep["n_pairs_per_exposure"] == 500, "Expected 500 fresh pairs per exposure")
    require(a["bootstrap_repetitions"] == 20000, "Unexpected bootstrap budget")
    for name in ("H1", "H2", "H3"):
        t = rep["tests"][name]
        require(t["status"] == "estimated" and t["alternative"] == "greater", f"{name} definition/status changed")
        for key in ("effect_size", "p_value", "p_value_holm", "standard_error"):
            number(t[key], f"{name}.{key}")
        require(0 <= t["p_value_holm"] <= 1, "Invalid Holm p-value")
        pdisplay(t)
        require(t["reject_h0_holm"] == (t["p_value_holm"] <= .05), "Inconsistent Holm decision")
        require(not (t["reject_h0_holm"] and t["effect_size"] <= 0), "Nonpositive effect cannot support a positive hypothesis")
        ci(t["confidence_interval"])
        boot = t["studentized_bootstrap"]
        require(boot["status"] == "estimated" and boot["bootstrap_repetitions"] == 20000 and boot["invalid_bootstrap_draws"] == 0, "Incomplete bootstrap")
        ci(boot["confidence_interval"])
        require(rep["precision_vs_v03"][name]["old_effect_size"] == e["analysis"]["tests"][name]["effect_size"], "Old comparison changed")
    require(robust["scenarios_including_baseline"] == 20 and robust["n_independent_seed_blocks"] == 100, "Wrong robustness design")
    for family, count in ((rep["simultaneous_exposure_intervals"], 5), (robust["simultaneous_shift_intervals"], 19)):
        require(family["status"] == "estimated" and family["family_size"] == count and len(family["intervals"]) == count, "Incomplete simultaneous family")
        for row in family["intervals"]:
            number(row["estimate"], "simultaneous estimate"); ci(row["confidence_interval"])
    require(set(row["scenario"] for row in robust["scenario_effects"]) == set(SCENARIOS), "Unexpected/missing robustness scenario")
    require(a["control"]["passed"] and a["control"]["n_pairs"] == 30, "Negative control failed or incomplete")
    require(e["path_audit"]["passed"] and e["path_audit"]["paths_checked"] == 10560, "All-path audit is incomplete")
    require(e["reference_audit"]["passed"] and e["reference_audit"]["paths_checked"] == 44, "Scalar reference replay is incomplete")
    audit = e["calibration_audit"]
    require(audit["status"] == "completed_conditional_calibration_audit" and not audit["parameters_refitted"], "Calibration audit changed baseline")
    require(audit["monte_carlo_ranking"]["repetitions"] == 20000 and not audit["monte_carlo_ranking"]["common_seed_blocks_exist"], "Calibration bootstrap assumptions differ")
    for name in FIGURES:
        path = root / "results/extension-v04/figures" / f"{name}.png"
        require(path.is_file(), f"Missing final figure: {path}")
        width, height = ImageReader(str(path)).getSize()
        require(width >= 1000 and height >= 400, f"Low-resolution final figure: {path}")
        e["paths"][name] = path
    return e


class ExtensionSlides(Slides):
    def start(self, title, *, subtitle="", sources=""):
        super().start(title, subtitle=subtitle, sources=sources, badge=BADGE)

    def save(self):
        require(self.page == 13, f"Expected 13 slides, got {self.page}")
        self.c.save()


def forest(s, records):
    """Two readable vector columns; one common scale and all 19 fixed shifts."""
    values = [100 * value for row in records for value in row["confidence_interval"]] + [0]
    extreme = max(abs(value) for value in values) * 1.07
    unit = 10 ** math.floor(math.log10(extreme))
    bound = math.ceil(extreme / unit) * unit
    lo, hi = -bound, bound
    for column, subset in enumerate((records[:10], records[10:])):
        x, graph_x, graph_w = 42 + column * 449, 42 + column * 449 + 187, 235
        convert = lambda value: graph_x + (value - lo) / (hi - lo) * graph_w
        s.c.setStrokeColor(RULE); s.c.setLineWidth(.8)
        s.c.line(convert(0), PAGE[1] - 146, convert(0), PAGE[1] - 435)
        for index, row in enumerate(subset):
            top = 151 + index * 28
            s.text(escaped(SCENARIOS[row["label"]]), x, top - 7, 181, size=13, max_height=20)
            lower, upper = [100 * value for value in row["confidence_interval"]]
            y = PAGE[1] - top
            s.c.setStrokeColor(ACCENT); s.c.setFillColor(ACCENT); s.c.setLineWidth(1.3)
            s.c.line(convert(lower), y, convert(upper), y)
            for value in (lower, upper):
                s.c.line(convert(value), y - 3, convert(value), y + 3)
            s.c.circle(convert(100 * row["estimate"]), y, 2.8, fill=1, stroke=0)
        for fraction in (0, .25, .5, .75, 1):
            value = lo + fraction * (hi - lo)
            s.c.setFillColor(INK); s.c.setFont("Body",11)
            s.c.drawCentredString(convert(value), PAGE[1] - 454, fmt(value,3))
    s.text("Сдвиг D относительно базового сценария, п.п. годовой волатильности",
           42, 469, CONTENT, size=16, max_height=24)


def build(e, output):
    a, cfg = e["extension"], e["config"]
    rep, robust = a["replication"], a["robustness"]
    tests, old = rep["tests"], e["analysis"]["tests"]
    cal = e["calibration_audit"]["monte_carlo_ranking"]
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    s = ExtensionSlides(temporary, e)
    try:
        s.start("Память волатильности и дельта-хеджирование",
                sources="Вопрос: [1] Black-Scholes; [2] Foster-Nelson; [4] Anderegg et al. Источники - research/literature.md.")
        s.text("Может ли окно оценки риска<br/>изменить устойчивость рынка?", 42, 133, 840, size=35, bold=True, leading=42, max_height=100)
        s.text("Агентный рынок с эндогенной ценой.<br/>Исходный эксперимент и проверка его устойчивости.", 42, 264, 840, size=23, max_height=66)
        s.text("<br/>".join(escaped(x) for x in e["project"]["authors"]), 42, 378, 700, size=21, max_height=61)
        s.text(escaped(e["project"]["institution"]), 42, 459, 840, size=15, color=MUTED, max_height=24)

        s.start("Окно влияет на заявки, заявки - на цену",
                subtitle="100 агентов: 30 фундаментальных, 30 трендовых, 20 шумовых, 20 дилеров",
                sources="[1] Black-Scholes; [6] Majewski et al.; [9] Schmitt-Westerhoff. Двухэтапное исполнение - наша спецификация.")
        s.panel(42, 128, 420, 163); s.panel(489, 128, 429, 163)
        s.text("1. Фоновая торговля", 59, 144, 386, size=24, bold=True, max_height=35)
        s.text("Заявки по известной цене S<sub>t</sub><br/>формируют промежуточную S*.<br/>Общий шумовой сигнал зависит<br/>от прошлых колебаний.", 59, 193, 386, size=20, max_height=98)
        s.text("2. Дельта-хедж дилеров", 506, 144, 395, size=24, bold=True, max_height=35)
        s.text("По S* и прошлой σ вычисляется Δ.<br/>Заявка = q × Δ - текущий запас.<br/>Хедж меняет конечную цену;<br/>будущие доходности неизвестны.", 506, 193, 395, size=20, max_height=98)
        s.text("<b>Меняем память дилера:</b> σ(w) = √252 × sd последних w доходностей.<br/>Окна: 10, 20, 40, 60, 120 торговых дней.", 42, 325, CONTENT, size=22, max_height=66)
        s.text(f"Память фоновой координации m = {fmt(cfg['uncertainty_memory'],5)} фиксирована в основном сравнении.<br/>Цены возникают внутри модели; исторический S&amp;P 500 не воспроизводится по шагам.", 42, 426, CONTENT, size=17, max_height=53)

        s.start("Калибровка привязана к данным, но условна",
                subtitle="FRED SP500: 2017-2022 для подгонки; 2023-2025 уже просматривался при разработке",
                sources="[7] Gao et al.; [8] Cont; [9] Schmitt-Westerhoff. Сравнение: train и 30 новых baseline-прогонов v0.3.")
        real, model = e["validation"]["target"]["moments"], e["validation_means"]
        s.table(["Показатель", "Данные train", "Модель"],
                [["Годовая волатильность",pct(real['realized_volatility']),pct(model['realized_volatility'])],
                 ["ACF |r|, среднее лагов 1-5",fmt(real['abs_acf_1_5']),fmt(model['abs_acf_1_5'])],
                 ["ACF r, лаг 1",fmt(real['return_acf_1']),fmt(model['return_acf_1'])],
                 ["Избыточный эксцесс",fmt(real['excess_kurtosis']),fmt(model['excess_kurtosis'])]],
                42, 132, [426,225,225], row_height=45, size=18)
        s.text("Подобраны только κ, β и σ<sub>N</sub> при w = 20, e = 1.<br/>Импакт, опционные позиции и правила фиксированы; при сравнении окон подгонки нет.", 42, 390, CONTENT, size=20, max_height=64)
        s.text("Кластеризация воспроизводится частично. Хвосты заметно слабее эмпирических.", 42, 472, CONTENT, size=16, color=MUTED, max_height=23)

        s.start("Три гипотезы; старые и новые данные раздельно",
                subtitle="D = V(10) - V(120); A = U(10) - U(120). Положительные альтернативы сохранены.")
        hypotheses = [("H1", "E[D] > 0", "Парный t-тест: волатильность"), ("H2", "E[A] > 0", "Парный t-тест: оборот хеджа"), ("H3", "b > 0 в D = a + b(e - 1)", "Регрессия с HC3: средний тренд по e")]
        for i,(name,formula,label) in enumerate(hypotheses):
            top=130+i*61
            s.text(f"<b>{name}</b>  {escaped(formula)}",42,top,400,size=21,max_height=30)
            s.text(escaped(label),466,top,452,size=18,max_height=30)
        s.table(["Ансамбль", "Назначение", "Запусков"],
                [["Исходный: 13 × 50", "Сохранён отдельно", "650"],
                 ["Новый: 13 × 500", "Повторение H1-H3", "6500"],
                 ["20 × 100 пар / e = 0", "Устойчивость / контроль", "4000 / 60"]],
                42, 329, [315,386,175], row_height=36, size=16)
        s.text("План расширения составлен после v0.3. Общие шоки внутри seed-пары; бюджет фиксирован.",42,480,CONTENT,size=14.5,max_height=21)

        s.start("Новая репликация: H1 и H2",
                subtitle="e = 1; 500 независимых пар. График: отдельные средние; тесты используют парные разности.")
        s.picture("windows_mean_se",42,120,CONTENT,244)
        for x,name,scale,unit in [(42,"H1",100,"п.п. волатильности"),(490,"H2",1,"норм. оборота")]:
            t=tests[name]; practical=rep["practical_effects"][name]
            s.panel(x,377,428,114)
            s.text(f"<b>{name}: {fmt(scale*t['effect_size'],4,signed=True)}</b> {unit}",x+13,388,402,size=19,max_height=29)
            s.text(f"Bootstrap-t 95% {ci(t['studentized_bootstrap']['confidence_interval'],scale)}<br/>"
                   f"Относительно w=120: {fmt(practical['relative_change_percent'],3,signed=True)}%; {pstatement(t,True)}<br/>"
                   f"{escaped(verdict(t,confirmatory=True))}",x+13,423,402,size=14.5,max_height=61)

        s.start("H3: общий тренд и пять отдельных экспозиций",
                subtitle="В точках - совместные 95% max-|t*| интервалы одного семейства из пяти эффектов")
        s.picture("exposure_simultaneous",42,124,610,300)
        t=tests["H3"]
        s.panel(675,132,243,290)
        s.text("Наклон b",692,149,209,size=23,bold=True,max_height=34)
        s.text(fmt(100*t['effect_size'],4,signed=True),692,193,209,size=32,bold=True,max_height=45)
        s.text(f"п.п. / +1 к e<br/><br/>Bootstrap-t 95%<br/>{ci(t['studentized_bootstrap']['confidence_interval'],100)}<br/><br/>{pstatement(t,True)}",692,249,209,size=17,max_height=159)
        exposures=rep["simultaneous_exposure_intervals"]["intervals"]
        zero=[fmt(float(row['label'])) for row in exposures if row['confidence_interval'][0]<=0<=row['confidence_interval'][1]]
        note="Совместный интервал включает 0 при e="+"; ".join(zero)+"." if zero else "Все пять совместных интервалов исключают 0; знак проверяется отдельно."
        s.text(escaped(note),42,440,CONTENT,size=17,max_height=25)
        s.text("Линейный тренд не доказывает строгую монотонность, порог или универсальный эффект.",42,475,CONTENT,size=16,max_height=23)

        s.start("Больше повторов уточняет оценку, а не модель",
                subtitle="График: префиксы нового ансамбля. Карточки: исходные 50 пар → новые 500.")
        s.picture("fixed_prefix_convergence",42,122,CONTENT,245)
        for i,name in enumerate(("H1","H2","H3")):
            x=42+i*299; p=rep['precision_vs_v03'][name]; scale=1 if name=='H2' else 100
            s.panel(x,383,278,109)
            s.text(f"<b>{name}</b>: {fmt(scale*p['old_effect_size'],3)} → {fmt(scale*p['new_effect_size'],3)}",x+12,396,254,size=21,max_height=31)
            s.text(f"SE меньше в {fmt(p['old_to_new_standard_error_ratio'],3)} раза<br/>Единицы: {'норм. оборот' if name=='H2' else ('п.п.' if name=='H1' else 'п.п. / +1 e')}",x+12,439,254,size=15,max_height=44)

        s.start("Устойчивость: сравнение 19 изменений условий",
                subtitle="19 сдвигов Δ = Dсценария - Dбазы; совместные 95% интервалы отдельного семейства")
        forest(s,robust["simultaneous_shift_intervals"]["intervals"])
        shifts=a['quick_summary']['robustness_simultaneous_shifts_excluding_zero']
        s.text(f"{shifts} из 19 совместных интервалов исключают ноль. Это не доказывает одинаковые эффекты.",42,490,CONTENT,size=13.5,max_height=19)

        s.start("Калибровка, старт и горизонт: сам эффект D",
                subtitle="Шесть заранее выбранных проверок из полного набора; интервалы здесь индивидуальные")
        records={row['scenario']:row for row in robust['scenario_effects']}
        rows=[]
        for name in FOCUS_SCENARIOS:
            row=records[name]
            rows.append([SCENARIOS[name],fmt(100*row['mean_difference'],4,signed=True),ci(row['studentized_bootstrap']['confidence_interval'],100)])
        s.table(["Сценарий", "D, п.п.", "95% bootstrap-t"],rows,42,128,[370,180,326],row_height=43,size=17)
        s.text("Проверки не являются доверительной областью параметров.<br/>Оборот в единицах актива дополнительно исключает масштабирование денежного оборота ценой.",42,451,CONTENT,size=17,max_height=47)

        s.start("Отрицательный контроль и проверка расчётов",
                subtitle="Проверка реализации отделена от статистического и экономического вывода")
        control=a['control']; paths=e['path_audit']; reference=e['reference_audit']
        s.panel(42,132,420,190);s.panel(489,132,429,190)
        s.text("e = 0: дилерский канал выключен",59,149,386,size=22,bold=True,max_height=60)
        s.text(f"{control['n_pairs']} пар окон 10/120.<br/>Максимум |D| = {fmt(control['max_absolute_volatility_difference'])}.<br/>Оборот хеджа равен нулю.<br/>Контроль пройден.",59,221,386,size=20,max_height=99)
        s.text("Сохранённые траектории проверены",506,149,395,size=22,bold=True,max_height=60)
        s.text(f"Метрики пересчитаны для {paths['paths_checked']} путей.<br/>Скалярный эталон повторил {reference['paths_checked']} пути.<br/>Срабатываний sigma-floor: {paths['total_sigma_floor_hits']}.",506,221,395,size=20,max_height=98)
        s.text("Проверка тех же данных не добавляет независимых наблюдений.<br/>Совпадение двух реализаций не доказывает реалистичность рынка.",42,365,CONTENT,size=22,max_height=65)
        h1_diag=tests['H1']['diagnostics']; h3_diag=tests['H3']['residual_diagnostics']
        s.text(f"Shapiro p: H1 {fmt(h1_diag['shapiro_wilk']['p_value'])}; H3 {fmt(h3_diag['shapiro_wilk']['p_value'])}. "
               f"Экстремальных 3 IQR: {h1_diag['extreme_outlier_count_3iqr']} / {h3_diag['extreme_outlier_count_3iqr']}.<br/>"
               "Выбросы сохранены; Student/HC3 и bootstrap остаются приближениями.",42,458,CONTENT,size=16,max_height=45)

        s.start("Победитель калибровки не отделён уверенно",
                subtitle="20 000 bootstrap-выборок; цели и веса фиксированы; внутри финалиста пересэмплируется целый запуск",
                sources="research/calibration-audit-v04.md; поправка о разных seeds до расчёта. Politis-Romano; Franke-Westerhoff.")
        s.table(["Финалист", "Исходный loss", "Доля минимального loss"],
                [[str(row['candidate_id']),fmt(row['observed_loss'],5),pct(row['rank_frequencies'][0])] for row in cal['candidates']],
                42,136,[200,270,406],row_height=49,size=20)
        pair=next(row for row in cal['pairwise_loss_differences'] if row['left_candidate_id']==50 and row['right_candidate_id']==46)
        s.text(f"Loss 50 - loss 46: {fmt(pair['observed_difference'],4)};<br/>условные 2,5-97,5% квантили {ci([pair['bootstrap_difference_percentiles_2_5_50_97_5'][0],pair['bootstrap_difference_percentiles_2_5_50_97_5'][-1]])}.",42,363,CONTENT,size=22,max_height=63)
        s.text("Это MC-устойчивость выбранных финалистов, не вероятность истинности и не интервалы параметров.<br/>Блоки данных 10/20/60 меняют диагностические веса; новой подгонки по ним нет.",42,453,CONTENT,size=16,max_height=43)

        s.start("Что проверки уточнили и чего не устранили",
                sources="[8] Cont; [9] Schmitt-Westerhoff. Полные исходные и дополнительные ограничения сохранены в отчёте.")
        limitations=[("Точность ≠ реализм","Новые seeds уменьшают Monte Carlo-ошибку. Недооценка хвостов и различия периодов остаются."),
                     ("Калибровка условна","Параметры зависят от фиксированных масштабов импакта и опционных позиций; полной идентификации нет."),
                     ("Семейства раздельны","Holm: три теста. Max-|t*|: пять экспозиций и отдельно 19 сдвигов. Общей гарантии на всё нет."),
                     ("Упрощённое исполнение","Нет книги заявок, комиссий и ограничений капитала; внешний резерв принимает встречные сделки.")]
        for i,(title,body) in enumerate(limitations):
            top=131+i*88
            s.text(escaped(title),42,top,253,size=21,bold=True,max_height=55)
            s.text(escaped(body),314,top,604,size=19,max_height=66)

        s.start("Ответ остаётся условным, проверка стала сильнее",
                subtitle="Знак, величина и устойчивость эффекта важнее одного маленького p-value")
        rows=[]
        for name in ("H1","H2","H3"):
            t=tests[name];scale=1 if name=='H2' else 100;unit='норм. оборот' if name=='H2' else ('п.п.' if name=='H1' else 'п.п. / +1 e')
            rows.append([name,fmt(scale*t['effect_size'],4,signed=True)+' '+unit,verdict(t,confirmatory=True)])
        s.table(["Гипотеза", "Новая оценка", "Решение после Holm"],rows,42,134,[105,295,476],row_height=52,size=18)
        alternative_count=sum(records[name]['studentized_bootstrap']['confidence_interval'][0]<=0<=records[name]['studentized_bootstrap']['confidence_interval'][1] for name in ('calibration_46','calibration_4'))
        s.text(f"В {alternative_count} из 2 альтернативных калибровок индивидуальный интервал D включает ноль.<br/>"
               f"Ноль исключают {shifts} из 19 совместных интервалов сдвигов; равенство эффектов не доказано.<br/>"
               "Вывод относится к выбранной модели и базовой калибровке.",42,373,CONTENT,size=17,max_height=78)
        repository=e['project']['repository']
        s.text(f"Протоколы, данные, исходные и новые результаты, код и источники:<br/><link href='{html.escape(repository,quote=True)}' color='#236875'>{escaped(repository)}</link>",42,463,CONTENT,size=15,max_height=40)
        s.save();temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def notes(e):
    a=e['extension'];rep=a['replication'];tests=rep['tests'];cal=e['calibration_audit']['monte_carlo_ranking']
    robust={row['scenario']:row for row in a['robustness']['scenario_effects']}
    effect_lines=[]
    for name in ('H1','H2','H3'):
        t=tests[name];scale=1 if name=='H2' else 100
        effect_lines.append(f"- {name}: {fmt(scale*t['effect_size'],5,signed=True)}; 95% bootstrap-t {ci(t['studentized_bootstrap']['confidence_interval'],scale,4)}; {pstatement(t)}. {verdict(t,confirmatory=True)}.")
    scenario_lines=[f"- {SCENARIOS[name]}: D={fmt(100*robust[name]['mean_difference'],4,signed=True)} п.п.; индивидуальный 95% bootstrap-t {ci(robust[name]['studentized_bootstrap']['confidence_interval'],100,4)}." for name in FOCUS_SCENARIOS]
    rank_text='; '.join(f"{row['candidate_id']}: {pct(row['rank_frequencies'][0])}" for row in cal['candidates'])
    return f"""# Заметки к защите: исходный эксперимент и проверка v0.4

Готовый сценарий рассчитан на 10 минут и 13 слайдов. Числа извлечены из сохранённых результатов; новые симуляции при подготовке слайдов не запускаются. Предлагаемое распределение речи: Константин Гладченко — слайды 1–5, около 4 минут; Артем Варламов — 6–13, около 6 минут. Это удобный порядок выступления, **не утверждение о фактическом вкладе**. Участники должны распределить речь после репетиции и самостоятельно понимать методы.

## 1. Вопрос — 25 секунд

Мы исследуем, меняет ли длина окна оценки волатильности поведение дилеров настолько, что меняется волатильность самого рынка. Сравниваем в первую очередь 10 и 120 дней. Это не сравнение торговой доходности стратегий и не рекомендация покупать опционы. Работа включает первоначальные 650 запусков и отдельно запланированную последующую проверку.

## 2. Механизм — 65 секунд

У нас 100 агентов четырёх типов. Фундаментальные реагируют на отклонение от заданного ориентира, трендовые — на прошлую динамику, шумовые получают индивидуальные и общий сигналы. Их заявки формируют промежуточную цену S*. Затем дилеры с короткими коллами вычисляют Black–Scholes delta по S* и волатильности прошлых завершённых доходностей. Заявка доводит запас акции до qΔ, а её исполнение меняет конечную цену. Будущая доходность никому не известна.

Окно w относится только к оценке sigma дилера. Механизм корреляции шумовых заявок — отдельная память: большие прошлые колебания усиливают общий сигнал, снижая компенсацию заявок. Параметры этого механизма фиксированы в основном сравнении. Эффект короткого окна не вставлен в формулу цены готовым знаком. Исторический S&P 500 служит для калибровки, а не воспроизводится по шагам.

## 3. Данные и частичная реалистичность — 50 секунд

Реальные дневные цены FRED используются для лог-доходностей. В train 2017–2022 — 1509 доходностей; в 2023–2025 — 752. Доходность на границе периодов рассчитана по предыдущему торговому дню. Поздний период уже просматривался во время разработки, поэтому его нельзя называть нетронутым holdout.

Три коэффициента κ, β и σN подобраны только при w=20, e=1. В сравнении окон они не меняются. Таблица показывает приблизительно верную волатильность и положительную кластеризацию, но сильную недооценку эксцесса. Это частичная проверка, а не подтверждение полной реалистичности. Слабая ACF обычных доходностей и положительная ACF абсолютных величин измеряют разные свойства.

## 4. Гипотезы и независимые блоки — 60 секунд

H1: короткое окно повышает годовую реализованную волатильность. H2: повышает нормированный денежный оборот хеджа. H3: средний линейный контраст D растёт с экспозицией e. Направления гипотез не изменены после результатов.

Исходные 650 запусков хранятся отдельно. В новом основном блоке 6500 запусков: те же 13 конфигураций, 500 повторов каждой. Ещё 4000 запусков — 20 сценариев по 100 пар окон. Отрицательный контроль e=0 содержит 30 пар, то есть 60 запусков. Всего новых запусков 10560. План расширения создан после просмотра v0.3, но до новых расчётов. Это честно последующее исследование, а не первоначальная регистрация всего проекта.

В паре окна получают общие случайные инновации. Между уровнями экспозиции новые пары независимы. В robustness общий seed связывает сразу все сценарии: их нельзя считать 2000 независимыми парами для сравнения с базой. Базовые прогоны — 2500 шагов, 500 прогрева. Длинный прогрев и горизонт проверяются отдельно.

## 5. H1 и H2 новой репликации — 55 секунд

Сначала называем единицы, эффект и интервал, затем решение. H1 выражен в процентных пунктах годовой волатильности; H2 — в долях начального опционного номинала в день. На графике ошибки отдельных средних, тогда как тест использует распределение разности внутри пары.

{chr(10).join(effect_lines[:2])}

Относительное изменение волатильности к длинному окну: {fmt(rep['practical_effects']['H1']['relative_change_percent'],4)}%; денежного оборота: {fmt(rep['practical_effects']['H2']['relative_change_percent'],4)}%. Процентный пункт отличается от процента: не смешивать абсолютную и относительную оценки. Отрицательная или неопределённая оценка не подтверждает положительную гипотезу.

## 6. H3 и совместные интервалы экспозиций — 50 секунд

{effect_lines[2]}

H3 — средний линейный тренд, а не тест строгой монотонности всех соседних уровней. Пять точек на графике имеют совместные max-|t*| интервалы одной семьи. Назвать уровни, где интервал включает ноль, точно по слайду. Не объявлять по виду графика доказанный порог или смену знака; для этого нужны другие заранее заданные проверки.

## 7. Что изменило число повторов — 35 секунд

Мы не объединили старые и новые данные и не выбрали более выгодную оценку. Старый и новый эффекты указаны отдельно. SE H1 уменьшилась в {fmt(rep['precision_vs_v03']['H1']['old_to_new_standard_error_ratio'],4)} раза. График префиксов 50/100/250/500 описательный: количество прогонов зафиксировано заранее, по значимости мы не останавливали расчёт. Уменьшение MC-ошибки уточняет ответ данной модели, но не делает модель автоматически правдивее.

## 8. Полная чувствительность — 50 секунд

На графике 19 изменений относительно базового сценария. Для каждого seed сначала вычисляем D сценария и D базы, затем их разность Δ. В bootstrap весь seed-блок со всеми сценариями пересэмплируется вместе. Поэтому общая база и зависимость сценариев учтены. Семья из 19 интервалов имеет свой приближённый уровень 95%.

Ноль исключают {a['quick_summary']['robustness_simultaneous_shifts_excluding_zero']} из 19 совместных интервалов сдвигов. Это не доказывает равенство эффектов: широкие интервалы могут отражать недостаточную точность. Положительный Δ не обязательно означает положительный D; отрицательный Δ не означает отрицательный эффект окна. Слайд показывает все сценарии, неудобные не отбрасываются.

## 9. Калибровка, старт и длительность — 40 секунд

Следующая таблица отвечает другому вопросу: каков сам D в шести заранее выбранных проверках? Здесь интервалы индивидуальные, а не совместные. Полный набор из 20 сценариев остаётся в отчёте.

{chr(10).join(scenario_lines)}

При длинном горизонте или изменённом дрейфе денежный оборот механически зависит от уровня цены. Поэтому дополнительно сохранён оборот в единицах базового актива, нормированный на размер опционной позиции. Он не заменяет исходную H2 после просмотра результатов.

## 10. Отрицательный контроль и проверка кода — 40 секунд

При e=0 смена дилерского окна не должна влиять на рыночную цену: дилерские сделки отсутствуют. Все {a['control']['n_pairs']} пар прошли контроль; максимум разности волатильности {fmt(a['control']['max_absolute_volatility_difference'])}, оборот нулевой. По каждой сохранённой траектории метрики пересчитаны независимо от production-функции. Таких путей {e['path_audit']['paths_checked']}. Отдельная скалярная реализация повторила {e['reference_audit']['paths_checked']} заранее выбранных пути. Это те же наблюдения, а не дополнительная исследовательская выборка.

Sigma-floor сработал {e['path_audit']['total_sigma_floor_hits']} раз по новому ансамблю. Это технический нижний порог sigma в BS; не путать с floor весов калибровки. Проверка реализации не доказывает экономическую правдоподобность. Shapiro p для H1={fmt(tests['H1']['diagnostics']['shapiro_wilk']['p_value'])}, для остатков H3={fmt(tests['H3']['residual_diagnostics']['shapiro_wilk']['p_value'])}; экстремальных наблюдений по 3 IQR соответственно {tests['H1']['diagnostics']['extreme_outlier_count_3iqr']} и {tests['H3']['residual_diagnostics']['extreme_outlier_count_3iqr']}. Выбросы не удалялись; Student/HC3 и studentized bootstrap остаются приближениями при тяжёлых хвостах.

## 11. Неопределённость калибровки — 50 секунд

У трёх финалистов разные, непересекающиеся наборы seeds. До bootstrap опубликована поправка: пересэмплирование независимо по кандидатам, целым вектором моментов одного запуска. Частоты минимального loss: {rank_text}. Это не вероятность истинности кандидата. Все попарные интервалы разности loss включают ноль.

Цели и веса в этом расчёте фиксированы; отбор кандидатов не повторяется. Следовательно, это только MC-неопределённость сохранённого ранжирования, не доверительные интервалы параметров и не correction winner selection. Для исторических целей выполнены круговые блоки 10/20/60 с 2000 выборками на каждый период и длину. Веса чувствительны к этому выбору; параметры по новым весам не подгонялись. Короткие блоки могут ослаблять ACF на искусственных стыках. Нельзя выбрать наиболее удобный блок постфактум.

## 12. Пределы выводов — 40 секунд

Модель содержит один актив, фиксированный импакт, внешнюю ликвидность и заданные short-call позиции. Нет полноценной книги заявок, комиссий и ограничений капитала. Три целевых момента не устанавливают структурную идентификацию трёх коэффициентов. Price impact и размер опционных позиций имеют взаимозаменяемый масштаб в ценовой динамике; фиксируем их как условные предпосылки.

Holm относится к трём новым первичным тестам. Отдельно построены совместные интервалы для пяти экспозиций и 19 сдвигов. У каждого семейства свой уровень; общей 95%-й гарантии на все утверждения нет. Ни bootstrap, ни большое число симуляций не устраняет неверные предпосылки, недооценку хвостов или зависимость от выбранной модели.

## 13. Ответ и материалы — 40 секунд

Назвать решения H1–H3 по финальному слайду, сохраняя знак и единицы. Расширение повысило точность и показало чувствительность к объявленным условиям. Не превращать условный эффект в универсальную рекомендацию выбирать длинное окно или в прогноз кризиса.

Репозиторий: {e['project']['repository']}. В нём протоколы, конфигурации, данные с происхождением, сырые метрики, результаты, код и источники. Если репозиторий приватный, доступ преподавателю требуется предоставить фактически; одна ссылка его не гарантирует.

## Вопросы, к которым нужно быть готовыми

**Почему Black–Scholes при иной ценовой динамике?** Это поведенческое правило дилера. Мы изучаем последствия применения стандартной delta с оценённой sigma; не утверждаем истинную арбитражную цену опциона для нашего ABM.

**Не вставлен ли нужный эффект заранее?** Задан механизм фоновой координации, мотивированный литературой. Но знак влияния w не задан; w меняет только прошлую оценку sigma, затем заявки и эндогенную цену. Нулевой контроль проверяет отсутствие другого канала в реализации.

**Почему 6500 запусков не равны 6500 независимым наблюдениям H1?** H1 использует 500 независимых пар при e=1. В H3 2500 независимых контрастов, по 500 на уровень. Общие шоки внутри пары создают намеренную зависимость.

**Что означает интервал с нулём?** Данные не дают уверенного направления на данном уровне точности; это не доказательство отсутствия эффекта. Нельзя объявить отрицательный эффект установленным, если индивидуальный или заявленный совместный интервал содержит ноль.

**Почему проверка другого кандидата не даёт интервал параметра?** Это конечный набор ранее сохранённых альтернатив, а не выборки из установленного распределения оценки параметров. Для полноценной калибровочной неопределённости пришлось бы повторить всю процедуру оценки с обоснованными предпосылками.

**Что сделано с AI?** Первоначальный код и материалы подготовлены с помощью ИИ от OpenAI, происхождение указано в проекте. Участники должны честно назвать собственную проверку, изменения, понимание и фактическую работу. Предложенное распределение речи не приписывает им чужой вклад.

## Контроль перед выступлением

1. Использовать текущие 13 страниц; исходная презентация v0.3 архивирована отдельно.
2. Сверить числа с analysis.json, bootstrap-t интервалы не называть t/HC3 интервалами.
3. Отличать сам эффект D от сдвига Δ и индивидуальные интервалы от совместных семейств.
4. Проверить каждую отрендеренную страницу, затем провести репетицию на 10 минут.
5. Не утверждать независимость выбора модели от разработки или нетронутость поздних данных.
"""


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        root=args.root.resolve();e=load_extension(root)
        if args.validate_only:
            print('Validated complete extension evidence; no PDF or notes written.');return 0
        fonts();output=build(e,args.out or root/'deliverables/slides.pdf')
        path=root/'docs/defense-notes.md';temporary=path.with_suffix('.md.tmp')
        temporary.write_text(notes(e),encoding='utf-8');temporary.replace(path)
        print(output);print(path);return 0
    except (EvidenceError,KeyError,TypeError,json.JSONDecodeError,OSError) as exc:
        print(f'Cannot build extension slides: {exc}',file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
