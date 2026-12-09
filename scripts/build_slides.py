"""Build 11 Russian defense slides from persisted project evidence.

Original implementation prepared with OpenAI tools, 2026-12-09.
ReportLab is the layout engine; fonts() is reused from build_pdf.py.
No simulation, statistical test, or fallback dataset is run by this script.
Scientific references [1]--[9] follow research/literature.md.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
from build_pdf import fonts

ROOT = Path(__file__).resolve().parents[1]
PAGE = (960, 540)
INK = colors.HexColor("#172936")
MUTED = colors.HexColor("#5F6F76")
ACCENT = colors.HexColor("#236875")
PAPER = colors.HexColor("#FAF9F5")
RULE = colors.HexColor("#D7E0E2")
PALE = colors.HexColor("#EAF0EF")
MARGIN, CONTENT = 42, 876
FILES = {
    "project": "project.json", "config": "configs/baseline.json",
    "analysis": "results/final/analysis.json", "runs": "results/final/runs.csv",
    "calibration": "results/calibration-v03/calibration_report.json",
    "validation": "results/validation-train-v03/validation_report.json",
    "data": "results/data/data_summary.json",
}
FIGURES = ("acf_comparison", "window_effects", "exposure_effect", "diagnostics")
METRICS = ("realized_volatility", "abs_acf_1_5", "return_acf_1", "excess_kurtosis")


class EvidenceError(ValueError):
    """Missing or inconsistent evidence must not produce a plausible-looking PDF."""


def number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise EvidenceError(f"{label} must be a finite number")
    return float(value)


def fmt(value: Any, digits: int = 3, *, signed: bool = False) -> str:
    """Retain small nonzero values instead of rounding them to zero."""
    x = number(value, "formatted value")
    return format(x, f"+.{digits}g" if signed else f".{digits}g").replace(".", ",")


def pct(value: Any) -> str:
    return f"{100 * number(value, 'percentage'):.2f}".replace(".", ",") + "%"


def interval(test: dict[str, Any], scale: float = 1, *, key: str = "confidence_interval") -> str:
    lo, hi = test[key]
    return f"[{fmt(scale * lo)}; {fmt(scale * hi)}]"


def plain(text: str) -> str:
    return text.replace("\u2011", "-").replace("\u2013", "-").replace("\u2014", "-")


def escaped(text: Any) -> str:
    return html.escape(plain(str(text)))


def verdict(test: dict[str, Any], *, confirmatory: bool) -> str:
    """A negative estimate cannot support a prespecified positive alternative."""
    if number(test["effect_size"], "effect_size") <= 0:
        return "Не поддержана; оценка неположительна"
    if test["reject_h0_holm"]:
        return "Поддержана в этой модели" if confirmatory else "Пилотный сигнал; не подтверждающий результат"
    return "Не поддержана после поправки Holm"


def read_evidence(root: Path) -> dict[str, Any]:
    paths = {key: root / relative for key, relative in FILES.items()}
    paths.update({key: root / "results/figures" / f"{key}.png" for key in FIGURES})
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise EvidenceError("Required inputs are missing:\n" + "\n".join(missing))
    result: dict[str, Any] = {"paths": paths}
    for key in FILES:
        if key == "runs":
            with paths[key].open(newline="", encoding="utf-8") as handle:
                result[key] = list(csv.DictReader(handle))
        else:
            result[key] = json.loads(paths[key].read_text(encoding="utf-8"))
    cfg, a, cal, val = (result[k] for k in ("config", "analysis", "calibration", "validation"))
    runs = result["runs"]
    if not runs or a.get("n_rows") != len(runs):
        raise EvidenceError("analysis.json and runs.csv must contain the same nonzero run count")
    if a.get("status") not in {"confirmatory", "exploratory"} or a.get("issues"):
        raise EvidenceError("Analysis is blocked, incomplete, or has unresolved design issues")
    if any(row.get("status") != "ok" for row in runs):
        raise EvidenceError("Final study has failed runs; do not hide them in presentation")
    if len({row.get("run_id") for row in runs}) != len(runs):
        raise EvidenceError("Duplicate or missing run identifiers")
    if any(row.get("phase") != a.get("phase") for row in runs):
        raise EvidenceError("CSV phase disagrees with analysis.json")
    for field in ("steps", "burn_in"):
        if any(int(row[field]) != cfg[field] for row in runs):
            raise EvidenceError(f"CSV {field} disagrees with baseline.json")
    if cfg.get("two_stage") is not True or number(cfg.get("correlation_strength"), "correlation_strength") <= 0:
        raise EvidenceError("Narrative requires the v0.3 two-stage, correlated-signal model")
    for field in ("kappa", "beta", "noise_sigma", "contract_size", "price_impact", "two_stage",
                  "uncertainty_memory", "correlation_strength", "correlation_slope", "correlation_threshold"):
        if cfg.get(field) != cal.get("best_config", {}).get(field):
            raise EvidenceError(f"Locked baseline and calibration disagree at {field}")
        if cfg.get(field) != val.get("config", {}).get(field):
            raise EvidenceError(f"Locked baseline and independent validation disagree at {field}")
    if not cal.get("calibration_completed"):
        raise EvidenceError("Calibration did not complete")
    alpha = number(a["alpha_familywise"], "alpha_familywise")
    for name in ("H1", "H2", "H3"):
        test = a.get("tests", {}).get(name)
        if not isinstance(test, dict) or test.get("status") != "estimated":
            raise EvidenceError(f"{name} must be estimated")
        for field in ("effect_size", "p_value", "p_value_holm"):
            number(test.get(field), f"{name}.{field}")
        if test.get("alternative") != "greater":
            raise EvidenceError(f"{name} must retain its positive one-sided alternative")
        for field in ("confidence_interval", "bootstrap_confidence_interval"):
            ci = test.get(field)
            if not isinstance(ci, list) or len(ci) != 2:
                raise EvidenceError(f"{name} is missing {field}")
            if number(ci[0], f"{name}.{field}.lower") > number(ci[1], f"{name}.{field}.upper"):
                raise EvidenceError(f"{name} has a reversed {field}")
        if any(not 0 <= test[field] <= 1 for field in ("p_value", "p_value_holm")):
            raise EvidenceError(f"{name} has an invalid p-value")
        if test.get("reject_h0_holm") is not (test["p_value_holm"] <= alpha):
            raise EvidenceError(f"{name} decision disagrees with its Holm-adjusted p-value")
        if test["effect_size"] <= 0 and test["reject_h0_holm"]:
            raise EvidenceError(f"{name}: nonpositive estimate cannot support positive alternative")
    levels = a.get("sensitivity_summary", {}).get("levels", [])
    if len(levels) != 5:
        raise EvidenceError("Five exposure-level sensitivity summaries are required")
    for level in levels:
        number(level.get("mean_difference"), "exposure mean_difference")
    validation_runs = val.get("runs")
    if not isinstance(validation_runs, list) or len(validation_runs) < 30:
        raise EvidenceError("At least 30 independent baseline validation runs are required")
    successful = [row for row in validation_runs if row.get("status") == "ok"]
    if not successful:
        raise EvidenceError("Independent validation has no successful runs")
    result["validation_means"] = {
        key: statistics.mean(number(row.get(key), f"validation.{key}") for row in successful)
        for key in METRICS
    }
    result["validation_failures"] = len(validation_runs) - len(successful)
    for key in METRICS:
        number(val["target"]["moments"][key], f"target.{key}")
    for period in ("train", "validation"):
        for field in ("start", "end", "n_returns"):
            if field not in result["data"]["periods"][period]:
                raise EvidenceError(f"Data summary is missing {period}.{field}")
    if not result["project"].get("authors") or not result["project"].get("repository"):
        raise EvidenceError("project.json requires authors and repository")
    result["windows"] = sorted({int(row["window"]) for row in runs if float(row["exposure"]) == 1})
    result["exposures"] = sorted({float(row["exposure"]) for row in runs})
    result["configuration_count"] = len({(row["exposure"], row["window"]) for row in runs})
    result["confirmatory"] = a["status"] == "confirmatory"
    for name in FIGURES:
        width, height = ImageReader(str(paths[name])).getSize()
        if width < 1000 or height < 400:
            raise EvidenceError(f"{paths[name]} is too small for projection")
    return result


class Slides:
    def __init__(self, path: Path, evidence: dict[str, Any]):
        self.e = evidence
        self.c = canvas.Canvas(str(path), pagesize=PAGE, pageCompression=1)
        self.c.setTitle(evidence["project"]["title"])
        self.c.setAuthor(", ".join(evidence["project"]["authors"]))
        self.page = 0

    def text(self, text: str, x: float, top: float, width: float, *, size: float = 18,
             color=INK, bold: bool = False, max_height: float = 200, leading: float | None = None):
        style = ParagraphStyle("slide", fontName="BodyBold" if bold else "Body",
                               fontSize=size, leading=leading or size * 1.22, textColor=color)
        p = Paragraph(plain(text), style)
        _, h = p.wrap(width, max_height)
        if h > max_height + .1:
            raise EvidenceError(f"Slide {self.page}: text exceeds box ({h:.1f}>{max_height:.1f}): {text[:90]}")
        p.drawOn(self.c, x, PAGE[1] - top - h)
        return h

    def panel(self, x, top, width, height, *, fill=PALE):
        self.c.setFillColor(fill)
        self.c.roundRect(x, PAGE[1] - top - height, width, height, 7, fill=1, stroke=0)

    def start(self, title: str, *, subtitle: str = "", sources: str = "", badge: str | None = None):
        if self.page:
            self.c.showPage()
        self.page += 1
        self.c.setFillColor(PAPER)
        self.c.rect(0, 0, *PAGE, fill=1, stroke=0)
        self.c.setFillColor(ACCENT)
        self.c.rect(MARGIN, PAGE[1] - 29, 34, 3, fill=1, stroke=0)
        badge = badge or ("ЭКСПЕРИМЕНТ ПО ЗАФИКСИРОВАННОМУ ПРОТОКОЛУ" if self.e["confirmatory"] else "ИССЛЕДОВАТЕЛЬСКИЙ ПИЛОТ")
        self.text(badge, MARGIN + 47, 21, 780, size=10.5, color=MUTED, max_height=15)
        self.text(escaped(title), MARGIN, 46, CONTENT, size=29, bold=True, max_height=72)
        if subtitle:
            self.text(escaped(subtitle), MARGIN, 89, CONTENT, size=14, color=MUTED, max_height=35)
        self.c.setStrokeColor(RULE)
        self.c.line(MARGIN, 33, PAGE[0] - MARGIN, 33)
        self.text(escaped(sources or "Источник: сохранённые результаты проекта"), MARGIN, 513,
                  CONTENT - 46, size=10, color=MUTED, max_height=14)
        self.text(str(self.page).zfill(2), PAGE[0] - 66, 511, 24, size=13, color=MUTED, max_height=18)

    def picture(self, name, x, top, width, height):
        reader = ImageReader(str(self.e["paths"][name]))
        iw, ih = reader.getSize()
        factor = min(width / iw, height / ih)
        dw, dh = iw * factor, ih * factor
        self.c.drawImage(reader, x + (width - dw) / 2, PAGE[1] - top - dh,
                         width=dw, height=dh, mask="auto")

    def table(self, headers, rows, x, top, widths, *, row_height=43, size=17):
        self.panel(x, top, sum(widths), row_height, fill=PALE)
        for i, row in enumerate([headers, *rows]):
            xx = x
            for value, width in zip(row, widths):
                self.text(escaped(value), xx + 10, top + i * row_height + 10, width - 20,
                          size=size if i else size - 2, bold=i == 0, max_height=row_height - 13)
                xx += width
            if i:
                self.c.setStrokeColor(RULE)
                yy = PAGE[1] - top - (i + 1) * row_height
                self.c.line(x, yy, x + sum(widths), yy)

    def save(self):
        if self.page != 11:
            raise EvidenceError(f"Expected 11 slides, got {self.page}")
        self.c.save()


def build_slides(e: dict[str, Any], output: Path) -> Path:
    cfg, a, p = e["config"], e["analysis"], e["project"]
    tests = a["tests"]
    real, simulated = e["validation"]["target"]["moments"], e["validation_means"]
    periods = e["data"]["periods"]
    n_agents = sum(cfg[name] for name in ("n_fundamental", "n_momentum", "n_noise", "n_hedgers"))
    reps = a["planned_repetitions"]
    windows = ", ".join(str(w) for w in e["windows"])
    exposures = "; ".join(fmt(x) for x in e["exposures"])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    s = Slides(temporary, e)
    try:
        s.start("Память волатильности и дельта-хеджирование",
                sources="Основание вопроса: [1] Black-Scholes; [2] Foster-Nelson; [4] Anderegg et al.")
        s.text("Может ли длина окна оценки риска<br/>изменить устойчивость самого рынка?",
               42, 133, 840, size=34, bold=True, leading=41, max_height=110)
        s.text("Сравниваем короткую и длинную память дилеров<br/>в агентном рынке с эндогенной ценой.",
               42, 263, 840, size=23, max_height=65)
        s.text("<br/>".join(escaped(x) for x in p["authors"]), 42, 373, 540, size=20, max_height=65)
        s.text(escaped(p["institution"]), 42, 455, 820, size=15, color=MUTED, max_height=32)

        s.start("Как сделки дилеров меняют цену",
                subtitle=f"{n_agents} агентов; европейские коллы; срок {cfg['maturity_days']} торговых дней",
                sources="[1] Black-Scholes; [4] Anderegg et al.; [6] Majewski et al. Исполнение - наша спецификация.")
        groups = [("Фундаментальные", cfg["n_fundamental"]), ("Трендовые", cfg["n_momentum"]),
                  ("Шумовые", cfg["n_noise"]), ("Дилеры", cfg["n_hedgers"])]
        for i, (name, count) in enumerate(groups):
            x = 42 + i * 224
            s.panel(x, 132, 204, 67)
            s.text(f"<b>{count}</b><br/>{escaped(name)}", x + 12, 144, 180, size=17, max_height=49)
        s.text("<b>1. Остальные агенты</b><br/>Заявки по известной цене S<sub>t</sub> формируют промежуточную цену S*.",
               42, 233, 385, size=21, max_height=116)
        s.text("<b>2. Дилеры</b><br/>Рассчитывают Δ по S* и прошлой σ. Их покупки и продажи формируют S<sub>final</sub>.",
               493, 233, 425, size=21, max_height=116)
        s.panel(42, 381, CONTENT, 85)
        s.text(f"Заявка дилера = q × Δ(S*, σ) - текущий запас<br/>"
               f"q = {fmt(cfg['contract_size'])} × e; импакт λ = {fmt(cfg['price_impact'])}",
               59, 397, CONTENT - 34, size=21, max_height=58)

        s.start("Две разные памяти в модели",
                subtitle="Исследуем окно дилера; механизм фоновой координации фиксируем",
                sources="[1] Black-Scholes; [2] Foster-Nelson; [9] Schmitt-Westerhoff, уравнения (6)-(7).")
        s.panel(42, 134, 420, 238)
        s.panel(488, 134, 430, 238, fill=colors.HexColor("#F0EDE6"))
        s.text("Оценка дилера", 59, 151, 386, size=23, bold=True, max_height=35)
        s.text(f"σ<sub>t</sub>(w) = √{fmt(cfg['annualization'], 5)} × sd(r за последние w дней)<br/><br/>"
               f"Меняем только w:<br/><b>{windows}</b>",
               59, 204, 386, size=20, max_height=150)
        s.text("Координация шумовых заявок", 505, 151, 396, size=22, bold=True, max_height=60)
        s.text("Большие прошлые колебания усиливают общий сигнал. Заявки хуже компенсируют друг друга.<br/><br/>"
               f"Память m = {fmt(cfg['uncertainty_memory'], 5)}; индивидуальная дисперсия постоянна.",
               505, 218, 396, size=19, max_height=142)
        s.text("Ценовая история возникает внутри симуляции.<br/>Готовый ряд S&amp;P 500 в неё не подставляется.",
               42, 402, CONTENT, size=22, max_height=65)

        s.start("Реальные данные задают масштаб и проверки",
                sources="Данные: FRED SP500, индекс цен без дивидендов. Методы: [7] Gao et al.; [8] Cont; [9] Schmitt-Westerhoff.")
        train, holdout = periods["train"], periods["validation"]
        s.text(f"<b>Калибровка:</b> {escaped(train['start'])} - {escaped(train['end'])}, "
               f"{train['n_returns']} доходностей.<br/>"
               f"<b>Диагностика:</b> {escaped(holdout['start'])} - {escaped(holdout['end'])}, "
               f"{holdout['n_returns']} доходностей; период уже просматривался.",
               42, 120, CONTENT, size=17, max_height=52)
        s.table(["Показатель", "Реальные train", "Новые симуляции"],
                [["Годовая волатильность", pct(real["realized_volatility"]), pct(simulated["realized_volatility"])],
                 ["ACF |r|, среднее лагов 1-5", fmt(real["abs_acf_1_5"]), fmt(simulated["abs_acf_1_5"])],
                 ["ACF r, лаг 1", fmt(real["return_acf_1"]), fmt(simulated["return_acf_1"])],
                 ["Избыточный эксцесс", fmt(real["excess_kurtosis"]), fmt(simulated["excess_kurtosis"])]],
                42, 193, [402, 223, 251], row_height=42, size=17)
        s.text(f"Подобраны только κ = {fmt(cfg['kappa'], 4)}, β = {fmt(cfg['beta'], 4)}, "
               f"σ<sub>N</sub> = {fmt(cfg['noise_sigma'], 4)} при w = 20, e = 1.<br/>"
               "В сравнении окон параметры уже не меняются. Совпадение моментов - частичная проверка.",
               42, 428, CONTENT, size=17, max_height=52)

        s.start("Три направленные гипотезы и один дизайн",
                subtitle="D = V(10) - V(120); A = U(10) - U(120). Все альтернативы положительные.")
        hypotheses = [
            ("H1", "Короткое окно увеличивает волатильность: E[D] > 0.", "Парный t-тест, e = 1"),
            ("H2", "Короткое окно увеличивает оборот хеджа: E[A] > 0.", "Парный t-тест, e = 1"),
            ("H3", "Разность D растёт с экспозицией: наклон b > 0.", "Регрессия D = a + b(e - 1), ошибки HC3"),
        ]
        for i, (name, text, method) in enumerate(hypotheses):
            top = 133 + i * 85
            s.panel(42, top, 67, 63)
            s.text(name, 55, top + 16, 43, size=23, bold=True, max_height=32)
            s.text(escaped(text), 129, top + 1, 770, size=20, max_height=28)
            s.text(escaped(method), 129, top + 34, 770, size=16, color=MUTED, max_height=24)
        s.text(f"<b>{e['configuration_count']} конфигураций × {reps} повторений = {len(e['runs'])} прогонов.</b> "
               f"{cfg['steps']} шагов, первые {cfg['burn_in']} отброшены.<br/>"
               "Единица анализа - независимая seed-пара; внутри неё окна получают общие шоки.<br/>"
               f"Holm для H1-H3, α = {fmt(a['alpha_familywise'])}. 95% интервалы индивидуальные.",
               42, 407, CONTENT, size=17, max_height=77)

        s.start("H1 и H2: волатильность и оборот",
                subtitle=f"e = 1; {tests['H1']['n_pairs']} независимых пар; разность: короткое окно минус длинное")
        s.picture("window_effects", 42, 121, CONTENT, 241)
        for x, name, scale, unit in [(42, "H1", 100, "п.п. годовой волатильности"),
                                      (490, "H2", 1, "ед. нормированного оборота")]:
            t = tests[name]
            s.panel(x, 377, 428, 111)
            s.text(f"<b>{name}: {fmt(scale * t['effect_size'], 4, signed=True)}</b> {unit}",
                   x + 13, 388, 402, size=17, max_height=43)
            s.text(f"95% ДИ {interval(t, scale)}; p<sub>Holm</sub> = {fmt(t['p_value_holm'])}<br/>"
                   f"{escaped(verdict(t, confirmatory=e['confirmatory']))}",
                   x + 13, 434, 402, size=14.5, max_height=49)

        s.start("H3: пять уровней опционной экспозиции",
                subtitle=f"e = {exposures}; интервалы в точках описательные и не являются одновременными")
        s.picture("exposure_effect", 42, 129, 610, 278)
        t = tests["H3"]
        s.panel(675, 132, 243, 275)
        s.text("Наклон b", 692, 149, 209, size=21, bold=True, max_height=31)
        s.text(fmt(100 * t["effect_size"], 4, signed=True), 692, 192, 209, size=32, bold=True, max_height=42)
        s.text(f"п.п. волатильности на +1 к e<br/><br/>95% ДИ {interval(t, 100)}<br/>"
               f"p<sub>Holm</sub> = {fmt(t['p_value_holm'])}",
               692, 248, 209, size=17, max_height=143)
        s.text(escaped(verdict(t, confirmatory=e["confirmatory"])), 42, 421, CONTENT, size=21, bold=True, max_height=30)
        sensitivity = a["sensitivity_summary"]["levels"]
        zero_levels = [fmt(row["exposure"]) for row in sensitivity
                       if row["confidence_interval"][0] <= 0 <= row["confidence_interval"][1]]
        zero_note = ("95% ДИ включает 0 при e = " + "; ".join(zero_levels) + ". "
                     if zero_levels else "")
        s.text(escaped(zero_note + "Порог и смена знака не тестировались."),
               42, 459, CONTENT, size=15, max_height=22)
        declines = [(left["exposure"], right["exposure"]) for left, right in zip(sensitivity, sensitivity[1:])
                    if right["mean_difference"] < left["mean_difference"]]
        trend_note = (f"Есть снижение среднего при e: {fmt(declines[0][0])} -> {fmt(declines[0][1])}."
                      if declines else "Строгая монотонность не установлена.")
        s.text(escaped(f"{t['n_independent_pairs']} контрастов; тест среднего линейного тренда. {trend_note}"),
               42, 484, CONTENT, size=14, color=MUTED, max_height=19)

        nonnormal = [name for name in ("H1", "H2", "H3")
                     if tests[name].get("diagnostics", tests[name].get("residual_diagnostics", {}))
                     .get("normality_flag_at_0_05")]
        diagnosis_title = ("Диагностика показывает ненормальность"
                           if nonnormal else "Диагностика независимых контрастов")
        diagnostic_labels = {"H1": "контрасты H1", "H2": "контрасты H2", "H3": "остатки H3"}
        diagnosis_subtitle = (", ".join(diagnostic_labels[name] for name in nonnormal) + "; "
                              if nonnormal else "")
        s.start(diagnosis_title,
                subtitle=diagnosis_subtitle + "t/HC3 p-value и интервалы приближённые; выбросы не удаляются")
        s.picture("diagnostics", 42, 123, CONTENT, 247)
        shapiro = []
        for name in ("H1", "H2", "H3"):
            diagnostic = tests[name].get("diagnostics", tests[name].get("residual_diagnostics", {})).get("shapiro_wilk")
            if diagnostic and diagnostic.get("p_value") is not None:
                shapiro.append(f"{name}: {fmt(diagnostic['p_value'])}")
        diagnostic_text = "; ".join(shapiro) if shapiro else "Нормальность не установлена автоматически."
        s.text(escaped("p Shapiro-Wilk - " + diagnostic_text), 42, 379, CONTENT, size=16, max_height=23)
        count_h1 = tests["H1"]["diagnostics"]["extreme_outlier_count_3iqr"]
        count_h3 = tests["H3"]["residual_diagnostics"]["extreme_outlier_count_3iqr"]
        s.text(f"Экстремальные наблюдения по правилу 3 IQR: H1 - {count_h1}; остатки H3 - {count_h3}.",
               42, 411, CONTENT, size=16, max_height=23)
        s.text(f"Bootstrap 95% ДИ: H1 {interval(tests['H1'], 100, key='bootstrap_confidence_interval')} п.п.; "
               f"H3 {interval(tests['H3'], 100, key='bootstrap_confidence_interval')} п.п. / +1 e.",
               42, 443, CONTENT, size=16, max_height=25)
        positive_bootstrap = all(tests[name]["bootstrap_confidence_interval"][0] > 0 for name in ("H1", "H3"))
        bootstrap_note = ("Bootstrap поддерживает направление, но не гарантирует контроль общей ошибки первого рода."
                          if positive_bootstrap else
                          "Bootstrap не даёт общей положительной поддержки H1/H3 и не гарантирует семейную ошибку.")
        s.text(bootstrap_note,
               42, 478, CONTENT, size=15, max_height=22)

        s.start("Проверка реалистичности остаётся частичной",
                subtitle="Кластеризация |r| и малая предсказуемость r - разные требования",
                sources="[8] Cont; [9] Schmitt-Westerhoff. График: данные и независимые baseline-симуляции.")
        s.picture("acf_comparison", 42, 125, CONTENT, 269)
        gate_text = "выполнен" if e["validation"].get("gate", {}).get("passed") is True else "не выполнен"
        s.text(f"Заранее выбранный диагностический критерий: <b>{gate_text}</b>.<br/>"
               f"Новых baseline-прогонов: {e['validation']['repetitions']}; "
               f"сбоев: {e['validation_failures']}. Эксцесс модели {fmt(simulated['excess_kurtosis'])} "
               f"против {fmt(real['excess_kurtosis'])} в train.",
               42, 414, CONTENT, size=18, max_height=53)
        s.text("Это не доказательство полной реалистичности и не прогноз будущей динамики S&amp;P 500.",
               42, 477, CONTENT, size=15, color=MUTED, max_height=21)

        s.start("Что ограничивает перенос выводов",
                sources="[4] Anderegg et al.; [5] Buis et al.; [8] Cont. Ограничения нашей спецификации.")
        limitations = [
            ("Рынок упрощён", "Один актив, постоянный коэффициент импакта, нет полноценной книги заявок и комиссий."),
            ("Опционные позиции заданы", "Проверяем фиксированную short-call структуру дилеров, а не все реальные портфели."),
            ("Калибровка условна", "Несколько моментов не идентифицируют единственную истинную структуру рынка."),
            ("Вывод локален", "Результат относится к этой спецификации, выбранной экспозиции, окнам и периоду данных."),
        ]
        for i, (heading, body) in enumerate(limitations):
            top = 129 + i * 88
            s.text(escaped(heading), 42, top, 240, size=21, bold=True, max_height=54)
            s.text(escaped(body), 299, top, 619, size=19, max_height=63)

        s.start("Ответ на исследовательский вопрос",
                subtitle="Выводы следуют из знака эффекта и поправки Holm, а не только из величины p-value")
        rows = []
        for name in ("H1", "H2", "H3"):
            t = tests[name]
            effect = fmt(t["effect_size"] * (100 if name != "H2" else 1), 4, signed=True)
            unit = "п.п." if name == "H1" else ("норм. оборот" if name == "H2" else "п.п. / +1 e")
            rows.append([name, effect + " " + unit, verdict(t, confirmatory=e["confirmatory"])])
        s.table(["Гипотеза", "Оценка эффекта", "Результат"], rows, 42, 132,
                [110, 290, 476], row_height=58, size=18)
        if e["confirmatory"] and all(t["effect_size"] > 0 and t["reject_h0_holm"] for t in tests.values()):
            conclusion = ("При выбранных правилах короткое окно повышает волатильность и оборот хеджа.<br/>"
                          "С экспозицией связан положительный средний линейный тренд эффекта; выводы приближённые.")
        else:
            conclusion = ("Отсутствие поддержки положительной гипотезы не означает отсутствия любого эффекта.<br/>"
                          "Отрицательную оценку нельзя объявить подтверждением положительной альтернативы.")
        s.text(conclusion, 42, 390, CONTENT, size=18, max_height=66)
        s.text(f"Код, протокол, данные и полный список источников [1]-[9]:<br/>"
               f"<link href='{html.escape(p['repository'], quote=True)}' color='#236875'>{escaped(p['repository'])}</link>",
               42, 462, CONTENT, size=14.5, max_height=39)
        s.save()
        temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, help="Default: ROOT/deliverables/slides.pdf")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        evidence = read_evidence(args.root.resolve())
        if args.validate_only:
            print("Validated all slide inputs; no PDF was written.")
            return 0
        fonts()
        print(build_slides(evidence, args.out or args.root / "deliverables/slides.pdf"))
        return 0
    except (EvidenceError, KeyError, TypeError, json.JSONDecodeError, OSError) as exc:
        print(f"Cannot build slides: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
