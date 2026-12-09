#!/usr/bin/env python3
"""Render the v0.5 research defense: 12 main slides + 3 reserve slides.

Original text/layout implementation assisted by OpenAI tools, 2026-12-09.
Reuses the approved ReportLab style without modifying prior builders. All
effects/intervals come from persisted analyses. No market simulation or fit.
An independent v0.5 audit is required before final output is generated.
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

from build_extension_slides import load_extension, ci, require, pstatement
from build_slides import (Slides, EvidenceError, fonts, number, fmt, pct, escaped,
                          INK, MUTED, ACCENT, RULE, PALE, PAGE, CONTENT, ROOT)

ARCHIVES = {
    "deliverables/archive/v0.4/slides.pdf": "0a1e8257878c7dbb4340ad99f384dcaf2c5e5560b2e71f4bae1203f99c52d4a0",
    "docs/archive/defense-notes-v04.md": "4279aaa72a3a76881079a02c6ffcfcc99801a461e9be911c5c9609727f8aaec5",
}
FILES = {
    "mechanism": "results/mechanism-v05/analysis.json",
    "mechanism_design": "configs/mechanism_v05.json",
    "ensemble": "results/calibration-ensemble-v05/analysis.json",
    "ensemble_design": "configs/calibration_ensemble_v05.json",
    "independent_audit": "results/verification/research-v05-audit.json",
}
CONTRASTS = ("C_sigma", "C_rho", "C_interaction")
MOMENTS = ("realized_volatility", "excess_kurtosis", "abs_acf_1_5")
SOURCE_ROWS = (
    ("Foster-Nelson (1996)", "Окно: шум оценки и изменение риска", "10.2307/2171927"),
    ("Frey-Stremme (1997)", "Обратная связь динамического хеджа", "10.1111/1467-9965.00036"),
    ("Ruf-Wang (2022)", "Delta: каналы gamma и vanna", "10.1080/07350015.2021.1931241"),
    ("Schmitt-Westerhoff (2017)", "Корреляция заявок и кластеризация", "10.1080/14697688.2016.1267391"),
    ("Buis et al. (2024)", "Опционные хеджеры в агентном стакане", "10.1016/j.jedc.2024.104880"),
    ("Grazzini-Richiardi (2015)", "Условия оценки и идентификации ABM", "10.1016/j.jedc.2014.10.006"),
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_v05(root):
    e = load_extension(root)
    for path, digest in ARCHIVES.items():
        require(sha(root / path) == digest, f"Archived v0.4 artifact changed: {path}")
    for key, name in FILES.items():
        path = root / name
        require(path.is_file(), f"Required completed evidence is missing: {path}")
        e[key] = json.loads(path.read_text(encoding="utf-8"))
    m, c, audit = e["mechanism"], e["ensemble"], e["independent_audit"]
    require(audit.get("passed") is True and audit.get("status") == "passed", "Independent v0.5 audit has not passed")
    require(audit.get("failed_checks") == [] and audit.get("counted_rows") == {"mechanism":2400,"calibration":1600}, "Independent v0.5 audit is incomplete")
    require("mechanism" in audit and "calibration" in audit, "Independent audit omits a research block")
    require(m["planned_runs"] == 2400 and m["failed_runs"] == 0 and m["n_seed_blocks"] == 200, "Incomplete mechanism design")
    require(m["family"] == list(CONTRASTS) and m["bootstrap_repetitions"] == 20000, "Mechanism inference family changed")
    require(m["singular_draws_dropped"] == 0 and m["quantile_method"] == "higher", "Unexpected bootstrap handling")
    require(e["mechanism_design"]["base_config"] == e["config"], "Mechanism baseline changed")
    encoded = json.dumps(e["mechanism_design"], sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    require(hashlib.sha256(encoded).hexdigest() == m["design_sha256"], "Mechanism design hash mismatch")
    require(sha(root / "results/mechanism-v05/runs.csv") == m["runs_csv_sha256"], "Mechanism rows changed after analysis")
    require(c["status"] == "complete" and c["recorded_runs"] == 1600 and c["failed_runs"] == 0, "Incomplete calibration ensemble")
    require(sha(root / "results/calibration-ensemble-v05/runs.csv") == c["input_artifacts"]["runs_sha256"], "Calibration rows changed after analysis")
    require(e["ensemble_design"]["base_config"] == e["config"], "Calibration audit changed baseline")
    require(len(c["candidates"]) == 10 and {item["candidate_id"] for item in c["candidates"]} == set(e["ensemble_design"]["candidate_ids"]), "Wrong calibration candidates")
    for relative, expected in (("results/mechanism-v05/runs.csv",2400),("results/calibration-ensemble-v05/runs.csv",1600)):
        with (root/relative).open(newline="",encoding="utf-8") as handle:
            rows=list(csv.DictReader(handle))
        require(len(rows)==expected and len({row['run_id'] for row in rows})==expected, "Missing/duplicate new runs")
        require(all(row['status']=='ok' and not row['error'] for row in rows), "Failed new runs must not be hidden")
    d=m['descriptive_D']
    require(set(d)=={'D00','D01','D10','D11'}, "Missing factorial state")
    for key,result in {**d,**m['primary_C']}.items():
        require(result['status']=='ok', f"Unestimated {key}")
        ci(result['interval'])
        require(math.isclose(100*number(result['estimate'],key),result['estimate_percentage_points'],rel_tol=1e-12,abs_tol=1e-13), "Percentage-point mismatch")
        require(result['interval_scope']==('pointwise_descriptive' if key.startswith('D') else 'simultaneous_family_of_three'), "Mixed interval family")
    computed={'C_sigma':d['D11']['estimate']-d['D01']['estimate'],
              'C_rho':d['D11']['estimate']-d['D10']['estimate'],
              'C_interaction':d['D11']['estimate']-d['D10']['estimate']-d['D01']['estimate']+d['D00']['estimate']}
    require(all(math.isclose(value,m['primary_C'][key]['estimate'],abs_tol=1e-13) for key,value in computed.items()), "Contrast identities fail")
    require(m['path_audit']['paths_checked']==2400 and m['path_audit']['control_seed_blocks_checked']==200, "Incomplete mechanism path/control audit")
    e['baseline_candidate']=next(item for item in c['candidates'] if item['candidate_id']==50)
    for item in c['candidates']:
        for stage in ('train','validation'):
            require(item[stage]['valid_runs']==40, "Incomplete candidate stage")
            for key in MOMENTS:
                number(item[stage]['moments'][key]['mean'], f"{stage}.{key}")
    e['passing_both']=[item['candidate_id'] for item in c['candidates'] if item['train']['passed'] and item['validation']['passed']]
    return e


class ResearchSlides(Slides):
    def start(self,title,*,subtitle="",sources=""):
        backup=self.page>=12
        badge="РЕЗЕРВ ДЛЯ ВОПРОСОВ" if backup else "ОКНО ОЦЕНКИ РИСКА: МЕХАНИЗМ И ПРОВЕРКА"
        super().start(title,subtitle=subtitle,sources=sources,badge=badge)

    def save(self):
        require(self.page==15,f"Expected 12 main + 3 reserve pages, got {self.page}")
        self.c.save()


def arrow(s,x1,top1,x2,top2):
    y1,y2=PAGE[1]-top1,PAGE[1]-top2
    s.c.setStrokeColor(ACCENT);s.c.setFillColor(ACCENT);s.c.setLineWidth(1.6)
    s.c.line(x1,y1,x2,y2)
    angle=math.atan2(y2-y1,x2-x1);length=8
    p=s.c.beginPath();p.moveTo(x2,y2)
    p.lineTo(x2-length*math.cos(angle-.45),y2-length*math.sin(angle-.45))
    p.lineTo(x2-length*math.cos(angle+.45),y2-length*math.sin(angle+.45));p.close()
    s.c.drawPath(p,fill=1,stroke=0)


def effect(result):
    return fmt(100*result['estimate'],5,signed=True)


def build(e,output):
    m,c,p=e['mechanism'],e['ensemble'],e['project']
    d,contrasts=m['descriptive_D'],m['primary_C']
    rep=e['extension']['replication'];tests=rep['tests'];cfg=e['config']
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_name(output.name+'.tmp');s=ResearchSlides(temporary,e)
    try:
        s.start("Память волатильности и дельта-хеджирование",
                sources="Изначальное название и состав команды сохранены. Длина окна - конечная история оценки риска.")
        s.text("Как окно оценки риска действует<br/>через обратные связи рынка?",42,132,850,size=34,bold=True,leading=41,max_height=100)
        s.text(escaped(p['title']),42,268,850,size=17,max_height=62)
        s.text("Измеряем реализованную волатильность.<br/>Кризисы и отказ рынка этим показателем не устанавливаются.",42,350,850,size=19,max_height=53)
        s.text(" · ".join(escaped(x) for x in p['authors']),42,435,850,size=21,max_height=31)
        s.text(escaped(p['institution']),42,478,850,size=14,color=MUTED,max_height=20)

        s.start("Цена возникает из двух последовательных стадий",
                subtitle="100 агентов: 30 фундаментальных, 30 трендовых, 20 шумовых и 20 дилеров",
                sources="Black-Scholes: DOI 10.1086/260062. Schmitt-Westerhoff: DOI 10.1080/14697688.2016.1267391.")
        s.panel(42,132,420,167);s.panel(489,132,429,167)
        s.text("1. Фоновая торговля",59,149,386,size=24,bold=True,max_height=36)
        s.text("Фундаментальный ориентир,<br/>прошлый тренд и шумовые заявки<br/>формируют промежуточную S*.",59,204,386,size=21,max_height=81)
        s.text("2. Дельта-хедж дилеров",506,149,395,size=24,bold=True,max_height=36)
        s.text("Короткие call; цель запаса qΔ.<br/>Заявка = qΔ(S*, σ) - запас.<br/>Исполнение меняет конечную цену.",506,204,395,size=20,max_height=81)
        s.text("σ(w) = √252 × sd последних w завершённых доходностей.<br/>Окно w меняет входную оценку; будущие цены не используются.",42,337,CONTENT,size=22,max_height=66)
        s.text("Корреляция шумовых заявок ρ зависит от прошлых колебаний.<br/>Это самостоятельная обратная связь, отличная от памяти дилера.",42,440,CONTENT,size=18,max_height=48)

        s.start("Три исходные гипотезы сохранены",
                subtitle="D = V(10) - V(120); A = U(10) - U(120). Положительные альтернативы заданы заранее.")
        rows=[('H1','E[D] > 0','Парный t-тест: волатильность'),('H2','E[A] > 0','Парный t-тест: оборот хеджа'),('H3','b > 0 в D = a + b(e - 1)','HC3: средний тренд по экспозиции')]
        for i,(name,formula,method) in enumerate(rows):
            top=137+i*73
            s.text(f"<b>{name}</b> {escaped(formula)}",42,top,420,size=22,max_height=35)
            s.text(escaped(method),489,top,429,size=18,max_height=44)
        s.panel(42,370,CONTENT,111)
        s.text("650 исходных запусков и 10 560 запусков v0.4 хранятся отдельно.<br/>В повторении H1-H3: 13 конфигураций × 500 повторов = 6500 запусков.<br/>Общие шоки внутри пары; Holm для трёх новых тестов; выборки не объединены.",59,389,842,size=18,max_height=76)

        s.start("Калибровка использует реальные доходности",
                subtitle="FRED SP500, индекс цен без дивидендов; пропуски удаляются до расчёта лог-доходностей",
                sources="FRED SP500; Grazzini-Richiardi: DOI 10.1016/j.jedc.2014.10.006.")
        s.panel(42,132,420,185);s.panel(489,132,429,185)
        s.text("Исторические цели",59,150,386,size=24,bold=True,max_height=35)
        s.text("2017-2022: 1509 доходностей.<br/>Годовая волатильность,<br/>эксцесс и средняя ACF |r|<br/>на лагах 1-5.",59,204,386,size=20,max_height=101)
        s.text("Три подбираемых коэффициента",506,150,395,size=22,bold=True,max_height=54)
        s.text("κ: фундаментальный спрос.<br/>β: трендовый спрос.<br/>σN: масштаб шумовых заявок.<br/>Подбор только при w=20, e=1.",506,204,395,size=20,max_height=101)
        s.text("При сравнении окон параметры уже фиксированы.<br/>Импакт и опционные позиции заданы условно, а не восстановлены из рынка.",42,359,CONTENT,size=21,max_height=64)
        s.text("2023-2025 уже просматривался при разработке. Свежие seeds дают независимость симуляций,<br/>но не превращают эту историю в нетронутую эмпирическую проверку.",42,457,CONTENT,size=16.5,max_height=44)

        s.start("Исходный эффект повторился в базовой модели",
                subtitle="Репликация v0.4: 500 пар на уровень экспозиции; H1/H2 при e=1")
        s.picture('windows_mean_se',42,120,CONTENT,243)
        for i,name in enumerate(('H1','H2','H3')):
            x=42+i*299;t=tests[name];factor=1 if name=='H2' else 100
            s.panel(x,378,278,117)
            units='норм. оборота' if name=='H2' else ('п.п.' if name=='H1' else 'п.п. / +1 e')
            s.text(f"<b>{name}: {fmt(t['effect_size']*factor,4,signed=True)}</b><br/>{units}",x+12,389,254,size=19,max_height=49)
            extra=f"Оборот {fmt(rep['practical_effects']['H2']['relative_change_percent'],4,signed=True)}%" if name=='H2' else 'Bootstrap-t 95%'
            s.text(f"{extra}<br/>{ci(t['studentized_bootstrap']['confidence_interval'],factor)}",x+12,446,254,size=15,max_height=41)

        s.start("Размыкаем петли через общий донорский путь",
                subtitle="Donor и экспериментальная ветвь получают одинаковые внешние инновации; история доступна лишь до t-1")
        s.panel(42,137,281,177);s.panel(595,137,323,177)
        s.text("Donor: η = 0",57,155,251,size=23,bold=True,max_height=35)
        s.text("Хедж рассчитывается,<br/>но его ценовой вклад выключен.<br/>Прошлые r и ρ не зависят<br/>от экспериментальной ветви.",57,208,251,size=17,max_height=91)
        s.text("Своя история: η = 1",611,155,291,size=23,bold=True,max_height=35)
        s.text("Цена содержит impact хеджа.<br/>Собственные прошлые r<br/>могут возвращаться в σ и ρ.",611,211,291,size=19,max_height=77)
        s.panel(361,172,196,108)
        s.text("Выбор источника<br/><b>a: σ(w)</b><br/><b>b: ρ</b>",378,186,162,size=20,max_height=80)
        arrow(s,323,226,361,226);arrow(s,595,226,557,226);arrow(s,459,280,459,345)
        s.text("Delta всегда использует собственную текущую S*.<br/>Перевыпуск контрактов и фундаментальный/трендовый спрос - также собственные.",42,358,CONTENT,size=20,max_height=63)
        s.text("Donor σ пересчитывается с тем же w; donor ρ меняется во времени (это не ρ=0).<br/>В каждом шаге доступна только прошлая история обоих источников.",42,454,CONTENT,size=16.5,max_height=44)

        s.start("Факторный дизайн: источник σ × источник ρ",
                subtitle="Dab = E[V(10,a,b) - V(120,a,b)]; a относится к σ, b - к ρ; 1=своя, 0=donor")
        s.text("ρ: своя история",255,127,290,size=20,bold=True,max_height=29)
        s.text("ρ: donor",607,127,290,size=20,bold=True,max_height=29)
        s.text("σ: своя<br/>история",42,201,158,size=22,bold=True,max_height=64)
        s.text("σ: donor",42,343,158,size=22,bold=True,max_height=35)
        for key,x,top in [('D11',232,172),('D10',585,172),('D01',232,312),('D00',585,312)]:
            s.panel(x,top,333,119)
            s.text(f"<b>{key}: {effect(d[key])} п.п.</b>",x+16,top+15,301,size=22,max_height=34)
            s.text(f"Отдельный 95% интервал<br/>{ci(d[key]['interval'],100,4)}",x+16,top+63,301,size=16,max_height=44)
        s.text("200 независимых seed-блоков; 2400 запусков вместе с donor и контролями.<br/>Эти четыре D описательные; их интервалы не образуют совместное семейство.",42,459,CONTENT,size=16.5,max_height=44)

        positive=contrasts['C_rho']['interval'][0]>0
        s.start("Собственная ρ усиливает эффект окна" if positive else "Три контраста двух обратных связей",
                subtitle="Одно семейство из трёх двусторонних контрастов; совместные 95% max-|t*| интервалы")
        rows=[]
        for key,label,formula in [('C_sigma','Собственная σ','D11 - D01'),('C_rho','Собственная ρ','D11 - D10'),('C_interaction','Взаимодействие I','D11 - D10 - D01 + D00')]:
            r=contrasts[key];rows.append([label,formula,f"{effect(r)}\n{ci(r['interval'],100,4)}"])
        # Explicit row rendering preserves the estimate/interval line break.
        s.table(['Включаемая связь','Контраст','Эффект и интервал, п.п.'],[],42,139,[230,300,346],row_height=43,size=17)
        for i,row in enumerate(rows):
            top=191+i*78
            s.text(escaped(row[0]),52,top,210,size=20,bold=i==1,max_height=55)
            s.text(escaped(row[1]),282,top+2,280,size=16,max_height=47)
            s.text(escaped(row[2]).replace('\n','<br/>'),582,top-3,326,size=20,bold=i==1,max_height=58)
        s.text("20 000 пересэмплирований целых seed-блоков сохраняют зависимость всех ветвей.<br/>Интервалы учитывают MC-ошибку при фиксированной модели, не всю ошибку калибровки.",42,453,CONTENT,size=17,max_height=46)

        s.start("Обнаружено условное усиление через фон рынка",
                subtitle="Интервенция проверяет обратную связь внутри заданной модели, а не причинную долю реального рынка",
                sources="Механизм координации: Schmitt-Westerhoff, DOI 10.1080/14697688.2016.1267391. Интервенции - проект v0.5.")
        chain=["Хедж меняет<br/>цену", "Меняется<br/>собственная ρ", "Шум хуже<br/>компенсируется", "Меняются<br/>следующие цены"]
        for i,label in enumerate(chain):
            x=42+i*224;s.panel(x,147,204,105);s.text(label,x+14,171,176,size=20,bold=True,max_height=67)
            if i<3:arrow(s,x+204,199,x+221,199)
        s.text("Cρ > 0: при собственной σ включение собственной ρ усиливает контраст окон.<br/>Замена ρ на donor убирает возврат цен ветви в корреляцию её шумовых заявок.",42,299,CONTENT,size=21,max_height=66)
        s.text("Интервал Cσ включает 0: дополнительный вклад собственной sigma-петли не установлен.<br/>Это не доказательство нулевого вклада. Для взаимодействия вывод также неопределённый.",42,403,CONTENT,size=18,max_height=58)
        s.text("Cσ, Cρ и I не являются аддитивными процентными долями общей причинности.",42,477,CONTENT,size=15.5,color=MUTED,max_height=22)

        s.start("Новый аудит калибровок ограничил эмпирический вывод",
                subtitle="10 прежних screening-кандидатов; 40 train + 40 validation + 40 пар окон на каждого; всего 1600 запусков")
        s.panel(42,137,210,239)
        s.text(f"{len(e['passing_both'])} / {len(c['candidates'])}",61,161,172,size=44,bold=True,max_height=61)
        s.text("прошли фильтр<br/>на train и validation",61,239,172,size=20,max_height=80)
        val=e['baseline_candidate']['validation']['moments'];target=c['empirical']['train']
        s.table(['Момент','Train-цель','База: новые seeds'],
                [['Годовая σ',pct(target['realized_volatility']),pct(val['realized_volatility']['mean'])],
                 ['Эксцесс',fmt(target['excess_kurtosis'],4),fmt(val['excess_kurtosis']['mean'],4)],
                 ['ACF |r|, лаги 1-5',fmt(target['abs_acf_1_5'],4),fmt(val['abs_acf_1_5']['mean'],4)]],
                276,137,[260,167,215],row_height=51,size=17)
        failures={key:sum(not item['validation']['moments'][key]['passed'] for item in c['candidates']) for key in MOMENTS}
        s.text(f"Фильтр не пройден по эксцессу у {failures['excess_kurtosis']}/10, ACF |r| у {failures['abs_acf_1_5']}/10; по σ у {failures['realized_volatility']}/10.<br/>Validation здесь - новые независимые seeds при той же исторической цели.",276,362,642,size=17,max_height=53)
        s.text("Фильтр задан после v0.4, до новых запусков. Это наше инженерное условие, не требование задания.<br/>Проверены десять точек: невозможность подгонки во всём пространстве параметров не доказана.",42,452,CONTENT,size=16.5,max_height=46)

        s.start("Что нельзя заключить из этих результатов",
                sources="Foster-Nelson: DOI 10.2307/2171927; Buis et al.: DOI 10.1016/j.jedc.2024.104880.")
        limits=[('Конечная история','Окно 120 дней само по себе не означает математическую долгую память.'),
                ('Прокси устойчивости','Измерена волатильность. Кризис, банкротство или отказ ликвидности не установлены.'),
                ('D00 не «чистая gamma»','Остаются меняющаяся σ, gamma/vanna, страйки, перевыпуск и фундаментальный/трендовый спрос.'),
                ('Условная модель','Нет стакана, комиссий и ограничений капитала; реальные дилерские позиции не оценены.')]
        for i,(title,body) in enumerate(limits):
            top=132+i*88;s.text(escaped(title),42,top,260,size=21,bold=True,max_height=57)
            s.text(escaped(body),321,top,597,size=19,max_height=66)

        s.start("Главный вывод: важен канал возврата через рынок",
                subtitle="Воспроизводимый результат в конкретной модели; универсальное правило выбора окна не установлено")
        s.panel(42,134,CONTENT,117)
        s.text(f"<b>Cρ = {effect(contrasts['C_rho'])} п.п.</b><br/>Совместный 95% интервал {ci(contrasts['C_rho']['interval'],100,4)}",60,155,840,size=27,max_height=77)
        s.text("В базовой калибровке короткое окно повышает волатильность.<br/>Новый дизайн связывает усиление с эндогенной корреляцией фоновых заявок.",42,291,CONTENT,size=22,max_height=68)
        s.text("Собственная sigma-петля и взаимодействие: направление дополнительного вклада не установлено.<br/>Эмпирический фильтр не пройден; вывод ограничен спецификацией и рассмотренной калибровкой.",42,394,CONTENT,size=17,max_height=54)
        repository=p['repository']
        s.text(f"Код, протоколы, данные и полные результаты:<br/><link href='{html.escape(repository,quote=True)}' color='#236875'>{escaped(repository)}</link>",42,466,CONTENT,size=14.5,max_height=39)

        s.start("Резерв: исходная H3 и независимость ансамблей",
                subtitle="Результаты v0.4 не объединяются с механизмом v0.5 и не переписываются задним числом")
        s.picture('exposure_simultaneous',42,130,593,300)
        s.panel(660,137,258,286);t=tests['H3']
        s.text(f"<b>H3: {fmt(100*t['effect_size'],5,signed=True)}</b><br/>п.п. / +1 e<br/><br/>Bootstrap-t 95%<br/>{ci(t['studentized_bootstrap']['confidence_interval'],100,4)}<br/><br/>{pstatement(t,True)}",678,157,222,size=19,max_height=249)
        s.text("Тяжёлые хвосты.<br/>p и интервалы -<br/>приближённые.",678,355,222,size=16,max_height=62)
        s.text("H3 измеряет средний линейный тренд, а не строгую монотонность или порог.<br/>Новая семья Cσ/Cρ/I двусторонняя и отвечает другому вопросу при e=1.",42,455,CONTENT,size=17,max_height=46)

        s.start("Резерв: контроли и точные тождества реализации",
                subtitle="Проверка кода не является дополнительной рыночной выборкой или доказательством реалистичности")
        error=m['path_audit']['maximum_cross_window_control_error']
        s.table(['Контроль / проверка','Проверяемое следствие'],
                [['η=0, два окна','Совпадают полные пути цен'],
                 ['Одинаковая постоянная σ','Совпадают цены и агрегатный запас дилеров'],
                 ['r = rB + rH','Разность записей проверена по траекториям'],
                 ['ΣrH = ηλ(Hкон - Hнач)','Прямой хеджирующий компонент телескопируется']],
                42,133,[350,526],row_height=51,size=17)
        s.text(f"Все {m['n_seed_blocks']} seed-блоков; максимальная межоконная ошибка контролей {fmt(error)}.<br/>Независимый аудит перепроверил оба новых исследовательских блока.",42,417,CONTENT,size=18,max_height=53)
        s.text("V² = 252[var(rB) + var(rH) + 2cov(rB,rH)] - тождество, не причинное разложение.",42,480,CONTENT,size=14.5,max_height=21)

        s.start("Резерв: источники и границы вклада",
                subtitle="Известные механизмы объединены в контролируемый эксперимент; мировой приоритет не заявляется")
        for i,(title,role,doi) in enumerate(SOURCE_ROWS):
            column,row=i%2,i//2;x=42+column*449;top=136+row*107
            s.text(escaped(title),x,top,427,size=21,bold=True,max_height=31)
            s.text(escaped(role),x,top+35,427,size=16,max_height=42)
            s.text(f"<link href='https://doi.org/{doi}' color='#236875'>{doi}</link>",x,top+69,427,size=14,max_height=24)
        s.text("Полные первичные тексты и точные места: исследовательские записки «Память волатильности от механизма к проверке».<br/>Ни один из этих источников не доказывает положительный знак именно нашего сравнения 10/120.",42,468,CONTENT,size=14.5,max_height=39)
        s.save();temporary.replace(output)
    except Exception:
        temporary.unlink(missing_ok=True);raise
    return output


def notes(e):
    m,c=e['mechanism'],e['ensemble'];d=m['descriptive_D'];cs=m['primary_C']
    rep=e['extension']['replication'];t=rep['tests'];val=e['baseline_candidate']['validation']['moments']
    timing=(25,55,45,45,45,75,60,55,50,60,40,45)
    require(sum(timing)==600,'Speaking timing changed')
    return f"""# Защита v0.5: механизм и пределы калибровки

В PDF 12 основных слайдов на 600 секунд и 3 резервных для вопросов. Предлагаемое распределение: Константин Гладченко — слайды 1–6, Артем Варламов — 7–12; резерв обсуждается совместно. Это порядок выступления, **не приписывание фактического вклада**. Изначальное название, авторы и неподписанные формы не изменялись. V0.4 сохранена в docs/archive/defense-notes-v04.md и deliverables/archive/v0.4/slides.pdf с совпадающими SHA256.

## 1. Вопрос — 25 секунд

Мы исследуем, как длина истории для оценки дилерской волатильности влияет на рынок через хеджирующие сделки. «Память» здесь — конечное окно оценивателя, а не математический long memory. «Стабильность» представлена реализованной волатильностью. Мы не проверяем крах рынка, банкротство или отказ ликвидности. Основной вклад — контролируемое сравнение правил и проверка обратных связей, а не обнаружение нового общего закона.

## 2. Модель — 55 секунд

В рынке 100 агентов четырёх типов. Фундаментальные и трендовые участники реагируют на собственный рынок, шумовые получают независимый и общий сигналы. Их заявки формируют промежуточную S*. Затем дилеры, продавшие call, приводят запас акции к qΔ(S*,σ). Исполнение их заявки меняет конечную цену. Sigma вычисляется только по прошлым завершённым дням; будущая доходность неизвестна.

Отдельно задан механизм координации: большие прошлые колебания усиливают корреляцию шумовых заявок. При этом индивидуальные шумовые сигналы не обязаны становиться более дисперсными, но хуже компенсируются при сложении. Механизм мотивирован Schmitt–Westerhoff. Размер опционных позиций и импакт условны; капитал не ограничивает заявки. Формула Black–Scholes — поведенческое правило агента, а не утверждение истинной арбитражной цены в этом ABM.

## 3. Исходные гипотезы — 45 секунд

H1: короткое окно повышает волатильность; H2: повышает нормированный денежный оборот хеджа; H3: средний линейный контраст растёт с экспозицией. Направления гипотез не изменены после наблюдения результатов. 650 исходных запусков сохранены отдельно от 10 560 запусков v0.4. Из последних 6500 — репликация H1–H3, остальные — чувствительность и контроль.

Единица анализа — независимая seed-пара, а не отдельный элемент пары. H1/H2 используют 500 пар при e=1; H3 — 2500 контрастов по пяти независимым уровням. Общие внешние инновации внутри пары снижают шум сравнения. Старые и новые выборки не объединялись. Применены парные t-тесты, HC3 и Holm; выводы приближённые при ненормальности.

## 4. Исходная калибровка — 45 секунд

FRED SP500 даёт реальные дневные цены без дивидендов. Пропуски удалены до лог-доходностей, split выполнен после их вычисления. Train 2017–2022 содержит 1509 доходностей. Подбирались только κ, β и σN, только при w=20,e=1, по волатильности, эксцессу и средней ACF абсолютных доходностей на лагах 1–5. Параметры фиксируются во всех сравниваемых окнах.

Три момента и три коэффициента не доказывают идентифицируемость. Поздний период 2023–2025 уже просматривался при разработке. Свежие симуляционные seeds независимы от прежних, но история рынка от этого не становится новой или нетронутой. Результат калибровки нужно проверять отдельно от значимости H1.

## 5. Повторённый эффект — 45 секунд

В репликации v0.4 H1 = {fmt(100*t['H1']['effect_size'],6,signed=True)} п.п., bootstrap-t 95% {ci(t['H1']['studentized_bootstrap']['confidence_interval'],100,6)}. H2 = {fmt(t['H2']['effect_size'],6,signed=True)} доли начального опционного номинала в день; относительное изменение оборота {fmt(rep['practical_effects']['H2']['relative_change_percent'],6)}%. H3 = {fmt(100*t['H3']['effect_size'],6,signed=True)} п.п. на +1 к e. Все три положительные альтернативы поддержаны после Holm в базовой модели.

Это условный эффект, не его объяснение. Короткое окно меняет шум, задержку и средний уровень входной sigma. Нельзя из одного положительного D сразу заключить, что именно быстрая адаптация sigma вызвала рост волатильности. Новые эксперименты предназначены различить каналы.

## 6. Donor и собственная история — 75 секунд

В каждом seed-блоке сначала рассчитывается общий donor-путь. Дилеры там продолжают рассчитывать и исполнять хедж, но масштаб его ценового воздействия η равен нулю. Поэтому donor не содержит влияния хеджей на цену и не реагирует на экспериментальную ветвь. Остальные правила и внешние инновации сохраняются.

В экспериментальной ветви η=1. Для sigma и корреляции rho можно выбрать собственную прошлую историю или общий donor. **Donor sigma строится с тем же сравниваемым окном 10 либо 120**, а не фиксируется одной константой. Donor rho также меняется во времени; замена на неё не равна rho=0. На шаге используются только уже завершённые дни, несмотря на предварительное вычисление всего пути.

Что остаётся собственным во всех ветвях: текущая S* для delta, страйки и перевыпуск контрактов, фундаментальный и трендовый спрос. Меняется источник входной sigma и rho, а не весь рынок на готовый исторический ряд. Это и позволяет исследовать контролируемое размыкание двух обратных связей.

## 7. Факторный дизайн — 60 секунд

Первый индекс a относится к sigma, второй b — к rho; 1 означает собственную историю, 0 — donor. D_ab всегда сравнивает волатильность окна 10 минус 120 внутри данного режима. По 200 независимым блокам получены:

- D11 = {effect(d['D11'])} п.п.: обе истории собственные.
- D01 = {effect(d['D01'])} п.п.: sigma donor, rho собственная.
- D10 = {effect(d['D10'])} п.п.: sigma собственная, rho donor.
- D00 = {effect(d['D00'])} п.п.: обе истории donor.

Четыре интервала на слайде индивидуальные и описательные. Не выдаём их за общее 95%-е семейство и не вводим четыре новых подтверждающих теста. Всего 2400 запусков: один donor, восемь факторных ветвей и три дополнительных контроля на блок. Общие инновации сохраняются; реализованные шумовые заявки могут отличаться из-за rho.

## 8. Три контраста — 55 секунд

Для собственной sigma-петли C_sigma=D11−D01 = {effect(cs['C_sigma'])} п.п.; совместный 95% интервал {ci(cs['C_sigma']['interval'],100,6)}. Для rho-петли C_rho=D11−D10 = {effect(cs['C_rho'])} п.п.; интервал {ci(cs['C_rho']['interval'],100,6)}. Взаимодействие I=D11−D10−D01+D00 = {effect(cs['C_interaction'])} п.п.; интервал {ci(cs['C_interaction']['interval'],100,6)}.

Здесь одно заранее заданное двустороннее семейство трёх контрастов. Все 200 ветвящихся seed-блоков пересэмплируются целиком; 20 000 выборок, критический max-|t*| квантиль методом higher. Неопределённость калибровки в интервалы не включена. Семейство не объединяется со старыми H1–H3.

## 9. Экономическое объяснение — 50 секунд

Положительный C_rho означает: при собственной sigma включение зависимости rho от собственных цен усиливает эффект окна относительно режима с внешней donor rho. Хедж меняет цену, прошлые колебания меняют координацию шумовой группы, затем меняется агрегатный спрос и дальнейшая цена. Это условное усиление через фон рынка.

C_sigma и I имеют интервалы, включающие ноль. Дополнительный вклад собственной sigma-петли и неаддитивное взаимодействие не установлены с данной точностью. Это не доказательство отсутствия таких вкладов. C не являются процентными долями причинности и не оценивают естественную медиацию реального рынка. Формулировка «быстрая sigma всегда дестабилизирует рынок» результатом не поддерживается.

## 10. Глубокий аудит калибровки — 60 секунд

Рассмотрены десять ранее сохранённых screening-кандидатов, без выбора по знаку эффекта окна. У каждого 40 train-прогонов, 40 новых validation-прогонов и 40 пар окон: 1600 запусков независимо от прохождения фильтра. Между кандидатами общие инновации, между этапами независимые seeds. Validation проверяет прежнюю историческую цель на новых симуляциях.

Для каждого момента требуем |среднее−цель|+t×MCSE≤2×исходный scale, дополнительно ограничиваем абсолютную ACF обычных доходностей и требуем отсутствие сбоев. **Это наш инженерный фильтр после v0.4, а не требование преподавателя или формальный совместный тест валидности.**

Обе стадии прошли {len(e['passing_both'])} из 10 кандидатов. У всех не пройдены эксцесс и ACF |r|, у шести — волатильность. У базового кандидата новая validation-волатильность {pct(val['realized_volatility']['mean'])} против {pct(c['empirical']['train']['realized_volatility'])}, но эксцесс {fmt(val['excess_kurtosis']['mean'],4)} против {fmt(c['empirical']['train']['excess_kurtosis'],4)}, ACF |r| {fmt(val['abs_acf_1_5']['mean'],4)} против {fmt(c['empirical']['train']['abs_acf_1_5'],4)}. Дефицит теперь измерен точнее. Не ослабляем фильтр и не объявляем невозможность подгонки всего параметрического пространства: исследованы десять точек.

## 11. Границы интерпретации — 40 секунд

Конечное окно оценки не доказывает математическую долгую память. Волатильность не равна кризису или отказу рынка. D00 не «чистая gamma»: sigma остаётся изменчивой, delta зависит от spot и sigma, сохраняются vanna, moneyness, старение и перевыпуск контрактов, фундаментальный и трендовый спрос. Даже разделение дневной дисперсии на компоненты — бухгалтерское тождество, не причинные доли.

Реальных дилерских портфелей мы не оценивали. Нет стакана, комиссий и ограничений капитала; внешний резерв принимает встречные сделки. Достоверность реализации и большое число seeds не снимают эти ограничения.

## 12. Ответ — 45 секунд

Главный результат: в выбранной модели установлен положительный контраст включения собственной rho-петли, C_rho={effect(cs['C_rho'])} п.п. с совместным интервалом {ci(cs['C_rho']['interval'],100,4)}. Старая репликация показала положительный эффект окна; новое вмешательство уточнило, какой канал поддерживает его усиление.

Отдельный вклад собственной sigma и взаимодействие неопределённы. Новый конечный набор калибровок не прошёл наш фильтр. Поэтому защищаем условный механизм и воспроизводимый эксперимент, не универсальный выбор «лучшего» окна и не эмпирически установленный закон рынка. Код и полные результаты: {e['project']['repository']}. Приватная ссылка требует фактического доступа преподавателя.

## Резерв 13. H3

H3 относится к средней линейной связи по пяти экспозициям, не доказывает строгую монотонность или порог. Интервалы в пяти точках совместные в своей семье. Их нельзя переносить на новую семью C_sigma/C_rho/I при фиксированной e=1. У H2 stored p-value может быть 0 из-за underflow; в материалах используется проверенная граница {pstatement(t['H2'])}, не утверждение точного нуля вероятности.

Ненормальность здесь наблюдается в данных: Shapiro p для H1 {fmt(t['H1']['diagnostics']['shapiro_wilk']['p_value'])}, для остатков H3 {fmt(t['H3']['residual_diagnostics']['shapiro_wilk']['p_value'])}; экстремальных наблюдений по правилу 3 IQR соответственно {t['H1']['diagnostics']['extreme_outlier_count_3iqr']} и {t['H3']['residual_diagnostics']['extreme_outlier_count_3iqr']}. Они не удалялись. Student/HC3 и studentized bootstrap остаются приближениями при тяжёлых хвостах; положительные bootstrap-интервалы поддерживают направление, но не гарантируют точного конечновыборочного контроля семейной ошибки.

## Резерв 14. Реализация

Контроли η=0 двух окон дают одинаковые полные пути цен; фиксированная общая sigma даёт одинаковые цены и aggregate hedge inventory. По сохранённым данным проверены r=diff(log S), r=rB+rH, rH=ηλΔH и телескопирование ΣrH=ηλ(Hкон−Hнач). Тождество V²=252[var(rB)+var(rH)+2cov(rB,rH)] не означает причинное разложение: rB сам реагирует на предыдущие цены. Независимый аудит применён к тем же сохранённым данным; новых исследовательских наблюдений он не создаёт.

## Резерв 15. Литература и вклад

Frey–Stremme и другие уже исследовали хеджирующую обратную связь; Buis и соавторы моделировали хеджеров в ABM. Foster–Nelson объясняют компромисс окна в задаче оценивания, не оптимальное окно устойчивости рынка. Ruf–Wang показывают значимость gamma/vanna для хеджа. Schmitt–Westerhoff мотивируют корреляцию шумовых заявок; перенос их коэффициентов не подтверждает автоматически нашу модифицированную модель. Grazzini–Richiardi обсуждают условия оценивания ABM, а не достаточность совпадения нескольких моментов.

На резервном слайде даны DOI; подробные ссылки на первичные тексты и формулы — research_notes/Память волатильности от механизма к проверке. Мировой приоритет не заявляется. Участники должны честно назвать собственную проверку и фактическую работу; первоначальный код и материалы подготовлены с помощью ИИ от OpenAI. Подписи и вклад автоматически не заполнены.

## Короткие ответы на трудные вопросы

**Почему H1, D11 и эффект базового кандидата 50 разные?** Это разные независимые наборы seeds и размеры выборок, поэтому оценки испытывают ошибку Монте-Карло. Центральная H1 остаётся оценкой v0.4 по 500 парам: {fmt(100*t['H1']['effect_size'],6,signed=True)} п.п., bootstrap-t 95% {ci(t['H1']['studentized_bootstrap']['confidence_interval'],100,6)}. D11 получена по 200 свежим парам для механизма: {effect(d['D11'])} п.п., индивидуальный описательный bootstrap-интервал {ci(d['D11']['interval'],100,6)}. У базового кандидата 50 в аудите по 40 новым парам: {fmt(100*e['baseline_candidate']['effects']['volatility_difference']['mean'],6,signed=True)} п.п., индивидуальный описательный t-интервал {ci(e['baseline_candidate']['effects']['volatility_difference']['mean_ci95'],100,6)}. Эти интервалы имеют разное назначение, не являются одной совместной семьёй. Выборки не объединяли и удобную оценку не выбирали. Новые блоки нужны для контрастов механизма и аудита калибровок, а не для замены центральной H1.

**Почему не просто rho=0?** Это одновременно уменьшило бы масштаб совокупного шума. Donor rho остаётся меняющейся во времени, но перестаёт реагировать на цену экспериментальной ветви. Это другой, более адресный контроль обратной связи, хотя он также условен относительно выбранного donor.

**Если sigma donor, то какая цена используется в delta?** Всегда собственная текущая S*; donor заменяет только прошлую историю для sigma. Ветвь сама задаёт страйки и roll. Gamma-реакция на фактическую цену не выключена.

**Почему весь donor можно вычислить заранее?** Он не получает сигналов от ветви; при каждом шаге ветвь читает только уже доступный префикс. Случайные будущие доходности не используются в входных sigma/rho текущего решения.

**C_sigma около нуля — sigma не важна?** Нет. Это конкретная разность режимов own/donor при own rho, с конечной точностью. Даже donor sigma меняется с w и влияет на delta/gamma. Интервал включает ноль, но не исключает содержательные положительные или отрицательные значения.

**0/10 означает, что тема не выполнена?** Нет. Это наш дополнительный фильтр совместимости, не формулировка задания. Результат ограничивает эмпирическую интерпретацию и раскрывает дефицит модели. Он не отменяет выполненный контролируемый модельный эксперимент и не оправдывает сокрытие несовпадений.

**Можно ли просто подобрать другие параметры?** В этом фиксированном аудите нет. Менять кандидатов и критерий после результатов означало бы другую работу. Перспектива — заранее заданное исследование другой спецификации/исполнения и полноценной неопределённости оценки, а не поиск удобного p-value.
"""


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--validate-only',action='store_true')
    args=parser.parse_args(argv)
    try:
        root=args.root.resolve();e=load_v05(root)
        if args.validate_only:
            print('Validated v0.5 evidence and byte-identical v0.4 archives.');return 0
        fonts();output=build(e,args.out or root/'deliverables/slides.pdf')
        target=root/'docs/defense-notes.md';temporary=target.with_suffix('.md.tmp')
        temporary.write_text(notes(e),encoding='utf-8');temporary.replace(target)
        print(output);print(target);return 0
    except (EvidenceError,KeyError,TypeError,json.JSONDecodeError,OSError) as exc:
        print(f'Cannot build research slides: {exc}',file=sys.stderr);return 2


if __name__=='__main__':
    raise SystemExit(main())
