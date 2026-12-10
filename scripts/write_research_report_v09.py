#!/usr/bin/env python3
"""Document the existing baseline and algorithm without recomputing science.

AI-assisted documentation, OpenAI tools, 2026-12-10. Values are read from the
frozen baseline configuration; algorithm statements describe market.py.
The report body is preserved from the archived v0.8 release except one explicit
normality-diagnostic scope correction; all scientific numbers remain unchanged.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import re

from write_research_report_v07 import markdown_to_tex

ROOT = Path(__file__).resolve().parents[1]
BASE_REPORT_SHA = '174ef2e0b1289b2a071c6f881bd7e9fc9b3333be29e61babfa5f94eaaec2c5a3'

# One entry per actual dataclass field: meaning and provenance category.
PARAMETERS = {
    'n_fundamental': ('Фундаментальные участники, счетов', 'С'),
    'n_momentum': ('Трендовые участники, счетов', 'С'),
    'n_noise': ('Шумовые участники, счетов', 'С'),
    'n_hedgers': ('Опционные дилеры, счетов', 'С'),
    'steps': ('Всего торговых дней в прогоне', 'С'),
    'burn_in': ('Разогрев: первые дни исключаются', 'С'),
    'window': ('Окно оценки, дней; база калибровки', 'С'),
    'exposure': ('Множитель опционной позиции', 'С'),
    'initial_price': ('Начальная цена, условных единиц', 'С'),
    'initial_cash': ('Начальные деньги каждого агента', 'С'),
    'contract_size': ('Число условных call на дилера при e=1', 'С'),
    'maturity_days': ('Полный срок нового call, торговых дней', 'С'),
    'hedge_every': ('Интервал перестройки хеджа, дней', 'С'),
    'price_impact': ('Заявка → изменение логарифма цены', 'С'),
    'risk_free_rate': ('Годовая непрерывная ставка', 'С'),
    'annualization': ('Торговых дней в годовом масштабе', 'С'),
    'two_stage': ('Фон торгует раньше дилеров', 'С'),
    'kappa': ('Сила фундаментального спроса', 'К'),
    'beta': ('Сила трендового спроса', 'К'),
    'noise_sigma': ('Масштаб шумовых заявок', 'К'),
    'momentum_alpha': ('Вес новой доходности в тренде, 2/21', 'С'),
    'momentum_scale': ('Дневное SD обучающих доходностей', 'Д'),
    'heterogeneity': ('Разброс начальных весов: U(0.8, 1.2)', 'С'),
    'fundamental_drift': ('Средняя дневная обучающая доходность', 'Д'),
    'sigma_floor': ('Нижний предел годовой оценки риска', 'Ч'),
    'initial_sigma': ('Годовое SD обучающих доходностей', 'Д'),
    'max_abs_log_return': ('Предел сбоя, не обрезка доходности', 'Ч'),
    'correlation_strength': ('Интенсивность корреляции заявок', 'Л'),
    'uncertainty_memory': ('Вес старой оценки неопределённости', 'Л'),
    'correlation_slope': ('Крутизна логистического отклика', 'Л'),
    'correlation_threshold': ('Масштаб дневной дисперсии', 'Л'),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(keys, baseline):
    lines = ['| Поле конфигурации | Значение | Смысл | Ист. |', '| --- | --- | --- | --- |']
    for key in keys:
        value = json.dumps(baseline[key], ensure_ascii=False, allow_nan=False)
        meaning, source = PARAMETERS[key]
        lines.append(f'| `{key}` | `{value}` | {meaning} | {source} |')
    return '\n'.join(lines)


def make_appendix(baseline):
    keys = list(PARAMETERS)
    return r'''---page---

# Приложение Д. Все параметры базового рынка

Таблицы перечисляют все 31 поле `configs/baseline.json`. Значения переписаны автоматически с полной сохранённой точностью; точка обозначает десятичный разделитель. Это параметры проведённых опытов, а не новый подбор.

**Источники:** С — сценарное решение или нормировка; К — подбор по трём моментам S&P 500 за 2017–2022; Д — прямая характеристика того же обучающего ряда; Л — параметры механизма из [9]; Ч — численная защита, не свойство реального рынка. Их роль и ограничения обсуждаются в разделах 3 и 5.

## Д.1. Участники, время и контракты

''' + table(keys[:17], baseline) + r'''

Начальный запас актива у всех агентов и деньги/актив внешнего резерва равны нулю. Производные величины: 100 агентов, 2000 дней после разогрева, $q=0{,}05e$ call на дилера, начальный совокупный номинал $20\times0{,}05\times1\times100=100$. Это не дополнительные оцениваемые параметры.

---page---

## Д.2. Правила спроса и оценки риска

''' + table(keys[17:], baseline) + r'''

Начальные индивидуальные веса генерируются один раз и затем нормируются внутри групп; это постоянная неоднородность, а не переоценка весов каждый день. Значение `max_abs_log_return=20` вызывает явный сбой при превышении; доходности не обрезаются до порога и этот порог не измеряет рыночную устойчивость.

**Что меняется в экспериментах.** Окно 20 относится к калибровочной базе. H1/H2 сопоставляют 10 и 120 при $e=1$; H3 использует $e\in\{0{,}5;0{,}75;1;1{,}25;1{,}5\}$. Дополнительная сетка окон: 10, 20, 40, 60, 120. Варианты чувствительности явно перечислены в `configs/extension_design.json`. В опытах v07 источники сигналов и доступная дилеру цена заданы отдельно в `configs/precision_v07.json` и `configs/timing_v07.json`; базовые 31 поля не подбирались заново.

**Настройки запуска.** Seed, число повторений и параметры bootstrap не являются полями рынка. Они хранятся в плане/манифесте соответствующей серии. Одна seed-пара объединяет два окна с одинаковыми внешними случайными воздействиями. Для H1/H2 использованы 500 независимых пар; для H3 — 500 пар на каждом из пяти уровней, всего 2500. Новые серии механизма (800 блоков) и доступной цены (400 блоков) отделены от этих проверок.

---page---

# Приложение Е. Алгоритм одного прогона

Ниже — псевдокод базового двухстадийного режима `src/volmemory/market.py`, функция `run_simulation`. Он уточняет порядок раздела 3, не заменяя формулы приложения А. Параметры передаются из таблиц Д.1–Д.2; фиксируется отдельный seed.

**1. Инициализировать.** Создать 100 счетов, нулевые запасы актива и внешний резерв. По seed заранее получить постоянные веса и все внешние случайные сигналы; выбор окна и погашение не расходуют новые случайные числа. Начать с $S_0=100$, нулевого тренда и дисперсии $v_0=\sigma_0^2/252$. Разнести начальные оставшиеся сроки call по дилерам; новые выпуски далее имеют полный срок 63 дня.

**2. Для каждого $t=0,\ldots,2499$ оценить риск.** Из уже завершённых дневных доходностей вычислить $\widehat\sigma_{t,w}$; до накопления окна использовать начальную оценку, далее применять нижний предел. Из прошлой неопределённости вычислить $\rho_t$. Промежуточное и итоговое движения текущего дня в эти оценки не входят.

**3. Погасить и перевыпустить опционы.** Если срок истёк, перевести покупателю $q\max(S_t-K,0)$, установить новый страйк $K=S_t$ и срок 63. В первый день также выпустить начальные контракты. Премию Black–Scholes при $S_t$ и текущей оценке риска перевести от покупателя дилеру; между выпусками страйк не менять.

**4. Сформировать фоновые заявки.** Фундаментальные агенты реагируют на отклонение от ориентира, трендовые — на прошлый сглаженный сигнал, шумовые — на индивидуальную и общую случайные составляющие с корреляцией $\rho_t$. Просуммировать их в $Q^B_t$.

**5. Исполнить фон.** Рассчитать $S^*_t=S_t\exp(\lambda Q^B_t)$, исполнить фоновые заявки по $\sqrt{S_tS^*_t}$ и обновить их деньги/запасы. Внешний резерв принимает противоположную сумму сделок.

**6. Рассчитать хедж.** По наблюдаемой $S^*_t$, фиксированному страйку, оставшемуся сроку и прежней $\widehat\sigma_{t,w}$ пересчитать дельту. Установить $h^*_{i,t}=q\Delta_{i,t}$ и $Q^H_{i,t}=h^*_{i,t}-h_{i,t}$ в день хеджирования или выпуска. В базе хеджирование ежедневное.

**7. Исполнить хедж.** Рассчитать $S_{t+1}=S^*_t\exp(\lambda\sum_i Q^H_{i,t})$ и исполнить сделки по $\sqrt{S^*_tS_{t+1}}$. Обновить счета дилеров и резерв. После собственного воздействия повторно дельту в этот день не пересчитывать.

**8. Проверить и записать.** Начислить процент всем денежным счетам, включая резерв (при базовой ставке 0 эффекта нет); проверить конечность чисел и сохранение денег/актива. При нарушении зарегистрировать сбой, не подменять seed. Сохранить цену, $r_{t+1}$, заявки и события опционов; обновить тренд и неопределённость для следующего дня, уменьшить оставшиеся сроки на один.

**9. Завершить горизонт.** Выплатить опционы, истёкшие ровно на границе прогона, без нового выпуска; запас актива принудительно не ликвидировать. Статистики доходностей вычислить только по последним 2000 дням после разогрева.

**10. Измерить и сравнить.** Для оборота H2 суммировать абсолютную денежную стоимость обычных перестроек после разогрева, исключив сделки конкретного дилера при открытии/перевыпуске; разделить на 2000 дней и начальный совокупный номинал. Повторить оба окна в каждой независимой seed-паре; по межпрогонным разностям выполнить заявленные в разделе 4 тесты и поправку Holm. Дни одного прогона не считаются независимыми повторениями.

Приложения Д–Е подготовлены с помощью ИИ от OpenAI 10 декабря 2026 года по существующим исходникам. Новых симуляций, оценённых параметров и статистических тестов это дополнение не вводит.
'''


def appendix_tex(markdown):
    # Use the same typography as the report, with wider description cells.
    tex = markdown_to_tex(markdown)
    body = tex.split('\\hypersetup{pageanchor=true}\n', 1)[1].rsplit('\\end{document}', 1)[0]
    equal_columns = '@{}' + r'>{\raggedright\arraybackslash}p{\dimexpr0.25000\linewidth-2\tabcolsep\relax}' * 4 + '@{}'
    widths = (0.27, 0.30, 0.37, 0.06)
    columns = '@{}' + ''.join(r'>{\raggedright\arraybackslash}p{\dimexpr' + f'{w:.5f}' + r'\linewidth-2\tabcolsep\relax}' for w in widths) + '@{}'
    body = body.replace(equal_columns, columns)
    return body


def main():
    baseline_path = ROOT / 'configs/baseline.json'
    baseline = json.loads(baseline_path.read_text())
    tree = ast.parse((ROOT / 'src/volmemory/config.py').read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'MarketConfig')
    fields = {node.target.id for node in cls.body if isinstance(node, ast.AnnAssign)}
    assert fields == set(baseline) == set(PARAMETERS), 'All and only actual MarketConfig fields must be documented'
    assert len(fields) == 31
    for name in ('extension_design', 'precision_v07', 'timing_v07'):
        config = json.loads((ROOT / f'configs/{name}.json').read_text())
        assert config['base_config'] == baseline, f'{name} baseline differs'
    old = ROOT / 'docs/archive/v0.8/report.md'
    assert sha(old) == BASE_REPORT_SHA, 'Archived report must remain unchanged'
    source = old.read_text()
    original_body = source[source.index('# 1. Введение'):]
    old_sentence = 'Проверялись распределения межпрогонных разностей и остатков: они не нормальны и имеют тяжёлые хвосты.'
    new_sentence = 'Проверялись распределения межпрогонных разностей и остатков: для части из них выявлены отклонения от нормальности и тяжёлые хвосты.'
    assert original_body.count(old_sentence) == 1, 'Expected exactly the reviewed normality sentence'
    body = original_body.replace(old_sentence, new_sentence)
    assert body.replace(new_sentence, old_sentence) == original_body
    assert re.findall(r'[-+]?\d+(?:[.,]\d+)?', body) == re.findall(r'[-+]?\d+(?:[.,]\d+)?', original_body)
    appendix = make_appendix(baseline)
    (ROOT / 'docs/report-technical-appendix-v09.md').write_text(appendix)
    metadata = source[:source.index('# 1. Введение')].replace('9 декабря 2026 года · Версия v07', '10 декабря 2026 года · Редакция v09; исследование v07')
    combined = metadata + body + '\n' + appendix
    (ROOT / 'build').mkdir(exist_ok=True)
    (ROOT / 'build/report-v09.md').write_text(combined)
    tex = markdown_to_tex(body)
    tex = tex.replace('Volatility Memory: исследование v07', 'Volatility Memory: исследование v07, редакция v09')
    tex = tex.replace('Исследование v07\\\\9 декабря 2026 года', 'Исследование v07; редакция v09\\\\10 декабря 2026 года')
    tex = tex.rsplit('\\end{document}', 1)[0] + appendix_tex(appendix) + '\\end{document}\n'
    target = ROOT / 'docs/report-v09.tex'
    target.write_text(tex)
    actual_rows = re.findall(r'^\| `([^`]+)` \| `([^`]+)` \|', appendix, re.M)
    parsed = {key: json.loads(value) for key, value in actual_rows}
    assert parsed == baseline and len(actual_rows) == len(fields)
    # One reviewed scope correction is the only change to the archived body.
    assert combined[combined.index('# 1. Введение'):].startswith(body)
    receipt = {'passed':True, 'release':'0.9.0', 'scientific_release':'0.7.0',
               'baseline_fields':len(fields), 'documented_exact_values':parsed,
               'baseline_sha256':sha(baseline_path), 'archived_report_sha256':sha(old),
               'scientific_body_preserved_except_recorded_sentence':True, 'scientific_numbers_preserved':True, 'algorithm_steps':10,
               'prose_corrections':[{'old':old_sentence,'new':new_sentence,'reason':'H2 differences do not reject normality (saved Shapiro p=0.7795); the prior sentence overgeneralized diagnostics.'}],
               'new_market_simulations':0, 'new_statistical_tests':0,
               'output_markdown':'build/report-v09.md', 'output_tex':'docs/report-v09.tex',
               'input_sha256':{p:sha(ROOT/p) for p in ('src/volmemory/config.py','src/volmemory/market.py','src/volmemory/cli.py','scripts/write_research_report_v07.py','scripts/write_research_report_v09.py')},
               'limitations':['Parameter coverage and exact values are checked mechanically. Algorithm order is reviewed against source, not a new independent simulation.','PDF layout must be checked separately after compilation.']}
    (ROOT / 'build/report-v09-source-audit.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps({k:receipt[k] for k in ('passed','baseline_fields','scientific_body_preserved_except_recorded_sentence','algorithm_steps')}))


if __name__ == '__main__':
    main()
