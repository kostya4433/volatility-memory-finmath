#!/usr/bin/env python3
"""Fixed-budget, conditional audit of saved calibration runs and real targets.

Original implementation, AI-assisted by OpenAI tools, 2026-12-09.
No market simulation, parameter fit, model selection or hypothesis test runs.
Whole moment vectors from independent simulation seeds are resampled within
each already selected finalist; the three finalists have DISJOINT seeds.
Empirical circular-block bootstrap follows Politis and Romano (1992),
https://mathweb.ucsd.edu/~politis/DPpublication.html . Interpretation of
simulation noise and identification follows Franke and Westerhoff's author
manuscript, linked in SOURCES. Neither yields parameter confidence intervals
from this limited, conditional exercise.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volmemory.data import read_sp500, split_sp500
from volmemory.metrics import MOMENT_KEYS, block_bootstrap_moments, return_metrics

MC_REPETITIONS = 20_000
EMPIRICAL_REPETITIONS = 2_000
BLOCK_LENGTHS = (10, 20, 60)
MC_SEED = 90_404_01
EMPIRICAL_SEED_BASE = 90_405_00
OBJECTIVE_KEYS = ("realized_volatility", "excess_kurtosis", "abs_acf_1_5")
CORRECTION = "research/calibration-protocol-correction-v04.md"
LABELS = {
    "realized_volatility": "Годовая волатильность",
    "excess_kurtosis": "Эксцесс",
    "abs_acf_1_5": "Средняя ACF(|r|), лаги 1–5",
    "return_acf_1": "ACF(r), лаг 1 — диагностика",
}
SOURCES = [
    {
        "id": "data",
        "title": "S&P 500 daily closing price index, FRED / S&P Dow Jones Indices",
        "url": "https://fred.stlouisfed.org/series/SP500",
        "role": "Real price data; index excludes dividends. Saved CSV and metadata hashes are verified.",
    },
    {
        "id": "circular_bootstrap",
        "title": "Politis and Romano (1992), A Circular Block-Resampling Procedure for Stationary Data, pp. 263–270",
        "url": "https://mathweb.ucsd.edu/~politis/DPpublication.html",
        "role": "Author bibliography verifies the circular-block method. Fixed lengths are sensitivity choices, not estimates of an optimal length.",
    },
    {
        "id": "calibration_noise",
        "title": "Franke and Westerhoff, Estimation of a Structural Stochastic Volatility Model of Asset Pricing, open author manuscript, November 2009",
        "url": "https://www.uni-bamberg.de/fileadmin/uni/fakultaeten/sowi_lehrstuehle/vwl_wirtschaftspolitik/Team/Westerhoff/Publications/2010/2010_Pbl_Franke_Westerhoff.pdf",
        "role": "Distinguishes stochastic objective evaluation, weighting and parameter identification; motivates checking seed sensitivity rather than claiming identification from one optimum.",
    },
    {
        "id": "ergodicity",
        "title": "Grazzini and Richiardi (2015), Estimation of ergodic agent-based models by simulated minimum distance",
        "doi": "10.1016/j.jedc.2014.10.006",
        "url": "https://www.nuffield.ox.ac.uk/economics/Papers/2014/ABMestimation-ergodicv.18.pdf",
        "role": "Estimation requires dynamic and ergodicity assumptions; resampling saved runs does not establish them or eliminate initialization effects.",
    },
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message: str):
    if not condition:
        raise ValueError(message)


def load_inputs(root: Path):
    """Fail before resampling on missing provenance, invalid runs or changed data."""
    names = (
        "data/raw/sp500.csv", "data/raw/sp500.metadata.json",
        "results/calibration-v03/calibration_report.json",
        "configs/baseline.json", "research/extension-protocol-v04.md", CORRECTION,
        "src/volmemory/data.py", "src/volmemory/metrics.py",
        "scripts/audit_calibration.py",
    )
    hashes = {name: sha256(root / name) for name in names}
    metadata = json.loads((root / names[1]).read_text(encoding="utf-8"))
    calibration = json.loads((root / names[2]).read_text(encoding="utf-8"))
    baseline = json.loads((root / "configs/baseline.json").read_text(encoding="utf-8"))
    require(hashes[names[0]] == metadata["sha256"], "Raw CSV SHA256 differs from recorded metadata")
    require((root / names[0]).stat().st_size == metadata["bytes"], "Raw CSV size differs from metadata")
    frame = read_sp500(root / names[0])
    observed = {
        "raw_rows": frame.attrs["source_rows"],
        "usable_price_rows": len(frame),
        "usable_return_rows": int(frame.log_return.notna().sum()),
        "missing_rows_removed": frame.attrs["missing_rows_removed"],
        "first_observed_date": str(frame.date.iloc[0].date()),
        "last_observed_date": str(frame.date.iloc[-1].date()),
    }
    for key, value in observed.items():
        require(value == metadata[key], f"Data provenance mismatch: {key}")
    require(baseline == calibration["best_config"], "Baseline no longer equals the saved calibration choice")
    require(tuple(calibration["objective"]["moment_keys"]) == OBJECTIVE_KEYS, "Unexpected objective moments")
    require(tuple(calibration["objective"]["diagnostic_only_keys"]) == ("return_acf_1",), "Raw-return ACF must remain diagnostic")
    parts = split_sp500(frame)
    annualization = float(baseline["annualization"])
    train_returns = parts["train"].log_return.dropna().to_numpy()
    require(len(train_returns) == calibration["target_sample_size"], "Train sample length changed")
    target = return_metrics(train_returns, annualization)
    for key in MOMENT_KEYS:
        require(np.isclose(target[key], calibration["target_moments"][key], rtol=1e-12, atol=1e-13), f"Recorded target differs: {key}")
    finalists = calibration["finalists"]
    require(len(finalists) == 3, "Exactly the three saved finalists are required")
    candidate_ids = [item["candidate_id"] for item in finalists]
    require(set(candidate_ids) == {50, 46, 4}, "Expected exactly saved candidates 50, 46 and 4")
    all_seeds, checked = set(), []
    target_vector = np.array([target[k] for k in OBJECTIVE_KEYS])
    scales = np.array([calibration["objective"]["scales"][k] for k in OBJECTIVE_KEYS])
    require(np.isfinite(scales).all() and (scales > 0).all(), "Invalid saved scales")
    for item in finalists:
        runs = item["runs"]
        require(len(runs) == 30 and item["repetitions"] == 30, "Exactly 30 saved runs per finalist are required")
        require(all(run["valid"] is True for run in runs), "A failed finalist run cannot silently be discarded")
        require(item["invalid_repetitions"] == 0 and item["valid_repetitions"] == 30, "Invalid saved run counts")
        seeds = [int(run["seed"]) for run in runs]
        require(len(set(seeds)) == len(seeds), "Duplicate seeds within a finalist")
        require(not all_seeds.intersection(seeds), "Shared finalist seeds require a different, paired audit; refusing independent resampling")
        all_seeds.update(seeds)
        matrix = np.array([[run["metrics"][key] for key in MOMENT_KEYS] for run in runs], dtype=float)
        require(matrix.shape == (30, 4) and np.isfinite(matrix).all(), "Incomplete finalist moments")
        means = matrix.mean(axis=0)
        require(np.allclose(means, [item["mean_metrics"][k] for k in MOMENT_KEYS], rtol=1e-12, atol=1e-13), "Saved finalist mean mismatch")
        loss = float(np.sum(((means[:3] - target_vector) / scales) ** 2))
        require(np.isclose(loss, item["objective"], rtol=1e-12, atol=1e-13), "Saved objective does not reproduce")
        require(item["config"]["window"] == 20 and item["config"]["exposure"] == 1, "Finalist is not w20/e1")
        checked.append({"saved": item, "matrix": matrix, "seeds": seeds, "loss": loss})
    return {
        "hashes": hashes, "metadata": metadata, "observed": observed,
        "calibration": calibration, "baseline": baseline, "parts": parts,
        "target": target, "scales": scales, "checked": checked,
    }


def bootstrap_finalists(checked: list[dict], target: dict, scales: np.ndarray) -> dict:
    """Resample complete independent-run vectors; recompute loss of their MEAN.

    Crucially, this is not the mean of per-run losses and not a bootstrap of
    three parameter vectors. Separate RNG streams preserve independence of
    the recorded candidate ensembles, not an invented row-number pairing.
    """
    target_vector = np.array([target[k] for k in OBJECTIVE_KEYS])
    loss_draws = []
    summaries = []
    for item in checked:
        candidate = int(item["saved"]["candidate_id"])
        rng = np.random.default_rng(np.random.SeedSequence([MC_SEED, candidate]))
        matrix = item["matrix"]
        indices = rng.integers(0, len(matrix), size=(MC_REPETITIONS, len(matrix)))
        resampled_means = matrix[indices].mean(axis=1)
        losses = np.sum(((resampled_means[:, :3] - target_vector) / scales) ** 2, axis=1)
        require(np.isfinite(losses).all(), "Nonfinite resampled loss")
        loss_draws.append(losses)
        summaries.append({
            "candidate_id": candidate,
            "parameters": item["saved"]["parameters"],
            "run_count": len(matrix), "run_seeds": item["seeds"],
            "resampling_seed_sequence_entropy": [MC_SEED, candidate],
            "observed_loss": item["loss"],
            "observed_mean_moments": item["saved"]["mean_metrics"],
            "loss_contributions": {
                key: float(((matrix[:, j].mean() - target_vector[j]) / scales[j]) ** 2)
                for j, key in enumerate(OBJECTIVE_KEYS)
            },
            "bootstrap_loss_mean": float(losses.mean()),
            "bootstrap_loss_standard_deviation": float(losses.std(ddof=1)),
            "bootstrap_loss_percentiles_2_5_50_97_5": np.quantile(losses, [.025, .5, .975]).tolist(),
        })
    draws = np.column_stack(loss_draws)
    order = np.argsort(draws, axis=1, kind="stable")
    tie_count = int(np.sum(np.any(np.diff(np.sort(draws, axis=1), axis=1) == 0, axis=1)))
    require(tie_count == 0, "Exact bootstrap ranking ties require explicit treatment")
    ranks = np.argsort(order, axis=1)
    for column, item in enumerate(summaries):
        counts = [int(np.sum(ranks[:, column] == rank)) for rank in range(len(checked))]
        item["rank_counts"] = counts
        item["rank_frequencies"] = [count / MC_REPETITIONS for count in counts]
        p = counts[0] / MC_REPETITIONS
        item["lowest_loss_frequency_numerical_mc_se"] = float(np.sqrt(p * (1 - p) / MC_REPETITIONS))
    differences = []
    for left in range(len(checked)):
        for right in range(left + 1, len(checked)):
            values = draws[:, left] - draws[:, right]
            frequency = float(np.mean(values < 0))
            differences.append({
                "left_candidate_id": summaries[left]["candidate_id"],
                "right_candidate_id": summaries[right]["candidate_id"],
                "definition": "loss_left - loss_right; a negative value favors left",
                "observed_difference": summaries[left]["observed_loss"] - summaries[right]["observed_loss"],
                "bootstrap_difference_percentiles_2_5_50_97_5": np.quantile(values, [.025, .5, .975]).tolist(),
                "bootstrap_difference_standard_deviation": float(values.std(ddof=1)),
                "frequency_left_loss_lower": frequency,
                "frequency_numerical_mc_se": float(np.sqrt(frequency * (1 - frequency) / MC_REPETITIONS)),
            })
    return {
        "method": "independent_nonparametric_whole_run_vector_bootstrap_within_each_saved_finalist",
        "repetitions": MC_REPETITIONS, "seed_base": MC_SEED,
        "bit_generator": "PCG64", "common_seed_blocks_exist": False,
        "distinct_original_seeds": sum(len(item["seeds"]) for item in checked),
        "targets_and_scales_fixed": True, "parameter_refits": 0,
        "interpretation": "Conditional Monte Carlo sensitivity of the saved 30-run mean-loss ranking, among these three already selected finalists only. Frequencies are not probabilities of a true best model, p-values, or parameter confidence intervals.",
        "simultaneous_coverage_claimed": False,
        "candidates": summaries, "pairwise_loss_differences": differences,
        "exact_ranking_tie_draws": tie_count,
    }


def empirical_audit(inputs: dict) -> dict:
    calibration = inputs["calibration"]
    floors = calibration["objective"]["scale_floors"]
    old_scales = calibration["objective"]["scales"]
    periods = {}
    for period_index, (name, source_key) in enumerate((("train", "train"), ("later", "validation"))):
        part = inputs["parts"][source_key]
        usable = part.loc[part.log_return.notna()]
        returns = usable.log_return.to_numpy()
        by_length = []
        for block_length in BLOCK_LENGTHS:
            seed = EMPIRICAL_SEED_BASE + period_index * 100 + block_length
            boot = block_bootstrap_moments(
                returns, repetitions=EMPIRICAL_REPETITIONS, block_length=block_length,
                seed=seed, annualization=inputs["baseline"]["annualization"],
            )
            require(all(v == 0 for v in boot["undefined_counts"].values()), "Undefined empirical bootstrap moments; do not silently discard")
            scales = {key: max(boot["standard_errors"][key], floors[key]) for key in MOMENT_KEYS}
            boot["diagnostic_scales_same_floor_rule"] = scales
            boot["floor_active"] = {key: boot["standard_errors"][key] < floors[key] for key in MOMENT_KEYS}
            boot["diagonal_weights"] = {key: 1 / scales[key] ** 2 for key in OBJECTIVE_KEYS}
            boot["weight_ratio_to_original_train_objective"] = {
                key: (old_scales[key] / scales[key]) ** 2 for key in OBJECTIVE_KEYS
            }
            if name == "train":
                # Descriptive evaluation of the SAME saved means; no candidate
                # search, replacement or change to the frozen baseline follows.
                boot["saved_finalist_losses_with_diagnostic_weights"] = [
                    {
                        "candidate_id": item["saved"]["candidate_id"],
                        "loss": float(sum(
                            ((item["saved"]["mean_metrics"][key] - inputs["target"][key]) / scales[key]) ** 2
                            for key in OBJECTIVE_KEYS
                        )),
                    }
                    for item in inputs["checked"]
                ]
            by_length.append(boot)
        periods[name] = {
            "return_count": len(returns),
            "first_return_date": str(usable.date.iloc[0].date()),
            "last_return_date": str(usable.date.iloc[-1].date()),
            "observed_moments": return_metrics(returns, inputs["baseline"]["annualization"]),
            "previously_viewed_during_development": True,
            "used_for_original_parameter_fit": name == "train",
            "bootstrap_by_block_length": by_length,
        }
    return {
        "method": "circular_moving_block_bootstrap",
        "repetitions_per_period_and_length": EMPIRICAL_REPETITIONS,
        "block_lengths": list(BLOCK_LENGTHS), "total_bootstrap_samples": 12_000,
        "original_weights_replaced": False, "parameters_refitted": False,
        "point_estimates_depend_on_block_length": False,
        "interpretation": "Block length changes estimated uncertainty and diagnostic weights, not the observed point moments. Later-period weights are descriptive only and never enter calibration.",
        "periods": periods,
    }


def audit(root: Path) -> dict:
    inputs = load_inputs(root)
    print("Provenance verified; starting fixed 20000-draw independent finalist bootstrap.", flush=True)
    monte_carlo = bootstrap_finalists(inputs["checked"], inputs["target"], inputs["scales"])
    print("Finalist resampling complete; starting 2 periods x 3 lengths x 2000 circular-block samples.", flush=True)
    empirical = empirical_audit(inputs)
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed_conditional_calibration_audit",
        "scope": "Post-v0.3 descriptive audit, not a new calibration or confirmatory hypothesis analysis.",
        "protocol_correction": CORRECTION,
        "input_sha256": inputs["hashes"],
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
        "data_provenance": {**inputs["observed"], "raw_sha256_matches_metadata": True, "source_url": inputs["metadata"]["source_url"], "downloaded_at_recorded": inputs["metadata"]["downloaded_at"]},
        "integrity_checks": {"baseline_matches_saved_best_config": True, "train_targets_reproduced": True, "three_saved_30_run_objectives_reproduced": True, "finalist_seed_sets_disjoint": True},
        "fixed_objective": inputs["calibration"]["objective"],
        "selected_baseline_candidate_id_unchanged": inputs["calibration"]["best_candidate_id"],
        "model_runs_added": 0, "parameters_refitted": False,
        "monte_carlo_ranking": monte_carlo, "empirical_targets": empirical,
        "limitations": [
            "Finalists and the model were selected earlier. Resampling does not repeat the search, correct winner selection, identify structural parameters or provide parameter confidence intervals.",
            "The finalist audit fixes real targets and weighting scales. It does not propagate data, weight, model, initialization or horizon uncertainty into the window-effect estimates.",
            "Three candidate ensembles have disjoint seeds. Same row numbers cannot be treated as common random numbers or paired observations.",
            "Only 30 original runs per candidate are available. 20000 resamples reduce bootstrap numerical error, not the original simulation uncertainty; percentile summaries are approximate and pointwise.",
            "The empirical circular bootstrap assumes a sufficiently stationary, weakly dependent series. Crisis regimes, tail sensitivity, circular end-to-start joins and artificial block boundaries can distort coverage, kurtosis and ACF estimates.",
            "Lengths 10, 20 and 60 are fixed sensitivity choices, not an optimized block length. ACF is attenuated at block boundaries, especially for short blocks; no bias correction is applied.",
            "Both historical periods were inspected during development. The later period is not an untouched holdout and its weights are not used to fit parameters.",
            "The original objective is diagonal and ignores covariance among moments; this audit preserves that objective rather than silently replacing it with efficient GMM weighting.",
            "Reweighted saved losses are descriptive counterfactual scores only. Original parameters, objective, baseline and H1-H3 definitions remain unchanged.",
            "Bootstrap ranking stability is not a test of market realism. Structural tail mismatch, conditional impact/option-position scales and assumptions about unconstrained capital remain unresolved.",
        ],
        "sources": SOURCES,
    }


def interval(values, digits=4):
    return f"[{values[0]:.{digits}f}; {values[-1]:.{digits}f}]"


def markdown(report: dict) -> str:
    mc = report["monte_carlo_ranking"]
    provenance = report["data_provenance"]
    lines = [
        "# Аудит калибровки v0.4",
        "",
        "Это дополнительный анализ после просмотра результатов v0.3. Он оценивает случайность уже сохранённой калибровки и чувствительность неопределённости исторических моментов. Новые параметры и рыночные траектории не вычисляются; baseline, исходный PROTOCOL.md и определения H1–H3 не меняются.",
        "",
        "## Зафиксированная поправка и воспроизводимость",
        "",
        f"[Поправка до расчёта](calibration-protocol-correction-v04.md) исправляет ошибочную предпосылку об общих seeds. Все 90 seed ID трёх финалистов различны. Поэтому целые четырёхмерные векторы моментов пересэмплируются **независимо внутри каждого кандидата**; одинаковые номера строк не создают парность. Корреляция разных моментов одного запуска сохраняется.",
        "",
        f"Фиксированный бюджет: {MC_REPETITIONS:,} пересэмплирований для ранжирования и {EMPIRICAL_REPETITIONS:,} круговых блочных выборок для каждой пары «период × длина блока»; длины 10, 20, 60. Всего 12 000 эмпирических выборок. Бюджет после просмотра результатов не расширялся. Потоки PCG64: finalist SeedSequence([{MC_SEED}, candidate_id]); эмпирические seeds = {EMPIRICAL_SEED_BASE} + 100 × индекс периода + длина блока.",
        "",
        f"SHA256 сырого CSV совпал с metadata: `{report['input_sha256']['data/raw/sp500.csv']}`. Проверены размер, {provenance['usable_price_rows']} цен, {provenance['missing_rows_removed']} пропусков, даты {provenance['first_observed_date']}–{provenance['last_observed_date']}. Лог-доходности вычисляются до разделения периодов: первая доходность 2023 года сохраняет предыдущую торговую цену 2022 года. Исходные цели, средние по 30 запускам и все три loss воспроизведены.",
        "",
        "Команда: `/opt/miniconda3/bin/python scripts/audit_calibration.py`. Полные значения, версии библиотек, seeds и хеши входов: [calibration_audit.json](../results/extension-v04/calibration_audit.json). Скрипт отказывается работать при несовпадении SHA, невалидных строках или пересечении seed-наборов.",
        "",
        "## Monte Carlo-неопределённость сохранённого ранжирования",
        "",
        "Для каждого пересэмплирования вычисляется loss **среднего вектора моментов**, а не среднее индивидуальных loss. Цели и масштабы строго прежние: сумма квадратов стандартизованных отклонений волатильности, эксцесса и ACF(|r|). ACF(r) сохраняется только как диагностика. Ни исторические цели, ни параметры здесь не пересэмплируются.",
        "",
        "| Кандидат | κ | β | σ_N | Исходный loss | 2,5–97,5% bootstrap loss | Частота минимального loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for item in mc["candidates"]:
        p = item["parameters"]
        lines.append(f"| {item['candidate_id']} | {p['kappa']:.6f} | {p['beta']:.6f} | {p['noise_sigma']:.6f} | {item['observed_loss']:.4f} | {interval(item['bootstrap_loss_percentiles_2_5_50_97_5'])} | {100 * item['rank_frequencies'][0]:.2f}% |")
    lines += [
        "",
        "| Разность loss | Исходная | 2,5–97,5% bootstrap разности | Доля разностей < 0 |",
        "|---|---:|---:|---:|",
    ]
    for item in mc["pairwise_loss_differences"]:
        lines.append(f"| {item['left_candidate_id']} − {item['right_candidate_id']} | {item['observed_difference']:.4f} | {interval(item['bootstrap_difference_percentiles_2_5_50_97_5'])} | {100 * item['frequency_left_loss_lower']:.2f}% |")
    covers_zero = sum(item["bootstrap_difference_percentiles_2_5_50_97_5"][0] <= 0 <= item["bootstrap_difference_percentiles_2_5_50_97_5"][-1] for item in mc["pairwise_loss_differences"])
    lines += [
        "",
        f"Ноль попадает в {covers_zero} из 3 интервалов разностей. Частоты — условная устойчивость ранжирования **только этих трёх ранее отобранных кандидатов**; это не вероятность истинности модели, не p-value и не доверительная область параметров. Численная MC SE частоты при 20 000 выборках не превышает {100 * np.sqrt(.25 / MC_REPETITIONS):.3f} процентного пункта; она не отражает неопределённость исходных 30 запусков.",
        "",
        "Отбор финалистов и победителя не повторяется. Поэтому этот bootstrap не устраняет winner selection и не измеряет неопределённость всего поиска. Кандидат 50 остаётся исходной базой; альтернативы используются только в отдельно заявленной проверке чувствительности оконного эффекта.",
        "",
        "## Эмпирические моменты: чувствительность к длине блока",
        "",
        "Круговые блоки имеют равновероятные стартовые позиции; после последней доходности идёт первая, блоки конкатенируются и обрезаются до исходной длины ряда. Точечные эмпирические моменты не меняются с длиной блока. Меняются bootstrap SE, percentile-интервалы и диагностические веса 1/max(SE, floor)². Никакая длина блока не выбирается по удобству результата.",
    ]
    for name, title in (("train", "2017–2022: исходная калибровочная выборка"), ("later", "2023–2025: ранее просмотренный другой период")):
        period = report["empirical_targets"]["periods"][name]
        lines += ["", f"### {title}", "", f"{period['return_count']} доходностей, {period['first_return_date']}–{period['last_return_date']}.", "", "| Момент | Наблюдаемый | Блок | Bootstrap SE | 95% percentile-интервал | Вес / исходный вес |", "|---|---:|---:|---:|---:|---:|"]
        for key in MOMENT_KEYS:
            for block in period["bootstrap_by_block_length"]:
                ratio = block["weight_ratio_to_original_train_objective"].get(key)
                ratio_text = "—" if ratio is None else f"{ratio:.3f}"
                lines.append(f"| {LABELS[key]} | {period['observed_moments'][key]:.4f} | {block['block_length']} | {block['standard_errors'][key]:.4f} | {interval(block['intervals'][key])} | {ratio_text} |")
    train = report["empirical_targets"]["periods"]["train"]
    active = [(name, block["block_length"], key) for name, period in report["empirical_targets"]["periods"].items() for block in period["bootstrap_by_block_length"] for key, flag in block["floor_active"].items() if flag]
    short_block = next(item for item in train["bootstrap_by_block_length"] if item["block_length"] == 10)
    short_acf_upper = short_block["intervals"]["abs_acf_1_5"][1]
    train_acf = train["observed_moments"]["abs_acf_1_5"]
    if short_acf_upper < train_acf:
        lines += [
            "",
            f"Конкретный признак чувствительности: при блоке 10 верхний bootstrap-квантиль train ACF(|r|) равен {short_acf_upper:.4f}, ниже наблюдаемого {train_acf:.4f}. Это совместимо с ослаблением зависимости на стыках блоков и показывает, почему percentile-интервалы здесь нельзя считать гарантией покрытия. По этому результату не выбирается новая длина блока.",
        ]
    lines += [
        "", "### Те же финалисты при диагностических train-весах", "",
        "Это пересчёт оценки фиксированных средних, а не новый поиск и не замена baseline. Отличие от старых весов включает как смену длины блока, так и повышение числа bootstrap-выборок с 200 до 2000. Для другого периода параметры не подбирались и новые loss не оптимизировались.",
        "", "| Длина блока | Loss 50 | Loss 46 | Loss 4 |", "|---|---:|---:|---:|",
    ]
    for block in train["bootstrap_by_block_length"]:
        by_id = {item["candidate_id"]: item["loss"] for item in block["saved_finalist_losses_with_diagnostic_weights"]}
        lines.append(f"| {block['block_length']} | {by_id[50]:.4f} | {by_id[46]:.4f} | {by_id[4]:.4f} |")
    lines += [
        "",
        "Порог масштаба (floor) " + (f"сработал в следующих случаях: {active}." if active else "не сработал ни в одной из 24 оценок SE: 2 периода × 3 блока × 4 момента.") + " Это floor весов целевой функции, а не технический sigma-floor в BS-хедже; частота срабатывания последнего этим аудитом не оценивается.",
        "",
        "## Что этот аудит не устанавливает",
        "",
        "- Квантили loss и разностей — приближённые точечные описания условной MC-ошибки; одновременное покрытие и коррекция множественности не заявляются. 20 000 повторных выборок не превращают 30 исходных запусков в 20 000 независимых симуляций.",
        "- Круговой bootstrap предполагает достаточно стационарную зависимость. Кризисные режимы, редкие экстремумы, искусственные стыки блоков и соединение конца с началом могут искажать SE и покрытие. Короткие блоки ослабляют наблюдаемую ACF на стыках; коррекция такого смещения не выполнялась. Длины 10/20/60 не объявляются оптимальными.",
        "- Оригинальный loss использует диагональные веса и игнорирует ковариацию разных моментов. Аудит сохраняет эту спецификацию; он не выдаётся за эффективную GMM-оценку.",
        "- Три свободных коэффициента и три целевых момента не доказывают идентифицируемость. Зафиксированные price impact и размер опционной позиции остаются условными масштабами; данные о ценах сами по себе не разделяют их действие. Доверительные интервалы для κ, β, σ_N здесь не строятся.",
        "- Инициализация, прогрев, горизонт и другие допущения требуют отдельных запусков. Эти bootstrap-расчёты не доказывают эргодичность, достаточность прогрева или устойчивость H1–H3. Обе исторические выборки уже просматривались; поздний период не является нетронутым holdout.",
        "- Тяжёлые хвосты и межпериодное несовпадение волатильности нельзя устранить увеличением числа пересэмплирований. Новая оценка весов не используется, чтобы получить желаемый знак оконного эффекта.",
        "",
        "## Методические источники",
        "",
        "- [FRED / S&P Dow Jones Indices](https://fred.stlouisfed.org/series/SP500): реальные дневные цены; индекс без дивидендов. Здесь использован сохранённый CSV, повторной загрузки не было.",
        "- [Politis и Romano (1992), авторская библиография](https://mathweb.ucsd.edu/~politis/DPpublication.html), *A Circular Block-Resampling Procedure for Stationary Data*, pp. 263–270: основание для кругового блочного пересэмплирования. Ссылка не подтверждает оптимальность выбранных нами длин блока.",
        "- [Franke и Westerhoff, открытая авторская версия](https://www.uni-bamberg.de/fileadmin/uni/fakultaeten/sowi_lehrstuehle/vwl_wirtschaftspolitik/Team/Westerhoff/Publications/2010/2010_Pbl_Franke_Westerhoff.pdf), *Estimation of a Structural Stochastic Volatility Model of Asset Pricing*: различает оценку стохастической целевой функции, весовую матрицу и проверку идентификации. Используем эту логику для разделения MC-ошибки ранжирования и неизвестности параметров; результаты статьи не переносятся на нашу модель.",
        "- [Grazzini и Richiardi, открытая версия](https://www.nuffield.ox.ac.uk/economics/Papers/2014/ABMestimation-ergodicv.18.pdf), [DOI:10.1016/j.jedc.2014.10.006](https://doi.org/10.1016/j.jedc.2014.10.006): условия оценивания эргодических ABM и роль динамики процесса. Это основание отдельно проверять начальные состояния и горизонт, а не объявлять данный bootstrap доказательством эргодичности.",
        "",
        "Аудит и текст подготовлены с помощью ИИ от OpenAI; это воспроизводимая вычислительная проверка, не независимая человеческая экспертиза.",
    ]
    return "\n".join(lines) + "\n"


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--validate-only", action="store_true", help="Check inputs and saved arithmetic; do not resample or write outputs")
    args = parser.parse_args()
    root = args.project.resolve()
    if args.validate_only:
        checked = load_inputs(root)
        print(json.dumps({"status": "inputs_verified", "distinct_finalist_seeds": 90, "raw_sha256": checked["hashes"]["data/raw/sp500.csv"]}, indent=2))
        return
    report = audit(root)
    output = root / "results/extension-v04/calibration_audit.json"
    note = root / "research/calibration-audit-v04.md"
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    rendered = markdown(report)
    atomic_write(output, payload)
    atomic_write(note, rendered)
    print(json.dumps({"status": report["status"], "output": str(output), "note": str(note), "model_runs_added": 0}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
