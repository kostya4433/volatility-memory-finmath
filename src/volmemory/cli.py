"""Reproducible project commands. Original code assisted by OpenAI tools, 2026-12-08."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .config import MarketConfig
from .data import fetch_sp500, read_sp500, split_sp500
from .metrics import return_metrics, block_bootstrap_moments
from .market import run_simulation
from .calibration import run_calibration, assess_stylized_fact_gate
from .experiments import run_study, canonical_hash, file_hash
from .statistics import analyze_study, json_safe

ROOT = Path(__file__).resolve().parents[2]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_config(path=None):
    return MarketConfig() if path is None else MarketConfig.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def read_periods(path):
    return split_sp500(read_sp500(path))


def data_summary(args):
    from .reporting import plot_data
    frame = read_sp500(args.data)
    periods = split_sp500(frame)
    result = {"source": "https://fred.stlouisfed.org/series/SP500", "data_sha256": file_hash(args.data), "cleaning": frame.attrs, "periods": {}}
    for name, part in periods.items():
        values = part.log_return.dropna().to_numpy()
        result["periods"][name] = {"start": str(part.date.min().date()), "end": str(part.date.max().date()), "n_returns": len(values), **block_bootstrap_moments(values, repetitions=500, seed=61001)}
    save_json(args.out / "data_summary.json", result)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out / "cleaned_prices_returns.csv", index=False)
    plot_data(frame, args.out / "sp500.png")
    return {"output": str(args.out), "periods": {name: {"n_returns": item["n_returns"], **item["moments"]} for name, item in result["periods"].items()}}


def simulate(args):
    from .reporting import plot_simulation
    config = load_config(args.config)
    changes = {key: getattr(args, key) for key in ("steps", "burn_in", "window", "exposure") if getattr(args, key) is not None}
    config = replace(config, **changes)
    result = run_simulation(config, args.seed, record_series=True)
    save_json(args.out / "config.json", config.to_dict())
    save_json(args.out / "metrics.json", {"scope": "exploratory single run, not hypothesis evidence", **result.metrics})
    save_json(args.out / "diagnostics.json", result.diagnostics)
    np.savez_compressed(args.out / "series.npz", **result.series)
    pd.DataFrame({"step": np.arange(config.steps), "price_before": result.series["prices"][:-1], "price_after": result.series["prices"][1:], "log_return": result.series["returns"], "input_sigma": result.series["estimated_volatility"]}).to_csv(args.out / "series.csv", index=False)
    plot_simulation(result.series, config.burn_in, args.out / "simulation.png", title="Exploratory simulation — not final evidence")
    return {"output": str(args.out), **result.metrics, "max_cash_error": result.diagnostics["max_abs_cash_conservation_error"]}


def calibrate(args):
    from .reporting import plot_calibration_comparison
    values = read_periods(args.data)["train"].log_return.dropna().to_numpy()
    daily_sigma = float(np.std(values, ddof=1))
    # These three empirical nuisance inputs use training observations only.
    base = replace(load_config(args.config), fundamental_drift=float(values.mean()), initial_sigma=daily_sigma * np.sqrt(252), momentum_scale=daily_sigma, window=20, exposure=1.0)
    save_json(args.out / "calibration_inputs.json", {"data_sha256": file_hash(args.data), "train": "2017–2022", "validation_used_for_fitting": False, "empirical_inputs": {"fundamental_drift": base.fundamental_drift, "initial_sigma": base.initial_sigma, "momentum_scale": base.momentum_scale}, "config_sha256": canonical_hash(base.to_dict())})
    bounds = None if args.bounds is None else json.loads(args.bounds.read_text(encoding="utf-8"))
    report = run_calibration(base, values, candidate_count=args.candidates, repetitions=args.screen_reps, finalist_count=args.finalists, finalist_repetitions=args.final_reps, seed=args.seed, output_dir=args.out, parameter_bounds=bounds)
    if report["best_config"] is not None:
        plot_calibration_comparison(report, args.out / "calibration_comparison.png")
    return {"output": str(args.out), "status": report["status"], "best_candidate_id": report["best_candidate_id"], "best_config": report["best_config"], "gate": report["stylized_fact_gate"]}


def validate(args):
    if args.reps < 1:
        raise ValueError("Validation requires at least one requested replication.")
    config = load_config(args.config)
    values = read_periods(args.data)[args.period].log_return.dropna().to_numpy()
    # Match the empirical sample length; no coefficient is re-estimated.
    validation_config = replace(config, steps=config.burn_in + len(values), window=20, exposure=1.0)
    try:
        validation_config.validate(production=True)
        production_scale_valid = True
    except ValueError:
        production_scale_valid = False
    rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for rep in range(args.reps):
        seed = args.seed + rep
        try:
            run = run_simulation(validation_config, seed)
            rows.append({"replication": rep, "seed": seed, "status": "ok", **run.metrics})
        except Exception as exc:
            rows.append({"replication": rep, "seed": seed, "status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        pd.DataFrame(rows).to_csv(args.out / "validation_runs.csv", index=False)
    uncertainty = block_bootstrap_moments(values, repetitions=500, seed=args.seed + 100000)
    good = [row for row in rows if row["status"] == "ok"]
    gate = assess_stylized_fact_gate(uncertainty["moments"], uncertainty["intervals"], good)
    gate["scope"] = f"Independent {args.period} diagnostic with matched empirical sample length; not proof of model validity"
    if len(good) != args.reps:
        gate["passed"] = False
        gate.setdefault("unresolved", []).append("Failed runs were retained; this validation cannot pass.")
    if not production_scale_valid:
        gate["passed"] = False
        gate.setdefault("unresolved", []).append("Configuration does not meet the production agent/step requirements.")
    report = {"scope": "independent baseline diagnostic; no short/long comparison", "period": args.period, "config": validation_config.to_dict(), "production_scale_valid": production_scale_valid, "gate_does_not_automatically_establish_model_validity": True, "original_config_sha256": canonical_hash(config.to_dict()), "data_sha256": file_hash(args.data), "repetitions": args.reps, "n_real_returns": len(values), "target": uncertainty, "gate": gate, "runs": rows}
    save_json(args.out / "validation_report.json", report)
    return {"output": str(args.out), "period": args.period, "gate": gate}


def study(args):
    from .reporting import plot_study
    phase = "pilot" if args.command == "pilot" else "confirmatory"
    if phase == "confirmatory" and args.reps != 50:
        raise ValueError("The current protocol prescribes 50 replications per configuration. Amend the protocol before changing this.")
    frame = run_study(load_config(args.config), args.out, repetitions=args.reps, phase=phase, protocol_path=args.protocol, confirmatory_evidence=args.evidence)
    result = analyze_study(frame, production=phase == "confirmatory", diagnostic=False, expected_repetitions=args.reps)
    save_json(args.out / "analysis.json", result)
    plot_study(frame, args.out / "study.png", title="Exploratory pilot" if phase == "pilot" else "Prespecified experiment")
    return {"output": str(args.out), "phase": phase, "runs": len(frame), "analysis_status": result["status"], "issues": result["issues"]}


def analyze(args):
    # A CSV phase label alone is not evidence that the protocol was followed.
    # Re-running `study` resumes its saved manifest and performs all gates.
    if not args.exploratory:
        raise ValueError("Standalone CSV analysis requires --exploratory. For a confirmatory re-analysis, resume `study` with the original config, output directory, protocol and evidence.")
    result = analyze_study(pd.read_csv(args.runs), production=False, diagnostic=args.allow_incomplete)
    save_json(args.out / "analysis.json", result)
    return {"output": str(args.out), "status": result["status"], "issues": result["issues"]}


def parser():
    p = argparse.ArgumentParser(description="Volatility-memory ABM: data, calibration and prespecified experiments")
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("data-summary", "fetch-data", "calibrate", "validate"):
        sub = commands.add_parser(name)
        sub.add_argument("--data", type=Path, default=ROOT / "data/raw/sp500.csv")
        if name != "fetch-data":
            sub.add_argument("--out", type=Path, default=ROOT / "results" / name)
        if name in ("calibrate", "validate"):
            sub.add_argument("--config", type=Path, required=name == "validate")
    fetch = commands.choices["fetch-data"]
    fetch.add_argument("--start", default="2017-01-01")
    fetch.add_argument("--end", default="2025-12-31")
    cal = commands.choices["calibrate"]
    cal.add_argument("--candidates", type=int, default=12)
    cal.add_argument("--screen-reps", type=int, default=3)
    cal.add_argument("--finalists", type=int, default=2)
    cal.add_argument("--final-reps", type=int, default=30)
    cal.add_argument("--seed", type=int, default=61001)
    cal.add_argument("--bounds", type=Path, help="JSON parameter bounds fixed before the calibration run")
    val = commands.choices["validate"]
    val.add_argument("--period", choices=("train", "validation"), default="validation")
    val.add_argument("--reps", type=int, default=30)
    val.add_argument("--seed", type=int, default=6200000000000000)
    sim = commands.add_parser("simulate")
    sim.add_argument("--config", type=Path)
    sim.add_argument("--seed", type=int, default=800001)
    sim.add_argument("--out", type=Path, default=ROOT / "results/smoke")
    for option in ("steps", "burn-in", "window"):
        sim.add_argument("--" + option, type=int)
    sim.add_argument("--exposure", type=float)
    for name, reps in (("pilot", 3), ("study", 50)):
        sub = commands.add_parser(name)
        sub.add_argument("--config", type=Path, required=True)
        sub.add_argument("--out", type=Path, default=ROOT / "results" / name)
        sub.add_argument("--reps", type=int, default=reps)
        sub.add_argument("--protocol", type=Path, default=ROOT / "PROTOCOL.md")
        sub.add_argument("--evidence", type=Path)
    ana = commands.add_parser("analyze")
    ana.add_argument("--runs", type=Path, required=True)
    ana.add_argument("--out", type=Path, default=ROOT / "results/analysis")
    ana.add_argument("--exploratory", action="store_true")
    ana.add_argument("--allow-incomplete", action="store_true", help="Explicit diagnostic only; cannot become confirmatory")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    dispatch = {"data-summary": data_summary, "simulate": simulate, "calibrate": calibrate, "validate": validate, "pilot": study, "study": study, "analyze": analyze, "fetch-data": lambda a: fetch_sp500(a.data, a.start, a.end)}
    try:
        answer = dispatch[args.command](args)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(json_safe(answer), ensure_ascii=False, indent=2, allow_nan=False))
    analysis_status = answer.get("analysis_status", answer.get("status"))
    if analysis_status in ("blocked", "confirmatory_incomplete"):
        return 2
    if args.command == "study" and analysis_status != "confirmatory":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
