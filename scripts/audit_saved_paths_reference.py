"""Replay 44 preselected saved paths with the independent scalar reference.

AI-assisted original verification, OpenAI tools, 2026-12-09.
Selection is fixed: replication e=1, rep=0, windows 10/120; all 20 robustness
scenarios at rep=0, windows 10/120; control rep=0, windows 10/120.
This is a numerical replay of existing observations, NOT additional research
runs. No production simulation, pricing, metrics, or configuration function
is invoked. The oracle uses math.erfc, absolute expiry dates and scalar orders.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# Fixed before reading results: accommodate different summation and price
# accumulation over 2500--5500 steps; report actual errors, not only pass/fail.
TOLERANCES = {
    "prices": {"rtol": 2e-10, "atol": 2e-9},
    "log_returns": {"rtol": 2e-10, "atol": 2e-11},
    "rebalance_dollars": {"rtol": 2e-9, "atol": 2e-8},
    "total_dollars": {"rtol": 2e-9, "atol": 2e-8},
    "rebalance_units": {"rtol": 2e-9, "atol": 2e-10},
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    serialized = json.dumps(value, sort_keys=True, separators=(",", ":"),
                            ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(serialized).hexdigest()


def selected_plan(design):
    """Select by design coordinates only; never inspect a metric or outcome."""
    planned = {}
    robustness_scenarios = set()
    block_counts = {"replication": 0, "robustness": 0, "control": 0}
    for group in design["groups"]:
        block = group["block"]
        if block not in block_counts or group["repetitions"] < 1:
            raise ValueError("Unexpected extension block or empty group")
        for setting in group["configurations"]:
            if setting["window"] not in (10, 120):
                continue
            if block == "replication" and setting["exposure"] != 1.0:
                continue
            if block == "robustness":
                robustness_scenarios.add(group["scenario"])
            if block == "control" and setting["exposure"] != 0.0:
                raise ValueError("Expected zero-exposure control")
            config = {**design["base_config"], **group["overrides"], **setting}
            run_id = (f"{block}-{group['scenario']}-e{setting['exposure']:.2f}"
                      f"-w{setting['window']:03d}-r0000")
            if run_id in planned:
                raise ValueError(f"Duplicate selected run: {run_id}")
            planned[run_id] = {
                "run_id": run_id, "block": block, "scenario": group["scenario"],
                "replication": 0, "seed": group["seed_base"],
                "exposure": setting["exposure"], "window": setting["window"],
                "config": config, "config_sha256": canonical(config),
            }
            block_counts[block] += 1
    if block_counts != {"replication": 2, "robustness": 40, "control": 2}:
        raise ValueError(f"Preselected design requires 2+40+2 paths: {block_counts}")
    if len(robustness_scenarios) != 20 or len(planned) != 44:
        raise ValueError("Preselected replay requires exactly twenty scenarios and 44 paths")
    return planned


def reference_saved_arrays(reference_result, cfg):
    """Build stored aggregates independently from scalar orders and events.

    This calculation does not use any saved turnover arrays, engine metrics,
    or the extension runner's metric helper.
    """
    series = reference_result["series"]
    start = cfg.burn_in
    orders = series["hedge_orders"][start:]
    events = series["option_events"][start:]
    executions = series["hedge_execution_prices"][start:]
    rebalance_units, rebalance_dollars, total_dollars = [], [], []
    # Explicit per-dealer accumulation provides a different aggregation route
    # from the runner's vectorised np.where(...).sum(axis=1).
    for day_orders, day_events, price in zip(orders, events, executions):
        units = ordinary_dollars = all_dollars = 0.0
        for quantity, event in zip(day_orders, day_events):
            magnitude = abs(float(quantity))
            all_dollars += magnitude * float(price)
            if not event:
                units += magnitude
                ordinary_dollars += magnitude * float(price)
        rebalance_units.append(units)
        rebalance_dollars.append(ordinary_dollars)
        total_dollars.append(all_dollars)
    return {
        "prices": np.asarray(series["prices"][start:], dtype=float),
        "log_returns": np.asarray(series["returns"][start:], dtype=float),
        "rebalance_dollars": np.asarray(rebalance_dollars),
        "total_dollars": np.asarray(total_dollars),
        "rebalance_units": np.asarray(rebalance_units),
    }


def compare_arrays(stored, expected):
    errors = {}
    for name, tolerance in TOLERANCES.items():
        actual = np.asarray(stored[name], dtype=float)
        target = np.asarray(expected[name], dtype=float)
        if actual.shape != target.shape or not np.isfinite(actual).all() or not np.isfinite(target).all():
            raise AssertionError(f"{name}: shape mismatch or nonfinite values")
        difference = np.abs(actual - target)
        limit = tolerance["atol"] + tolerance["rtol"] * np.abs(target)
        errors[name] = {
            "observations": int(actual.size),
            "max_absolute_error": float(difference.max(initial=0)),
            "max_error_fraction_of_tolerance": float((difference / limit).max(initial=0)),
        }
        if np.any(difference > limit):
            index = int(np.argmax(difference / limit))
            raise AssertionError(
                f"{name}: mismatch at index {index}; saved={actual[index]:.17g}, "
                f"reference={target[index]:.17g}, absolute_error={difference[index]:.6g}, "
                f"allowed={limit[index]:.6g}")
    return errors


def run_audit(out):
    report = {
        "audit_version": "0.4-scalar-saved-path-replay",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "44 fixed saved observations replayed numerically; not new independent research observations",
        "selection": "replication exposure=1 replication=0 windows10/120; all20 robustness scenarios replication=0 windows10/120; control replication=0 windows10/120",
        "planned_paths": 44, "tolerances": TOLERANCES, "paths": [], "failures": [],
    }
    try:
        manifest_path = out / "manifest.json"
        report["manifest_sha256"] = sha(manifest_path)
        specification = json.loads(manifest_path.read_text())["specification"]
        design = specification["design"]
        # Verify the locked evidence and unchanged four-file engine without
        # importing that engine or running the production simulator.
        expected_files = {
            ROOT / "configs/extension_design.json": specification["design_sha256"],
            ROOT / "research/extension-protocol-v04.md": specification["protocol_sha256"],
            ROOT / "scripts/run_extension.py": specification["runner_sha256"],
            ROOT / "results/final/analysis.json": design["previous_final_analysis_sha256"],
        }
        for path, digest in expected_files.items():
            if sha(path) != digest:
                raise ValueError(f"Locked input hash mismatch: {path}")
        current_design = json.loads((ROOT / "configs/extension_design.json").read_text())
        if canonical(current_design) != canonical(design):
            raise ValueError("Manifest design differs from the locked design file")
        engine_hashes = {name: sha(ROOT / "src/volmemory" / name)
                         for name in ("config.py", "market.py", "black_scholes.py", "metrics.py")}
        if canonical(engine_hashes) != specification["engine_sha256"]:
            raise ValueError("Frozen engine hash mismatch")
        report["engine_sha256"] = specification["engine_sha256"]
        reference_path = ROOT / "scripts/audit_engine.py"
        report["reference_implementation_sha256"] = sha(reference_path)
        report["replay_script_sha256"] = sha(__file__)
        module_spec = importlib.util.spec_from_file_location("scalar_saved_path_reference", reference_path)
        reference = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(reference)
        plan = selected_plan(design)
        csv_path = out / "runs.csv"
        report["runs_csv_sha256"] = sha(csv_path)
        rows = {}
        all_count = 0
        with csv_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                all_count += 1
                if row["run_id"] in plan:
                    if row["run_id"] in rows:
                        raise ValueError(f"Duplicate selected CSV record: {row['run_id']}")
                    rows[row["run_id"]] = row
        if all_count != specification["planned_runs"]:
            raise ValueError(f"Main experiment is not complete: {all_count}/{specification['planned_runs']} rows")
        missing = sorted(set(plan) - set(rows))
        if missing:
            raise ValueError(f"Missing preselected paths: {missing}")
    except Exception as error:
        report["failures"].append({"stage": "locked_evidence", "exception": type(error).__name__, "message": str(error)})
        report.update(status="failed", passed=False, paths_checked=0)
        return report
    for number, (run_id, task) in enumerate(plan.items(), 1):
        record = {key: value for key, value in task.items() if key != "config"}
        try:
            row = rows[run_id]
            if row["status"] != "ok":
                raise ValueError(f"Selected run failed: {row.get('error', '')}")
            for key in ("block", "scenario", "config_sha256"):
                if row[key] != str(task[key]):
                    raise ValueError(f"Selected row {key} mismatch")
            for key in ("seed", "replication", "window", "exposure"):
                if float(row[key]) != task[key]:
                    raise ValueError(f"Selected coordinate {key} mismatch")
            path_file = (out / row["trajectory_file"]).resolve()
            if out.resolve() not in path_file.parents:
                raise ValueError("Trajectory path leaves the experiment directory")
            if sha(path_file) != row["trajectory_sha256"]:
                raise ValueError("Saved NPZ hash mismatch")
            config = SimpleNamespace(**task["config"])
            # The only simulation called is the independent scalar oracle.
            replay = reference.reference_simulation(config, task["seed"])
            expected = reference_saved_arrays(replay, config)
            with np.load(path_file, allow_pickle=False) as stored:
                errors = compare_arrays(stored, expected)
            record.update(status="passed", trajectory_sha256=row["trajectory_sha256"],
                          array_errors=errors)
        except Exception as error:
            record.update(status="failed", exception=type(error).__name__, message=str(error))
            report["failures"].append({"run_id": run_id, "exception":type(error).__name__, "message":str(error)})
        report["paths"].append(record)
        if number % 4 == 0 or number == len(plan):
            print(f"Scalar replay checked {number}/{len(plan)} preselected saved paths", flush=True)
    passed = [item for item in report["paths"] if item["status"] == "passed"]
    report.update(
        passed=not report["failures"] and len(passed) == 44,
        paths_checked=len(report["paths"]), paths_passed=len(passed),
        arrays_compared=len(passed) * len(TOLERANCES),
        individual_values_compared=sum(value["observations"] for item in passed
                                       for value in item["array_errors"].values()),
        max_absolute_errors={name:max((item["array_errors"][name]["max_absolute_error"]
                                      for item in passed), default=None) for name in TOLERANCES},
    )
    report["status"] = "passed" if report["passed"] else "failed"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/extension-v04")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report_path = args.report or args.out / "reference_path_audit.json"
    report = run_audit(args.out)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"status":report["status"],"paths_checked":report["paths_checked"],
                      "failures":report["failures"],"report":str(report_path)}, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
