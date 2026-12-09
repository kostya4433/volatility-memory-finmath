"""Reproducible, resumable execution of the prespecified 13 configurations.

Original project implementation, AI-assisted by OpenAI tools, 2026-12-08.
Common random numbers pair windows within an exposure level; distinct seed
ensembles keep the exposure-regression observations independent.  Failure rows
are retained.  A resumed study never silently retries an unfavorable run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping
from datetime import datetime, timezone

import pandas as pd

from .config import MarketConfig
from .market import run_simulation, SimulationError
from .statistics import CORE_METRICS, EXPOSURES, WINDOWS, json_safe

DESIGN_VERSION = "volatility-memory-raw-contrast-v1"
SCHEMA_VERSION = 1
SEED_BASE = {"pilot": 700_000, "confirmatory": 1_000_000}
SEED_STRIDE = 10_000
OPTIONAL_METRICS = ("excess_kurtosis", "abs_acf_1_5", "return_acf_1")
CSV_COLUMNS = (
    "run_id", "phase", "planned_repetitions", "replication", "seed", "exposure", "window",
    "steps", "burn_in", "n_analysis_steps", "status", "error", "elapsed_seconds",
    "config_sha256", "protocol_sha256", *CORE_METRICS, *OPTIONAL_METRICS, "metrics_json",
)


class StudyResumeError(ValueError):
    """Existing outputs belong to another or structurally damaged study."""


class ConfirmatoryGateError(ValueError):
    """Required explicit evidence is absent or not bound to the locked inputs."""


def canonical_hash(mapping: Mapping[str, Any]) -> str:
    """SHA-256 of sorted, compact, strict JSON (UTF-8, ensure_ascii=False)."""
    encoded = json.dumps(dict(mapping), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_design(repetitions: int = 50, phase: str = "pilot") -> list[dict[str, Any]]:
    """Return the locked 13-configuration study grid with deterministic seeds.

    Repetitions are numbered from zero.  Different exposures never share a
    seed; windows at the same exposure and replication deliberately do.
    Production minimum is enforced before running a confirmatory experiment.
    """
    if phase not in SEED_BASE:
        raise ValueError("phase must be 'pilot' or 'confirmatory'")
    if isinstance(repetitions, bool) or not isinstance(repetitions, int) or not 1 <= repetitions < SEED_STRIDE:
        raise ValueError(f"repetitions must be an integer in [1, {SEED_STRIDE - 1}]")
    if phase == "confirmatory" and repetitions < 30:
        raise ValueError("confirmatory runs require at least 30 replications per configuration")
    configurations = [(1.0, window) for window in WINDOWS]
    configurations += [(exposure, window) for exposure in EXPOSURES if exposure != 1.0 for window in (10, 120)]
    design = []
    for replication in range(repetitions):
        for exposure, window in configurations:
            seed = SEED_BASE[phase] + EXPOSURES.index(exposure) * SEED_STRIDE + replication
            design.append({
                "run_id": f"{phase}-e{exposure:.2f}-w{window:03d}-r{replication:04d}",
                "phase": phase, "planned_repetitions": repetitions,
                "replication": replication, "seed": seed, "exposure": exposure, "window": window,
            })
    return design


def _read_evidence(evidence: Mapping[str, Any] | str | Path | None) -> dict[str, Any] | None:
    if evidence is None:
        return None
    if isinstance(evidence, Mapping):
        return dict(evidence)
    parsed = json.loads(Path(evidence).read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ConfirmatoryGateError("confirmatory evidence must be a JSON object")
    return parsed


def validate_confirmatory_evidence(evidence: Mapping[str, Any] | None, *, config_sha256: str, protocol_sha256: str | None) -> None:
    """Require explicit external records; a flag alone does not establish truth.

    The program checks record presence and exact hashes.  It cannot verify that
    an instructor actually approved a topic or that a model passed validation.
    These records must be completed from real user/instructor evidence and real
    model-validation results, never auto-filled merely to unblock execution.
    """
    if evidence is None:
        raise ConfirmatoryGateError("confirmatory evidence is missing; pilot runs remain available")
    problems = []
    if evidence.get("teacher_approved") is not True:
        problems.append("teacher_approved must be true based on an actual approval record")
    if not isinstance(evidence.get("teacher_approval_reference"), str) or not evidence["teacher_approval_reference"].strip():
        problems.append("teacher_approval_reference must identify the actual approval record")
    if evidence.get("model_validated") is not True:
        problems.append("model_validated must be true based on completed validation")
    if not isinstance(evidence.get("model_validation_reference"), str) or not evidence["model_validation_reference"].strip():
        problems.append("model_validation_reference must identify validation results")
    if evidence.get("locked_config_sha256") != config_sha256:
        problems.append("locked_config_sha256 does not match the supplied locked configuration")
    if protocol_sha256 is None or evidence.get("protocol_sha256") != protocol_sha256:
        problems.append("protocol_sha256 does not match an existing protocol file")
    if problems:
        raise ConfirmatoryGateError("; ".join(problems))


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _engine_hash() -> str:
    """Bind resumed trajectories to the market/config implementation as well."""
    directory = Path(__file__).parent
    sources = {}
    for name in ("config.py", "market.py", "black_scholes.py", "metrics.py"):
        path = directory / name
        if path.exists():
            sources[name] = file_hash(path)
    return canonical_hash(sources)


def _config_from_input(config: MarketConfig | Mapping[str, Any]) -> MarketConfig:
    if isinstance(config, Mapping):
        return MarketConfig.from_dict(dict(config))
    if not isinstance(config, MarketConfig):
        raise TypeError("config must be a MarketConfig or mapping")
    return config


def _audit_existing_rows(frame: pd.DataFrame, design: list[dict[str, Any]], expected_protocol_hash: str | None) -> set[str]:
    if frame.empty:
        return set()
    if not set(CSV_COLUMNS).issubset(frame.columns):
        raise StudyResumeError("existing CSV does not have the required complete schema")
    if frame["run_id"].isna().any() or frame["run_id"].duplicated().any():
        raise StudyResumeError("existing CSV has missing or duplicate run identifiers")
    expected = {item["run_id"]: item for item in design}
    for row in frame.to_dict("records"):
        if row["run_id"] not in expected:
            raise StudyResumeError(f"unexpected run identifier: {row['run_id']}")
        planned = expected[row["run_id"]]
        for name in ("phase", "planned_repetitions", "replication", "seed", "window", "exposure"):
            if row[name] != planned[name]:
                raise StudyResumeError(f"existing row {row['run_id']} disagrees with the design at {name}")
        if row["status"] not in ("ok", "failed"):
            raise StudyResumeError(f"existing row {row['run_id']} has an incomplete/unknown status")
        stored_protocol = row["protocol_sha256"]
        if pd.isna(stored_protocol):
            stored_protocol = None
        if stored_protocol != expected_protocol_hash:
            raise StudyResumeError(f"existing row {row['run_id']} has a different protocol hash")
    return set(frame["run_id"].astype(str))


def run_study(config: MarketConfig | Mapping[str, Any], output_dir: str | Path, repetitions: int = 50, phase: str = "pilot", *, protocol_path: str | Path | None = None, confirmatory_evidence: Mapping[str, Any] | str | Path | None = None, resume: bool = True) -> pd.DataFrame:
    """Run, append, and flush every result; return all rows as a DataFrame.

    Output files are manifest.json and runs.csv.  A new study in an existing
    output directory is refused if its immutable specification differs.  Both
    successful and failed existing rows are retained and skipped on resume.
    No approval is inferred from a pilot.  Confirmatory runs require a locked
    protocol, explicit teacher-approval record, validated-model record and
    matching parameter hashes before the first simulation is run.
    """
    design = build_design(repetitions, phase)
    cfg = _config_from_input(config)
    cfg.validate(production=phase == "confirmatory")
    if cfg.window != 20 or cfg.exposure != 1.0:
        raise ValueError("the locked base configuration must use window=20 and exposure=1; the study grid overrides them explicitly")
    base_config = cfg.to_dict()
    base_hash = canonical_hash(base_config)
    protocol_hash = file_hash(protocol_path) if protocol_path is not None else None
    evidence = _read_evidence(confirmatory_evidence)
    if phase == "confirmatory":
        validate_confirmatory_evidence(evidence, config_sha256=base_hash, protocol_sha256=protocol_hash)
    # Validate every derived configuration, not just the baseline supplied by
    # the caller (production constraints apply to all reported configurations).
    configs: dict[tuple[float, int], tuple[MarketConfig, str]] = {}
    for item in design:
        key = (item["exposure"], item["window"])
        if key not in configs:
            values = {**base_config, "window": item["window"], "exposure": item["exposure"]}
            derived = MarketConfig.from_dict(values)
            derived.validate(production=phase == "confirmatory")
            configs[key] = (derived, canonical_hash(derived.to_dict()))
    spec = {
        "schema_version": SCHEMA_VERSION, "design_version": DESIGN_VERSION, "phase": phase,
        "repetitions": repetitions, "planned_runs": len(design), "base_config": base_config,
        "base_config_sha256": base_hash, "protocol_sha256": protocol_hash,
        "engine_sha256": _engine_hash(), "design_sha256": canonical_hash({"runs": design}),
        "confirmation_evidence_sha256": canonical_hash(evidence) if phase == "confirmatory" and evidence is not None else None,
        "seed_policy": "same seed across windows within exposure; independent seeds between exposures and replications",
    }
    out = Path(output_dir)
    manifest_path, csv_path = out / "manifest.json", out / "runs.csv"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("specification") != spec:
            raise StudyResumeError("existing manifest differs in configuration, protocol, phase, implementation or design; use a new output directory")
        if not resume:
            raise StudyResumeError("study output already exists and resume=False; no files were overwritten")
    elif csv_path.exists():
        raise StudyResumeError("runs.csv exists without a manifest; cannot establish a safe resume")
    else:
        out.mkdir(parents=True, exist_ok=True)
        manifest = {
            "specification": spec, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "interpretation": "Exploratory pilot only" if phase == "pilot" else "Confirmatory execution authorized by explicit external records; results still require statistical and scientific evaluation",
            "confirmatory_evidence": evidence if phase == "confirmatory" else None,
        }
        _atomic_json(manifest_path, manifest)
    if csv_path.exists():
        try:
            existing = pd.read_csv(csv_path)
        except Exception as exc:
            raise StudyResumeError(f"cannot read existing runs.csv: {exc}") from exc
        completed = _audit_existing_rows(existing, design, protocol_hash)
        # Verify the full derived config hash for every persisted row as well.
        for row in existing.to_dict("records"):
            expected_hash = configs[(row["exposure"], row["window"])][1]
            if row["config_sha256"] != expected_hash:
                raise StudyResumeError(f"existing run {row['run_id']} has a different derived configuration hash")
    else:
        completed = set()
    mode = "a" if csv_path.exists() else "w"
    with csv_path.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        if mode == "w":
            writer.writeheader()
            handle.flush()
            os.fsync(handle.fileno())
        for item in design:
            if item["run_id"] in completed:
                continue
            run_cfg, run_hash = configs[(item["exposure"], item["window"])]
            values = run_cfg.to_dict()
            row: dict[str, Any] = {
                **item, "steps": values["steps"], "burn_in": values["burn_in"],
                "n_analysis_steps": values["steps"] - values["burn_in"],
                "config_sha256": run_hash, "protocol_sha256": protocol_hash or "",
                "status": "failed", "error": "", "metrics_json": "{}",
            }
            started = time.perf_counter()
            try:
                simulation = run_simulation(run_cfg, item["seed"], record_series=False)
                metrics = dict(simulation.metrics)
                for metric in CORE_METRICS:
                    value = float(metrics[metric])
                    if not math.isfinite(value) or value < 0:
                        raise SimulationError(f"invalid required metric {metric}: {value!r}")
                    row[metric] = value
                for metric in OPTIONAL_METRICS:
                    value = metrics.get(metric)
                    if isinstance(value, (int, float)) and math.isfinite(float(value)):
                        row[metric] = float(value)
                row["metrics_json"] = json.dumps(json_safe(metrics), ensure_ascii=False, sort_keys=True, allow_nan=False)
                row["status"] = "ok"
            except Exception as exc:
                # Exceptions are an auditable result, never permission to drop
                # a seed and replace it by a more favorable realization.
                row["error"] = f"{type(exc).__name__}: {exc}"
                for metric in CORE_METRICS + OPTIONAL_METRICS:
                    row.pop(metric, None)
            row["elapsed_seconds"] = time.perf_counter() - started
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())
    frame = pd.read_csv(csv_path)
    frame.attrs["manifest"] = manifest
    frame.attrs["manifest_path"] = str(manifest_path)
    frame.attrs["csv_path"] = str(csv_path)
    return frame
