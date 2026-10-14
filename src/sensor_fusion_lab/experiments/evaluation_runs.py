"""Phase 6 experiment runner: a Monte Carlo study with an optional parameter sweep.

For every sweep value and every seed:

1. take the sensor suite of a Phase 2 experiment, modify it for the sweep
   value (noise scale or detection probability of the target sensors) and
   simulate it with that seed over the same ground truth;
2. run every configuration - fused and each sensor alone - through the same
   fusion engine (Phase 5 rules);
3. score each on the common time grid with the established metrics (GOSPA,
   CLEAR MOT, IDF1) and the earlier ones (RMSE, NEES, coverage, ...).

Seeds are shared across sweep values ("common random numbers", see Phase 2),
so curves over the sweep are smooth and differences between settings are not
masked by fresh noise. The ground truth stays fixed: results describe this
scenario, not scenarios in general.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from sensor_fusion_lab import __version__
from sensor_fusion_lab.evaluation.association import evaluate_association
from sensor_fusion_lab.evaluation.mot import evaluate_mot
from sensor_fusion_lab.evaluation.resample import resample_states
from sensor_fusion_lab.evaluation.statistics import METRIC_DIRECTIONS, paired_comparison, summarise
from sensor_fusion_lab.evaluation.tracking import evaluate_tracking
from sensor_fusion_lab.experiments.fusion_runs import FUSED, TrackerPolicy, configurations_for_sensors
from sensor_fusion_lab.experiments.ground_truth_runs import ReproductionCheck, load_ground_truth
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.store import ExperimentStore, table_to_csv
from sensor_fusion_lab.fusion import TimeHandling, run_fusion
from sensor_fusion_lab.rng import MAX_SEED
from sensor_fusion_lab.sensors import simulate_sensors, suite_from_dict

PHASE = "evaluation"
SWEEP_PARAMETERS = {
    "none": "no sweep (sensors as configured)",
    "noise_scale": "noise scale factor (real and reported σ × factor)",
    "detection_probability": "detection probability",
}
MAX_RUNS = 2000
RESULTS_FILE, SUMMARY_FILE, PAIRED_FILE = "results.csv", "summary.csv", "paired.csv"
ALGORITHM = {
    "name": "monte_carlo_evaluation_v1",
    "metrics": "GOSPA (p=2, alpha=2), CLEAR MOT, IDF1, RMSE, NEES, coverage, association accuracy",
    "statistics": "mean, Student-t 95% CI, paired per-seed differences vs best single sensor",
    "package_version": __version__,
}
Progress = Callable[[float, str], None]


def modified_sensors(sensors: list[dict], parameter: str, value, target: str) -> list[dict]:
    """Sensor dicts with the sweep applied to ``target`` ("all" or one sensor id)."""
    out = []
    for s in sensors:
        s = dict(s)
        if parameter != "none" and (target == "all" or s["id"] == target):
            if parameter == "noise_scale":
                s["noise_std"] = [float(v) * float(value) for v in s["noise_std"]]
                if s.get("reported_std"):
                    s["reported_std"] = [float(v) * float(value) for v in s["reported_std"]]
            elif parameter == "detection_probability":
                s["detection_probability"] = float(value)
        out.append(s)
    return out


@dataclass(frozen=True, slots=True)
class StudyRun:
    record: ExperimentRecord
    results: pd.DataFrame  # one row per (sweep value, seed, configuration)
    summary: pd.DataFrame  # mean / CI per (sweep value, configuration, metric)
    paired: pd.DataFrame  # fused vs best single per (sweep value, metric)


def validate_study(cfg: dict, sensor_record: ExperimentRecord) -> list[str]:
    p = []
    seeds = cfg["seeds"]
    if not (isinstance(seeds["count"], int) and seeds["count"] >= 1):
        p.append("number of seeds must be >= 1")
    if not (isinstance(seeds["base"], int) and 0 <= seeds["base"] and seeds["base"] + seeds["count"] <= MAX_SEED):
        p.append(f"seeds must stay in [0, {MAX_SEED}]")
    sweep = cfg["sweep"]
    if sweep["parameter"] not in SWEEP_PARAMETERS:
        p.append(f"unknown sweep parameter {sweep['parameter']!r}")
    elif sweep["parameter"] != "none":
        values = sweep["values"]
        if not values:
            p.append("give at least one sweep value")
        elif sweep["parameter"] == "noise_scale" and any(not (v > 0) for v in values):
            p.append("noise scale factors must be > 0")
        elif sweep["parameter"] == "detection_probability" and any(not 0 <= v <= 1 for v in values):
            p.append("detection probabilities must be in [0, 1]")
        ids = [s["id"] for s in sensor_record.config["sensors"]]
        if sweep["target"] != "all" and sweep["target"] not in ids:
            p.append(f"sweep target must be 'all' or one of {ids}")
    if len(sensor_record.config["sensors"]) < 2:
        p.append("a fusion study needs a sensor experiment with at least two sensors")
    n_values = 1 if sweep["parameter"] == "none" else len(sweep["values"])
    n_configs = len(sensor_record.config["sensors"]) + 1
    if seeds["count"] * n_values * n_configs > MAX_RUNS:
        p.append(f"too many runs ({seeds['count'] * n_values * n_configs}); the limit is {MAX_RUNS}")
    p += TimeHandling(**cfg["fusion"]["timing"]).problems() + TrackerPolicy(**cfg["fusion"]["tracker_policy"]).problems()
    return p


def _compute(store: ExperimentStore, cfg: dict, progress: Progress | None = None) -> pd.DataFrame:
    sensor_record = store.load_record(cfg["sensor_experiment"])
    gt = load_ground_truth(store, sensor_record.parent_id)
    base_sensors = sensor_record.config["sensors"]
    sweep = cfg["sweep"]
    values = [None] if sweep["parameter"] == "none" else list(sweep["values"])
    seeds = [cfg["seeds"]["base"] + i for i in range(cfg["seeds"]["count"])]
    ev = cfg["evaluation"]
    grid = np.arange(0.0, gt.config.duration_s + 1e-9, ev["grid_dt_s"] or gt.config.dt_s)
    fusion_cfg = {
        "adapters": [{"sensor_id": s["id"], "enabled": True, "covariance_scale": 1.0} for s in base_sensors],
        "correlated_copy_of": None, "timing": cfg["fusion"]["timing"],
        "association_variant": cfg["fusion"]["association_variant"],
        "tracker_policy": cfg["fusion"]["tracker_policy"], "compare_single_sensors": True,
    }
    rows = []
    total = len(values) * len(seeds)
    done = 0
    for value in values:
        sensors = modified_sensors(base_sensors, sweep["parameter"], value, sweep.get("target", "all"))
        configs = configurations_for_sensors(fusion_cfg, sensors)
        for seed in seeds:
            sim = simulate_sensors(gt, suite_from_dict({"seed": seed, "sensors": sensors}))
            observations = sim.observations  # algorithm-facing data only
            for name, config in configs.items():
                result = run_fusion(observations, config)
                enabled = [a.sensor_id for a in config.adapters if a.enabled]
                fovs = [sim.fields_of_view[s] for s in enabled]
                on_grid = resample_states(result.tracking.states, result.tracking.events, grid,
                                          config.tracker.process_noise_q)
                basic = evaluate_tracking(on_grid, gt, match_distance_m=ev["match_distance_m"], field_of_view=fovs)
                mot = evaluate_mot(on_grid, gt, grid, match_distance_m=ev["match_distance_m"],
                                   gospa_cutoff_m=ev["gospa_cutoff_m"], field_of_view=fovs)
                links = sim.truth_links[sim.truth_links["sensor_id"].isin(enabled)]
                assoc = evaluate_association(result.tracking.decisions, result.tracking.candidates,
                                             result.tracking.events, links)
                row = {"sweep_value": "as configured" if value is None else float(value), "seed": seed,
                       "configuration": name, **mot.metrics}
                for key in ("position_rmse_m", "velocity_rmse_mps", "mean_position_nees", "coverage", "false_tracks"):
                    row[key] = basic.metrics[key]
                row["association_accuracy"] = assoc.metrics["association_accuracy"]
                row["observations"] = len(result.stream.processed)
                row["dropped"] = len(result.stream.dropped)
                rows.append(row)
            done += 1
            if progress:
                progress(done / total, f"setting {values.index(value) + 1}/{len(values)}, seed {seed}")
    return pd.DataFrame(rows)


def _derive(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [m for m in METRIC_DIRECTIONS if m in results.columns]
    return summarise(results, metrics), paired_comparison(results, metrics, fused=FUSED)


def study_config(sensor_experiment: ExperimentRecord, *, seeds: int, base_seed: int, sweep_parameter: str = "none",
                 sweep_values: list[float] | None = None, sweep_target: str = "all",
                 timing: TimeHandling = TimeHandling(), association_variant: str = "gnn_euclidean",
                 policy: TrackerPolicy = TrackerPolicy(), match_distance_m: float = 25.0,
                 gospa_cutoff_m: float = 25.0, grid_dt_s: float | None = None) -> dict:
    return {
        "sensor_experiment": sensor_experiment.experiment_id,
        "sensor_experiment_config_hash": sensor_experiment.config_hash,
        "seeds": {"base": int(base_seed), "count": int(seeds)},
        "sweep": {"parameter": sweep_parameter,
                  "values": [] if sweep_parameter == "none" else [float(v) for v in (sweep_values or [])],
                  "target": sweep_target},
        "fusion": {"timing": timing.to_dict(), "association_variant": association_variant,
                   "tracker_policy": policy.to_dict()},
        "evaluation": {"match_distance_m": float(match_distance_m), "gospa_cutoff_m": float(gospa_cutoff_m),
                       "grid_dt_s": None if grid_dt_s is None else float(grid_dt_s)},
    }


def run_study(store: ExperimentStore, cfg: dict, progress: Progress | None = None) -> StudyRun:
    sensor_record = store.load_record(cfg["sensor_experiment"])
    if sensor_record.phase != "sensors" or sensor_record.status != RunStatus.COMPLETED:
        raise ValueError(f"{cfg['sensor_experiment']} is not a completed sensor experiment")
    problems = validate_study(cfg, sensor_record)
    if problems:
        raise ValueError("; ".join(problems))
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE), phase=PHASE, name=f"{sensor_record.name} / study",
        seed=cfg["seeds"]["base"], config=cfg, config_hash=config_hash(cfg), algorithm=dict(ALGORITHM),
        status=RunStatus.RUNNING, parent_id=cfg["sensor_experiment"],
    )
    store.save_record(record)
    started = time.perf_counter()
    results = summary = paired = pd.DataFrame()
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, cfg)
        results = _compute(store, cfg, progress)
        summary, paired = _derive(results)
        record.artifacts["results"] = store.save_table(record.experiment_id, RESULTS_FILE, results)
        record.artifacts["summary"] = store.save_table(record.experiment_id, SUMMARY_FILE, summary)
        record.artifacts["paired"] = store.save_table(record.experiment_id, PAIRED_FILE, paired)
        record.metrics = {
            "runs": int(len(results)),
            "verdicts": paired["verdict"].value_counts().to_dict() if len(paired) else {},
            "gospa_mean_m": {f"{v} / {c}": float(g["gospa_mean_m"].mean())
                             for (v, c), g in results.groupby(["sweep_value", "configuration"], sort=False)},
        }
        record.status = RunStatus.COMPLETED
    except Exception as exc:
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 3)
    store.save_record(record)
    return StudyRun(record=record, results=results, summary=summary, paired=paired)


def _completed(store: ExperimentStore, experiment_id: str) -> ExperimentRecord:
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    return record


def _restore_sweep_values(table: pd.DataFrame) -> pd.DataFrame:
    """CSV turns sweep values into text when 'as configured' is used; keep numbers numeric."""
    if "sweep_value" in table and table["sweep_value"].astype(str).ne("as configured").all():
        table = table.assign(sweep_value=pd.to_numeric(table["sweep_value"]))
    return table


def with_display_columns(study: StudyRun) -> StudyRun:
    """Studies stored before the plain-difference columns existed: recompute the
    paired table from the stored per-run results (a deterministic derivation)."""
    if "diff_mean" in study.paired.columns or study.results.empty:
        return study
    _, paired = _derive(study.results)
    return StudyRun(record=study.record, results=study.results, summary=study.summary, paired=paired)


def load_study(store: ExperimentStore, experiment_id: str) -> StudyRun:
    record = _completed(store, experiment_id)
    load = lambda name: _restore_sweep_values(store.load_table(experiment_id, record.artifacts[name]))  # noqa: E731
    return with_display_columns(StudyRun(record=record, results=load("results"), summary=load("summary"),
                                         paired=load("paired")))


def check_study_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    """Re-runs the whole study (takes as long as the original run)."""
    record = _completed(store, experiment_id)
    results = _compute(store, record.config)
    summary, paired = _derive(results)
    identical = all(table_to_csv(table) == store.read_text(experiment_id, record.artifacts[name])
                    for table, name in ((results, "results"), (summary, "summary"), (paired, "paired")))
    sensor_record = store.load_record(record.config["sensor_experiment"])
    hash_ok = config_hash(record.config) == record.config_hash and \
        sensor_record.config_hash == record.config["sensor_experiment_config_hash"]
    return ReproductionCheck(identical=identical, config_hash_matches=hash_ok,
                             max_abs_difference=0.0 if identical else math.inf)
