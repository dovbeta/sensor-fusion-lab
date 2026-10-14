"""Phase 5 experiment runner: fused tracking vs single-sensor baselines.

Configurations, all on the same sensor experiment:

* ``fused``         - every enabled sensor through one tracker;
* ``only-<sensor>`` - each enabled sensor alone (the baselines).

Fairness rules, so differences come from the data and not from tuning:

* identical association variant, motion model, lifecycle *rules* and time
  handling for every configuration;
* parameters that must depend on the sensors are derived by one fixed policy
  from *published* sensor metadata (rate, reported σ x adapter scale):
  Euclidean gate = k x the largest σ, timeouts = multiples of the longest
  sensor period;
* every configuration is scored on the same common time grid
  (``evaluation/resample.py``), not at its own update times.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from sensor_fusion_lab import __version__
from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.evaluation.association import AssociationEvaluation, evaluate_association
from sensor_fusion_lab.evaluation.resample import resample_states
from sensor_fusion_lab.evaluation.tracking import TrackingEvaluation, evaluate_tracking
from sensor_fusion_lab.experiments.ground_truth_runs import ReproductionCheck
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.sensor_runs import SensorRun, load_observations, load_sensor_run
from sensor_fusion_lab.experiments.store import ExperimentStore, table_to_csv
from sensor_fusion_lab.fusion import (
    CORRELATED_COPY_ID,
    FusionConfig,
    FusionResult,
    SensorAdapterConfig,
    Stream,
    TimeHandling,
    run_fusion,
)
from sensor_fusion_lab.tracking.tracker import TrackerConfig, TrackingResult

PHASE = "fusion"
FUSED = "fused"
ALGORITHM = {
    "name": "centralized_observation_level_fusion_v1",
    "tracker": "cv_kalman, shared across sensors",
    "evaluation": "common time grid, latest estimate predicted to each grid time",
    "package_version": __version__,
}
DEFAULT_MATCH_DISTANCE_M = 25.0


@dataclass(frozen=True, slots=True)
class TrackerPolicy:
    """How tracker parameters follow from the sensors in a configuration."""

    process_noise_q: float = 1.0
    initial_velocity_std: float = 20.0
    confirm_hits: int = 3
    gate_sigmas: float = 5.0  # Euclidean gate = gate_sigmas x largest reported σ
    min_gate_m: float = 10.0
    gate_probability: float = 0.99
    tentative_periods: float = 2.5  # timeouts in units of the longest sensor period
    confirmed_periods: float = 5.5

    def problems(self) -> list[str]:
        p = []
        for name in ("process_noise_q", "initial_velocity_std", "gate_sigmas", "min_gate_m", "tentative_periods",
                     "confirmed_periods"):
            value = getattr(self, name)
            if not (isinstance(value, (int, float)) and math.isfinite(value) and value > 0):
                p.append(f"{name} must be a positive number, got {value!r}")
        if not (isinstance(self.confirm_hits, int) and self.confirm_hits >= 1):
            p.append(f"confirm_hits must be an integer >= 1, got {self.confirm_hits!r}")
        if not 0 < self.gate_probability < 1:
            p.append(f"gate_probability must be in (0, 1), got {self.gate_probability!r}")
        return p

    def to_dict(self) -> dict:
        return {
            "process_noise_q": float(self.process_noise_q), "initial_velocity_std": float(self.initial_velocity_std),
            "confirm_hits": int(self.confirm_hits), "gate_sigmas": float(self.gate_sigmas),
            "min_gate_m": float(self.min_gate_m), "gate_probability": float(self.gate_probability),
            "tentative_periods": float(self.tentative_periods), "confirmed_periods": float(self.confirmed_periods),
        }

    def tracker_for(self, sensors: list[dict], variant: str) -> TrackerConfig:
        """``sensors``: dicts with ``rate_hz`` and effective ``sigma`` (m)."""
        period = max(1.0 / s["rate_hz"] for s in sensors)
        sigma = max(s["sigma"] for s in sensors)
        v = VARIANTS[variant]
        return TrackerConfig(
            process_noise_q=self.process_noise_q, initial_velocity_std=self.initial_velocity_std,
            confirm_hits=self.confirm_hits, gate_distance_m=max(self.min_gate_m, self.gate_sigmas * sigma),
            gate_probability=self.gate_probability, tentative_timeout_s=self.tentative_periods * period,
            confirmed_timeout_s=self.confirmed_periods * period, gating=v.gating, assignment=v.assignment,
            cost=v.cost, confirmed_first=v.confirmed_first,
        ).validate()


@dataclass(frozen=True, slots=True)
class ConfigurationResult:
    name: str
    fusion: FusionResult
    tracking_eval: TrackingEvaluation
    association_eval: AssociationEvaluation
    extra_metrics: dict

    @property
    def tracking(self) -> TrackingResult:
        return self.fusion.tracking

    @property
    def metrics(self) -> dict:
        merged = {**self.tracking_eval.metrics, **self.association_eval.metrics, **self.extra_metrics}
        return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in merged.items()}


@dataclass(frozen=True, slots=True)
class FusionRun:
    record: ExperimentRecord
    configurations: dict[str, ConfigurationResult]
    sensor_run: SensorRun | None


_TABLES = {
    "track_states.csv": lambda c: c.tracking.states,
    "track_events.csv": lambda c: c.tracking.events,
    "decisions.csv": lambda c: c.tracking.decisions,
    "candidates.csv": lambda c: c.tracking.candidates,
    "stream.csv": lambda c: c.fusion.stream.processed,
    "dropped.csv": lambda c: c.fusion.stream.dropped,
    "evaluation/grid_matches.csv": lambda c: c.tracking_eval.matches,
    "evaluation/per_object.csv": lambda c: c.tracking_eval.per_object,
    "evaluation/per_track.csv": lambda c: c.tracking_eval.per_track,
    "evaluation/association_decisions.csv": lambda c: c.association_eval.decisions,
}


def _sensor_meta(sensors: list[dict], adapters: list[SensorAdapterConfig]) -> dict[str, dict]:
    """Published metadata per sensor: rate and effective reported σ."""
    scale = {a.sensor_id: a.covariance_scale for a in adapters}
    meta = {}
    for s in sensors:
        reported = s["reported_std"] or s["noise_std"]
        meta[s["id"]] = {"rate_hz": s["rate_hz"], "sigma": max(reported) * math.sqrt(scale.get(s["id"], 1.0))}
    return meta


def configurations(cfg: dict, sensor_record: ExperimentRecord) -> dict[str, FusionConfig]:
    return configurations_for_sensors(cfg, sensor_record.config["sensors"])


def configurations_for_sensors(cfg: dict, sensors: list[dict]) -> dict[str, FusionConfig]:
    """Fused + single-sensor configurations for sensor dicts (as in a sensor
    experiment's config), following ``cfg`` (adapters, timing, policy, ...)."""
    adapters = [SensorAdapterConfig(**a) for a in cfg["adapters"]]
    enabled = [a.sensor_id for a in adapters if a.enabled]
    meta = _sensor_meta(sensors, adapters)
    policy = TrackerPolicy(**cfg["tracker_policy"])
    timing = TimeHandling(**cfg["timing"])
    copy_of = cfg.get("correlated_copy_of")
    out = {}
    fused_meta = [meta[s] for s in enabled] + ([meta[copy_of]] if copy_of else [])
    out[FUSED] = FusionConfig(tuple(adapters), timing, policy.tracker_for(fused_meta, cfg["association_variant"]),
                              correlated_copy_of=copy_of)
    if cfg.get("compare_single_sensors", True):
        for sid in enabled:
            only = tuple(replace(a, enabled=a.sensor_id == sid) for a in adapters)
            out[f"only-{sid}"] = FusionConfig(only, timing, policy.tracker_for([meta[sid]], cfg["association_variant"]))
    return out


def _evaluation_links(links: pd.DataFrame, config: FusionConfig) -> pd.DataFrame:
    """Answer key for the sensors in a configuration (+ the correlated copy)."""
    mine = links[links["sensor_id"].isin([a.sensor_id for a in config.adapters if a.enabled])]
    if config.correlated_copy_of:
        copy_id = CORRELATED_COPY_ID.format(config.correlated_copy_of)
        source = links[links["sensor_id"] == config.correlated_copy_of].copy()
        source["observation_id"] = copy_id + "-" + source["observation_id"].str.rsplit("-", n=1).str[-1]
        source["sensor_id"] = copy_id
        mine = pd.concat([mine, source], ignore_index=True)
    return mine


def _run_all(store: ExperimentStore, cfg: dict) -> tuple[dict[str, ConfigurationResult], SensorRun]:
    sensor_record = store.load_record(cfg["sensor_experiment"])
    configs = configurations(cfg, sensor_record)
    # 1. Algorithm side: observations only.
    observations = load_observations(store, cfg["sensor_experiment"])
    fused = {name: run_fusion(observations, config) for name, config in configs.items()}
    # 2. Evaluation side.
    sensor_run = load_sensor_run(store, cfg["sensor_experiment"])
    gt = sensor_run.ground_truth
    grid_dt = cfg["evaluation"]["grid_dt_s"] or gt.config.dt_s
    grid = np.arange(0.0, gt.config.duration_s + 1e-9, grid_dt)
    links = sensor_run.simulation.truth_links
    results = {}
    for name, result in fused.items():
        config = configs[name]
        fovs = [sensor_run.simulation.fields_of_view[a.sensor_id] for a in config.adapters if a.enabled]
        on_grid = resample_states(result.tracking.states, result.tracking.events, grid, config.tracker.process_noise_q)
        tracking_eval = evaluate_tracking(on_grid, gt, match_distance_m=cfg["evaluation"]["match_distance_m"],
                                          field_of_view=fovs)
        association_eval = evaluate_association(result.tracking.decisions, result.tracking.candidates,
                                                result.tracking.events, _evaluation_links(links, config))
        processed = result.stream.processed
        delay = (processed["processed_at"] - processed["measured_at"]) if len(processed) else pd.Series(dtype=float)
        extra = {
            "sensors": config.sensor_ids,
            "observations_processed": int(len(processed)),
            "observations_dropped": int(len(result.stream.dropped)),
            "mean_processing_delay_s": float(delay.mean()) if len(delay) and config.timing.mode != "offline" else None,
            "tracker_gate_m": config.tracker.gate_distance_m,
            "tracker_tentative_timeout_s": config.tracker.tentative_timeout_s,
            "tracker_confirmed_timeout_s": config.tracker.confirmed_timeout_s,
        }
        results[name] = ConfigurationResult(name, result, tracking_eval, association_eval, extra)
    return results, sensor_run


def run_fusion_experiment(
    store: ExperimentStore, sensor_experiment_id: str, adapters: list[SensorAdapterConfig], *,
    timing: TimeHandling = TimeHandling(), association_variant: str = "gnn_euclidean",
    policy: TrackerPolicy = TrackerPolicy(), correlated_copy_of: str | None = None,
    compare_single_sensors: bool = True, match_distance_m: float = DEFAULT_MATCH_DISTANCE_M,
    grid_dt_s: float | None = None,
) -> FusionRun:
    sensor_record = store.load_record(sensor_experiment_id)
    if sensor_record.phase != "sensors" or sensor_record.status != RunStatus.COMPLETED:
        raise ValueError(f"{sensor_experiment_id} is not a completed sensor experiment")
    known = [s["id"] for s in sensor_record.config["sensors"]]
    problems = [p for a in adapters for p in a.problems()] + timing.problems() + policy.problems()
    if sorted(a.sensor_id for a in adapters) != sorted(known):
        problems.append(f"configure an adapter for each sensor of the experiment: {known}")
    if not any(a.enabled for a in adapters):
        problems.append("enable at least one sensor")
    if association_variant not in VARIANTS:
        problems.append(f"unknown association variant {association_variant!r}")
    if correlated_copy_of is not None and correlated_copy_of not in [a.sensor_id for a in adapters if a.enabled]:
        problems.append("the correlated copy must be of an enabled sensor")
    if problems:
        raise ValueError("; ".join(problems))
    config = {
        "sensor_experiment": sensor_experiment_id,
        "sensor_experiment_config_hash": sensor_record.config_hash,
        "adapters": [a.to_dict() for a in adapters],
        "correlated_copy_of": correlated_copy_of,
        "timing": timing.to_dict(),
        "association_variant": association_variant,
        "tracker_policy": policy.to_dict(),
        "compare_single_sensors": bool(compare_single_sensors),
        "evaluation": {"match_distance_m": float(match_distance_m),
                       "grid_dt_s": None if grid_dt_s is None else float(grid_dt_s)},
    }
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE), phase=PHASE, name=f"{sensor_record.name} / fusion",
        seed=sensor_record.seed, config=config, config_hash=config_hash(config), algorithm=dict(ALGORITHM),
        status=RunStatus.RUNNING, parent_id=sensor_experiment_id,
    )
    store.save_record(record)
    started = time.perf_counter()
    results, sensor_run = {}, None
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, config)
        results, sensor_run = _run_all(store, config)
        for name, result in results.items():
            for file, getter in _TABLES.items():
                record.artifacts[f"{name}/{file}"] = store.save_table(
                    record.experiment_id, f"configurations/{name}/{file}", getter(result))
        record.metrics = {"configurations": {name: r.metrics for name, r in results.items()}}
        record.status = RunStatus.COMPLETED
    except Exception as exc:
        results = {}
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 4)
    store.save_record(record)
    return FusionRun(record=record, configurations=results, sensor_run=sensor_run)


def _completed(store: ExperimentStore, experiment_id: str) -> ExperimentRecord:
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    return record


def load_fusion_run(store: ExperimentStore, experiment_id: str) -> FusionRun:
    """Algorithm outputs come from the stored files (what was actually
    produced); only the association verdicts are recomputed from them."""
    record = _completed(store, experiment_id)
    cfg = record.config
    configs = configurations(cfg, store.load_record(cfg["sensor_experiment"]))
    sensor_run = load_sensor_run(store, record.parent_id)
    links = sensor_run.simulation.truth_links
    results = {}
    for name, config in configs.items():
        load = lambda file: store.load_table(experiment_id, record.artifacts[f"{name}/{file}"])  # noqa: E731
        tracking = TrackingResult(
            config=config.tracker, states=load("track_states.csv").astype({"updated": bool}),
            events=load("track_events.csv"), decisions=load("decisions.csv"),
            candidates=load("candidates.csv").astype({"in_gate": bool, "assigned": bool}),
        )
        fusion = FusionResult(config=config, tracking=tracking,
                              stream=Stream(processed=load("stream.csv"), dropped=load("dropped.csv")))
        per_track = load("evaluation/per_track.csv")
        metrics = record.metrics["configurations"][name]
        tracking_eval = TrackingEvaluation(
            matches=load("evaluation/grid_matches.csv"), per_object=load("evaluation/per_object.csv"),
            per_track=per_track.astype({"is_false_track": bool}) if len(per_track) else per_track, metrics=metrics)
        association_eval = evaluate_association(tracking.decisions, tracking.candidates, tracking.events,
                                                _evaluation_links(links, config))
        extra = {k: metrics.get(k) for k in ("sensors", "observations_processed", "observations_dropped",
                                             "mean_processing_delay_s", "tracker_gate_m",
                                             "tracker_tentative_timeout_s", "tracker_confirmed_timeout_s")}
        results[name] = ConfigurationResult(name, fusion, tracking_eval, association_eval, extra)
    return FusionRun(record=record, configurations=results, sensor_run=sensor_run)


def check_fusion_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    record = _completed(store, experiment_id)
    results, _ = _run_all(store, record.config)
    identical = all(
        table_to_csv(getter(result)) == store.read_text(experiment_id, record.artifacts[f"{name}/{file}"])
        for name, result in results.items() for file, getter in _TABLES.items()
    )
    sensor_record = store.load_record(record.config["sensor_experiment"])
    hash_ok = config_hash(record.config) == record.config_hash and \
        sensor_record.config_hash == record.config["sensor_experiment_config_hash"]
    return ReproductionCheck(identical=identical, config_hash_matches=hash_ok,
                             max_abs_difference=0.0 if identical else float("inf"))


__all__ = ["FUSED", "FusionRun", "Stream", "TrackerPolicy", "check_fusion_reproduction", "load_fusion_run",
           "run_fusion_experiment"]
