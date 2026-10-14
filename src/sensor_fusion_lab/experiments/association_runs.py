"""Phase 4 experiment runner: compare association variants on the same data.

One experiment = one sensor's observations, one set of shared tracker
parameters (motion model, lifecycle, gate sizes), and several association
*variants* that differ only in gating / assignment / cost. Each variant is
tracked and evaluated separately and stored under ``variants/<name>/``.
Changing one ingredient at a time shows what each one contributes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np

from sensor_fusion_lab import __version__
from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.evaluation.association import AssociationEvaluation, evaluate_association
from sensor_fusion_lab.evaluation.tracking import TrackingEvaluation, evaluate_tracking
from sensor_fusion_lab.experiments.ground_truth_runs import ReproductionCheck
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.sensor_runs import SensorRun, load_observations, load_sensor_run
from sensor_fusion_lab.experiments.store import ExperimentStore, table_to_csv
from sensor_fusion_lab.tracking.tracker import TrackerConfig, TrackingResult, run_tracker

PHASE = "association"
ALGORITHM = {
    "name": "association_variant_comparison_v1",
    "tracker": "single_sensor_cv_kalman_v1",
    "variants": {name: v.description for name, v in VARIANTS.items()},
    "package_version": __version__,
}
DEFAULT_MATCH_DISTANCE_M = 25.0

# file name -> how to get the table from a VariantResult
_TABLES = {
    "track_states.csv": lambda v: v.tracking.states,
    "track_events.csv": lambda v: v.tracking.events,
    "decisions.csv": lambda v: v.tracking.decisions,
    "candidates.csv": lambda v: v.tracking.candidates,
    "predictions.csv": lambda v: v.tracking.predictions,
    "evaluation/matches.csv": lambda v: v.tracking_eval.matches,
    "evaluation/per_object.csv": lambda v: v.tracking_eval.per_object,
    "evaluation/per_track.csv": lambda v: v.tracking_eval.per_track,
    "evaluation/association_decisions.csv": lambda v: v.association_eval.decisions,
    "evaluation/association_per_scan.csv": lambda v: v.association_eval.per_scan,
}


@dataclass(frozen=True, slots=True)
class VariantResult:
    name: str
    tracker: TrackerConfig
    tracking: TrackingResult
    tracking_eval: TrackingEvaluation
    association_eval: AssociationEvaluation

    @property
    def metrics(self) -> dict:
        merged = {**self.tracking_eval.metrics, **self.association_eval.metrics}
        return {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in merged.items()}


@dataclass(frozen=True, slots=True)
class AssociationRun:
    record: ExperimentRecord
    variants: dict[str, VariantResult]
    sensor_run: SensorRun | None

    @property
    def focus(self) -> VariantResult:
        return self.variants[self.record.config["focus_variant"]]


def variant_tracker(base: TrackerConfig, name: str) -> TrackerConfig:
    v = VARIANTS[name]
    return replace(base, gating=v.gating, assignment=v.assignment, cost=v.cost, confirmed_first=v.confirmed_first)


def _config(sensor_record, sensor_id, base: TrackerConfig, variants, focus, match_distance_m) -> dict:
    return {
        "sensor_experiment": sensor_record.experiment_id,
        "sensor_experiment_config_hash": sensor_record.config_hash,
        "sensor_id": sensor_id,
        "tracker": base.to_dict(),  # shared parameters; association fields come from each variant
        "variants": list(variants),
        "focus_variant": focus,
        "evaluation": {"match_distance_m": float(match_distance_m)},
    }


def _run_variants(store, cfg) -> tuple[dict[str, VariantResult], SensorRun]:
    sensor_id = cfg["sensor_id"]
    base = TrackerConfig.from_dict(cfg["tracker"])
    # 1. Algorithm side: observations only, every variant gets the same input.
    observations = load_observations(store, cfg["sensor_experiment"])
    mine = observations[observations["sensor_id"] == sensor_id]
    trackings = {name: (variant_tracker(base, name), run_tracker(mine, variant_tracker(base, name)))
                 for name in cfg["variants"]}
    # 2. Evaluation side.
    sensor_run = load_sensor_run(store, cfg["sensor_experiment"])
    links = sensor_run.simulation.truth_links
    links = links[links["sensor_id"] == sensor_id]
    true_detections = links[~links["is_false_alarm"].astype(bool)]
    results = {}
    for name, (tracker, tracking) in trackings.items():
        tracking_eval = evaluate_tracking(
            tracking.states, sensor_run.ground_truth, match_distance_m=cfg["evaluation"]["match_distance_m"],
            field_of_view=sensor_run.simulation.fields_of_view[sensor_id], measurement_errors=true_detections,
        )
        association_eval = evaluate_association(tracking.decisions, tracking.candidates, tracking.events, links)
        results[name] = VariantResult(name, tracker, tracking, tracking_eval, association_eval)
    return results, sensor_run


def run_association_experiment(store: ExperimentStore, sensor_experiment_id: str, sensor_id: str,
                               base: TrackerConfig, variants: list[str], focus_variant: str | None = None,
                               match_distance_m: float = DEFAULT_MATCH_DISTANCE_M) -> AssociationRun:
    sensor_record = store.load_record(sensor_experiment_id)
    if sensor_record.phase != "sensors" or sensor_record.status != RunStatus.COMPLETED:
        raise ValueError(f"{sensor_experiment_id} is not a completed sensor experiment")
    known = [s["id"] for s in sensor_record.config["sensors"]]
    if sensor_id not in known:
        raise ValueError(f"sensor {sensor_id!r} is not part of {sensor_experiment_id} (has {known})")
    unknown = [v for v in variants if v not in VARIANTS]
    if not variants or unknown:
        raise ValueError(f"choose one or more variants from {list(VARIANTS)}; unknown: {unknown}")
    variants = [v for v in VARIANTS if v in variants]  # canonical order
    focus = focus_variant if focus_variant in variants else variants[-1]
    base.validate()
    config = _config(sensor_record, sensor_id, base, variants, focus, match_distance_m)
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE), phase=PHASE,
        name=f"{sensor_record.name} / associate {sensor_id}", seed=sensor_record.seed,
        config=config, config_hash=config_hash(config), algorithm=dict(ALGORITHM),
        status=RunStatus.RUNNING, parent_id=sensor_experiment_id,
    )
    store.save_record(record)
    started = time.perf_counter()
    results, sensor_run = {}, None
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, config)
        results, sensor_run = _run_variants(store, config)
        for name, result in results.items():
            for file, getter in _TABLES.items():
                record.artifacts[f"{name}/{file}"] = store.save_table(
                    record.experiment_id, f"variants/{name}/{file}", getter(result))
        record.metrics = {"focus_variant": focus, "variants": {name: r.metrics for name, r in results.items()}}
        record.status = RunStatus.COMPLETED
    except Exception as exc:
        results = {}
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 4)
    store.save_record(record)
    return AssociationRun(record=record, variants=results, sensor_run=sensor_run)


def _completed(store: ExperimentStore, experiment_id: str) -> ExperimentRecord:
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    return record


def load_association_run(store: ExperimentStore, experiment_id: str) -> AssociationRun:
    record = _completed(store, experiment_id)
    base = TrackerConfig.from_dict(record.config["tracker"])
    sensor_run = load_sensor_run(store, record.parent_id)
    links = sensor_run.simulation.truth_links
    links = links[links["sensor_id"] == record.config["sensor_id"]]
    variants = {}
    for name in record.config["variants"]:
        load = lambda file: store.load_table(experiment_id, record.artifacts[f"{name}/{file}"])  # noqa: E731
        tracking = TrackingResult(
            config=variant_tracker(base, name), states=load("track_states.csv").astype({"updated": bool}),
            events=load("track_events.csv"), decisions=load("decisions.csv"),
            candidates=load("candidates.csv").astype({"in_gate": bool, "assigned": bool}),
            predictions=load("predictions.csv"),
        )
        per_track = load("evaluation/per_track.csv")
        tracking_eval = TrackingEvaluation(
            matches=load("evaluation/matches.csv"), per_object=load("evaluation/per_object.csv"),
            per_track=per_track.astype({"is_false_track": bool}) if len(per_track) else per_track,
            metrics=record.metrics["variants"][name],
        )
        # Recomputed (deterministic, cheap) to also get the d2 sample.
        association_eval = evaluate_association(tracking.decisions, tracking.candidates, tracking.events, links)
        variants[name] = VariantResult(name, tracking.config, tracking, tracking_eval, association_eval)
    return AssociationRun(record=record, variants=variants, sensor_run=sensor_run)


def check_association_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    record = _completed(store, experiment_id)
    cfg = record.config
    results, _ = _run_variants(store, cfg)
    identical = all(
        table_to_csv(getter(result)) == store.read_text(experiment_id, record.artifacts[f"{name}/{file}"])
        for name, result in results.items() for file, getter in _TABLES.items()
    )
    sensor_record = store.load_record(cfg["sensor_experiment"])
    hash_ok = config_hash(cfg) == record.config_hash and \
        sensor_record.config_hash == cfg["sensor_experiment_config_hash"]
    return ReproductionCheck(identical=identical, config_hash_matches=hash_ok, max_abs_difference=0.0 if identical else float("inf"))
