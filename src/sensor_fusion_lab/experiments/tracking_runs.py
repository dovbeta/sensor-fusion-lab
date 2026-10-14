"""Phase 3 experiment runner: track one sensor's observations, then evaluate.

The data flow enforces the truth boundary at run time:

* the tracker receives ``load_observations(...)`` - the algorithm-facing
  loader that cannot return the answer key;
* only afterwards does the evaluator load ground truth and the answer key.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from sensor_fusion_lab import __version__
from sensor_fusion_lab.evaluation.tracking import TrackingEvaluation, evaluate_tracking
from sensor_fusion_lab.experiments.ground_truth_runs import ReproductionCheck
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.sensor_runs import SensorRun, load_observations, load_sensor_run
from sensor_fusion_lab.experiments.store import ExperimentStore, table_to_csv
from sensor_fusion_lab.tracking.tracker import TrackerConfig, TrackingResult, run_tracker

PHASE = "tracking"
ALGORITHM = {
    "name": "single_sensor_cv_kalman_v1",
    "motion_model": "constant velocity, white-noise acceleration (q)",
    "lifecycle": "tentative -> confirmed after confirm_hits updates; delete after timeout without update",
    "package_version": __version__,
}
STATES_FILE = "tracks/track_states.csv"
EVENTS_FILE = "tracks/track_events.csv"
DECISIONS_FILE = "tracks/decisions.csv"
MATCHES_FILE = "evaluation/matches.csv"
PER_OBJECT_FILE = "evaluation/per_object.csv"
PER_TRACK_FILE = "evaluation/per_track.csv"
DEFAULT_MATCH_DISTANCE_M = 25.0


def describe_association(tracker: TrackerConfig) -> str:
    gate = (f"Euclidean gate {tracker.gate_distance_m:g} m" if tracker.gating == "euclidean"
            else f"Mahalanobis gate P_G = {tracker.gate_probability:g}")
    return f"{tracker.assignment} assignment, {gate}, cost {tracker.cost}"


@dataclass(frozen=True, slots=True)
class TrackingRun:
    record: ExperimentRecord
    tracking: TrackingResult | None
    evaluation: TrackingEvaluation | None
    sensor_run: SensorRun | None


def _config(sensor_record: ExperimentRecord, sensor_id: str, tracker: TrackerConfig, match_distance_m: float) -> dict:
    return {
        "sensor_experiment": sensor_record.experiment_id,
        "sensor_experiment_config_hash": sensor_record.config_hash,
        "sensor_id": sensor_id,
        "tracker": tracker.to_dict(),
        "evaluation": {"match_distance_m": float(match_distance_m)},
    }


def _track_and_evaluate(store, sensor_experiment_id, sensor_id, tracker, match_distance_m):
    # 1. Algorithm side: observations only.
    observations = load_observations(store, sensor_experiment_id)
    mine = observations[observations["sensor_id"] == sensor_id]
    tracking = run_tracker(mine, tracker)
    # 2. Evaluation side: now (and only now) load the answer key.
    sensor_run = load_sensor_run(store, sensor_experiment_id)
    links = sensor_run.simulation.truth_links
    true_detections = links[(links["sensor_id"] == sensor_id) & ~links["is_false_alarm"].astype(bool)]
    evaluation = evaluate_tracking(
        tracking.states, sensor_run.ground_truth, match_distance_m=match_distance_m,
        field_of_view=sensor_run.simulation.fields_of_view[sensor_id], measurement_errors=true_detections,
    )
    return tracking, evaluation, sensor_run


def run_tracking_experiment(
    store: ExperimentStore,
    sensor_experiment_id: str,
    sensor_id: str,
    tracker: TrackerConfig,
    match_distance_m: float = DEFAULT_MATCH_DISTANCE_M,
) -> TrackingRun:
    sensor_record = store.load_record(sensor_experiment_id)
    if sensor_record.phase != "sensors" or sensor_record.status != RunStatus.COMPLETED:
        raise ValueError(f"{sensor_experiment_id} is not a completed sensor experiment")
    known = [s["id"] for s in sensor_record.config["sensors"]]
    if sensor_id not in known:
        raise ValueError(f"sensor {sensor_id!r} is not part of {sensor_experiment_id} (has {known})")
    tracker.validate()
    config = _config(sensor_record, sensor_id, tracker, match_distance_m)
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE),
        phase=PHASE,
        name=f"{sensor_record.name} / track {sensor_id}",
        seed=sensor_record.seed,
        config=config,
        config_hash=config_hash(config),
        algorithm={**ALGORITHM, "association": describe_association(tracker)},
        status=RunStatus.RUNNING,
        parent_id=sensor_experiment_id,
    )
    store.save_record(record)
    started = time.perf_counter()
    tracking = evaluation = sensor_run = None
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, config)
        tracking, evaluation, sensor_run = _track_and_evaluate(
            store, sensor_experiment_id, sensor_id, tracker, match_distance_m
        )
        eid = record.experiment_id
        record.artifacts["track_states"] = store.save_table(eid, STATES_FILE, tracking.states)
        record.artifacts["track_events"] = store.save_table(eid, EVENTS_FILE, tracking.events)
        record.artifacts["decisions"] = store.save_table(eid, DECISIONS_FILE, tracking.decisions)
        record.artifacts["matches"] = store.save_table(eid, MATCHES_FILE, evaluation.matches)
        record.artifacts["per_object"] = store.save_table(eid, PER_OBJECT_FILE, evaluation.per_object)
        record.artifacts["per_track"] = store.save_table(eid, PER_TRACK_FILE, evaluation.per_track)
        record.metrics = {key: (None if isinstance(v, float) and np.isnan(v) else v)
                          for key, v in evaluation.metrics.items()}
        record.status = RunStatus.COMPLETED
    except Exception as exc:
        tracking = evaluation = None
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 4)
    store.save_record(record)
    return TrackingRun(record=record, tracking=tracking, evaluation=evaluation, sensor_run=sensor_run)


def _completed(store: ExperimentStore, experiment_id: str) -> ExperimentRecord:
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    return record


def load_tracking_run(store: ExperimentStore, experiment_id: str) -> TrackingRun:
    record = _completed(store, experiment_id)
    load = lambda name: store.load_table(experiment_id, record.artifacts[name])  # noqa: E731
    tracker = TrackerConfig.from_dict(record.config["tracker"])
    states = load("track_states").astype({"updated": bool})
    tracking = TrackingResult(config=tracker, states=states, events=load("track_events"), decisions=load("decisions"))
    per_track = load("per_track")
    evaluation = TrackingEvaluation(
        matches=load("matches"), per_object=load("per_object"),
        per_track=per_track.astype({"is_false_track": bool}) if len(per_track) else per_track,
        metrics=record.metrics,
    )
    return TrackingRun(record=record, tracking=tracking, evaluation=evaluation,
                       sensor_run=load_sensor_run(store, record.parent_id))


def check_tracking_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    """Re-run tracker and evaluation from the stored config; compare files."""
    record = _completed(store, experiment_id)
    cfg = record.config
    tracking, evaluation, _ = _track_and_evaluate(
        store, cfg["sensor_experiment"], cfg["sensor_id"], TrackerConfig.from_dict(cfg["tracker"]),
        cfg["evaluation"]["match_distance_m"],
    )
    pairs = [
        (tracking.states, "track_states"), (tracking.events, "track_events"), (tracking.decisions, "decisions"),
        (evaluation.matches, "matches"), (evaluation.per_object, "per_object"), (evaluation.per_track, "per_track"),
    ]
    identical = all(table_to_csv(table) == store.read_text(experiment_id, record.artifacts[name]) for table, name in pairs)
    stored = store.load_table(experiment_id, record.artifacts["track_states"])
    numeric = ["t", "x", "y", "vx", "vy"]
    max_diff = (
        float(np.max(np.abs(stored[numeric].to_numpy(float) - tracking.states[numeric].to_numpy(float)), initial=0.0))
        if stored.shape == tracking.states.shape else float("inf")
    )
    # Integrity of the stored inputs: the stored config still hashes to the
    # recorded value, and the parent experiment is unchanged. (Rebuilding the
    # config from today's dataclass would add parameters introduced later with
    # default values, and change the hash without changing behaviour.)
    sensor_record = store.load_record(cfg["sensor_experiment"])
    hash_ok = (config_hash(cfg) == record.config_hash
               and sensor_record.config_hash == cfg["sensor_experiment_config_hash"])
    return ReproductionCheck(identical=identical, config_hash_matches=hash_ok,
                             max_abs_difference=max_diff)
