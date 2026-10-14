"""Phase 2 experiment runner: simulate sensors over a stored ground truth.

A sensor experiment always refers to a completed ground-truth experiment
(``parent_id``). Its configuration records that experiment's ID and config
hash, so it can be reproduced exactly from the stored files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensor_fusion_lab import __version__
from sensor_fusion_lab.experiments.ground_truth_runs import ReproductionCheck, load_ground_truth
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.store import (
    DETECTIONS_FILE,
    OBSERVATION_LINKS_FILE,
    OBSERVATIONS_FILE,
    ExperimentStore,
    table_to_csv,
)
from sensor_fusion_lab.sensors.config import SensorSuiteConfig, suite_from_dict, suite_to_dict
from sensor_fusion_lab.sensors.simulate import SensorSimulation, simulate_sensors
from sensor_fusion_lab.sensors.statistics import suite_metrics
from sensor_fusion_lab.simulation.ground_truth import GroundTruth

PHASE = "sensors"
ALGORITHM = {
    "name": "cartesian_position_sensor_v1",
    "measurement_model": "z = p_true + N(0, diag(noise_std^2)); R = diag(reported_std^2)",
    "package_version": __version__,
}


@dataclass(frozen=True, slots=True)
class SensorRun:
    record: ExperimentRecord
    simulation: SensorSimulation | None
    ground_truth: GroundTruth | None


def _experiment_config(ground_truth_record: ExperimentRecord, suite: SensorSuiteConfig) -> dict:
    return {
        "ground_truth_experiment": ground_truth_record.experiment_id,
        "ground_truth_config_hash": ground_truth_record.config_hash,
        **suite_to_dict(suite),
    }


def run_sensor_experiment(store: ExperimentStore, ground_truth_id: str, suite: SensorSuiteConfig) -> SensorRun:
    """Simulate ``suite`` over the stored ground truth ``ground_truth_id``.

    Raises if the ground-truth experiment is missing or incomplete (a
    precondition, nothing is recorded). Failures during simulation are
    recorded with status ``failed``.
    """
    gt_record = store.load_record(ground_truth_id)
    gt = load_ground_truth(store, ground_truth_id)
    config = _experiment_config(gt_record, suite)
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE),
        phase=PHASE,
        name=f"{gt_record.name} / sensors",
        seed=suite.seed,
        config=config,
        config_hash=config_hash(config),
        algorithm=dict(ALGORITHM),
        status=RunStatus.RUNNING,
        parent_id=ground_truth_id,
    )
    store.save_record(record)
    started = time.perf_counter()
    sim = None
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, config)
        sim = simulate_sensors(gt, suite)
        record.artifacts["observations"] = store.save_table(record.experiment_id, OBSERVATIONS_FILE, sim.observations)
        record.artifacts["observation_links"] = store.save_table(
            record.experiment_id, OBSERVATION_LINKS_FILE, sim.truth_links
        )
        record.artifacts["detections"] = store.save_table(record.experiment_id, DETECTIONS_FILE, sim.detections)
        record.metrics = suite_metrics(sim, gt.config.duration_s)
        record.status = RunStatus.COMPLETED
    except Exception as exc:  # recorded, surfaced via status
        sim = None
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 4)
    store.save_record(record)
    return SensorRun(record=record, simulation=sim, ground_truth=gt)


def _completed(store: ExperimentStore, experiment_id: str) -> ExperimentRecord:
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    return record


def load_observations(store: ExperimentStore, experiment_id: str) -> pd.DataFrame:
    """Algorithm-facing loader: observations only, no answer key."""
    record = _completed(store, experiment_id)
    return store.load_table(experiment_id, record.artifacts["observations"])


def load_sensor_run(store: ExperimentStore, experiment_id: str) -> SensorRun:
    """Evaluator/UI loader: observations plus the answer key and ground truth."""
    record = _completed(store, experiment_id)
    suite = suite_from_dict(record.config)
    sim = SensorSimulation(
        config=suite,
        observations=store.load_table(experiment_id, record.artifacts["observations"]),
        truth_links=store.load_table(experiment_id, record.artifacts["observation_links"]),
        detections=store.load_table(experiment_id, record.artifacts["detections"]),
        fields_of_view={k: tuple(v) for k, v in record.metrics["fields_of_view"].items()},
    )
    return SensorRun(record=record, simulation=sim, ground_truth=load_ground_truth(store, record.parent_id))


def check_sensor_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    """Re-simulate from the stored config and the stored ground truth and
    compare the files byte for byte."""
    record = _completed(store, experiment_id)
    gt_record = store.load_record(record.parent_id)
    rerun = simulate_sensors(load_ground_truth(store, record.parent_id), suite_from_dict(record.config))
    pairs = [
        (rerun.observations, record.artifacts["observations"]),
        (rerun.truth_links, record.artifacts["observation_links"]),
        (rerun.detections, record.artifacts["detections"]),
    ]
    identical = all(table_to_csv(table) == store.read_text(experiment_id, path) for table, path in pairs)
    stored = store.load_table(experiment_id, record.artifacts["observations"])
    if stored.shape == rerun.observations.shape:
        numeric = ["measured_at", "delivered_at", "x", "y", "cov_xx", "cov_xy", "cov_yy"]
        max_diff = float(np.max(np.abs(stored[numeric].to_numpy(float) - rerun.observations[numeric].to_numpy(float)), initial=0.0))
    else:
        max_diff = float("inf")
    rerun_hash = config_hash(_experiment_config(gt_record, rerun.config))
    return ReproductionCheck(
        identical=identical,
        config_hash_matches=rerun_hash == record.config_hash and gt_record.config_hash == record.config["ground_truth_config_hash"],
        max_abs_difference=max_diff,
    )
