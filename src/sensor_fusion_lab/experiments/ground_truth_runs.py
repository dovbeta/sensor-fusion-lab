"""Phase 1 experiment runner: simulate ground truth and record everything."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensor_fusion_lab import __version__
from sensor_fusion_lab.experiments.record import ExperimentRecord, RunStatus, config_hash, new_experiment_id
from sensor_fusion_lab.experiments.store import GROUND_TRUTH_FILE, ExperimentStore
from sensor_fusion_lab.simulation.config import ScenarioConfig, scenario_from_dict, scenario_to_dict
from sensor_fusion_lab.simulation.ground_truth import GroundTruth, simulate_ground_truth
from sensor_fusion_lab.simulation.summary import scenario_metrics

PHASE = "ground_truth"
ALGORITHM = {
    "name": "closed_form_piecewise_constant_acceleration",
    "package_version": __version__,
}


@dataclass(frozen=True, slots=True)
class GroundTruthRun:
    record: ExperimentRecord
    ground_truth: GroundTruth | None


def run_ground_truth_experiment(config: ScenarioConfig, store: ExperimentStore) -> GroundTruthRun:
    """Simulate ``config``, save artifacts and a record. Never raises for
    simulation errors: a failed run is recorded with status ``failed``."""
    config_dict = scenario_to_dict(config)
    record = ExperimentRecord(
        experiment_id=new_experiment_id(PHASE),
        phase=PHASE,
        name=config.name,
        seed=config.seed,
        config=config_dict,
        config_hash=config_hash(config_dict),
        algorithm=dict(ALGORITHM),
        status=RunStatus.RUNNING,
    )
    store.save_record(record)
    started = time.perf_counter()
    try:
        record.artifacts["config"] = store.save_config(record.experiment_id, config_dict)
        gt = simulate_ground_truth(config)
        record.artifacts["ground_truth"] = store.save_table(record.experiment_id, GROUND_TRUTH_FILE, gt.states)
        record.metrics = scenario_metrics(gt)
        record.status = RunStatus.COMPLETED
    except Exception as exc:  # recorded, then surfaced to the caller via status
        gt = None
        record.status = RunStatus.FAILED
        record.error = f"{type(exc).__name__}: {exc}"
    record.runtime_s = round(time.perf_counter() - started, 4)
    store.save_record(record)
    return GroundTruthRun(record=record, ground_truth=gt)


def load_ground_truth(store: ExperimentStore, experiment_id: str) -> GroundTruth:
    """Rebuild a ``GroundTruth`` from stored artifacts (no re-simulation)."""
    record = store.load_record(experiment_id)
    if record.phase != PHASE:
        raise ValueError(f"experiment {experiment_id} is a {record.phase} experiment, not {PHASE}")
    if record.status != RunStatus.COMPLETED:
        raise ValueError(f"experiment {experiment_id} is {record.status}, not completed")
    config = scenario_from_dict(record.config)
    states = store.load_table(experiment_id, record.artifacts["ground_truth"])
    return GroundTruth(config=config, states=states)


@dataclass(frozen=True, slots=True)
class ReproductionCheck:
    identical: bool
    config_hash_matches: bool
    max_abs_difference: float


def check_reproduction(store: ExperimentStore, experiment_id: str) -> ReproductionCheck:
    """Re-run a stored experiment from its saved config and compare outputs."""
    stored = load_ground_truth(store, experiment_id)
    record = store.load_record(experiment_id)
    rerun = simulate_ground_truth(scenario_from_dict(record.config))
    numeric = ["t", "x", "y", "vx", "vy", "ax", "ay"]
    same_shape = stored.states.shape == rerun.states.shape and (
        stored.states[["object_id", "step"]].equals(rerun.states[["object_id", "step"]])
    )
    max_diff = (
        float(np.max(np.abs(stored.states[numeric].to_numpy() - rerun.states[numeric].to_numpy())))
        if same_shape
        else float("inf")
    )
    return ReproductionCheck(
        identical=same_shape and bool(
            pd.DataFrame(stored.states[numeric]).equals(pd.DataFrame(rerun.states[numeric]))
        ),
        config_hash_matches=config_hash(scenario_to_dict(rerun.config)) == record.config_hash,
        max_abs_difference=max_diff,
    )
