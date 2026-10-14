"""Phase 3 experiments: storage, reproducibility, and the run-time truth boundary."""

import pandas as pd
import pytest

import sensor_fusion_lab.experiments.tracking_runs as tracking_runs
from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    check_tracking_reproduction,
    load_tracking_run,
    run_ground_truth_experiment,
    run_sensor_experiment,
    run_tracking_experiment,
)
from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig
from sensor_fusion_lab.tracking import TrackerConfig

SUITE = SensorSuiteConfig(5, (SensorConfig("a", rate_hz=2.0, noise_std=(4.0, 4.0), detection_probability=0.9,
                                           false_alarms_per_scan=0.3),
                              SensorConfig("b", rate_hz=1.0, noise_std=(2.0, 2.0))))


@pytest.fixture
def setup(tmp_path, two_object_config):
    store = ExperimentStore(tmp_path)
    gt = run_ground_truth_experiment(two_object_config, store).record.experiment_id
    sensors = run_sensor_experiment(store, gt, SUITE).record.experiment_id
    return store, sensors


def test_run_and_artifacts(setup):
    store, sensors = setup
    run = run_tracking_experiment(store, sensors, "a", TrackerConfig(gate_distance_m=25.0))
    record = run.record
    assert record.status == RunStatus.COMPLETED, record.error
    assert record.parent_id == sensors
    assert set(record.artifacts) == {"config", "track_states", "track_events", "decisions", "matches",
                                     "per_object", "per_track"}
    assert record.artifacts["track_states"].startswith("tracks/")
    assert record.artifacts["matches"].startswith("evaluation/")
    assert record.metrics["tracks_confirmed"] >= 2
    assert record.metrics["position_rmse_m"] < record.metrics["measurement_rmse_m"]


def test_tracker_receives_observations_only(setup, monkeypatch):
    store, sensors = setup
    seen = {}
    real = tracking_runs.run_tracker

    def spy(observations, config):
        seen["columns"] = list(observations.columns)
        seen["sensors"] = set(observations["sensor_id"])
        return real(observations, config)

    monkeypatch.setattr(tracking_runs, "run_tracker", spy)
    run_tracking_experiment(store, sensors, "b", TrackerConfig())
    assert seen["columns"] == list(OBSERVATION_COLUMNS)
    assert seen["sensors"] == {"b"}


def test_reload_and_reproduce(setup):
    store, sensors = setup
    run = run_tracking_experiment(store, sensors, "a", TrackerConfig())
    loaded = load_tracking_run(store, run.record.experiment_id)
    pd.testing.assert_frame_equal(loaded.tracking.states[["t", "x", "y"]], run.tracking.states[["t", "x", "y"]])
    assert loaded.tracking.config == run.tracking.config
    check = check_tracking_reproduction(store, run.record.experiment_id)
    assert check.identical and check.config_hash_matches and check.max_abs_difference == 0.0


def test_invalid_inputs(setup):
    store, sensors = setup
    with pytest.raises(ValueError, match="not part of"):
        run_tracking_experiment(store, sensors, "zzz", TrackerConfig())
    gt_id = store.load_record(sensors).parent_id
    with pytest.raises(ValueError, match="not a completed sensor experiment"):
        run_tracking_experiment(store, gt_id, "a", TrackerConfig())
