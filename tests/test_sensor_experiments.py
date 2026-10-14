"""Phase 2 experiment storage: layout, truth separation, reproducibility."""

import json

import pandas as pd
import pytest

from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    check_sensor_reproduction,
    load_observations,
    load_sensor_run,
    run_ground_truth_experiment,
    run_sensor_experiment,
)
from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig

SUITE = SensorSuiteConfig(
    seed=11,
    sensors=(
        SensorConfig("a", rate_hz=4.0, noise_std=(6.0, 6.0), detection_probability=0.85, false_alarms_per_scan=0.3,
                     latency_s=0.1, latency_jitter_s=0.05),
        SensorConfig("b", rate_hz=1.0, time_offset_s=0.3, noise_std=(2.0, 2.0), reported_std=(1.0, 1.0),
                     detection_probability=0.7, reports_track_ids=True),
    ),
)


@pytest.fixture
def setup(tmp_path, two_object_config):
    store = ExperimentStore(tmp_path)
    gt = run_ground_truth_experiment(two_object_config, store)
    return store, gt.record.experiment_id


def test_run_writes_observations_apart_from_answer_key(setup):
    store, gt_id = setup
    run = run_sensor_experiment(store, gt_id, SUITE)
    record = run.record
    assert record.status == RunStatus.COMPLETED, record.error
    assert record.parent_id == gt_id
    assert record.artifacts == {
        "config": "config.yaml",
        "observations": "observations/observations.csv",
        "observation_links": "truth/observation_links.csv",
        "detections": "truth/detections.csv",
    }
    directory = store.path_for(record.experiment_id)
    header = (directory / "observations" / "observations.csv").read_text(encoding="utf-8").splitlines()[0]
    assert header.split(",") == list(OBSERVATION_COLUMNS)
    assert "object_id" not in header
    stored = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    assert stored["config"]["ground_truth_experiment"] == gt_id
    assert set(stored["metrics"]["per_sensor"]) == {"a", "b"}


def test_algorithm_loader_returns_observations_only(setup):
    store, gt_id = setup
    run = run_sensor_experiment(store, gt_id, SUITE)
    observations = load_observations(store, run.record.experiment_id)
    assert list(observations.columns) == list(OBSERVATION_COLUMNS)
    assert len(observations) == len(run.simulation.observations)


def test_reload_matches_memory(setup):
    store, gt_id = setup
    run = run_sensor_experiment(store, gt_id, SUITE)
    loaded = load_sensor_run(store, run.record.experiment_id)
    numeric = ["measured_at", "delivered_at", "x", "y", "cov_xx", "cov_xy", "cov_yy"]
    pd.testing.assert_frame_equal(loaded.simulation.observations[numeric], run.simulation.observations[numeric])
    assert loaded.simulation.observations["observation_id"].tolist() == run.simulation.observations["observation_id"].tolist()
    assert loaded.simulation.config == SUITE
    assert loaded.simulation.fields_of_view == run.simulation.fields_of_view


def test_reproduction_is_byte_identical(setup):
    store, gt_id = setup
    run = run_sensor_experiment(store, gt_id, SUITE)
    check = check_sensor_reproduction(store, run.record.experiment_id)
    assert check.identical and check.config_hash_matches and check.max_abs_difference == 0.0


def test_reproduction_detects_tampering(setup):
    store, gt_id = setup
    run = run_sensor_experiment(store, gt_id, SUITE)
    path = store.path_for(run.record.experiment_id) / "observations" / "observations.csv"
    table = pd.read_csv(path)
    table.loc[0, "x"] += 1.0
    table.to_csv(path, index=False)
    assert not check_sensor_reproduction(store, run.record.experiment_id).identical


def test_same_inputs_same_hash_and_files(setup):
    store, gt_id = setup
    first = run_sensor_experiment(store, gt_id, SUITE).record
    second = run_sensor_experiment(store, gt_id, SUITE).record
    assert first.config_hash == second.config_hash
    assert store.read_text(first.experiment_id, "observations/observations.csv") == \
        store.read_text(second.experiment_id, "observations/observations.csv")


def test_requires_completed_ground_truth(setup):
    store, gt_id = setup
    with pytest.raises(FileNotFoundError):
        run_sensor_experiment(store, "20990101-000000-ground_truth-ffffff", SUITE)
    sensors = run_sensor_experiment(store, gt_id, SUITE).record.experiment_id
    with pytest.raises(ValueError, match="not completed|ground_truth"):
        run_sensor_experiment(store, sensors, SUITE)  # not a ground-truth experiment


def test_loaders_reject_wrong_phase(setup):
    store, gt_id = setup
    with pytest.raises(ValueError, match="not sensors"):
        load_observations(store, gt_id)
