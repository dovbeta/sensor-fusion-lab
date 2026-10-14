"""Phase 5 experiments: configurations, fairness policy, storage, reproducibility."""

import numpy as np
import pytest

import sensor_fusion_lab.experiments.fusion_runs as fusion_runs
from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    TrackerPolicy,
    check_fusion_reproduction,
    load_fusion_run,
    run_fusion_experiment,
    run_ground_truth_experiment,
    run_sensor_experiment,
)
from sensor_fusion_lab.fusion import SensorAdapterConfig, TimeHandling
from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig

SUITE = SensorSuiteConfig(3, (
    SensorConfig("fast", rate_hz=4.0, noise_std=(6.0, 6.0), detection_probability=0.9, false_alarms_per_scan=0.2),
    SensorConfig("slow", rate_hz=1.0, time_offset_s=0.1, noise_std=(2.0, 2.0), latency_s=0.6),
))
ADAPTERS = [SensorAdapterConfig("fast"), SensorAdapterConfig("slow")]


@pytest.fixture
def setup(tmp_path, two_object_config):
    store = ExperimentStore(tmp_path)
    gt = run_ground_truth_experiment(two_object_config, store).record.experiment_id
    return store, run_sensor_experiment(store, gt, SUITE).record.experiment_id


def test_policy_derives_parameters_from_published_metadata():
    policy = TrackerPolicy(gate_sigmas=5.0, tentative_periods=2.0, confirmed_periods=4.0)
    tracker = policy.tracker_for([{"rate_hz": 4.0, "sigma": 6.0}, {"rate_hz": 1.0, "sigma": 2.0}], "gnn_euclidean")
    assert tracker.gate_distance_m == 30.0  # 5 x largest sigma
    assert (tracker.tentative_timeout_s, tracker.confirmed_timeout_s) == (2.0, 4.0)  # x longest period (1 s)
    assert (tracker.assignment, tracker.confirmed_first) == ("optimal", True)


def test_fused_and_single_configurations(setup):
    store, sensors = setup
    run = run_fusion_experiment(store, sensors, ADAPTERS)
    assert run.record.status == RunStatus.COMPLETED, run.record.error
    assert list(run.configurations) == ["fused", "only-fast", "only-slow"]
    metrics = run.record.metrics["configurations"]
    assert metrics["fused"]["sensors"] == ["fast", "slow"]
    assert metrics["only-slow"]["tracker_gate_m"] == 10.0 and metrics["fused"]["tracker_gate_m"] == 30.0
    assert metrics["fused"]["observations_processed"] == \
        metrics["only-fast"]["observations_processed"] + metrics["only-slow"]["observations_processed"]
    # Common time grid: every configuration is scored at the scenario's grid times.
    grid = set(np.round(run.sensor_run.ground_truth.times, 9))
    for result in run.configurations.values():
        assert set(np.round(result.tracking_eval.matches["t"], 9)) <= grid


def test_engine_receives_observations_only(setup, monkeypatch):
    store, sensors = setup
    seen = []
    real = fusion_runs.run_fusion

    def spy(observations, config):
        seen.append(list(observations.columns))
        return real(observations, config)

    monkeypatch.setattr(fusion_runs, "run_fusion", spy)
    run_fusion_experiment(store, sensors, ADAPTERS, compare_single_sensors=False)
    assert seen == [list(OBSERVATION_COLUMNS)]


def test_buffer_zero_drops_the_late_sensor(setup):
    store, sensors = setup
    run = run_fusion_experiment(store, sensors, ADAPTERS, timing=TimeHandling("buffer", 0.0))
    fused = run.record.metrics["configurations"]["fused"]
    assert fused["observations_dropped"] > 0
    assert fused["mean_processing_delay_s"] is not None
    assert run.record.metrics["configurations"]["only-slow"]["observations_dropped"] == 0  # alone, nothing overtakes it


def test_correlated_copy_is_evaluated(setup):
    store, sensors = setup
    run = run_fusion_experiment(store, sensors, ADAPTERS, correlated_copy_of="slow", compare_single_sensors=False)
    fused = run.record.metrics["configurations"]["fused"]
    assert fused["sensors"] == ["fast", "slow", "copy-of-slow"]
    assert fused["association_accuracy"] is not None and fused["association_accuracy"] > 0.5


def test_reload_and_reproduce(setup):
    store, sensors = setup
    run = run_fusion_experiment(store, sensors, [SensorAdapterConfig("fast", covariance_scale=2.0),
                                                 SensorAdapterConfig("slow")])
    loaded = load_fusion_run(store, run.record.experiment_id)
    assert loaded.configurations["fused"].metrics["position_rmse_m"] == \
        run.configurations["fused"].metrics["position_rmse_m"]
    assert len(loaded.configurations["fused"].fusion.stream.processed) == \
        len(run.configurations["fused"].fusion.stream.processed)
    check = check_fusion_reproduction(store, run.record.experiment_id)
    assert check.identical and check.config_hash_matches


def test_invalid_inputs(setup):
    store, sensors = setup
    with pytest.raises(ValueError, match="enable at least one"):
        run_fusion_experiment(store, sensors, [SensorAdapterConfig("fast", False), SensorAdapterConfig("slow", False)])
    with pytest.raises(ValueError, match="adapter for each sensor"):
        run_fusion_experiment(store, sensors, [SensorAdapterConfig("fast")])
    with pytest.raises(ValueError, match="correlated copy"):
        run_fusion_experiment(store, sensors, [SensorAdapterConfig("fast"), SensorAdapterConfig("slow", False)],
                              correlated_copy_of="slow")
