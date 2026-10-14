"""Phase 4 experiments: variants stored side by side, reproducible, observations-only input."""

import pytest

import sensor_fusion_lab.experiments.association_runs as association_runs
from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    check_association_reproduction,
    load_association_run,
    run_association_experiment,
    run_ground_truth_experiment,
    run_sensor_experiment,
)
from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig
from sensor_fusion_lab.tracking import TrackerConfig

SUITE = SensorSuiteConfig(9, (SensorConfig("a", rate_hz=2.0, noise_std=(5.0, 5.0), detection_probability=0.9,
                                           false_alarms_per_scan=0.5),))
BASE = TrackerConfig(gate_distance_m=25.0, tentative_timeout_s=1.25, confirmed_timeout_s=2.75)


@pytest.fixture
def setup(tmp_path, two_object_config):
    store = ExperimentStore(tmp_path)
    gt = run_ground_truth_experiment(two_object_config, store).record.experiment_id
    return store, run_sensor_experiment(store, gt, SUITE).record.experiment_id


def test_all_variants_run_and_are_stored(setup):
    store, sensors = setup
    run = run_association_experiment(store, sensors, "a", BASE, list(VARIANTS))
    record = run.record
    assert record.status == RunStatus.COMPLETED, record.error
    assert list(run.variants) == list(VARIANTS)
    assert record.config["focus_variant"] == "gnn_likelihood"
    for name in VARIANTS:
        assert f"{name}/candidates.csv" in record.artifacts
        assert record.artifacts[f"{name}/track_states.csv"] == f"variants/{name}/track_states.csv"
        assert set(record.metrics["variants"][name]) >= {"id_switches", "association_accuracy"}
    configs = {name: (v.tracker.gating, v.tracker.assignment, v.tracker.cost) for name, v in run.variants.items()}
    assert configs["nearest_neighbour"] == ("euclidean", "greedy", "distance")
    assert configs["gnn_likelihood"] == ("mahalanobis", "optimal", "likelihood")


def test_variants_get_identical_observation_only_input(setup, monkeypatch):
    store, sensors = setup
    inputs = []
    real = association_runs.run_tracker

    def spy(observations, config):
        inputs.append(observations)
        return real(observations, config)

    monkeypatch.setattr(association_runs, "run_tracker", spy)
    run_association_experiment(store, sensors, "a", BASE, ["nearest_neighbour", "gnn_euclidean"])
    assert len(inputs) == 2
    assert list(inputs[0].columns) == list(OBSERVATION_COLUMNS)
    assert inputs[0].equals(inputs[1])


def test_reload_and_reproduce(setup):
    store, sensors = setup
    run = run_association_experiment(store, sensors, "a", BASE, ["nearest_neighbour", "gnn_mahalanobis"],
                                     focus_variant="nearest_neighbour")
    loaded = load_association_run(store, run.record.experiment_id)
    assert loaded.focus.name == "nearest_neighbour"
    assert loaded.variants["gnn_mahalanobis"].tracking.candidates["in_gate"].dtype == bool
    assert loaded.variants["gnn_mahalanobis"].association_eval.metrics == \
        run.variants["gnn_mahalanobis"].association_eval.metrics
    check = check_association_reproduction(store, run.record.experiment_id)
    assert check.identical and check.config_hash_matches


def test_invalid_variants(setup):
    store, sensors = setup
    with pytest.raises(ValueError, match="unknown"):
        run_association_experiment(store, sensors, "a", BASE, ["magic"])
    with pytest.raises(ValueError):
        run_association_experiment(store, sensors, "a", BASE, [])
