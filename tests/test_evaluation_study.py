"""Phase 6 study runner: sweeps, storage, reproducibility, validation."""

import pandas as pd
import pytest

from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    check_study_reproduction,
    load_study,
    run_ground_truth_experiment,
    run_sensor_experiment,
    run_study,
    study_config,
)
from sensor_fusion_lab.experiments.evaluation_runs import modified_sensors
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, sensor_to_dict

SUITE = SensorSuiteConfig(1, (
    SensorConfig("a", rate_hz=2.0, noise_std=(6.0, 6.0), detection_probability=0.9),
    SensorConfig("b", rate_hz=1.0, time_offset_s=0.2, noise_std=(2.0, 2.0), reported_std=(2.0, 2.0)),
))


@pytest.fixture
def setup(tmp_path, two_object_config):
    store = ExperimentStore(tmp_path)
    gt = run_ground_truth_experiment(two_object_config, store).record.experiment_id
    sensors = run_sensor_experiment(store, gt, SUITE)
    return store, sensors.record


def test_modified_sensors():
    sensors = [sensor_to_dict(s) for s in SUITE.sensors]
    noisy = modified_sensors(sensors, "noise_scale", 2.0, "b")
    assert noisy[0]["noise_std"] == [6.0, 6.0] and noisy[1]["noise_std"] == [4.0, 4.0]
    assert noisy[1]["reported_std"] == [4.0, 4.0]  # stays honest
    pd_all = modified_sensors(sensors, "detection_probability", 0.5, "all")
    assert [s["detection_probability"] for s in pd_all] == [0.5, 0.5]
    assert sensors[1]["noise_std"] == [2.0, 2.0]  # input untouched


def test_study_with_sweep(setup):
    store, sensors = setup
    cfg = study_config(sensors, seeds=3, base_seed=10, sweep_parameter="noise_scale", sweep_values=[0.5, 2.0],
                       sweep_target="a")
    progress = []
    study = run_study(store, cfg, progress=lambda f, text: progress.append(f))
    assert study.record.status == RunStatus.COMPLETED, study.record.error
    assert len(study.results) == 2 * 3 * 3  # values x seeds x configurations
    assert set(study.results["configuration"]) == {"fused", "only-a", "only-b"}
    assert progress[-1] == 1.0 and len(progress) == 6
    for column in ("gospa_mean_m", "mota", "idf1", "motp_m", "position_rmse_m", "association_accuracy"):
        assert column in study.results
    # Noisier sensor a -> its own GOSPA gets worse.
    a = study.results[study.results["configuration"] == "only-a"].groupby("sweep_value")["gospa_mean_m"].mean()
    assert a[2.0] > a[0.5]
    assert set(study.paired["verdict"]) <= {"fusion better", "fusion worse", "no significant difference"}
    assert set(study.record.artifacts) == {"config", "results", "summary", "paired"}


def test_load_and_reproduce(setup):
    store, sensors = setup
    study = run_study(store, study_config(sensors, seeds=2, base_seed=3))
    loaded = load_study(store, study.record.experiment_id)
    assert len(loaded.results) == len(study.results) == 6
    assert list(loaded.results["sweep_value"].unique()) == ["as configured"]
    check = check_study_reproduction(store, study.record.experiment_id)
    assert check.identical and check.config_hash_matches


def test_same_seed_same_numbers(setup):
    store, sensors = setup
    a = run_study(store, study_config(sensors, seeds=2, base_seed=5)).results
    b = run_study(store, study_config(sensors, seeds=2, base_seed=5)).results
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("changes, fragment", [
    (dict(seeds=0), "seeds"),
    (dict(sweep_parameter="noise_scale", sweep_values=[0.0]), "> 0"),
    (dict(sweep_parameter="detection_probability", sweep_values=[1.5]), "[0, 1]"),
    (dict(sweep_parameter="noise_scale", sweep_values=[]), "at least one"),
    (dict(sweep_parameter="noise_scale", sweep_values=[1.0], sweep_target="zzz"), "target"),
    (dict(seeds=200, sweep_parameter="noise_scale", sweep_values=[1, 2, 3, 4]), "too many runs"),
])
def test_validation(setup, changes, fragment):
    store, sensors = setup
    kwargs = dict(seeds=2, base_seed=1) | changes
    with pytest.raises(ValueError, match=None) as info:
        run_study(store, study_config(sensors, **kwargs))
    assert fragment in str(info.value)


def test_old_paired_tables_get_display_columns(setup):
    from sensor_fusion_lab.experiments.evaluation_runs import with_display_columns

    store, sensors = setup
    study = run_study(store, study_config(sensors, seeds=2, base_seed=1))
    old = study.paired.drop(columns=["diff_mean", "diff_ci_low", "diff_ci_high"])
    fixed = with_display_columns(type(study)(study.record, study.results, study.summary, old))
    pd.testing.assert_frame_equal(fixed.paired, study.paired)
