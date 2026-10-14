"""Experiment records, file storage and reproducibility."""

import json
from dataclasses import replace

import pandas as pd
import pytest
import yaml

from sensor_fusion_lab.experiments import (
    ExperimentStore,
    RunStatus,
    check_reproduction,
    config_hash,
    load_ground_truth,
    run_ground_truth_experiment,
)
from sensor_fusion_lab.experiments.record import new_experiment_id
from sensor_fusion_lab.simulation import scenario_from_dict, scenario_to_dict, simulate_ground_truth


@pytest.fixture
def store(tmp_path):
    return ExperimentStore(tmp_path)


def test_run_writes_record_config_and_truth_in_separate_files(store, two_object_config):
    run = run_ground_truth_experiment(two_object_config, store)
    record = run.record
    directory = store.path_for(record.experiment_id)

    assert record.status == RunStatus.COMPLETED
    assert record.error is None
    assert record.artifacts == {"config": "config.yaml", "ground_truth": "truth/ground_truth.csv"}
    assert (directory / "experiment.json").is_file()
    assert (directory / "truth" / "ground_truth.csv").is_file()

    stored = json.loads((directory / "experiment.json").read_text(encoding="utf-8"))
    for key in ("experiment_id", "seed", "config", "config_hash", "algorithm", "status", "metrics", "artifacts"):
        assert key in stored
    assert stored["seed"] == 42
    assert stored["status"] == "completed"
    # The record references the ground truth; it does not embed it.
    assert "states" not in json.dumps(stored)
    assert scenario_from_dict(yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))) == two_object_config


def test_stored_ground_truth_reloads_identically(store, two_object_config):
    run = run_ground_truth_experiment(two_object_config, store)
    loaded = load_ground_truth(store, run.record.experiment_id)
    pd.testing.assert_frame_equal(loaded.states, run.ground_truth.states)
    assert loaded.config == two_object_config


def test_reproduction_check_is_exact(store, two_object_config):
    run = run_ground_truth_experiment(two_object_config, store)
    check = check_reproduction(store, run.record.experiment_id)
    assert check.identical and check.config_hash_matches
    assert check.max_abs_difference == 0.0


def test_reproduction_check_detects_tampering(store, two_object_config):
    run = run_ground_truth_experiment(two_object_config, store)
    path = store.path_for(run.record.experiment_id) / "truth" / "ground_truth.csv"
    table = pd.read_csv(path)
    table.loc[3, "x"] += 0.5
    table.to_csv(path, index=False)
    check = check_reproduction(store, run.record.experiment_id)
    assert not check.identical
    assert check.max_abs_difference == pytest.approx(0.5)


def test_same_config_same_hash_and_identical_outputs(store, two_object_config):
    first = run_ground_truth_experiment(two_object_config, store)
    second = run_ground_truth_experiment(two_object_config, store)
    assert first.record.experiment_id != second.record.experiment_id
    assert first.record.config_hash == second.record.config_hash
    a = store.load_table(first.record.experiment_id, "truth/ground_truth.csv")
    b = store.load_table(second.record.experiment_id, "truth/ground_truth.csv")
    pd.testing.assert_frame_equal(a, b)


def test_changed_seed_changes_hash(two_object_config):
    a = config_hash(scenario_to_dict(two_object_config))
    b = config_hash(scenario_to_dict(replace(two_object_config, seed=43)))
    assert a != b


def test_config_hash_ignores_key_order():
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})


def test_failed_run_is_recorded(store, two_object_config):
    broken = replace(two_object_config, dt_s=-1.0)  # bypasses validation until simulation
    run = run_ground_truth_experiment(broken, store)
    assert run.ground_truth is None
    assert run.record.status == RunStatus.FAILED
    assert "dt_s" in run.record.error
    assert store.load_record(run.record.experiment_id).status == RunStatus.FAILED
    with pytest.raises(ValueError, match="not completed"):
        load_ground_truth(store, run.record.experiment_id)


def test_list_records_newest_first_and_skips_junk(store, two_object_config):
    ids = [run_ground_truth_experiment(two_object_config, store).record.experiment_id for _ in range(3)]
    (store.experiments_dir / "junk").mkdir()
    (store.experiments_dir / "broken").mkdir()
    (store.experiments_dir / "broken" / "experiment.json").write_text("{not json", encoding="utf-8")
    listed = [r.experiment_id for r in store.list_records()]
    assert sorted(listed) == sorted(ids)
    assert listed == sorted(listed, key=lambda i: (store.load_record(i).created_at, i), reverse=True)


def test_delete_removes_directory(store, two_object_config):
    run = run_ground_truth_experiment(two_object_config, store)
    store.delete(run.record.experiment_id)
    assert store.list_records() == []


@pytest.mark.parametrize("bad", ["", "../x", "a/b", "a\\b", ".hidden"])
def test_path_traversal_ids_rejected(store, bad):
    with pytest.raises(ValueError):
        store.path_for(bad)


def test_experiment_ids_are_unique_and_named_by_phase():
    ids = {new_experiment_id("ground_truth") for _ in range(200)}
    assert len(ids) == 200
    assert all("-ground_truth-" in i for i in ids)


def test_artifacts_root_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("SFL_ARTIFACTS_DIR", str(tmp_path / "elsewhere"))
    assert ExperimentStore().root == tmp_path / "elsewhere"


def test_csv_round_trip_is_bit_exact(store, two_object_config):
    gt = simulate_ground_truth(replace(two_object_config, dt_s=0.1))
    store.save_table("x", "truth/gt.csv", gt.states)
    pd.testing.assert_frame_equal(store.load_table("x", "truth/gt.csv"), gt.states, check_exact=True)
