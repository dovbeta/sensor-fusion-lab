"""Table <-> config conversion used by the Phase 1 editor (no Streamlit)."""

import numpy as np
import pandas as pd
import pytest

from sensor_fusion_lab.simulation import ConfigError
from ui.scenario_tables import MANEUVER_COLUMNS, config_from_tables, maneuvers_table, objects_table


def build(objects, maneuvers):
    return config_from_tables(name="t", seed=1, duration_s=10.0, dt_s=1.0, objects=objects, maneuvers=maneuvers)


def test_round_trip(two_object_config):
    config = config_from_tables(
        name=two_object_config.name, seed=two_object_config.seed, duration_s=two_object_config.duration_s,
        dt_s=two_object_config.dt_s, objects=objects_table(two_object_config),
        maneuvers=maneuvers_table(two_object_config),
    )
    assert config == two_object_config


def test_empty_rows_from_editor_are_ignored():
    objects = pd.DataFrame(
        [{"id": "a", "motion_model": "constant_velocity", "x0": 0, "y0": 0, "vx0": 1, "vy0": 0},
         {"id": None, "motion_model": None, "x0": np.nan, "y0": np.nan, "vx0": np.nan, "vy0": np.nan}]
    )
    config = build(objects, pd.DataFrame(columns=MANEUVER_COLUMNS))
    assert [o.object_id for o in config.objects] == ["a"]


def test_maneuvers_are_sorted_by_time():
    objects = pd.DataFrame([{"id": "a", "motion_model": "maneuvering", "x0": 0, "y0": 0, "vx0": 1, "vy0": 0}])
    maneuvers = pd.DataFrame(
        [{"object_id": "a", "time": 7.0, "kind": "set_velocity", "value_x": 0, "value_y": 1},
         {"object_id": "a", "time": 3.0, "kind": "set_acceleration", "value_x": 0.1, "value_y": 0}]
    )
    assert [m.time for m in build(objects, maneuvers).objects[0].maneuvers] == [3.0, 7.0]


def test_problems_are_reported():
    objects = pd.DataFrame([{"id": "a", "motion_model": "constant_velocity", "x0": "abc", "y0": None, "vx0": 1, "vy0": 0}])
    maneuvers = pd.DataFrame([{"object_id": "ghost", "time": 1, "kind": "set_velocity", "value_x": 0, "value_y": 0}])
    with pytest.raises(ConfigError) as info:
        build(objects, maneuvers)
    text = "\n".join(info.value.problems)
    assert "x0 is not a number" in text
    assert "y0 is empty" in text
    assert "'ghost' does not match any object" in text
