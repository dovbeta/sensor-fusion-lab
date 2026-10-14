"""Configuration validation and YAML/dict round trips."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from sensor_fusion_lab.simulation import ConfigError, Maneuver, scenario_from_dict, scenario_to_dict
from tests.conftest import cv, make_config, maneuvering

PRESETS = sorted((Path(__file__).parent.parent / "configs" / "scenarios").glob("*.yaml"))


def problems_of(config) -> list[str]:
    with pytest.raises(ConfigError) as info:
        config.validate()
    return info.value.problems


def test_valid_config_passes(two_object_config):
    assert two_object_config.validate() is two_object_config
    assert two_object_config.n_steps == 21


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"duration_s": 0.0}, "duration_s must be a positive"),
        ({"dt_s": -1.0}, "dt_s must be a positive"),
        ({"dt_s": float("nan")}, "dt_s must be a positive"),
        ({"dt_s": 20.0}, "dt_s must not be larger"),
        ({"dt_s": 3.0}, "whole number of time steps"),
        ({"duration_s": 1e6, "dt_s": 1.0}, "too many time steps"),
        ({"seed": -1}, "seed must be in"),
        ({"seed": 2**32}, "seed must be in"),
        ({"seed": True}, "seed must be an integer"),
        ({"seed": 1.5}, "seed must be an integer"),
        ({"name": "  "}, "name must be"),
        ({"objects": ()}, "at least one object"),
    ],
)
def test_invalid_scenario_fields(changes, fragment):
    config = replace(make_config(cv()), **changes)
    assert any(fragment in p for p in problems_of(config)), problems_of(config)


def test_float_rounding_does_not_break_whole_steps():
    # 60 / 0.1 = 599.9999999999999 in floating point; still 601 samples.
    assert make_config(cv(), duration_s=60.0, dt_s=0.1).validate().n_steps == 601


def test_object_problems():
    config = make_config(
        cv("dup"),
        cv("dup"),
        cv(""),
        cv("nan", position=(float("nan"), 0.0)),
        replace(cv("bad-model"), motion_model="teleport"),
        replace(cv("cv-with-maneuver"), maneuvers=(Maneuver(1.0, "set_velocity", (0.0, 0.0)),)),
    )
    problems = "\n".join(problems_of(config))
    assert "duplicate id" in problems
    assert "id must be a non-empty string" in problems
    assert "position must be two finite numbers" in problems
    assert "unknown motion_model 'teleport'" in problems
    assert "constant_velocity objects cannot have maneuvers" in problems


@pytest.mark.parametrize(
    "maneuvers, fragment",
    [
        ((Maneuver(0.0, "set_velocity", (1.0, 0.0)),), "time must be > 0"),
        ((Maneuver(11.0, "set_velocity", (1.0, 0.0)),), "after the end"),
        ((Maneuver(5.0, "set_velocity", (1.0, 0.0)), Maneuver(5.0, "set_velocity", (0.0, 1.0))), "strictly increasing"),
        ((Maneuver(6.0, "set_velocity", (1.0, 0.0)), Maneuver(5.0, "set_velocity", (0.0, 1.0))), "strictly increasing"),
        ((Maneuver(5.0, "warp", (1.0, 0.0)),), "unknown kind 'warp'"),
        ((Maneuver(5.0, "set_velocity", (float("inf"), 0.0)),), "value must be two finite numbers"),
    ],
)
def test_maneuver_problems(maneuvers, fragment):
    config = make_config(maneuvering("m", (0, 0), (1, 0), *maneuvers))
    assert any(fragment in p for p in problems_of(config))


def test_maneuver_exactly_at_end_is_allowed():
    make_config(maneuvering("m", (0, 0), (1, 0), Maneuver(10.0, "set_velocity", (0, 1)))).validate()


def test_all_problems_reported_at_once():
    config = replace(make_config(cv("dup"), cv("dup")), dt_s=-1.0, seed=-5)
    assert len(problems_of(config)) >= 3


def test_dict_round_trip(two_object_config):
    data = scenario_to_dict(two_object_config)
    assert scenario_from_dict(data) == two_object_config
    # And through YAML text.
    assert scenario_from_dict(yaml.safe_load(yaml.safe_dump(data))) == two_object_config


def test_from_dict_defaults_motion_model_from_maneuvers():
    config = scenario_from_dict(
        {
            "name": "x", "seed": 1, "duration_s": 10, "dt_s": 1,
            "objects": [
                {"id": "a", "position": [0, 0], "velocity": [1, 0]},
                {"id": "b", "position": [0, 0], "velocity": [1, 0],
                 "maneuvers": [{"time": 2, "set_velocity": [0, 1]}]},
            ],
        }
    )
    assert [o.motion_model for o in config.objects] == ["constant_velocity", "maneuvering"]


@pytest.mark.parametrize(
    "data, fragment",
    [
        ({"name": "x", "duration_s": "long", "dt_s": 1, "objects": []}, "duration_s must be a number"),
        ({"name": "x", "duration_s": 10, "dt_s": 1, "objects": [{"id": "a", "position": [0], "velocity": [1, 0]}]},
         "position must be a list of two numbers"),
        ({"name": "x", "duration_s": 10, "dt_s": 1,
          "objects": [{"id": "a", "position": [0, 0], "velocity": [1, 0],
                       "maneuvers": [{"time": 1, "set_velocity": [0, 1], "set_acceleration": [0, 0]}]}]},
         "exactly one of"),
        ({"name": "x", "duration_s": 10, "dt_s": 1, "objects": [], "random": {}}, "not both"),
    ],
)
def test_from_dict_errors(data, fragment):
    with pytest.raises(ConfigError) as info:
        scenario_from_dict(data)
    assert any(fragment in p for p in info.value.problems), info.value.problems


@pytest.mark.parametrize("path", PRESETS, ids=lambda p: p.stem)
def test_presets_are_valid(path):
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = scenario_from_dict(data)
    assert config.name == data["name"]
    assert config.seed == data["seed"]


def test_presets_exist():
    assert len(PRESETS) >= 3
