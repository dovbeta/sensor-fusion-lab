"""Random scenario generation: reproducibility and respect for the ranges."""

import math
from dataclasses import replace

import numpy as np
import pytest

from sensor_fusion_lab.rng import component_rng
from sensor_fusion_lab.simulation import (
    ConfigError,
    RandomScenarioSpec,
    generate_random_scenario,
    scenario_from_dict,
    scenario_to_dict,
    simulate_ground_truth,
)

SPEC = RandomScenarioSpec(
    n_objects=8, x_range=(-100.0, 100.0), y_range=(500.0, 900.0), speed_range=(5.0, 15.0),
    heading_range_deg=(0.0, 90.0), maneuver_probability=0.6, max_maneuvers=3, max_acceleration=0.8,
)


def generate(seed=11, spec=SPEC, duration_s=60.0, dt_s=0.5):
    return generate_random_scenario(name="rnd", seed=seed, duration_s=duration_s, dt_s=dt_s, spec=spec)


def test_same_seed_same_scenario_and_same_ground_truth():
    a, b = generate(seed=11), generate(seed=11)
    assert a == b
    assert simulate_ground_truth(a).states.equals(simulate_ground_truth(b).states)


def test_different_seed_different_scenario():
    assert generate(seed=11).objects != generate(seed=12).objects


def test_initial_states_respect_ranges():
    config = generate()
    assert len(config.objects) == 8
    for obj in config.objects:
        assert -100.0 <= obj.position[0] <= 100.0
        assert 500.0 <= obj.position[1] <= 900.0
        speed = math.hypot(*obj.velocity)
        assert 5.0 - 1e-2 <= speed <= 15.0 + 1e-2  # values are rounded to 1 mm/s
        heading = math.degrees(math.atan2(obj.velocity[1], obj.velocity[0]))
        assert -0.1 <= heading <= 90.1


def test_maneuvers_respect_settings():
    config = generate()
    for obj in config.objects:
        assert len(obj.maneuvers) <= 3
        times = [m.time for m in obj.maneuvers]
        assert times == sorted(set(times))
        assert all(0 < t <= 60.0 for t in times)
        for m in obj.maneuvers:
            if m.kind == "set_acceleration":
                assert math.hypot(*m.value) <= 0.8 + 1e-2
            else:
                assert 5.0 - 1e-2 <= math.hypot(*m.value) <= 15.0 + 1e-2


def test_zero_maneuver_probability_gives_constant_velocity_only():
    config = generate(spec=replace(SPEC, maneuver_probability=0.0))
    assert all(o.motion_model == "constant_velocity" and not o.maneuvers for o in config.objects)


def test_only_velocity_changes_when_accelerations_disabled():
    config = generate(spec=replace(SPEC, maneuver_probability=1.0, allow_accelerations=False))
    kinds = {m.kind for o in config.objects for m in o.maneuvers}
    assert kinds == {"set_velocity"}


def test_maneuver_settings_do_not_move_start_states():
    base = generate()
    other = generate(spec=replace(SPEC, maneuver_probability=1.0, max_maneuvers=5, max_acceleration=3.0))
    assert [(o.position, o.velocity) for o in base.objects] == [(o.position, o.velocity) for o in other.objects]


def test_adding_objects_keeps_existing_start_states():
    small = generate(spec=replace(SPEC, n_objects=3))
    big = generate(spec=replace(SPEC, n_objects=6))
    assert [(o.position, o.velocity) for o in small.objects] == [(o.position, o.velocity) for o in big.objects[:3]]


def test_provenance_recorded_and_round_trips():
    config = generate()
    assert config.generated_by["mode"] == "random"
    assert config.generated_by["n_objects"] == 8
    assert scenario_from_dict(scenario_to_dict(config)) == config


def test_random_block_in_dict_is_resolved():
    data = {"name": "r", "seed": 5, "duration_s": 30, "dt_s": 1, "random": {"n_objects": 3, "speed_range": [1, 2]}}
    config = scenario_from_dict(data)
    assert len(config.objects) == 3
    assert config == scenario_from_dict(data)


@pytest.mark.parametrize(
    "changes, fragment",
    [
        ({"n_objects": 0}, "n_objects"),
        ({"x_range": (10.0, 0.0)}, "x_range"),
        ({"speed_range": (-1.0, 5.0)}, "negative"),
        ({"maneuver_probability": 1.5}, "maneuver_probability"),
        ({"allow_velocity_changes": False, "allow_accelerations": False}, "both maneuver kinds"),
    ],
)
def test_invalid_spec(changes, fragment):
    with pytest.raises(ConfigError) as info:
        generate(spec=replace(SPEC, **changes))
    assert any(fragment in p for p in info.value.problems)


def test_invalid_seed():
    with pytest.raises(ConfigError):
        generate(seed=-3)


def test_unknown_random_parameter_rejected():
    with pytest.raises(ConfigError, match="unknown"):
        RandomScenarioSpec.from_dict({"n_object": 3})


def test_component_streams_are_reproducible_and_independent():
    a1 = component_rng(7, "scenario").uniform(size=5)
    a2 = component_rng(7, "scenario").uniform(size=5)
    b = component_rng(7, "sensor-a").uniform(size=5)
    np.testing.assert_array_equal(a1, a2)
    assert not np.allclose(a1, b)


def test_component_rng_rejects_bad_seed():
    with pytest.raises(ValueError):
        component_rng(-1, "x")
