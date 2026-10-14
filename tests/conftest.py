from __future__ import annotations

import pytest

from sensor_fusion_lab.simulation import Maneuver, ObjectSpec, ScenarioConfig


def make_config(*objects: ObjectSpec, duration_s: float = 10.0, dt_s: float = 1.0, seed: int = 0) -> ScenarioConfig:
    return ScenarioConfig(name="test", seed=seed, duration_s=duration_s, dt_s=dt_s, objects=tuple(objects))


def cv(object_id: str = "a", position=(0.0, 0.0), velocity=(1.0, 0.0)) -> ObjectSpec:
    return ObjectSpec(object_id, tuple(position), tuple(velocity))


def maneuvering(object_id: str, position, velocity, *maneuvers: Maneuver) -> ObjectSpec:
    return ObjectSpec(object_id, tuple(position), tuple(velocity), "maneuvering", tuple(maneuvers))


@pytest.fixture
def two_object_config() -> ScenarioConfig:
    return make_config(
        cv("a", (0.0, 0.0), (10.0, 0.0)),
        maneuvering("b", (100.0, 50.0), (-5.0, 0.0), Maneuver(4.0, "set_velocity", (0.0, -5.0))),
        duration_s=10.0,
        dt_s=0.5,
        seed=42,
    )
