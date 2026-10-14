"""Random scenario generation from a seed and parameter ranges.

The generator *chooses numbers*; it does not simulate anything. Its output is
an ordinary explicit ``ScenarioConfig`` - the same kind you would write by
hand - with ``generated_by`` recording the parameters used. Same seed + same
parameters = same scenario, on any machine.

How each object is drawn (all draws uniform):

1. Start position inside the ``x_range`` x ``y_range`` rectangle.
2. Speed in ``speed_range`` and heading in ``heading_range_deg`` (degrees
   counter-clockwise from east), converted to a velocity vector.
3. With probability ``maneuver_probability`` the object is ``maneuvering``
   and gets 1..``max_maneuvers`` maneuvers at random times inside the
   scenario. Each maneuver is either a new velocity (new speed and heading
   from the same ranges) or a constant acceleration with magnitude up to
   ``max_acceleration`` in a random direction - picked with equal odds,
   unless one of the two kinds is disabled.

Random start positions do not prevent objects from overlapping: closely spaced
objects are a valid (and later very useful) test case. The Phase 1 summary
reports the closest approach so you can see when it happens.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping

import numpy as np

from sensor_fusion_lab.rng import MAX_SEED, component_rng
from sensor_fusion_lab.simulation.config import (
    MAX_OBJECTS,
    ConfigError,
    Maneuver,
    ObjectSpec,
    ScenarioConfig,
)

RNG_COMPONENT = "scenario"


@dataclass(frozen=True, slots=True)
class RandomScenarioSpec:
    """Parameter ranges for random scenario generation."""

    n_objects: int = 4
    x_range: tuple[float, float] = (0.0, 1000.0)
    y_range: tuple[float, float] = (0.0, 1000.0)
    speed_range: tuple[float, float] = (5.0, 20.0)
    heading_range_deg: tuple[float, float] = (0.0, 360.0)
    maneuver_probability: float = 0.5
    max_maneuvers: int = 2
    allow_velocity_changes: bool = True
    allow_accelerations: bool = True
    max_acceleration: float = 1.0

    def problems(self) -> list[str]:
        problems: list[str] = []
        if not isinstance(self.n_objects, int) or not 1 <= self.n_objects <= MAX_OBJECTS:
            problems.append(f"n_objects must be an integer in [1, {MAX_OBJECTS}], got {self.n_objects!r}")
        for name in ("x_range", "y_range", "speed_range", "heading_range_deg"):
            low, high = getattr(self, name)
            if not (math.isfinite(low) and math.isfinite(high)) or low > high:
                problems.append(f"{name} must be [min, max] with min <= max, got {[low, high]}")
        if self.speed_range[0] < 0:
            problems.append("speed_range must not be negative")
        if not 0.0 <= self.maneuver_probability <= 1.0:
            problems.append(f"maneuver_probability must be in [0, 1], got {self.maneuver_probability}")
        if not isinstance(self.max_maneuvers, int) or self.max_maneuvers < 0:
            problems.append(f"max_maneuvers must be a non-negative integer, got {self.max_maneuvers!r}")
        if not math.isfinite(self.max_acceleration) or self.max_acceleration < 0:
            problems.append(f"max_acceleration must be >= 0, got {self.max_acceleration}")
        maneuvers_possible = self.maneuver_probability > 0 and self.max_maneuvers > 0
        if maneuvers_possible and not (self.allow_velocity_changes or self.allow_accelerations):
            problems.append("maneuvers are enabled but both maneuver kinds are disabled")
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RandomScenarioSpec":
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known - {"mode"})
        if unknown:
            raise ConfigError([f"unknown random-generation parameter(s): {', '.join(unknown)}"])
        values: dict[str, Any] = {}
        problems: list[str] = []
        for f in fields(cls):
            if f.name not in data:
                continue
            raw = data[f.name]
            try:
                if f.name.endswith("_range") or f.name == "heading_range_deg":
                    low, high = raw
                    values[f.name] = (float(low), float(high))
                elif f.name in ("n_objects", "max_maneuvers"):
                    if isinstance(raw, bool) or float(raw) != int(raw):
                        raise ValueError
                    values[f.name] = int(raw)
                elif f.name.startswith("allow_"):
                    if not isinstance(raw, bool):
                        raise ValueError
                    values[f.name] = raw
                else:
                    values[f.name] = float(raw)
            except (TypeError, ValueError):
                problems.append(f"random.{f.name}: invalid value {raw!r}")
        if problems:
            raise ConfigError(problems)
        return cls(**values)


def _velocity(speed: float, heading_deg: float) -> tuple[float, float]:
    heading = math.radians(heading_deg)
    return (speed * math.cos(heading), speed * math.sin(heading))


def _draw_maneuvers(
    rng: np.random.Generator, spec: RandomScenarioSpec, duration_s: float
) -> tuple[Maneuver, ...]:
    count = int(rng.integers(1, spec.max_maneuvers + 1))
    # Sorted distinct times strictly inside the scenario, rounded to 0.1 s so
    # they are readable in tables. Rounding can merge two draws; drop repeats.
    raw_times = np.sort(rng.uniform(0.0, duration_s, size=count))
    times = sorted({t for t in (round(float(t), 1) for t in raw_times) if 0 < t <= duration_s})
    kinds = [k for k, allowed in (("set_velocity", spec.allow_velocity_changes),
                                  ("set_acceleration", spec.allow_accelerations)) if allowed]
    maneuvers = []
    for t in times:
        kind = kinds[int(rng.integers(len(kinds)))]
        if kind == "set_velocity":
            value = _velocity(rng.uniform(*spec.speed_range), rng.uniform(*spec.heading_range_deg))
        else:
            magnitude = rng.uniform(0.0, spec.max_acceleration)
            value = _velocity(magnitude, rng.uniform(0.0, 360.0))
        maneuvers.append(Maneuver(time=t, kind=kind, value=_rounded(value)))
    return tuple(maneuvers)


def _rounded(pair: tuple[float, float], digits: int = 3) -> tuple[float, float]:
    # Rounding keeps generated configs readable; the rounded value *is* the
    # scenario (it is what gets stored and simulated), so nothing is lost.
    return (round(float(pair[0]), digits), round(float(pair[1]), digits))


def generate_random_scenario(
    *, name: str, seed: int, duration_s: float, dt_s: float, spec: RandomScenarioSpec
) -> ScenarioConfig:
    """Draw a scenario from ``spec`` using ``seed``. Deterministic."""
    problems = spec.problems()
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed <= MAX_SEED:
        problems.append(f"seed must be an integer in [0, {MAX_SEED}], got {seed!r}")
    if problems:
        raise ConfigError(problems)

    # Two separate streams: changing the maneuver settings never changes where
    # objects start or how fast they initially fly, and adding objects never
    # changes the earlier ones' start states.
    start_rng = component_rng(seed, f"{RNG_COMPONENT}/initial_state")
    maneuver_rng = component_rng(seed, f"{RNG_COMPONENT}/maneuvers")
    objects = []
    for index in range(spec.n_objects):
        position = (start_rng.uniform(*spec.x_range), start_rng.uniform(*spec.y_range))
        velocity = _velocity(start_rng.uniform(*spec.speed_range), start_rng.uniform(*spec.heading_range_deg))
        maneuvering = maneuver_rng.uniform() < spec.maneuver_probability and spec.max_maneuvers > 0
        maneuvers = _draw_maneuvers(maneuver_rng, spec, duration_s) if maneuvering else ()
        objects.append(
            ObjectSpec(
                object_id=f"obj-{index + 1}",
                position=_rounded(position),
                velocity=_rounded(velocity),
                motion_model="maneuvering" if maneuvering else "constant_velocity",
                maneuvers=maneuvers,
            )
        )
    return ScenarioConfig(
        name=name,
        seed=seed,
        duration_s=duration_s,
        dt_s=dt_s,
        objects=tuple(objects),
        generated_by={"mode": "random", **spec.to_dict()},
    ).validate()
