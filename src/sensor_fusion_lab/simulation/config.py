"""Scenario configuration: what the simulated world contains.

World conventions (Phase 1)
---------------------------
* One flat 2D Cartesian frame. ``x`` points east, ``y`` points north, metres.
* Velocity in m/s, acceleration in m/s^2.
* Time in seconds since scenario start. Samples are taken at ``t_k = k * dt``
  for ``k = 0 .. duration / dt`` (both ends included).

Motion models
-------------
``constant_velocity``
    The object flies in a straight line at constant speed for the whole
    scenario. No maneuvers allowed. This is the baseline model and also the
    model the Phase 3 Kalman filter will assume.

``maneuvering``
    Piecewise motion. The object starts like ``constant_velocity`` and may
    have a list of maneuvers, each at a given time:

    * ``set_velocity`` - instantly jump to a new velocity (a sharp turn or
      speed change) and stop accelerating.
    * ``set_acceleration`` - start accelerating at a constant rate from the
      current velocity (use ``[0, 0]`` to stop accelerating).

    Between maneuvers the motion is constant-acceleration, computed in closed
    form, so there is no numerical integration error.

Limitation: velocity jumps are instantaneous (infinite acceleration). Real
objects turn gradually. The sharp corners are deliberate: they are the
situations where a constant-velocity tracker will struggle later.

A scenario can be written by hand (``objects``) or generated from a seed and
parameter ranges (``random``, see ``random_scenario.py``). Either way the
result is a fully explicit ``ScenarioConfig``: random generation only decides
the numbers, it does not change how they are simulated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

from sensor_fusion_lab.rng import MAX_SEED

MotionModel = Literal["constant_velocity", "maneuvering"]
ManeuverKind = Literal["set_velocity", "set_acceleration"]

MOTION_MODELS: tuple[str, ...] = ("constant_velocity", "maneuvering")
MANEUVER_KINDS: tuple[str, ...] = ("set_velocity", "set_acceleration")

# Guard rails so a typo in the UI cannot ask for gigabytes of samples.
MAX_OBJECTS = 50
MAX_STEPS = 20_000

# Relative tolerance for "duration is a whole number of time steps",
# e.g. 60 / 0.1 = 599.9999999999999 in floating point.
_STEP_TOLERANCE = 1e-9


class ConfigError(ValueError):
    """Raised when a configuration is invalid. Lists every problem found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Invalid configuration:\n- " + "\n- ".join(problems))


@dataclass(frozen=True, slots=True)
class Maneuver:
    """A change of motion at ``time`` seconds.

    ``value`` is a velocity ``(vx, vy)`` in m/s for ``set_velocity`` or an
    acceleration ``(ax, ay)`` in m/s^2 for ``set_acceleration``.
    """

    time: float
    kind: ManeuverKind
    value: tuple[float, float]


@dataclass(frozen=True, slots=True)
class ObjectSpec:
    """Initial state and motion of one simulated object."""

    object_id: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    motion_model: MotionModel = "constant_velocity"
    maneuvers: tuple[Maneuver, ...] = ()


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """A complete, explicit Phase 1 scenario.

    ``generated_by`` records how the objects were produced (``None`` for a
    manual scenario, otherwise the random-generation parameters). It is
    provenance only; simulation reads ``objects``.
    """

    name: str
    seed: int
    duration_s: float
    dt_s: float
    objects: tuple[ObjectSpec, ...]
    generated_by: Mapping[str, Any] | None = field(default=None)

    @property
    def n_steps(self) -> int:
        """Number of time samples, including t = 0 and t = duration."""
        return round(self.duration_s / self.dt_s) + 1

    def validate(self) -> "ScenarioConfig":
        """Raise ``ConfigError`` listing every problem; return self if valid."""
        problems = _scenario_problems(self)
        if problems:
            raise ConfigError(problems)
        return self


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_pair(value: Any) -> bool:
    return isinstance(value, tuple) and len(value) == 2 and all(_is_number(v) for v in value)


def _scenario_problems(config: ScenarioConfig) -> list[str]:
    problems: list[str] = []

    if not isinstance(config.name, str) or not config.name.strip():
        problems.append("name must be a non-empty string")
    if not isinstance(config.seed, int) or isinstance(config.seed, bool):
        problems.append(f"seed must be an integer, got {config.seed!r}")
    elif not 0 <= config.seed <= MAX_SEED:
        problems.append(f"seed must be in [0, {MAX_SEED}], got {config.seed}")

    timing_ok = True
    if not _is_number(config.duration_s) or config.duration_s <= 0:
        problems.append(f"duration_s must be a positive number, got {config.duration_s!r}")
        timing_ok = False
    if not _is_number(config.dt_s) or config.dt_s <= 0:
        problems.append(f"dt_s must be a positive number, got {config.dt_s!r}")
        timing_ok = False
    if timing_ok:
        ratio = config.duration_s / config.dt_s
        if ratio < 1 - _STEP_TOLERANCE:
            problems.append("dt_s must not be larger than duration_s")
        elif abs(ratio - round(ratio)) > _STEP_TOLERANCE * max(1.0, ratio):
            problems.append(
                f"duration_s ({config.duration_s}) must be a whole number of time steps "
                f"dt_s ({config.dt_s}); got {ratio:.6g} steps"
            )
        elif round(ratio) + 1 > MAX_STEPS:
            problems.append(
                f"too many time steps ({round(ratio) + 1}); the limit is {MAX_STEPS}. "
                "Increase dt_s or shorten duration_s"
            )

    if not config.objects:
        problems.append("a scenario needs at least one object")
    elif len(config.objects) > MAX_OBJECTS:
        problems.append(f"at most {MAX_OBJECTS} objects are supported, got {len(config.objects)}")

    seen: set[str] = set()
    for index, obj in enumerate(config.objects):
        label = f"object #{index + 1} ({obj.object_id!r})"
        if not isinstance(obj.object_id, str) or not obj.object_id.strip():
            problems.append(f"object #{index + 1}: id must be a non-empty string")
        elif obj.object_id in seen:
            problems.append(f"{label}: duplicate id")
        else:
            seen.add(obj.object_id)
        if not _is_pair(obj.position):
            problems.append(f"{label}: position must be two finite numbers")
        if not _is_pair(obj.velocity):
            problems.append(f"{label}: velocity must be two finite numbers")
        if obj.motion_model not in MOTION_MODELS:
            problems.append(
                f"{label}: unknown motion_model {obj.motion_model!r}; "
                f"choose one of {', '.join(MOTION_MODELS)}"
            )
        elif obj.motion_model == "constant_velocity" and obj.maneuvers:
            problems.append(
                f"{label}: constant_velocity objects cannot have maneuvers; "
                "use motion_model 'maneuvering'"
            )
        previous_time = 0.0
        for m_index, maneuver in enumerate(obj.maneuvers):
            m_label = f"{label}, maneuver #{m_index + 1}"
            if maneuver.kind not in MANEUVER_KINDS:
                problems.append(
                    f"{m_label}: unknown kind {maneuver.kind!r}; "
                    f"choose one of {', '.join(MANEUVER_KINDS)}"
                )
            if not _is_pair(maneuver.value):
                problems.append(f"{m_label}: value must be two finite numbers")
            if not _is_number(maneuver.time):
                problems.append(f"{m_label}: time must be a finite number")
                continue
            if maneuver.time <= 0:
                problems.append(f"{m_label}: time must be > 0, got {maneuver.time}")
            elif timing_ok and maneuver.time > config.duration_s:
                problems.append(
                    f"{m_label}: time {maneuver.time} is after the end of the scenario "
                    f"({config.duration_s})"
                )
            if maneuver.time <= previous_time and m_index > 0:
                problems.append(
                    f"{m_label}: maneuver times must be strictly increasing "
                    f"({maneuver.time} follows {previous_time})"
                )
            previous_time = maneuver.time

    return problems


# --------------------------------------------------------------------------- #
# Dictionary / YAML representation
# --------------------------------------------------------------------------- #


def _pair(value: Any, what: str, problems: list[str]) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return (float(value[0]), float(value[1]))
        except (TypeError, ValueError):
            pass
    problems.append(f"{what} must be a list of two numbers, got {value!r}")
    return (math.nan, math.nan)


def _maneuver_from_dict(data: Mapping[str, Any], where: str, problems: list[str]) -> Maneuver:
    kinds = [k for k in MANEUVER_KINDS if k in data]
    if len(kinds) != 1:
        problems.append(
            f"{where}: specify exactly one of {', '.join(MANEUVER_KINDS)}, got keys {sorted(data)}"
        )
        return Maneuver(time=math.nan, kind="set_velocity", value=(math.nan, math.nan))
    kind = kinds[0]
    time = data.get("time")
    if not _is_number(time):
        problems.append(f"{where}: time must be a number, got {time!r}")
        time = math.nan
    return Maneuver(time=float(time), kind=kind, value=_pair(data[kind], f"{where}.{kind}", problems))


def object_from_dict(data: Mapping[str, Any], where: str, problems: list[str]) -> ObjectSpec:
    """Parse one object entry, appending any problems instead of raising."""
    maneuvers = tuple(
        _maneuver_from_dict(m, f"{where}.maneuvers[{i}]", problems)
        for i, m in enumerate(data.get("maneuvers") or [])
    )
    default_model = "maneuvering" if maneuvers else "constant_velocity"
    return ObjectSpec(
        object_id=str(data.get("id", "")).strip(),
        position=_pair(data.get("position"), f"{where}.position", problems),
        velocity=_pair(data.get("velocity"), f"{where}.velocity", problems),
        motion_model=data.get("motion_model", default_model),
        maneuvers=maneuvers,
    )


def scenario_from_dict(data: Mapping[str, Any]) -> ScenarioConfig:
    """Build and validate a scenario from a plain dictionary (e.g. parsed YAML).

    Accepts either an explicit ``objects`` list or a ``random`` block with
    generation parameters (resolved with the scenario seed).
    """
    # Imported here to avoid a circular import (random_scenario uses this module).
    from sensor_fusion_lab.simulation.random_scenario import RandomScenarioSpec, generate_random_scenario

    problems: list[str] = []
    if "objects" in data and "random" in data:
        raise ConfigError(["use either 'objects' (manual) or 'random' (generated), not both"])

    name = str(data.get("name", "")).strip()
    seed = data.get("seed", 0)
    duration = data.get("duration_s")
    dt = data.get("dt_s")
    for key, value in (("duration_s", duration), ("dt_s", dt)):
        if not _is_number(value):
            problems.append(f"{key} must be a number, got {value!r}")

    if "random" in data:
        if problems:
            raise ConfigError(problems)
        spec = RandomScenarioSpec.from_dict(data["random"])
        return generate_random_scenario(
            name=name, seed=seed, duration_s=float(duration), dt_s=float(dt), spec=spec
        )

    objects = tuple(
        object_from_dict(obj, f"objects[{i}]", problems) for i, obj in enumerate(data.get("objects") or [])
    )
    if problems:
        raise ConfigError(problems)
    return ScenarioConfig(
        name=name,
        seed=seed,
        duration_s=float(duration),
        dt_s=float(dt),
        objects=objects,
        generated_by=data.get("generated_by"),
    ).validate()


def scenario_to_dict(config: ScenarioConfig) -> dict[str, Any]:
    """Explicit, YAML/JSON-friendly form. ``scenario_from_dict`` inverts it."""
    result: dict[str, Any] = {
        "name": config.name,
        "seed": config.seed,
        "duration_s": float(config.duration_s),
        "dt_s": float(config.dt_s),
        "objects": [
            {
                "id": obj.object_id,
                "motion_model": obj.motion_model,
                "position": [float(v) for v in obj.position],
                "velocity": [float(v) for v in obj.velocity],
                **(
                    {
                        "maneuvers": [
                            {"time": float(m.time), m.kind: [float(v) for v in m.value]} for m in obj.maneuvers
                        ]
                    }
                    if obj.maneuvers
                    else {}
                ),
            }
            for obj in config.objects
        ],
    }
    if config.generated_by is not None:
        result["generated_by"] = dict(config.generated_by)
    return result
