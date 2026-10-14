"""Equations of motion, evaluated in closed form.

Inside one segment (between two maneuvers) the acceleration ``a`` is constant,
so for an elapsed time ``tau`` since the segment started at position ``p0``
with velocity ``v0``::

    p(tau) = p0 + v0 * tau + 0.5 * a * tau**2
    v(tau) = v0 + a * tau

With ``a = 0`` this is the constant-velocity model ``p = p0 + v0 * tau``.

A trajectory is a function of time, not a list of pre-computed samples.
Later, sensors with their own clocks (e.g. 7 Hz with a 0.13 s offset) will ask
"where was the object at exactly t = 7.35 s?" and get the exact answer
without interpolating between grid samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sensor_fusion_lab.simulation.config import ObjectSpec


@dataclass(frozen=True, slots=True)
class Segment:
    """State at the start of a constant-acceleration piece of a trajectory."""

    t_start: float
    position: np.ndarray  # [x, y] m
    velocity: np.ndarray  # [vx, vy] m/s
    acceleration: np.ndarray  # [ax, ay] m/s^2


def build_segments(obj: ObjectSpec) -> list[Segment]:
    """Split an object's motion into constant-acceleration segments."""
    zero = np.zeros(2)
    segments = [Segment(0.0, np.array(obj.position, float), np.array(obj.velocity, float), zero)]
    for maneuver in obj.maneuvers:
        current = segments[-1]
        tau = maneuver.time - current.t_start
        position = current.position + current.velocity * tau + 0.5 * current.acceleration * tau**2
        velocity = current.velocity + current.acceleration * tau
        if maneuver.kind == "set_velocity":
            velocity, acceleration = np.array(maneuver.value, float), zero
        else:  # set_acceleration: keep the current velocity, change the rate.
            acceleration = np.array(maneuver.value, float)
        segments.append(Segment(maneuver.time, position, velocity, acceleration))
    return segments


def evaluate(obj: ObjectSpec, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact position, velocity and acceleration of ``obj`` at each time.

    Returns three ``(len(times), 2)`` arrays. At a maneuver time the state
    *after* the maneuver is returned (velocity jumps are right-continuous).
    """
    times = np.asarray(times, dtype=float)
    if np.any(times < 0):
        raise ValueError("times must be >= 0")
    segments = build_segments(obj)
    starts = np.array([s.t_start for s in segments])
    index = np.searchsorted(starts, times, side="right") - 1

    p0 = np.stack([s.position for s in segments])[index]
    v0 = np.stack([s.velocity for s in segments])[index]
    acc = np.stack([s.acceleration for s in segments])[index]
    tau = (times - starts[index])[:, None]
    position = p0 + v0 * tau + 0.5 * acc * tau**2
    velocity = v0 + acc * tau
    return position, velocity, acc
