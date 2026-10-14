"""Ground truth: what every simulated object *actually* did.

Ground truth is the answer key. The simulator produces it and, later, the
sensor simulators and the evaluator read it. Tracking, association and
fusion code must never receive it - they will only see sensor observations.
To make that boundary visible:

* ``GroundTruth`` lives in ``sensor_fusion_lab.simulation`` and is stored in
  each experiment's ``truth/`` directory, apart from any future
  ``observations/`` or algorithm output.
* ``tests/test_truth_boundary.py`` fails if an algorithm package imports the
  simulation package.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensor_fusion_lab.simulation.config import ScenarioConfig
from sensor_fusion_lab.simulation.motion import evaluate

COLUMNS: tuple[str, ...] = ("object_id", "step", "t", "x", "y", "vx", "vy", "ax", "ay")


def time_grid(duration_s: float, dt_s: float) -> np.ndarray:
    """Sample times ``k * dt`` for ``k = 0 .. duration / dt``.

    Computed as ``k * dt`` rather than by adding ``dt`` repeatedly, so rounding
    errors do not accumulate over long scenarios.
    """
    n_steps = round(duration_s / dt_s) + 1
    return np.arange(n_steps) * dt_s


@dataclass(frozen=True, slots=True)
class GroundTruth:
    """Sampled true states of all objects, one row per (object, time step).

    ``states`` columns: object_id, step, t [s], x, y [m], vx, vy [m/s],
    ax, ay [m/s^2]. Rows are sorted by object (config order), then step.
    """

    config: ScenarioConfig
    states: pd.DataFrame

    @property
    def object_ids(self) -> list[str]:
        return [obj.object_id for obj in self.config.objects]

    @property
    def times(self) -> np.ndarray:
        return time_grid(self.config.duration_s, self.config.dt_s)

    def at_step(self, step: int) -> pd.DataFrame:
        return self.states[self.states["step"] == step]

    def for_object(self, object_id: str) -> pd.DataFrame:
        return self.states[self.states["object_id"] == object_id]


def simulate_ground_truth(config: ScenarioConfig) -> GroundTruth:
    """Sample every object's exact trajectory on the scenario time grid.

    Deterministic: no randomness is used here. (Randomness, when wanted, is
    applied earlier, when a random scenario's parameters are drawn.)
    """
    config.validate()
    times = time_grid(config.duration_s, config.dt_s)
    steps = np.arange(len(times))
    frames = []
    for obj in config.objects:
        position, velocity, acceleration = evaluate(obj, times)
        frames.append(
            pd.DataFrame(
                {
                    "object_id": obj.object_id,
                    "step": steps,
                    "t": times,
                    "x": position[:, 0],
                    "y": position[:, 1],
                    "vx": velocity[:, 0],
                    "vy": velocity[:, 1],
                    "ax": acceleration[:, 0],
                    "ay": acceleration[:, 1],
                }
            )
        )
    states = pd.concat(frames, ignore_index=True)[list(COLUMNS)]
    states["object_id"] = states["object_id"].astype(str)
    return GroundTruth(config=config, states=states)
