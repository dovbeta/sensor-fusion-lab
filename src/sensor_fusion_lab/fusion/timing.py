"""Time handling: in which order does the engine process observations?

Every observation has two times: ``measured_at`` (the instant the position
refers to) and ``delivered_at`` (when it reaches us, after latency). A
Kalman filter can only move forward in time: once a track has been updated
at t = 10.0 s, a measurement from t = 9.8 s that arrives later cannot simply
be applied. Three strategies:

``offline``
    Wait for all data, then process in ``measured_at`` order. Ideal accuracy,
    impossible in real time. The reference.
``buffer``
    Real-time with a reorder buffer of ``buffer_s`` seconds: hold incoming
    observations and release, in ``measured_at`` order, those measured more
    than ``buffer_s`` before the latest arrival. Observations arriving after
    newer ones were released are *late* and are dropped. A longer buffer
    drops less but delays every output by ``buffer_s``. ``buffer_s = 0``
    means "process on arrival, drop anything out of order".
``naive``
    Ignore ``measured_at`` and pretend each measurement was taken when it
    arrived. Nothing is dropped, but positions are applied at the wrong time:
    a target moving at 20 m/s with 0.4 s latency is reported 8 m behind. Shown
    as an example of what *not* to do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MODES = ("offline", "buffer", "naive")


@dataclass(frozen=True, slots=True)
class TimeHandling:
    mode: str = "offline"
    buffer_s: float = 0.5

    def problems(self) -> list[str]:
        p = []
        if self.mode not in MODES:
            p.append(f"time handling mode must be one of {MODES}, got {self.mode!r}")
        if not (isinstance(self.buffer_s, (int, float)) and math.isfinite(self.buffer_s) and self.buffer_s >= 0):
            p.append(f"buffer_s must be >= 0, got {self.buffer_s!r}")
        return p

    def to_dict(self) -> dict:
        return {"mode": self.mode, "buffer_s": float(self.buffer_s)}


@dataclass(frozen=True, slots=True)
class Stream:
    """What the engine processes, in order, plus what it had to drop.

    ``processed`` has the observation columns (``measured_at`` replaced by
    ``delivered_at`` in naive mode) plus ``processed_at``: when the system
    could act on it. ``dropped`` lists late observations.
    """

    processed: pd.DataFrame
    dropped: pd.DataFrame


def order_stream(observations: pd.DataFrame, timing: TimeHandling) -> Stream:
    obs = observations.reset_index(drop=True)
    empty = obs.iloc[0:0].assign(processed_at=pd.Series(dtype=float))
    if obs.empty:
        return Stream(processed=empty, dropped=obs.iloc[0:0])
    if timing.mode == "offline":
        out = obs.sort_values(["measured_at", "sensor_id", "observation_id"], kind="stable")
        # Offline: results are only available once all data is in.
        out = out.assign(processed_at=float(obs["delivered_at"].max()))
        return Stream(processed=out.reset_index(drop=True), dropped=obs.iloc[0:0])
    if timing.mode == "naive":
        out = obs.assign(measured_at=obs["delivered_at"], processed_at=obs["delivered_at"])
        out = out.sort_values(["measured_at", "sensor_id", "observation_id"], kind="stable")
        return Stream(processed=out.reset_index(drop=True), dropped=obs.iloc[0:0])

    # Reorder buffer, simulated event by event in arrival order.
    arrival = obs.sort_values(["delivered_at", "measured_at", "sensor_id", "observation_id"], kind="stable")
    measured = arrival["measured_at"].to_numpy(float)
    delivered = arrival["delivered_at"].to_numpy(float)
    index = arrival.index.to_numpy()
    sensor = arrival["sensor_id"].to_numpy(str)
    oid = arrival["observation_id"].to_numpy(str)
    watermark = -np.inf  # latest measured_at already released
    buffer: list[int] = []  # positions into `arrival`
    released: list[tuple[int, float]] = []  # (position, processed_at)
    dropped: list[int] = []

    def release(upto: float, now: float) -> None:
        nonlocal watermark, buffer
        ready = sorted((k for k in buffer if measured[k] <= upto),
                       key=lambda k: (measured[k], sensor[k], oid[k]))
        buffer = [k for k in buffer if measured[k] > upto]
        for k in ready:
            released.append((k, now))
            watermark = max(watermark, measured[k])

    for k in range(len(arrival)):
        if measured[k] < watermark:
            dropped.append(k)  # newer data already processed: too late
        else:
            buffer.append(k)
        release(delivered[k] - timing.buffer_s, delivered[k])
    release(np.inf, float(delivered.max()) if len(delivered) else 0.0)  # flush at the end of the data

    positions = [k for k, _ in released]
    out = obs.loc[index[positions]].assign(processed_at=[now for _, now in released])
    return Stream(processed=out.reset_index(drop=True), dropped=obs.loc[index[dropped]].reset_index(drop=True))
