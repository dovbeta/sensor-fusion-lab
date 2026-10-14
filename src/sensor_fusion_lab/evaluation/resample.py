"""Put tracker outputs from different configurations on a common time grid.

A 5 Hz configuration produces estimates every 0.2 s, a 1 Hz one every 1 s,
and each estimate is taken right after an update. Scoring each at its own
times compares different things: a slow sensor is only ever judged at the
moment it is freshest. For a fair comparison we ask every configuration the
same question: "what is your best estimate of every object at time t?" for a
fixed set of times t.

The answer is the track's most recent estimate, predicted forward to t with
the tracker's own motion model (this is exactly what a user of the system
would see between updates). A track is counted from its first estimate until
it is deleted (or, if it survives, until its last estimate).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sensor_fusion_lab.tracking import kalman
from sensor_fusion_lab.tracking.tracker import COV_COLUMNS, STATE_COLUMNS, covariance_from_row


def resample_states(states: pd.DataFrame, events: pd.DataFrame, times: np.ndarray, process_noise_q: float) -> pd.DataFrame:
    ended = dict(zip(events["track_id"], events["ended_at"]))
    rows = []
    for track_id, track in states.groupby("track_id", sort=False):
        track = track.sort_values("t", kind="stable").drop_duplicates("t", keep="last")
        t_states = track["t"].to_numpy(float)
        end = ended.get(track_id, math.nan)
        last = end if not (isinstance(end, float) and math.isnan(end)) else t_states[-1] + 1e-9
        mask = (times >= t_states[0]) & (times < last)
        for t in times[mask]:
            k = int(np.searchsorted(t_states, t, side="right") - 1)
            row = track.iloc[k]
            x, P = kalman.predict(row[["x", "y", "vx", "vy"]].to_numpy(float), covariance_from_row(row),
                                  float(t - t_states[k]), process_noise_q)
            out = {"track_id": track_id, "t": float(t), "status": row["status"], "updated": False,
                   "observation_id": None, "hits": int(row["hits"]), "x": x[0], "y": x[1], "vx": x[2], "vy": x[3],
                   "nis": math.nan}
            out.update({name: P[i, j] for name, (i, j) in zip(COV_COLUMNS, [(i, j) for i in range(4) for j in range(i, 4)])})
            rows.append(out)
    return pd.DataFrame(rows, columns=STATE_COLUMNS).sort_values(["t", "track_id"], kind="stable").reset_index(drop=True)
