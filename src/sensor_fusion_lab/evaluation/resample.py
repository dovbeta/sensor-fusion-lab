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
from sensor_fusion_lab.tracking.tracker import COV_COLUMNS, STATE_COLUMNS


def resample_states(states: pd.DataFrame, events: pd.DataFrame, times: np.ndarray, process_noise_q: float) -> pd.DataFrame:
    times = np.asarray(times, float)
    ended = dict(zip(events["track_id"], events["ended_at"]))
    index_pairs = [(i, j) for i in range(4) for j in range(i, 4)]
    rows = []
    for track_id, track in states.groupby("track_id", sort=False):
        track = track.sort_values("t", kind="stable").drop_duplicates("t", keep="last")
        t_states = track["t"].to_numpy(float)
        end = ended.get(track_id, math.nan)
        last = end if not (isinstance(end, float) and math.isnan(end)) else t_states[-1] + 1e-9
        grid = times[(times >= t_states[0]) & (times < last)]
        if not len(grid):
            continue
        k = np.searchsorted(t_states, grid, side="right") - 1
        x = track[["x", "y", "vx", "vy"]].to_numpy(float)
        P = np.zeros((len(track), 4, 4))
        for name, (i, j) in zip(COV_COLUMNS, index_pairs):
            P[:, i, j] = P[:, j, i] = track[name].to_numpy(float)
        status = track["status"].to_numpy(object)
        hits = track["hits"].to_numpy(int)
        for n, t in enumerate(grid):
            # Same call as the tracker uses, so results are bit-identical to it.
            xp, Pp = kalman.predict(x[k[n]], P[k[n]], float(t - t_states[k[n]]), process_noise_q)
            row = {"track_id": track_id, "t": float(t), "status": status[k[n]], "updated": False,
                   "observation_id": None, "hits": int(hits[k[n]]), "x": xp[0], "y": xp[1], "vx": xp[2],
                   "vy": xp[3], "nis": math.nan}
            row.update({name: Pp[i, j] for name, (i, j) in zip(COV_COLUMNS, index_pairs)})
            rows.append(row)
    out = pd.DataFrame(rows, columns=STATE_COLUMNS)
    return out.sort_values(["t", "track_id"], kind="stable").reset_index(drop=True)
