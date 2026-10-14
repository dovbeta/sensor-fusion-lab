"""Synthetic sensor simulation: ground truth in, observations out.

This is the only place (besides evaluation) that reads ground truth after
Phase 1. Its outputs are split by who may read them:

* ``observations`` - algorithm-visible (see ``sensor_fusion_lab.observations``).
* ``truth_links`` and ``detections`` - the answer key for evaluation: which
  object (if any) produced each observation, and every detection opportunity
  including misses. Never passed to tracking / association / fusion.

Measurement model for a detected object at scan time ``t``::

    z = p_true(t) + v,    v ~ N(0, diag(sx^2, sy^2))

``p_true(t)`` is evaluated exactly at the sensor's own scan time (not
interpolated from the Phase 1 grid), so sensors with any rate and offset see
the correct position.

Random numbers ("common random numbers")
----------------------------------------
For each sensor, the detection draw, the standard-normal noise draw and the
latency draw are made for *every* (scan, object) pair, detected or not, from
the sensor's own stream. Consequently, with the same seed:

* changing ``noise_std`` scales the same noise (errors grow smoothly),
* changing ``detection_probability`` only adds/removes detections,
* false alarms come from a separate stream and are unaffected by both.

This makes parameter comparisons much less noisy than fully fresh draws.

Report order
------------
Within one scan, reports are shuffled before IDs are assigned. Otherwise the
position in the list (objects first, false alarms last) would leak the
answer key to anything that reads the observations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sensor_fusion_lab.observations import OBSERVATION_COLUMNS
from sensor_fusion_lab.rng import component_rng
from sensor_fusion_lab.sensors.config import FieldOfView, SensorConfig, SensorSuiteConfig
from sensor_fusion_lab.simulation.ground_truth import GroundTruth
from sensor_fusion_lab.simulation.motion import evaluate

LINK_COLUMNS = ("observation_id", "sensor_id", "object_id", "is_false_alarm", "true_x", "true_y", "error_x", "error_y")
DETECTION_COLUMNS = ("sensor_id", "scan_index", "scan_time", "object_id", "in_fov", "detected", "observation_id")
AUTO_FOV_MARGIN_FRACTION = 0.10
AUTO_FOV_MIN_MARGIN_M = 50.0


@dataclass(frozen=True, slots=True)
class SensorSimulation:
    config: SensorSuiteConfig
    observations: pd.DataFrame  # algorithm-visible
    truth_links: pd.DataFrame  # evaluator-only
    detections: pd.DataFrame  # evaluator-only
    fields_of_view: dict[str, FieldOfView]  # resolved (auto ones filled in)

    def for_sensor(self, sensor_id: str) -> pd.DataFrame:
        return self.observations[self.observations["sensor_id"] == sensor_id]


def scan_times(sensor: SensorConfig, duration_s: float) -> np.ndarray:
    """Scan instants ``offset + k / rate`` within ``[0, duration]``."""
    if sensor.time_offset_s > duration_s:
        return np.empty(0)
    n = int(np.floor((duration_s - sensor.time_offset_s) * sensor.rate_hz + 1e-9)) + 1
    return sensor.time_offset_s + np.arange(n) / sensor.rate_hz


def auto_field_of_view(gt: GroundTruth) -> FieldOfView:
    """Scenario bounding box plus a margin: 'the sensor sees the whole area'."""
    x, y = gt.states["x"], gt.states["y"]
    pad_x = max(AUTO_FOV_MIN_MARGIN_M, AUTO_FOV_MARGIN_FRACTION * float(x.max() - x.min()))
    pad_y = max(AUTO_FOV_MIN_MARGIN_M, AUTO_FOV_MARGIN_FRACTION * float(y.max() - y.min()))
    return (float(x.min() - pad_x), float(x.max() + pad_x), float(y.min() - pad_y), float(y.max() + pad_y))


def _inside(points: np.ndarray, fov: FieldOfView) -> np.ndarray:
    x_min, x_max, y_min, y_max = fov
    return (points[..., 0] >= x_min) & (points[..., 0] <= x_max) & (points[..., 1] >= y_min) & (points[..., 1] <= y_max)


def _simulate_one(gt: GroundTruth, sensor: SensorConfig, seed: int, fov: FieldOfView):
    sid = sensor.sensor_id
    objects = gt.config.objects
    times = scan_times(sensor, gt.config.duration_s)
    n_scans, n_objects = len(times), len(objects)

    # True positions at the sensor's own scan times: (scans, objects, 2).
    truth = np.stack([evaluate(obj, times)[0] for obj in objects], axis=1) if n_scans else np.empty((0, n_objects, 2))

    rng = component_rng(seed, f"sensor/{sid}")
    u_detect = rng.uniform(size=(n_scans, n_objects))
    z = rng.standard_normal(size=(n_scans, n_objects, 2))
    u_latency = rng.uniform(size=(n_scans, n_objects))

    in_fov = _inside(truth, fov)
    detected = in_fov & (u_detect < sensor.detection_probability)
    measured = truth + z * np.asarray(sensor.noise_std)

    clutter_rng = component_rng(seed, f"sensor/{sid}/false_alarms")
    fa_counts = clutter_rng.poisson(sensor.false_alarms_per_scan, size=n_scans)
    n_fa = int(fa_counts.sum())
    x_min, x_max, y_min, y_max = fov
    fa_xy = np.column_stack([clutter_rng.uniform(x_min, x_max, n_fa), clutter_rng.uniform(y_min, y_max, n_fa)])
    fa_latency_u = clutter_rng.uniform(size=n_fa)
    fa_scan = np.repeat(np.arange(n_scans), fa_counts)

    det_scan, det_obj = np.nonzero(detected)
    scan_index = np.concatenate([det_scan, fa_scan])
    object_index = np.concatenate([det_obj, np.full(n_fa, -1)])
    xy = np.concatenate([measured[det_scan, det_obj], fa_xy]).reshape(-1, 2)
    latency_u = np.concatenate([u_latency[det_scan, det_obj], fa_latency_u])

    # Shuffle within each scan so list position reveals nothing (see module doc).
    order_rng = component_rng(seed, f"sensor/{sid}/report_order")
    order = np.lexsort((order_rng.uniform(size=len(scan_index)), scan_index))
    scan_index, object_index, xy, latency_u = scan_index[order], object_index[order], xy[order], latency_u[order]

    n = len(scan_index)
    observation_ids = np.array([f"{sid}-{k:06d}" for k in range(n)], dtype=object)
    measured_at = times[scan_index] if n else np.empty(0)
    rx, ry = (float(v) for v in sensor.effective_reported_std)
    is_fa = object_index < 0
    object_ids = np.array([objects[i].object_id if i >= 0 else None for i in object_index], dtype=object)

    track_ids = np.full(n, None, dtype=object)
    if sensor.reports_track_ids:
        # Stable per-object ID, numbered in order of first report; a fresh ID
        # for every false alarm. Local to this sensor only.
        assigned: dict[int, str] = {}
        for k in range(n):
            key = int(object_index[k]) if not is_fa[k] else -(k + 1)
            if key not in assigned:
                assigned[key] = f"{sid}-T{len(assigned) + 1}"
            track_ids[k] = assigned[key]

    observations = pd.DataFrame(
        {
            "observation_id": observation_ids,
            "sensor_id": sid,
            "measured_at": measured_at,
            "delivered_at": measured_at + sensor.latency_s + sensor.latency_jitter_s * latency_u,
            "x": xy[:, 0],
            "y": xy[:, 1],
            "cov_xx": rx**2,
            "cov_xy": 0.0,
            "cov_yy": ry**2,
            "class_label": None,
            "sensor_track_id": track_ids,
        },
        columns=list(OBSERVATION_COLUMNS),
    )

    true_xy = np.full((n, 2), np.nan)
    true_xy[~is_fa] = truth[scan_index[~is_fa], object_index[~is_fa]]
    links = pd.DataFrame(
        {
            "observation_id": observation_ids,
            "sensor_id": sid,
            "object_id": object_ids,
            "is_false_alarm": is_fa,
            "true_x": true_xy[:, 0],
            "true_y": true_xy[:, 1],
            "error_x": xy[:, 0] - true_xy[:, 0],
            "error_y": xy[:, 1] - true_xy[:, 1],
        },
        columns=list(LINK_COLUMNS),
    )

    obs_lookup = {(int(s), int(o)): oid for s, o, oid in zip(scan_index, object_index, observation_ids) if o >= 0}
    grid_scan, grid_obj = np.meshgrid(np.arange(n_scans), np.arange(n_objects), indexing="ij")
    grid_scan, grid_obj = grid_scan.ravel(), grid_obj.ravel()
    detections = pd.DataFrame(
        {
            "sensor_id": sid,
            "scan_index": grid_scan,
            "scan_time": times[grid_scan] if n_scans else np.empty(0),
            "object_id": [objects[o].object_id for o in grid_obj],
            "in_fov": in_fov.ravel(),
            "detected": detected.ravel(),
            "observation_id": [obs_lookup.get((int(s), int(o))) for s, o in zip(grid_scan, grid_obj)],
        },
        columns=list(DETECTION_COLUMNS),
    )
    return observations, links, detections


def simulate_sensors(gt: GroundTruth, suite: SensorSuiteConfig) -> SensorSimulation:
    """Run every sensor of ``suite`` over ``gt``. Deterministic for a given seed."""
    suite.validate()
    fovs: dict[str, FieldOfView] = {}
    parts = []
    for sensor in suite.sensors:
        fov = sensor.field_of_view or auto_field_of_view(gt)
        fovs[sensor.sensor_id] = tuple(float(v) for v in fov)
        parts.append(_simulate_one(gt, sensor, suite.seed, fov))

    def combine(index: int, columns: tuple[str, ...]) -> pd.DataFrame:
        frames = [p[index] for p in parts if len(p[index])]
        if not frames:
            return pd.DataFrame(columns=list(columns))
        return pd.concat(frames, ignore_index=True)

    observations = combine(0, OBSERVATION_COLUMNS)
    links = combine(1, LINK_COLUMNS)
    order = np.lexsort((observations["observation_id"].to_numpy(str), observations["measured_at"].to_numpy(float)))
    observations = observations.iloc[order].reset_index(drop=True)
    links = links.set_index("observation_id").loc[observations["observation_id"]].reset_index()[list(LINK_COLUMNS)]
    return SensorSimulation(
        config=suite,
        observations=observations,
        truth_links=links,
        detections=combine(2, DETECTION_COLUMNS),
        fields_of_view=fovs,
    )
