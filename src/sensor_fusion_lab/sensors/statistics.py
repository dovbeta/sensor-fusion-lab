"""Per-sensor statistics: does each simulated sensor behave as configured?

These use the answer key (truth links), so they are diagnostics of the
*simulation*, not something an algorithm could compute.

Key quantities
--------------
* ``pd_empirical`` = detections / opportunities (object inside the field of
  view at a scan). Close to ``detection_probability``, but not equal: it is a
  random sample (binomial). With n opportunities its standard deviation is
  sqrt(p (1 - p) / n).
* ``rmse_m`` = sqrt(mean(err_x^2 + err_y^2)) over true detections. For
  Gaussian noise the expected value is sqrt(sx^2 + sy^2).
* ``mean_nees`` - normalised estimation error squared, using the covariance
  the sensor *reported*:  NEES = e^T R^-1 e.  If the reported covariance is
  honest, NEES follows a chi-square distribution with 2 degrees of freedom,
  whose mean is **2**. Much larger: the sensor is over-confident (claims to
  be more precise than it is). Much smaller: it is conservative.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from sensor_fusion_lab.sensors.simulate import SensorSimulation, scan_times


def sensor_statistics(sim: SensorSimulation, duration_s: float) -> pd.DataFrame:
    rows = []
    for sensor in sim.config.sensors:
        sid = sensor.sensor_id
        obs = sim.observations[sim.observations["sensor_id"] == sid]
        links = sim.truth_links[sim.truth_links["sensor_id"] == sid]
        det = sim.detections[sim.detections["sensor_id"] == sid]
        true = links[~links["is_false_alarm"].astype(bool)]
        n_scans = len(scan_times(sensor, duration_s))
        opportunities = int(det["in_fov"].sum())
        hits = int(det["detected"].sum())
        ex, ey = true["error_x"].to_numpy(float), true["error_y"].to_numpy(float)
        rx, ry = sensor.effective_reported_std
        latency = (obs["delivered_at"] - obs["measured_at"]).to_numpy(float)
        rows.append(
            {
                "sensor_id": sid,
                "scans": n_scans,
                "observations": len(obs),
                "true_detections": hits,
                "false_alarms": int(links["is_false_alarm"].astype(bool).sum()),
                "missed": opportunities - hits,
                "opportunities": opportunities,
                "pd_configured": sensor.detection_probability,
                "pd_empirical": hits / opportunities if opportunities else np.nan,
                "fa_per_scan_configured": sensor.false_alarms_per_scan,
                "fa_per_scan_empirical": (len(links) - len(true)) / n_scans if n_scans else np.nan,
                "rmse_m": float(np.sqrt(np.mean(ex**2 + ey**2))) if len(true) else np.nan,
                "rmse_expected_m": float(np.hypot(*sensor.noise_std)),
                "mean_nees": float(np.mean(ex**2 / rx**2 + ey**2 / ry**2)) if len(true) else np.nan,
                "latency_mean_s": float(latency.mean()) if len(latency) else np.nan,
                "latency_max_s": float(latency.max()) if len(latency) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def out_of_order_fraction(observations: pd.DataFrame) -> float:
    """Share of observations that arrive after a *later-measured* one.

    A fusion engine processing in arrival order would see time go backwards
    for these. Caused by different latencies between (or jitter within)
    sensors.
    """
    if len(observations) < 2:
        return 0.0
    arrival = observations.sort_values(["delivered_at", "observation_id"], kind="stable")
    measured = arrival["measured_at"].to_numpy(float)
    latest_before = np.maximum.accumulate(np.concatenate([[-np.inf], measured[:-1]]))
    return float(np.mean(measured < latest_before))


def suite_metrics(sim: SensorSimulation, duration_s: float) -> dict[str, Any]:
    stats = sensor_statistics(sim, duration_s)
    per_sensor = {
        row["sensor_id"]: {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items() if k != "sensor_id"}
        for row in stats.to_dict("records")
    }
    return {
        "n_sensors": len(sim.config.sensors),
        "n_observations": len(sim.observations),
        "n_false_alarms": int(sim.truth_links["is_false_alarm"].astype(bool).sum()) if len(sim.truth_links) else 0,
        "out_of_order_fraction": out_of_order_fraction(sim.observations),
        "fields_of_view": {k: list(v) for k, v in sim.fields_of_view.items()},
        "per_sensor": per_sensor,
    }
