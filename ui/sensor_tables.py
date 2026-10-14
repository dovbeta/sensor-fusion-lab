"""Convert between ``SensorSuiteConfig`` and the editable sensor table on the
Phase 2 page. Pure pandas, no Streamlit.

Blank cells mean "default": blank reported_std = same as noise_std; all four
field-of-view cells blank = automatic (whole scenario area).
"""

from __future__ import annotations

import math

import pandas as pd

from sensor_fusion_lab.sensors.config import SensorConfig, SensorSuiteConfig
from sensor_fusion_lab.simulation.config import ConfigError

SENSOR_COLUMNS = [
    "id", "rate_hz", "time_offset_s", "noise_std_x", "noise_std_y", "reported_std_x", "reported_std_y",
    "detection_probability", "latency_s", "latency_jitter_s", "false_alarms_per_scan",
    "fov_x_min", "fov_x_max", "fov_y_min", "fov_y_max", "reports_track_ids",
]
FLOAT_COLUMNS = [c for c in SENSOR_COLUMNS if c not in ("id", "reports_track_ids")]
FOV_COLUMNS = ["fov_x_min", "fov_x_max", "fov_y_min", "fov_y_max"]


def _blank(value) -> bool:
    return value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, str) and not value.strip()
    )


def sensors_table(suite: SensorSuiteConfig) -> pd.DataFrame:
    rows = []
    for s in suite.sensors:
        fov = s.field_of_view or (None, None, None, None)
        reported = s.reported_std or (None, None)
        rows.append(
            {
                "id": s.sensor_id, "rate_hz": s.rate_hz, "time_offset_s": s.time_offset_s,
                "noise_std_x": s.noise_std[0], "noise_std_y": s.noise_std[1],
                "reported_std_x": reported[0], "reported_std_y": reported[1],
                "detection_probability": s.detection_probability, "latency_s": s.latency_s,
                "latency_jitter_s": s.latency_jitter_s, "false_alarms_per_scan": s.false_alarms_per_scan,
                "fov_x_min": fov[0], "fov_x_max": fov[1], "fov_y_min": fov[2], "fov_y_max": fov[3],
                "reports_track_ids": s.reports_track_ids,
            }
        )
    table = pd.DataFrame(rows, columns=SENSOR_COLUMNS)
    return table.astype({c: float for c in FLOAT_COLUMNS} | {"reports_track_ids": bool})


def suite_from_table(seed: int, table: pd.DataFrame) -> SensorSuiteConfig:
    """Build and validate a suite from the edited table. Empty rows ignored."""
    problems: list[str] = []
    sensors = []
    rows = table.dropna(how="all", subset=[c for c in SENSOR_COLUMNS if c != "reports_track_ids"])
    for number, row in enumerate(rows.to_dict("records"), start=1):
        where = f"sensor row {number}"

        def num(column: str, default: float | None = None) -> float | None:
            value = row.get(column)
            if _blank(value):
                if default is None:
                    problems.append(f"{where}: {column} is empty")
                    return math.nan
                return default
            try:
                return float(value)
            except (TypeError, ValueError):
                problems.append(f"{where}: {column} is not a number: {value!r}")
                return math.nan

        reported_cells = [row.get("reported_std_x"), row.get("reported_std_y")]
        if all(_blank(v) for v in reported_cells):
            reported = None
        elif any(_blank(v) for v in reported_cells):
            problems.append(f"{where}: fill both reported_std_x and reported_std_y, or neither")
            reported = None
        else:
            reported = (num("reported_std_x"), num("reported_std_y"))

        fov_cells = [row.get(c) for c in FOV_COLUMNS]
        if all(_blank(v) for v in fov_cells):
            fov = None
        elif any(_blank(v) for v in fov_cells):
            problems.append(f"{where}: fill all four field-of-view cells, or none (automatic)")
            fov = None
        else:
            fov = tuple(num(c) for c in FOV_COLUMNS)

        sensors.append(
            SensorConfig(
                sensor_id="" if _blank(row.get("id")) else str(row["id"]).strip(),
                rate_hz=num("rate_hz"),
                time_offset_s=num("time_offset_s", 0.0),
                noise_std=(num("noise_std_x"), num("noise_std_y")),
                reported_std=reported,
                detection_probability=num("detection_probability"),
                latency_s=num("latency_s", 0.0),
                latency_jitter_s=num("latency_jitter_s", 0.0),
                false_alarms_per_scan=num("false_alarms_per_scan", 0.0),
                field_of_view=fov,
                reports_track_ids=bool(row.get("reports_track_ids")) if not _blank(row.get("reports_track_ids")) else False,
            )
        )
    if problems:
        raise ConfigError(problems)
    return SensorSuiteConfig(seed=int(seed), sensors=tuple(sensors)).validate()
