"""Sensor table <-> config conversion for the Phase 2 editor."""

import numpy as np
import pytest

from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig
from sensor_fusion_lab.simulation import ConfigError
from ui.sensor_tables import sensors_table, suite_from_table

SUITE = SensorSuiteConfig(
    5,
    (
        SensorConfig("a", rate_hz=5.0, noise_std=(8.0, 8.0), false_alarms_per_scan=0.2),
        SensorConfig("b", rate_hz=1.0, time_offset_s=0.13, noise_std=(2.0, 3.0), reported_std=(1.0, 1.0),
                     field_of_view=(0.0, 100.0, -5.0, 5.0), reports_track_ids=True),
    ),
)


def test_round_trip():
    assert suite_from_table(5, sensors_table(SUITE)) == SUITE


def test_blank_cells_use_defaults_and_empty_rows_are_ignored():
    table = sensors_table(SUITE)
    table.loc[0, ["time_offset_s", "latency_s", "false_alarms_per_scan"]] = np.nan
    table.loc[len(table)] = [None] * len(table.columns)
    suite = suite_from_table(5, table)
    assert len(suite.sensors) == 2
    assert suite.sensors[0].false_alarms_per_scan == 0.0 and suite.sensors[0].reported_std is None


@pytest.mark.parametrize(
    "column, value, fragment",
    [
        ("fov_x_min", np.nan, "all four field-of-view"),
        ("reported_std_x", np.nan, "both reported_std"),
        ("rate_hz", np.nan, "rate_hz is empty"),
    ],
)
def test_partial_rows_rejected(column, value, fragment):
    table = sensors_table(SUITE)
    table.loc[1, column] = value
    with pytest.raises(ConfigError) as info:
        suite_from_table(5, table)
    assert any(fragment in p for p in info.value.problems)
