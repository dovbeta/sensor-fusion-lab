"""Phase 2: synthetic sensors that observe the ground truth imperfectly.

Reads ground truth (it is a simulator), so algorithm packages must not import
it. Algorithms use ``sensor_fusion_lab.observations`` instead.
"""

from sensor_fusion_lab.sensors.config import (
    SensorConfig,
    SensorSuiteConfig,
    sensor_to_dict,
    suite_from_dict,
    suite_to_dict,
)
from sensor_fusion_lab.sensors.simulate import SensorSimulation, scan_times, simulate_sensors

__all__ = [
    "SensorConfig",
    "SensorSimulation",
    "SensorSuiteConfig",
    "scan_times",
    "sensor_to_dict",
    "simulate_sensors",
    "suite_from_dict",
    "suite_to_dict",
]
