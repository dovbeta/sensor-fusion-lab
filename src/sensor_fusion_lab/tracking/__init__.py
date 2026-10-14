"""Phase 3: tracking. Consumes observations only - never ground truth.

``tests/test_truth_boundary.py`` enforces that nothing here imports
``sensor_fusion_lab.simulation`` or ``sensor_fusion_lab.sensors``.
"""

from sensor_fusion_lab.tracking.tracker import (
    CONFIRMED,
    TENTATIVE,
    TrackerConfig,
    TrackerConfigError,
    TrackingResult,
    covariance_from_row,
    run_tracker,
)

__all__ = [
    "CONFIRMED",
    "TENTATIVE",
    "TrackerConfig",
    "TrackerConfigError",
    "TrackingResult",
    "covariance_from_row",
    "run_tracker",
]
