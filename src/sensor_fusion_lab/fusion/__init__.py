"""Phase 5: centralized observation-level sensor fusion.

An algorithm package: consumes observations only (enforced by
``tests/test_truth_boundary.py``).
"""

from sensor_fusion_lab.fusion.adapters import SensorAdapterConfig, apply_adapters, correlated_copy
from sensor_fusion_lab.fusion.engine import CORRELATED_COPY_ID, FusionConfig, FusionResult, run_fusion
from sensor_fusion_lab.fusion.timing import MODES, Stream, TimeHandling, order_stream

__all__ = [
    "CORRELATED_COPY_ID",
    "MODES",
    "FusionConfig",
    "FusionResult",
    "SensorAdapterConfig",
    "Stream",
    "TimeHandling",
    "apply_adapters",
    "correlated_copy",
    "order_stream",
    "run_fusion",
]
