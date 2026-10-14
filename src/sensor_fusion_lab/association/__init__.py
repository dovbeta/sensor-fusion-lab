"""Phase 4: data association - which observation belongs to which track.

An algorithm package: consumes predicted track states and observations only.
"""

from sensor_fusion_lab.association.associate import (
    VARIANTS,
    AssociationConfig,
    ScanAssociation,
    Variant,
    associate_scan,
)
from sensor_fusion_lab.association.assignment import greedy_assignment, optimal_assignment
from sensor_fusion_lab.association.gating import chi2_gate

__all__ = [
    "VARIANTS",
    "AssociationConfig",
    "ScanAssociation",
    "Variant",
    "associate_scan",
    "chi2_gate",
    "greedy_assignment",
    "optimal_assignment",
]
