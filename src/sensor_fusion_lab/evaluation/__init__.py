"""Evaluation against ground truth. The only algorithm-side package allowed
to read the answer key - and only to score results, never to produce them."""

from sensor_fusion_lab.evaluation.association import AssociationEvaluation, evaluate_association
from sensor_fusion_lab.evaluation.tracking import TrackingEvaluation, evaluate_tracking

__all__ = ["AssociationEvaluation", "evaluate_association", "TrackingEvaluation", "evaluate_tracking"]
