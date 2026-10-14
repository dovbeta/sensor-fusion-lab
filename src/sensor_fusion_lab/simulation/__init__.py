"""Synthetic world simulation. Phase 1: ground-truth object motion."""

from sensor_fusion_lab.simulation.config import (
    ConfigError,
    Maneuver,
    ObjectSpec,
    ScenarioConfig,
    scenario_from_dict,
    scenario_to_dict,
)
from sensor_fusion_lab.simulation.ground_truth import GroundTruth, simulate_ground_truth, time_grid
from sensor_fusion_lab.simulation.random_scenario import RandomScenarioSpec, generate_random_scenario

__all__ = [
    "ConfigError",
    "GroundTruth",
    "Maneuver",
    "ObjectSpec",
    "RandomScenarioSpec",
    "ScenarioConfig",
    "generate_random_scenario",
    "scenario_from_dict",
    "scenario_to_dict",
    "simulate_ground_truth",
    "time_grid",
]
