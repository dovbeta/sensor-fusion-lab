"""Phase 3 figures build with the expected structure."""

import pytest

from sensor_fusion_lab.evaluation import evaluate_tracking
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, simulate_sensors
from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.tracking import TrackerConfig, run_tracker
from sensor_fusion_lab.visualization.tracking_plots import (
    error_figure,
    lifecycle_figure,
    measurements_figure,
    shared_ranges,
    track_styles,
    tracks_figure,
)


@pytest.fixture
def result(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    sim = simulate_sensors(gt, SensorSuiteConfig(1, (SensorConfig("s", rate_hz=2.0, detection_probability=0.8,
                                                                   false_alarms_per_scan=0.5),)))
    tracking = run_tracker(sim.observations, TrackerConfig())
    return gt, sim, tracking, evaluate_tracking(tracking.states, gt, match_distance_m=25.0)


def test_figures_build(result):
    gt, sim, tracking, ev = result
    ranges = shared_ranges(gt, sim.observations)
    measurements = measurements_figure(gt, sim.observations, ranges=ranges)
    assert [t.name for t in measurements.data] == ["measurements"]  # nothing but unlabeled input
    styles = track_styles(tracking.states)
    assert len(styles) >= 2
    names = {t.name for t in tracks_figure(gt, tracking.states, ellipse_sigma=2.0, show_tentative=True).data}
    assert set(styles) <= names
    assert len(error_figure(tracking.states, ev.matches, next(iter(styles))).data) == 4
    assert lifecycle_figure(tracking.states, tracking.events, ev.per_track).layout.title.text.startswith("Track")
