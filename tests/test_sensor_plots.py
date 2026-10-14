"""Phase 2 figure builders: structure, not pixels."""

import numpy as np
import pytest

from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, simulate_sensors
from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.visualization.sensor_plots import (
    MAX_ELLIPSES_PER_SENSOR,
    detection_timeline_figure,
    ellipse_paths,
    error_cloud_figure,
    latency_figure,
    sensor_map_figure,
)


@pytest.fixture
def run(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    suite = SensorSuiteConfig(3, (SensorConfig("a", rate_hz=20.0, false_alarms_per_scan=1.0, detection_probability=0.7),
                                  SensorConfig("b", reported_std=(1.0, 2.0))))
    return gt, simulate_sensors(gt, suite)


def test_ellipse_is_k_sigma_contour():
    cov = np.array([[[4.0, 0.0], [0.0, 1.0]]])
    x, y = ellipse_paths(np.array([[10.0, 5.0]]), cov, k=2.0)
    x, y = x[~np.isnan(x)], y[~np.isnan(y)]
    # Every point satisfies (p - c)^T C^-1 (p - c) = k^2.
    np.testing.assert_allclose((x - 10.0) ** 2 / 4.0 + (y - 5.0) ** 2 / 1.0, 4.0)


def test_ellipse_handles_correlation():
    cov = np.array([[[2.0, 1.2], [1.2, 1.0]]])
    x, y = ellipse_paths(np.zeros((1, 2)), cov, k=1.0)
    points = np.column_stack([x, y])[~np.isnan(x)]
    nees = np.einsum("ni,ij,nj->n", points, np.linalg.inv(cov[0]), points)
    np.testing.assert_allclose(nees, 1.0)


def test_map_truth_toggle_hides_answer_key(run):
    gt, sim = run
    revealed = {t.name for t in sensor_map_figure(gt, sim).data}
    hidden = {t.name for t in sensor_map_figure(gt, sim, reveal_truth=False).data}
    assert {"detections", "false alarms", "missed (true position)"} <= revealed
    assert "false alarms" not in hidden and "missed (true position)" not in hidden and "observations" in hidden


def test_map_caps_ellipses(run):
    gt, sim = run
    fig = sensor_map_figure(gt, sim, ["a"], ellipse_sigma=2.0)
    ellipse = next(t for t in fig.data if "uncertainty" in (t.name or ""))
    assert np.sum(np.isnan(np.asarray(ellipse.x, float))) <= MAX_ELLIPSES_PER_SENSOR


def test_other_figures_build(run):
    gt, sim = run
    assert len(detection_timeline_figure(sim, gt.object_ids).data) == 2 * 3
    assert "inside reported 2σ" in error_cloud_figure(sim, "b").layout.title.text
    assert len(latency_figure(sim).data) == 2
