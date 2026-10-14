"""Figure builders produce the expected structure (not pixel tests)."""

import numpy as np

from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.visualization.ground_truth_plots import (
    MAX_ANIMATION_FRAMES,
    PALETTE,
    _arrow_angle,
    animated_figure,
    comparison_figure,
    object_style,
    speed_figure,
    trajectory_figure,
)
from tests.conftest import cv, make_config


def test_trajectory_figure_has_one_legend_entry_per_object(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    fig = trajectory_figure(gt, step=3)
    legend = [t.name for t in fig.data if t.showlegend is not False]
    assert legend == ["a", "b"]
    assert fig.layout.yaxis.scaleanchor == "x"  # equal scale on both axes


def test_arrow_angle_points_along_velocity():
    # Plotly arrow: 0 deg = up, clockwise. East -> 90, North -> 0, West -> -90.
    np.testing.assert_allclose(_arrow_angle(np.array([1, 0, -1]), np.array([0, 1, 0])), [90, 0, -90])


def test_object_styles_unique_beyond_palette():
    styles = [object_style(i) for i in range(len(PALETTE) * 2)]
    assert len(set(styles)) == len(styles)


def test_animation_is_capped():
    gt = simulate_ground_truth(make_config(cv(), duration_s=1000.0, dt_s=0.5))
    fig = animated_figure(gt)
    assert 1 < len(fig.frames) <= MAX_ANIMATION_FRAMES


def test_other_figures_build(two_object_config):
    gt = simulate_ground_truth(two_object_config)
    assert len(speed_figure(gt).data) == 2
    assert len(comparison_figure(gt, gt, "A", "B").data) == 4
