"""Phase 4 figures build, and the scan view zooms to where the decisions are."""

import pytest

from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.evaluation.association import FALSE_ALARM, evaluate_association
from sensor_fusion_lab.experiments.association_runs import variant_tracker
from sensor_fusion_lab.sensors import SensorConfig, SensorSuiteConfig, simulate_sensors
from sensor_fusion_lab.simulation import simulate_ground_truth
from sensor_fusion_lab.tracking import TrackerConfig, run_tracker
from sensor_fusion_lab.visualization.association_plots import (
    ambiguity_timeline,
    d2_histogram,
    scan_figure,
    scan_times,
    variant_comparison_figure,
)
from tests.conftest import cv, make_config


@pytest.fixture
def scene():
    gt = simulate_ground_truth(make_config(cv("a", (0, 0), (10, 0)), cv("b", (0, 8), (10, 0)),
                                           cv("far", (2000, 2000), (0, -10)), duration_s=20.0, dt_s=1.0))
    sim = simulate_sensors(gt, SensorSuiteConfig(3, (SensorConfig("s", rate_hz=2.0, noise_std=(4.0, 4.0),
                                                                  false_alarms_per_scan=0.3),)))
    tracker = variant_tracker(TrackerConfig(gate_distance_m=20.0), "gnn_likelihood")
    tracking = run_tracker(sim.observations, tracker)
    return gt, sim, tracker, tracking, evaluate_association(tracking.decisions, tracking.candidates, tracking.events,
                                                            sim.truth_links)


def test_scan_figure_and_zoom(scene):
    gt, sim, tracker, tracking, ev = scene
    t = ev.per_scan.sort_values("ambiguous_observations").iloc[-1]["t"]
    links = sim.truth_links.set_index("observation_id")
    sources = links["object_id"].astype(object).where(~links["is_false_alarm"], FALSE_ALARM)
    fig = scan_figure(t, tracking.states, tracking.predictions, tracking.candidates, tracking.decisions,
                      sim.observations, tracker.association, sources=sources, verdicts=ev.decisions)
    x0, x1 = fig.layout.xaxis.range
    assert x1 - x0 < 500  # zoomed onto the close pair, not the whole 2 km scene
    whole = scan_figure(t, tracking.states, tracking.predictions, tracking.candidates, tracking.decisions,
                        sim.observations, tracker.association, zoom=False)
    assert whole.layout.xaxis.range is None


def test_other_figures(scene):
    gt, sim, tracker, tracking, ev = scene
    assert len(scan_times(tracking.predictions, tracking.decisions)) > 10
    assert len(ambiguity_timeline(ev.per_scan).data) == 2
    assert len(d2_histogram(ev.correct_pair_d2, 0.99).data) == 2
    fig = variant_comparison_figure({n: {"id_switches": 1} for n in VARIANTS}, {n: v.label for n, v in VARIANTS.items()})
    assert len(fig.data) == len(VARIANTS)
