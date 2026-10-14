"""Association inside the tracker: configuration, diagnostics, behaviour."""

from dataclasses import replace

import pandas as pd
import pytest

from sensor_fusion_lab.tracking import TrackerConfig, TrackerConfigError, run_tracker
from sensor_fusion_lab.tracking.tracker import ASSIGNED, LOST, OUTSIDE
from tests.test_tracker import observations, straight_line

BASE = TrackerConfig(process_noise_q=0.1, gate_distance_m=20.0, tentative_timeout_s=1.5, confirmed_timeout_s=3.5)


def test_defaults_are_the_phase3_baseline():
    config = TrackerConfig()
    assert (config.gating, config.assignment, config.cost, config.confirmed_first) == \
        ("euclidean", "greedy", "distance", False)


def test_old_configs_without_association_keys_still_load():
    old = {k: v for k, v in BASE.to_dict().items() if k not in ("gating", "gate_probability", "assignment", "cost",
                                                                  "confirmed_first")}
    assert TrackerConfig.from_dict(old) == BASE


def test_invalid_association_settings():
    with pytest.raises(TrackerConfigError, match="likelihood"):
        replace(BASE, cost="likelihood").validate()
    with pytest.raises(TrackerConfigError, match="gate_probability"):
        replace(BASE, gating="mahalanobis", gate_probability=2.0).validate()


@pytest.mark.parametrize("variant", [
    dict(),
    dict(assignment="optimal", confirmed_first=True),
    dict(gating="mahalanobis", assignment="optimal", confirmed_first=True),
    dict(gating="mahalanobis", assignment="optimal", cost="likelihood", confirmed_first=True),
])
def test_every_variant_tracks_separated_objects(variant):
    obs = observations(straight_line(30) + straight_line(30, v=(0.0, 5.0), start=(300.0, 0.0)))
    result = run_tracker(obs, replace(BASE, **variant))
    confirmed = result.states[result.states["status"] == "confirmed"]
    assert confirmed["track_id"].nunique() == 2


def test_diagnostics_are_consistent_with_decisions():
    obs = observations(straight_line(15) + straight_line(15, start=(0.0, 15.0)) + [(5.0, 25.0, 30.0)])
    result = run_tracker(obs, replace(BASE, gating="mahalanobis", assignment="optimal"))
    cand, dec = result.candidates, result.decisions
    assert set(cand["outcome"]) <= {ASSIGNED, LOST, OUTSIDE}
    assigned = cand[cand["assigned"]].set_index(["t", "observation_id"])["track_id"].sort_index()
    updates = dec[dec["action"] == "update"].set_index(["t", "observation_id"])["track_id"].sort_index()
    pd.testing.assert_series_equal(assigned, updates)
    assert (cand[cand["outcome"] == OUTSIDE]["in_gate"] == False).all()  # noqa: E712
    # A prediction for every track alive at a scan before its update.
    first_scan_after_birth = result.states.groupby("track_id")["t"].min()
    for track_id, group in result.predictions.groupby("track_id"):
        assert group["t"].min() > first_scan_after_birth[track_id]


def test_close_objects_create_ambiguous_candidates():
    # Two parallel objects 3 m apart, measured with 1 m noise: both observations sit in both gates.
    obs = observations(straight_line(10) + straight_line(10, start=(0.0, 3.0)))
    cand = run_tracker(obs, BASE).candidates
    in_gate = cand[cand["in_gate"]]
    assert (in_gate.groupby(["t", "observation_id"]).size() > 1).any()
    assert (cand["outcome"] == LOST).any()
