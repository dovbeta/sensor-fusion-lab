"""Confidence intervals and paired verdicts."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from sensor_fusion_lab.evaluation.statistics import mean_ci, paired_comparison, summarise


def test_mean_ci_matches_scipy():
    values = np.array([2.0, 4.0, 3.0, 5.0, 6.0])
    mean, low, high, n = mean_ci(values)
    expected = stats.t.interval(0.95, 4, loc=values.mean(), scale=stats.sem(values))
    assert (mean, n) == (4.0, 5)
    assert (low, high) == pytest.approx(expected)


def test_mean_ci_edge_cases():
    assert math.isnan(mean_ci(np.array([]))[0])
    mean, low, _, n = mean_ci(np.array([3.0]))
    assert mean == 3.0 and n == 1 and math.isnan(low)
    assert mean_ci(np.array([1.0, None, 3.0], dtype=object))[3] == 2


def table(fused, a, b, metric="gospa_mean_m", value=1.0):
    rows = []
    for seed, values in enumerate(zip(fused, a, b)):
        for name, v in zip(("fused", "only-a", "only-b"), values):
            rows.append({"sweep_value": value, "seed": seed, "configuration": name, metric: v})
    return pd.DataFrame(rows)


def test_paired_detects_consistent_improvement_despite_overlap():
    rng = np.random.default_rng(0)
    common = rng.normal(10, 3, 12)  # large shared seed-to-seed variation
    results = table(common - 0.5, common, common + 5)
    row = paired_comparison(results, ["gospa_mean_m"]).iloc[0]
    assert row["best_single"] == "only-a"
    assert row["verdict"] == "fusion better" and row["ci_high"] < 0


def test_paired_no_significant_difference_and_worse():
    rng = np.random.default_rng(1)
    a = rng.normal(10, 1, 10)
    same = paired_comparison(table(a + rng.normal(0, 1, 10), a, a + 5), ["gospa_mean_m"]).iloc[0]
    assert same["verdict"] == "no significant difference"
    worse = paired_comparison(table(a + 2, a, a + 5), ["gospa_mean_m"]).iloc[0]
    assert worse["verdict"] == "fusion worse"


def test_higher_is_better_and_target_metrics():
    up = paired_comparison(table([0.9] * 3 + [0.95] * 3, [0.8] * 6, [0.5] * 6, metric="mota"), ["mota"]).iloc[0]
    assert up["verdict"] == "fusion better"
    nees = paired_comparison(table([2.1, 1.9, 2.05, 1.95], [5.0, 5.2, 4.8, 5.1], [9.0] * 4, metric="mean_position_nees"),
                             ["mean_position_nees"]).iloc[0]
    assert nees["verdict"] == "fusion better"  # closer to 2


def test_too_few_runs():
    row = paired_comparison(table([1.0], [2.0], [3.0]), ["gospa_mean_m"]).iloc[0]
    assert row["verdict"] == "too few runs"


def test_summarise_shapes():
    results = table([1.0, 2.0], [3.0, 4.0], [5.0, 6.0])
    summary = summarise(results, ["gospa_mean_m"])
    assert len(summary) == 3
    assert summary.set_index("configuration").loc["fused", "mean"] == 1.5


def test_plain_difference_is_reported_for_display():
    row = paired_comparison(table([0.9, 0.92, 0.91], [0.8, 0.81, 0.79], [0.5] * 3, metric="mota"), ["mota"]).iloc[0]
    assert row["diff_mean"] == pytest.approx(0.11)  # fused - best, in MOTA units
    assert row["diff_ci_low"] < row["diff_mean"] < row["diff_ci_high"]
    assert row["badness_diff_mean"] == pytest.approx(-0.11)  # sign flipped: higher is better
