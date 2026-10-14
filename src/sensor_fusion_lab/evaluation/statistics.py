"""Statistics over repeated runs: is a difference real or just noise?

One run uses one random seed: one realisation of sensor noise, misses and
false alarms. Repeat with N seeds and every metric becomes a sample.

* **Mean and 95 % confidence interval** (Student t, N - 1 degrees of
  freedom): if we repeated the whole study many times, intervals built this
  way would contain the true mean 95 % of the time.
* **Paired comparison.** Fused and single-sensor configurations are run on
  the *same* seeds, i.e. the same noise realisations. So we look at the
  per-seed difference (fused - baseline): shared luck cancels out and much
  smaller real differences become visible than by comparing two separate
  means.
* **Verdict.** "better"/"worse" only if the 95 % interval of the mean
  difference excludes zero; otherwise "no significant difference". The
  verdict is computed on "badness" (sign flipped for higher-is-better
  metrics, distance from 2 for NEES); ``diff_*`` columns give the plain
  difference fused - best single for display.

Limitations: one fixed scenario (ground truth), synthetic sensors, and many
metrics x settings compared at once - at 95 % roughly 1 in 20 comparisons
looks significant by chance alone.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

# How to compare each metric: "lower" / "higher" is better, or "target" (closer to a value).
METRIC_DIRECTIONS: dict[str, tuple[str, float | None]] = {
    "gospa_mean_m": ("lower", None),
    "mota": ("higher", None),
    "motp_m": ("lower", None),
    "idf1": ("higher", None),
    "position_rmse_m": ("lower", None),
    "velocity_rmse_mps": ("lower", None),
    "mean_position_nees": ("target", 2.0),
    "coverage": ("higher", None),
    "clear_id_switches": ("lower", None),
    "fragmentations": ("lower", None),
    "duplicate_tracks": ("lower", None),
    "false_tracks": ("lower", None),
    "mostly_tracked": ("higher", None),
    "mostly_lost": ("lower", None),
    "association_accuracy": ("higher", None),
}


def badness(values: pd.Series | np.ndarray | float, metric: str):
    """Transform so that lower is always better."""
    direction, target = METRIC_DIRECTIONS[metric]
    if direction == "lower":
        return values
    if direction == "higher":
        return -values
    return abs(values - target)


def mean_ci(values: np.ndarray, level: float = 0.95) -> tuple[float, float, float, int]:
    values = np.asarray([v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))], float)
    n = len(values)
    if n == 0:
        return math.nan, math.nan, math.nan, 0
    mean = float(values.mean())
    if n < 2:
        return mean, math.nan, math.nan, n
    half = float(student_t.ppf(0.5 + level / 2, n - 1) * values.std(ddof=1) / math.sqrt(n))
    return mean, mean - half, mean + half, n


def summarise(results: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean, std and 95 % CI per (sweep value, configuration, metric)."""
    rows = []
    for (value, config), group in results.groupby(["sweep_value", "configuration"], sort=False):
        for metric in metrics:
            sample = pd.to_numeric(group[metric], errors="coerce").to_numpy(float)
            mean, low, high, n = mean_ci(sample)
            rows.append({"sweep_value": value, "configuration": config, "metric": metric, "mean": mean,
                         "std": float(np.nanstd(sample, ddof=1)) if n > 1 else math.nan,
                         "ci_low": low, "ci_high": high, "n": n})
    return pd.DataFrame(rows)


def paired_comparison(results: pd.DataFrame, metrics: list[str], fused: str = "fused") -> pd.DataFrame:
    """Fused vs the best single-sensor configuration (by mean, per setting),
    using per-seed differences of the 'badness' (lower = better)."""
    rows = []
    for value, at_value in results.groupby("sweep_value", sort=False):
        singles = [c for c in at_value["configuration"].unique() if c != fused]
        if fused not in set(at_value["configuration"]) or not singles:
            continue
        for metric in metrics:
            table = at_value.pivot_table(index="seed", columns="configuration", values=metric, aggfunc="first")
            table = table.apply(pd.to_numeric, errors="coerce")
            means = {c: float(np.nanmean(badness(table[c], metric))) for c in singles if c in table}
            means = {c: m for c, m in means.items() if not math.isnan(m)}
            if not means or fused not in table:
                continue
            best = min(means, key=means.get)
            diff = (badness(table[fused], metric) - badness(table[best], metric)).dropna().to_numpy(float)
            mean, low, high, n = mean_ci(diff)
            raw_mean, raw_low, raw_high, _ = mean_ci((table[fused] - table[best]).dropna().to_numpy(float))
            if n < 2 or math.isnan(low):
                verdict = "too few runs"
            elif high < 0:
                verdict = "fusion better"
            elif low > 0:
                verdict = "fusion worse"
            else:
                verdict = "no significant difference"
            rows.append({"sweep_value": value, "metric": metric, "best_single": best,
                         "fused_mean": float(np.nanmean(table[fused])), "best_single_mean": float(np.nanmean(table[best])),
                         "diff_mean": raw_mean, "diff_ci_low": raw_low, "diff_ci_high": raw_high,
                         "badness_diff_mean": mean, "ci_low": low, "ci_high": high, "n": n, "verdict": verdict})
    return pd.DataFrame(rows)
