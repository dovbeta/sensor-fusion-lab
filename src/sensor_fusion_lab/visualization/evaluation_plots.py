"""Plotly figures for Phase 6 (Monte Carlo evaluation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sensor_fusion_lab.evaluation.statistics import METRIC_DIRECTIONS
from sensor_fusion_lab.visualization.ground_truth_plots import PALETTE
from sensor_fusion_lab.visualization.sensor_plots import TRUTH_COLOR

METRIC_LABELS = {
    "gospa_mean_m": "GOSPA [m]",
    "mota": "MOTA",
    "motp_m": "MOTP [m]",
    "idf1": "IDF1",
    "position_rmse_m": "Position RMSE [m]",
    "velocity_rmse_mps": "Velocity RMSE [m/s]",
    "mean_position_nees": "Mean NEES",
    "coverage": "Coverage",
    "clear_id_switches": "ID switches (CLEAR)",
    "fragmentations": "Fragmentations",
    "duplicate_tracks": "Duplicate tracks",
    "false_tracks": "False tracks",
    "mostly_tracked": "Mostly tracked objects",
    "mostly_lost": "Mostly lost objects",
    "association_accuracy": "Association accuracy",
}


def direction_note(metric: str) -> str:
    direction, target = METRIC_DIRECTIONS[metric]
    if direction == "target":
        return f"closer to {target:g} is better"
    return f"{direction} is better"


def _is_numeric_sweep(values) -> bool:
    return all(isinstance(v, (int, float, np.floating, np.integer)) for v in values)


def sweep_figure(summary: pd.DataFrame, metric: str, colors: dict[str, str], x_label: str) -> go.Figure:
    """Mean ± 95 % CI per configuration across the sweep (or one setting)."""
    data = summary[summary["metric"] == metric]
    numeric = _is_numeric_sweep(data["sweep_value"].unique())
    fig = go.Figure()
    for config, group in data.groupby("configuration", sort=False):
        group = group.sort_values("sweep_value") if numeric else group
        error = dict(type="data", symmetric=False, array=(group["ci_high"] - group["mean"]).to_numpy(),
                     arrayminus=(group["mean"] - group["ci_low"]).to_numpy(), thickness=1.5, width=6)
        kwargs = dict(name=config, marker=dict(color=colors.get(config, TRUTH_COLOR)), error_y=error,
                      hovertemplate=f"{config}<br>%{{x}}<br>mean %{{y:.3f}}<extra></extra>")
        if numeric and len(group) > 1:
            fig.add_trace(go.Scatter(x=group["sweep_value"], y=group["mean"], mode="lines+markers",
                                     line=dict(color=colors.get(config, TRUTH_COLOR),
                                               width=2.5 if config == "fused" else 1.5), **kwargs))
        else:
            fig.add_trace(go.Bar(x=[str(v) for v in group["sweep_value"]], y=group["mean"], **kwargs))
    if METRIC_DIRECTIONS[metric][0] == "target":
        fig.add_hline(y=METRIC_DIRECTIONS[metric][1], line=dict(color=TRUTH_COLOR, dash="dash"))
    fig.update_layout(title=f"{METRIC_LABELS.get(metric, metric)} — mean and 95 % confidence interval "
                            f"({direction_note(metric)})", xaxis_title=x_label,
                      yaxis_title=METRIC_LABELS.get(metric, metric), barmode="group", height=400,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    return fig


def paired_figure(paired: pd.DataFrame, metric: str, x_label: str) -> go.Figure:
    """Per-seed difference fused − best single sensor, mean ± 95 % CI.
    Plotted as 'badness' (sign flipped where higher is better): below zero = fusion better."""
    data = paired[paired["metric"] == metric]
    fig = go.Figure()
    labels = [str(v) for v in data["sweep_value"]]
    colors = [{"fusion better": PALETTE[2], "fusion worse": PALETTE[7]}.get(v, TRUTH_COLOR) for v in data["verdict"]]
    fig.add_trace(go.Scatter(
        x=labels, y=data["badness_diff_mean"], mode="markers+text", text=data["verdict"], textposition="top center",
        marker=dict(size=11, color=colors, line=dict(width=1, color="white")),
        error_y=dict(type="data", symmetric=False, array=(data["ci_high"] - data["badness_diff_mean"]).to_numpy(),
                     arrayminus=(data["badness_diff_mean"] - data["ci_low"]).to_numpy(), thickness=1.5, width=8,
                     color="#52514e"),
        customdata=np.column_stack([data["best_single"], data["n"]]),
        hovertemplate="%{x}<br>difference %{y:.3f}<br>vs %{customdata[0]}<br>n = %{customdata[1]}<extra></extra>",
        showlegend=False,
    ))
    fig.add_hline(y=0, line=dict(color="#0b0b0b", width=1))
    fig.update_layout(title=f"Fused − best single sensor, per seed ({METRIC_LABELS.get(metric, metric)}); "
                            "below 0 = fusion better", xaxis_title=x_label, yaxis_title="difference (lower = fused better)",
                      height=360, margin=dict(l=10, r=10, t=50, b=10))
    fig.update_xaxes(type="category")
    return fig


def distribution_figure(results: pd.DataFrame, metric: str, sweep_value, colors: dict[str, str]) -> go.Figure:
    """Every seed as a point; grey lines join the same seed across configurations (the pairing)."""
    data = results[results["sweep_value"].astype(str) == str(sweep_value)]
    configs = list(dict.fromkeys(data["configuration"]))
    fig = go.Figure()
    for seed, group in data.groupby("seed"):
        group = group.set_index("configuration").reindex(configs)
        fig.add_trace(go.Scatter(x=configs, y=group[metric], mode="lines", line=dict(color="#c3c2b7", width=1),
                                 showlegend=False, hoverinfo="skip"))
    for config in configs:
        values = pd.to_numeric(data[data["configuration"] == config][metric], errors="coerce")
        fig.add_trace(go.Scatter(
            x=[config] * len(values), y=values, mode="markers", name=config,
            marker=dict(color=colors.get(config, TRUTH_COLOR), size=8, opacity=0.8),
            customdata=data[data["configuration"] == config]["seed"],
            hovertemplate=f"{config}<br>seed %{{customdata}}<br>%{{y:.3f}}<extra></extra>",
        ))
        fig.add_trace(go.Scatter(x=[config], y=[values.mean()], mode="markers", showlegend=False,
                                 marker=dict(symbol="line-ew", size=30, line=dict(width=3, color="#0b0b0b")),
                                 hovertemplate=f"{config} mean %{{y:.3f}}<extra></extra>"))
    fig.update_layout(title=f"{METRIC_LABELS.get(metric, metric)} per seed at setting {sweep_value} "
                            "(— = mean; grey lines = same seed)", yaxis_title=METRIC_LABELS.get(metric, metric),
                      height=380, margin=dict(l=10, r=10, t=50, b=10), showlegend=False)
    return fig


def gospa_decomposition_figure(results: pd.DataFrame, sweep_value) -> go.Figure:
    """Mean GOSPA² split into localisation, missed and false parts (same unit, so stacking is valid)."""
    data = results[results["sweep_value"].astype(str) == str(sweep_value)]
    means = data.groupby("configuration", sort=False)[["gospa2_localisation", "gospa2_missed", "gospa2_false"]].mean()
    fig = go.Figure()
    for column, label, color in (("gospa2_localisation", "localisation error", PALETTE[0]),
                                 ("gospa2_missed", "missed objects", PALETTE[1]),
                                 ("gospa2_false", "false tracks", PALETTE[2])):
        fig.add_trace(go.Bar(x=means.index, y=means[column], name=label, marker=dict(color=color, line=dict(width=1, color="white")),
                             hovertemplate=f"%{{x}}<br>{label}: %{{y:.1f}} m²<extra></extra>"))
    fig.update_layout(barmode="stack", title=f"What GOSPA² is made of at setting {sweep_value}",
                      yaxis_title="mean contribution to GOSPA² [m²]", height=360, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.2))
    return fig
