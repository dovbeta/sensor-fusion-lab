"""Plotly figures for Phase 5 (sensor fusion).

Colour follows the entity: each sensor keeps its Phase 2 colour (palette
order of the sensor experiment), its single-sensor baseline is drawn in that
colour, and the fused configuration is near-black.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sensor_fusion_lab.visualization.ground_truth_plots import PALETTE
from sensor_fusion_lab.visualization.sensor_plots import TRUTH_COLOR
from sensor_fusion_lab.visualization.tracking_plots import track_styles

FUSED_COLOR = "#0b0b0b"
COPY_COLOR = "#898781"


def configuration_colors(names: list[str], sensor_order: list[str]) -> dict[str, str]:
    colors = {}
    for name in names:
        if name == "fused":
            colors[name] = FUSED_COLOR
        else:
            sid = name.removeprefix("only-")
            colors[name] = PALETTE[sensor_order.index(sid) % len(PALETTE)] if sid in sensor_order else COPY_COLOR
    return colors


def sensor_colors(sensor_ids: list[str], sensor_order: list[str]) -> dict[str, str]:
    return {s: PALETTE[sensor_order.index(s) % len(PALETTE)] if s in sensor_order else COPY_COLOR for s in sensor_ids}


SUMMARY_PANELS = [
    ("position_rmse_m", "Position RMSE [m]", "lower is better"),
    ("velocity_rmse_mps", "Velocity RMSE [m/s]", "lower is better"),
    ("mean_position_nees", "Mean NEES (≈ 2 is honest)", "closest to 2"),
    ("coverage", "Coverage", "higher is better"),
]


def summary_figure(metrics: dict[str, dict], colors: dict[str, str]) -> go.Figure:
    """One small panel per measure (each with its own unit and axis)."""
    fig = make_subplots(rows=1, cols=len(SUMMARY_PANELS), subplot_titles=[t for _, t, _ in SUMMARY_PANELS])
    names = list(metrics)
    for col, (key, title, _) in enumerate(SUMMARY_PANELS, start=1):
        values = [metrics[n].get(key) for n in names]
        fig.add_trace(go.Bar(
            x=names, y=[np.nan if v is None else v for v in values], marker=dict(color=[colors[n] for n in names]),
            showlegend=False, text=["—" if v is None else f"{v:.2f}" for v in values], textposition="outside",
            hovertemplate=f"%{{x}}<br>{title}: %{{y:.3f}}<extra></extra>",
        ), row=1, col=col)
        if key == "mean_position_nees":
            fig.add_hline(y=2.0, line=dict(color=TRUTH_COLOR, dash="dash"), row=1, col=col)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def error_over_time_figure(matches: dict[str, pd.DataFrame], object_id: str, colors: dict[str, str]) -> go.Figure:
    """Position error of whichever track follows ``object_id``, per configuration, on the common grid."""
    fig = go.Figure()
    for name, m in matches.items():
        mine = m[m["object_id"] == object_id].sort_values("t")
        fig.add_trace(go.Scatter(
            x=mine["t"], y=np.hypot(mine["error_x"], mine["error_y"]), mode="lines", name=name,
            line=dict(color=colors[name], width=2.5 if name == "fused" else 1.5),
            hovertemplate=f"{name}<br>t = %{{x:.2f}} s<br>error = %{{y:.2f}} m<extra></extra>",
        ))
    fig.update_layout(title=f"Position error for {object_id} over time (gaps = no track following it)",
                      xaxis_title="t [s]", yaxis_title="|estimate − truth| [m]", height=360, hovermode="x unified",
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    fig.update_yaxes(rangemode="tozero")
    return fig


def contribution_figure(states: pd.DataFrame, decisions: pd.DataFrame, stream: pd.DataFrame,
                        colors: dict[str, str]) -> go.Figure:
    """Which sensor updated each confirmed fused track, when."""
    sensor_of = stream.set_index("observation_id")["sensor_id"]
    updates = decisions[decisions["action"] == "update"].assign(
        sensor_id=lambda d: d["observation_id"].map(sensor_of))
    tracks = list(track_styles(states))
    updates = updates[updates["track_id"].isin(tracks)]
    fig = go.Figure()
    for sensor_id, color in colors.items():
        mine = updates[updates["sensor_id"] == sensor_id]
        fig.add_trace(go.Scatter(
            x=mine["t"], y=mine["track_id"], mode="markers", name=sensor_id,
            marker=dict(color=color, size=7, symbol="line-ns-open", line=dict(width=2, color=color)),
            hovertemplate=f"{sensor_id}<br>%{{y}} updated at %{{x:.2f}} s<extra></extra>",
        ))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(tracks)), title=None)
    fig.update_layout(title="Who fed each fused track (one tick per update)", xaxis_title="t [s]",
                      height=max(240, 32 * len(tracks) + 130), margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return fig


def timing_figure(stream: pd.DataFrame, dropped: pd.DataFrame, colors: dict[str, str]) -> go.Figure:
    """Delay between measurement and processing, per sensor; ✕ = dropped as late."""
    fig = go.Figure()
    for sensor_id, color in colors.items():
        mine = stream[stream["sensor_id"] == sensor_id]
        fig.add_trace(go.Scatter(
            x=mine["measured_at"], y=mine["processed_at"] - mine["measured_at"], mode="markers", name=sensor_id,
            marker=dict(color=color, size=5, opacity=0.7),
            hovertemplate=f"{sensor_id}<br>measured %{{x:.2f}} s<br>processed after %{{y:.2f}} s<extra></extra>",
        ))
        late = dropped[dropped["sensor_id"] == sensor_id]
        if len(late):
            fig.add_trace(go.Scatter(
                x=late["measured_at"], y=late["delivered_at"] - late["measured_at"], mode="markers",
                name=f"{sensor_id}: dropped (late)", marker=dict(color=color, symbol="x", size=8, line=dict(width=1.5)),
                hovertemplate=f"{sensor_id} dropped<br>measured %{{x:.2f}} s<br>arrived after %{{y:.2f}} s<extra></extra>",
            ))
    fig.update_layout(title="Timing: how long after the measurement was each observation processed?",
                      xaxis_title="measured_at [s]", yaxis_title="delay [s]", height=360,
                      margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.25))
    fig.update_yaxes(rangemode="tozero")
    return fig
