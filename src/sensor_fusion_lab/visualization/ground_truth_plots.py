"""Plotly figures for Phase 1. Pure functions: data in, ``go.Figure`` out.

Colour identifies an object, consistently across every figure. The 8-hue
order is a colour-vision-deficiency-checked categorical palette. With more
than 8 objects the hues repeat with a different line dash, and every
trajectory is also labelled with its ID, so identity never depends on colour
alone.
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go

from sensor_fusion_lab.simulation.ground_truth import GroundTruth

PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
DASHES = ("solid", "dash", "dot", "dashdot")
MAX_ANIMATION_FRAMES = 200


def object_style(index: int) -> tuple[str, str]:
    """(colour, dash) for the object at position ``index`` in the config."""
    return PALETTE[index % len(PALETTE)], DASHES[(index // len(PALETTE)) % len(DASHES)]


def _arrow_angle(vx: np.ndarray, vy: np.ndarray) -> np.ndarray:
    # Plotly's "arrow" marker points up and rotates clockwise in degrees;
    # our heading is counter-clockwise from east.
    return 90.0 - np.degrees(np.arctan2(vy, vx))


def _equal_axes(fig: go.Figure) -> None:
    # Same scale on x and y so angles and distances look right.
    fig.update_yaxes(scaleanchor="x", scaleratio=1)


def _base_layout(fig: go.Figure, title: str) -> go.Figure:
    fig.update_layout(
        title=title,
        xaxis_title="x, east [m]",
        yaxis_title="y, north [m]",
        hovermode="closest",
        legend_title_text="Object",
        margin=dict(l=10, r=10, t=50, b=10),
        height=620,
    )
    _equal_axes(fig)
    return fig


def trajectory_figure(gt: GroundTruth, step: int | None = None, arrows_per_track: int = 8) -> go.Figure:
    """All trajectories with start (circle), end (square), heading arrows and
    ID labels. If ``step`` is given, objects' positions at that step are
    highlighted with a ring."""
    fig = go.Figure()
    hover = (
        "<b>%{customdata[0]}</b><br>t = %{customdata[1]:.2f} s<br>"
        "x = %{x:.1f} m, y = %{y:.1f} m<br>vx = %{customdata[2]:.2f}, vy = %{customdata[3]:.2f} m/s"
        "<extra></extra>"
    )
    for index, object_id in enumerate(gt.object_ids):
        color, dash = object_style(index)
        track = gt.for_object(object_id)
        custom = track[["object_id", "t", "vx", "vy"]].to_numpy()
        group = dict(legendgroup=object_id)
        fig.add_trace(
            go.Scatter(
                x=track["x"], y=track["y"], mode="lines", name=object_id,
                line=dict(color=color, width=2, dash=dash), customdata=custom, hovertemplate=hover, **group,
            )
        )
        # Heading arrows at evenly spaced samples (not at the very ends).
        n = len(track)
        if arrows_per_track > 0 and n > 2:
            idx = np.unique(np.linspace(0, n - 1, arrows_per_track + 2).round().astype(int)[1:-1])
            sub = track.iloc[idx]
            moving = np.hypot(sub["vx"], sub["vy"]) > 1e-9
            sub = sub[moving]
            fig.add_trace(
                go.Scatter(
                    x=sub["x"], y=sub["y"], mode="markers", showlegend=False, hoverinfo="skip",
                    marker=dict(symbol="arrow", size=11, color=color,
                                angle=_arrow_angle(sub["vx"].to_numpy(), sub["vy"].to_numpy())),
                    **group,
                )
            )
        first, last = track.iloc[0], track.iloc[-1]
        fig.add_trace(
            go.Scatter(
                x=[first["x"]], y=[first["y"]], mode="markers+text", showlegend=False,
                text=[object_id], textposition="top center", textfont=dict(size=11),
                marker=dict(symbol="circle", size=10, color=color, line=dict(width=2, color="white")),
                customdata=[custom[0]], hovertemplate="Start - " + hover, **group,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[last["x"]], y=[last["y"]], mode="markers", showlegend=False,
                marker=dict(symbol="square", size=10, color=color, line=dict(width=2, color="white")),
                customdata=[custom[-1]], hovertemplate="End - " + hover, **group,
            )
        )
        if step is not None:
            current = track[track["step"] == step]
            fig.add_trace(
                go.Scatter(
                    x=current["x"], y=current["y"], mode="markers", showlegend=False,
                    marker=dict(symbol="circle-open", size=18, color=color, line=dict(width=3)),
                    customdata=current[["object_id", "t", "vx", "vy"]].to_numpy(),
                    hovertemplate="Now - " + hover, **group,
                )
            )
    title = "Ground-truth trajectories  (● start, ■ end, ▲ heading)"
    if step is not None:
        title += f"  -  ring = position at t = {gt.times[step]:.2f} s"
    return _base_layout(fig, title)


def animated_figure(gt: GroundTruth, max_frames: int = MAX_ANIMATION_FRAMES) -> go.Figure:
    """Play/pause animation of objects moving along faint full trajectories.

    Long scenarios are subsampled to at most ``max_frames`` frames to keep the
    browser responsive; the frame label shows the true simulation time.
    """
    n_steps = gt.config.n_steps
    frame_steps = np.unique(np.linspace(0, n_steps - 1, min(n_steps, max_frames)).round().astype(int))
    ids = gt.object_ids
    by_object = {object_id: gt.for_object(object_id) for object_id in ids}

    fig = go.Figure()
    for index, object_id in enumerate(ids):
        color, dash = object_style(index)
        track = by_object[object_id]
        fig.add_trace(
            go.Scatter(
                x=track["x"], y=track["y"], mode="lines", line=dict(color=color, width=1, dash=dash),
                opacity=0.35, name=object_id, legendgroup=object_id, hoverinfo="skip",
            )
        )

    def moving_traces(step: int) -> list[go.Scatter]:
        traces = []
        for index, object_id in enumerate(ids):
            color, _ = object_style(index)
            row = by_object[object_id].iloc[step]
            traces.append(
                go.Scatter(
                    x=[row["x"]], y=[row["y"]], mode="markers+text", text=[object_id],
                    textposition="top center", showlegend=False, legendgroup=object_id,
                    marker=dict(symbol="arrow", size=16, color=color,
                                angle=float(_arrow_angle(np.array(row["vx"]), np.array(row["vy"])))),
                    hovertemplate=f"<b>{object_id}</b><br>x = %{{x:.1f}} m, y = %{{y:.1f}} m<extra></extra>",
                )
            )
        return traces

    for trace in moving_traces(int(frame_steps[0])):
        fig.add_trace(trace)
    moving_indices = list(range(len(ids), 2 * len(ids)))
    times = gt.times
    fig.frames = [
        go.Frame(data=moving_traces(int(k)), traces=moving_indices, name=f"{times[k]:.2f}")
        for k in frame_steps
    ]
    frame_ms = 80
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons", direction="left", x=0.0, y=1.02, xanchor="left", yanchor="bottom",
                buttons=[
                    dict(label="▶ Play", method="animate",
                         args=[None, dict(frame=dict(duration=frame_ms, redraw=False),
                                          transition=dict(duration=0), fromcurrent=True)]),
                    dict(label="❚❚ Pause", method="animate",
                         args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]),
                ],
            )
        ],
        sliders=[
            dict(
                x=0.0, y=-0.08, len=1.0, currentvalue=dict(prefix="t = ", suffix=" s"),
                steps=[
                    dict(method="animate", label=frame.name,
                         args=[[frame.name], dict(mode="immediate", frame=dict(duration=0, redraw=False))])
                    for frame in fig.frames
                ],
            )
        ],
    )
    # Fix the axis ranges so the view does not jump between frames.
    pad_x = max(1.0, 0.05 * float(np.ptp(gt.states["x"])))
    pad_y = max(1.0, 0.05 * float(np.ptp(gt.states["y"])))
    fig.update_xaxes(range=[gt.states["x"].min() - pad_x, gt.states["x"].max() + pad_x])
    fig.update_yaxes(range=[gt.states["y"].min() - pad_y, gt.states["y"].max() + pad_y])
    fig = _base_layout(fig, "Animated playback")
    fig.update_layout(margin=dict(l=10, r=10, t=90, b=110))
    return fig


def speed_figure(gt: GroundTruth) -> go.Figure:
    """Speed over time: flat lines = constant velocity, steps = velocity
    changes, slopes = acceleration."""
    fig = go.Figure()
    for index, object_id in enumerate(gt.object_ids):
        color, dash = object_style(index)
        track = gt.for_object(object_id)
        fig.add_trace(
            go.Scatter(
                x=track["t"], y=np.hypot(track["vx"], track["vy"]), mode="lines", name=object_id,
                line=dict(color=color, width=2, dash=dash, shape="linear"),
                hovertemplate=f"<b>{object_id}</b><br>t = %{{x:.2f}} s<br>speed = %{{y:.2f}} m/s<extra></extra>",
            )
        )
    fig.update_layout(
        title="Speed over time", xaxis_title="t [s]", yaxis_title="speed [m/s]", hovermode="x unified",
        legend_title_text="Object", margin=dict(l=10, r=10, t=50, b=10), height=320,
    )
    fig.update_yaxes(rangemode="tozero")
    return fig


def comparison_figure(left: GroundTruth, right: GroundTruth, left_label: str, right_label: str) -> go.Figure:
    """Overlay two scenarios: solid = left experiment, dotted = right."""
    fig = go.Figure()
    for gt, label, dash in ((left, left_label, "solid"), (right, right_label, "dot")):
        for index, object_id in enumerate(gt.object_ids):
            color, _ = object_style(index)
            track = gt.for_object(object_id)
            fig.add_trace(
                go.Scatter(
                    x=track["x"], y=track["y"], mode="lines", name=f"{label}: {object_id}",
                    legendgroup=label, legendgrouptitle_text=label,
                    line=dict(color=color, width=2, dash=dash),
                    hovertemplate=f"<b>{label} / {object_id}</b><br>x = %{{x:.1f}}, y = %{{y:.1f}}<extra></extra>",
                )
            )
    return _base_layout(fig, "Trajectory comparison (solid = A, dotted = B)")


def heading_deg(vx: float, vy: float) -> float:
    """Heading in degrees counter-clockwise from east, in [0, 360)."""
    return math.degrees(math.atan2(vy, vx)) % 360.0
