"""Plotly figures for Phase 3.

Raw measurements and estimated tracks are drawn in *separate* figures (same
axes), so the input and the output of the tracker can be compared without
one hiding the other. Ground truth is neutral grey; tracks take the
categorical palette in order of creation (confirmed tracks only; tentative
tracks are thin grey dots).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sensor_fusion_lab.simulation.ground_truth import GroundTruth
from sensor_fusion_lab.tracking.tracker import CONFIRMED, covariance_from_row
from sensor_fusion_lab.visualization.ground_truth_plots import DASHES, PALETTE
from sensor_fusion_lab.visualization.sensor_plots import TRUTH_COLOR, ellipse_paths

TENTATIVE_COLOR = "#c3c2b7"
LEGEND_WIDTH_PX = 130


def track_styles(states: pd.DataFrame) -> dict[str, tuple[str, str]]:
    """(colour, dash) per confirmed track, in order of first confirmation."""
    confirmed = states[states["status"] == CONFIRMED].drop_duplicates("track_id")["track_id"].tolist()
    return {tid: (PALETTE[i % len(PALETTE)], DASHES[(i // len(PALETTE)) % len(DASHES)]) for i, tid in enumerate(confirmed)}


def _axes(fig: go.Figure, title: str, ranges: tuple | None, height: int = 600) -> go.Figure:
    # Fixed right margin with the legend inside it, always shown: side-by-side
    # figures then get the same plot area and therefore the same scale.
    fig.update_layout(title=title, xaxis_title="x, east [m]", yaxis_title="y, north [m]", hovermode="closest",
                      height=height, margin=dict(l=60, r=LEGEND_WIDTH_PX, t=50, b=55, autoexpand=False),
                      showlegend=True, legend=dict(x=1.02, xanchor="left", y=1, yanchor="top"))
    if ranges:
        fig.update_xaxes(range=ranges[0])
        fig.update_yaxes(range=ranges[1])
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def shared_ranges(gt: GroundTruth, observations: pd.DataFrame, pad: float = 0.05) -> tuple:
    xs = np.concatenate([gt.states["x"].to_numpy(), observations["x"].to_numpy(float)])
    ys = np.concatenate([gt.states["y"].to_numpy(), observations["y"].to_numpy(float)])
    px, py = pad * max(np.ptp(xs), 1.0), pad * max(np.ptp(ys), 1.0)
    return ((xs.min() - px, xs.max() + px), (ys.min() - py, ys.max() + py))


def _truth_traces(fig: go.Figure, gt: GroundTruth, window: tuple[float, float]) -> None:
    for object_id in gt.object_ids:
        track = gt.for_object(object_id)
        track = track[track["t"].between(*window)]
        fig.add_trace(go.Scatter(
            x=track["x"], y=track["y"], mode="lines", line=dict(color=TRUTH_COLOR, width=1.5, dash="dot"),
            name=f"truth {object_id}", legendgroup="truth", legendgrouptitle_text="Ground truth",
            hovertemplate=f"truth {object_id}<br>x = %{{x:.1f}}, y = %{{y:.1f}}<extra></extra>",
        ))


def measurements_figure(gt: GroundTruth, observations: pd.DataFrame, *, show_truth: bool = False,
                        window: tuple[float, float] = (-np.inf, np.inf), ranges=None) -> go.Figure:
    """Tracker input: unlabeled measurements, exactly as the tracker sees them."""
    fig = go.Figure()
    if show_truth:
        _truth_traces(fig, gt, window)
    obs = observations[observations["measured_at"].between(*window)]
    fig.add_trace(go.Scatter(
        x=obs["x"], y=obs["y"], mode="markers", name="measurements",
        marker=dict(color="#52514e", size=5, opacity=0.55),
        customdata=np.column_stack([obs["observation_id"], obs["measured_at"]]),
        hovertemplate="%{customdata[0]}<br>t = %{customdata[1]:.2f} s<br>x = %{x:.1f}, y = %{y:.1f}<extra></extra>",
    ))
    return _axes(fig, "Input: raw measurements", ranges)


def tracks_figure(gt: GroundTruth, states: pd.DataFrame, *, show_truth: bool = True, show_tentative: bool = False,
                  ellipse_sigma: float = 0.0, window: tuple[float, float] = (-np.inf, np.inf), ranges=None,
                  max_ellipses: int = 300) -> go.Figure:
    """Tracker output: estimated tracks (line = estimate over time,
    ● = updated with a measurement, ○ = coasting on prediction only)."""
    fig = go.Figure()
    if show_truth:
        _truth_traces(fig, gt, window)
    styles = track_styles(states)
    shown = states[states["t"].between(*window)]
    hover = ("<b>%{customdata[0]}</b> (%{customdata[1]})<br>t = %{customdata[2]:.2f} s<br>x = %{x:.1f}, y = %{y:.1f}"
             "<br>v = (%{customdata[3]:.1f}, %{customdata[4]:.1f}) m/s<br>σpos = %{customdata[5]:.2f} m<extra></extra>")
    if show_tentative:
        tentative = shown[~shown["track_id"].isin(styles)]
        for track_id, group in tentative.groupby("track_id", sort=False):
            fig.add_trace(go.Scatter(
                x=group["x"], y=group["y"], mode="lines+markers", line=dict(color=TENTATIVE_COLOR, width=1),
                marker=dict(size=4, color=TENTATIVE_COLOR), name="tentative", legendgroup="tentative",
                showlegend=bool(track_id == tentative["track_id"].iloc[0]),
                hovertemplate=f"tentative {track_id}<br>x = %{{x:.1f}}, y = %{{y:.1f}}<extra></extra>",
            ))
    for track_id, (color, dash) in styles.items():
        group = shown[shown["track_id"] == track_id]
        if group.empty:
            continue
        sigma = np.sqrt(0.5 * (group["p00"] + group["p11"]))
        custom = np.column_stack([group["track_id"], group["status"], group["t"], group["vx"], group["vy"], sigma])
        fig.add_trace(go.Scatter(x=group["x"], y=group["y"], mode="lines", line=dict(color=color, width=2, dash=dash),
                                 name=track_id, legendgroup=track_id, customdata=custom, hovertemplate=hover))
        upd = group["updated"].to_numpy(bool)
        for mask, symbol, label in ((upd, "circle", "updated"), (~upd, "circle-open", "coasting")):
            if mask.any():
                fig.add_trace(go.Scatter(
                    x=group["x"][mask], y=group["y"][mask], mode="markers", showlegend=False, legendgroup=track_id,
                    marker=dict(color=color, symbol=symbol, size=5 if symbol == "circle" else 8,
                                line=dict(width=0.5, color="white") if symbol == "circle" else dict(width=1.5, color=color)),
                    customdata=custom[mask], hovertemplate=f"{label}<br>" + hover,
                ))
        if ellipse_sigma > 0:
            step = max(1, int(np.ceil(len(group) * len(styles) / max_ellipses)))
            subset = group.iloc[::step]
            covs = np.stack([covariance_from_row(r)[:2, :2] for _, r in subset.iterrows()])
            ex, ey = ellipse_paths(subset[["x", "y"]].to_numpy(float), covs, ellipse_sigma)
            fig.add_trace(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color=color, width=1), opacity=0.4,
                                     showlegend=False, legendgroup=track_id, hoverinfo="skip"))
    return _axes(fig, "Output: estimated tracks (● updated, ○ coasting)", ranges)


def error_figure(states: pd.DataFrame, matches: pd.DataFrame, track_id: str) -> go.Figure:
    """Estimation error of one track over time with the filter's own ±2σ band.

    A consistent filter keeps the error inside the band about 95% of the time
    (per axis). The band grows while coasting and shrinks after updates: the
    "sawtooth" of predict / update.
    """
    track = states[states["track_id"] == track_id].set_index("t")
    m = matches[matches["track_id"] == track_id].set_index("t")
    fig = go.Figure()
    colors = {"x": PALETTE[0], "y": PALETTE[1]}
    for axis, p in (("x", "p00"), ("y", "p11")):
        two_sigma = 2 * np.sqrt(track[p])
        color = colors[axis]
        fig.add_trace(go.Scatter(
            x=np.concatenate([track.index, track.index[::-1]]),
            y=np.concatenate([two_sigma, -two_sigma[::-1]]), fill="toself", line=dict(width=0), opacity=0.15,
            fillcolor=color, name=f"±2σ {axis} (filter's own)", hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=m.index, y=m[f"error_{axis}"], mode="lines+markers", line=dict(color=color, width=1.5),
            marker=dict(size=4), name=f"error {axis}",
            customdata=m["object_id"],
            hovertemplate=f"t = %{{x:.2f}} s<br>error {axis} = %{{y:.2f}} m<br>vs %{{customdata}}<extra></extra>",
        ))
    fig.add_hline(y=0, line=dict(color=TRUTH_COLOR, width=1))
    fig.update_layout(
        title=f"{track_id}: position error vs ground truth, with the filter's ±2σ uncertainty",
        xaxis_title="t [s]", yaxis_title="estimate − truth [m]", height=380, hovermode="x unified",
        margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig


def lifecycle_figure(states: pd.DataFrame, events: pd.DataFrame, per_track: pd.DataFrame,
                     include_tentative: bool = False) -> go.Figure:
    """One row per track: thin = tentative period, thick = confirmed, markers
    = updates. Label shows which true object it mostly followed (answer key)."""
    styles = track_styles(states)
    main = dict(zip(per_track["track_id"], per_track["main_object"])) if len(per_track) else {}
    fig = go.Figure()
    rows = []
    for _, event in events.iterrows():
        track_id = event["track_id"]
        if track_id not in styles and not include_tentative:
            continue
        color = styles.get(track_id, (TENTATIVE_COLOR, "solid"))[0]
        label = f"{track_id} → {main.get(track_id) or '—'}" if track_id in styles else f"{track_id} (tentative)"
        rows.append(label)
        group = states[states["track_id"] == track_id]
        end = event["ended_at"] if pd.notna(event["ended_at"]) else group["t"].max()
        confirmed_at = event["confirmed_at"]
        start_confirmed = confirmed_at if pd.notna(confirmed_at) else end
        fig.add_trace(go.Scatter(x=[event["created_at"], start_confirmed], y=[label, label], mode="lines",
                                 line=dict(color=color, width=3), showlegend=False, hoverinfo="skip"))
        if pd.notna(confirmed_at):
            fig.add_trace(go.Scatter(x=[confirmed_at, end], y=[label, label], mode="lines",
                                     line=dict(color=color, width=10), showlegend=False,
                                     hovertemplate=f"{track_id}<br>confirmed %{{x:.2f}} s<extra></extra>"))
        upd = group[group["updated"]]
        fig.add_trace(go.Scatter(x=upd["t"], y=[label] * len(upd), mode="markers", showlegend=False,
                                 marker=dict(color="white", size=3, line=dict(width=0)),
                                 hovertemplate=f"{track_id} update at %{{x:.2f}} s<extra></extra>"))
        if pd.notna(event["ended_at"]):
            fig.add_trace(go.Scatter(x=[event["ended_at"]], y=[label], mode="markers", showlegend=False,
                                     marker=dict(symbol="x-thin-open", size=10, color=color, line=dict(width=2)),
                                     hovertemplate=f"{track_id} deleted at %{{x:.2f}} s<extra></extra>"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(rows)), title=None)
    fig.update_layout(title="Track lifecycle (thin = tentative, thick = confirmed, ✕ = deleted)",
                      xaxis_title="t [s]", height=max(240, 30 * len(rows) + 110), margin=dict(l=10, r=10, t=50, b=10))
    return fig
