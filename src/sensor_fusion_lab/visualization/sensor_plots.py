"""Plotly figures for Phase 2. Colour = sensor (fixed palette order);
ground truth is drawn in neutral grey so it does not compete with sensors.

Several figures use the simulator's answer key (which observation came from
which object, which detections were missed). They are teaching views; the
``reveal_truth=False`` option of the map shows only what an algorithm would
see.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from sensor_fusion_lab.observations import covariance_matrices
from sensor_fusion_lab.sensors.simulate import SensorSimulation
from sensor_fusion_lab.simulation.ground_truth import GroundTruth
from sensor_fusion_lab.simulation.motion import evaluate
from sensor_fusion_lab.visualization.ground_truth_plots import PALETTE

TRUTH_COLOR = "#898781"
MAX_ELLIPSES_PER_SENSOR = 400
_ELLIPSE_POINTS = 32
# Probability that a 2D Gaussian sample falls inside its k-sigma ellipse: 1 - exp(-k^2 / 2).
TWO_SIGMA_COVERAGE = 1 - np.exp(-2.0)


def sensor_color(sim: SensorSimulation, sensor_id: str) -> str:
    ids = [s.sensor_id for s in sim.config.sensors]
    return PALETTE[ids.index(sensor_id) % len(PALETTE)]


def ellipse_paths(centers: np.ndarray, covariances: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """x/y arrays drawing one k-sigma ellipse per center, separated by NaN.

    The ellipse of covariance C is the set of points p with
    (p - c)^T C^-1 (p - c) = k^2. With C = V diag(l) V^T (eigen-decomposition)
    it is c + k V diag(sqrt(l)) [cos a, sin a].
    """
    if len(centers) == 0:
        return np.empty(0), np.empty(0)
    eigenvalues, eigenvectors = np.linalg.eigh(covariances)
    angle = np.linspace(0, 2 * np.pi, _ELLIPSE_POINTS)
    unit = np.stack([np.cos(angle), np.sin(angle)])  # (2, P)
    scaled = eigenvectors * np.sqrt(np.clip(eigenvalues, 0, None))[:, None, :]  # (n, 2, 2)
    points = centers[:, :, None] + k * scaled @ unit  # (n, 2, P)
    gap = np.full((len(centers), 2, 1), np.nan)
    points = np.concatenate([points, gap], axis=2)
    return points[:, 0, :].ravel(), points[:, 1, :].ravel()


def _equal_axes(fig: go.Figure, title: str, height: int = 640) -> go.Figure:
    fig.update_layout(
        title=title, xaxis_title="x, east [m]", yaxis_title="y, north [m]", hovermode="closest",
        margin=dict(l=10, r=10, t=50, b=10), height=height, legend=dict(groupclick="toggleitem"),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def sensor_map_figure(
    gt: GroundTruth,
    sim: SensorSimulation,
    sensor_ids: list[str] | None = None,
    *,
    reveal_truth: bool = True,
    show_missed: bool = True,
    ellipse_sigma: float = 0.0,
    time_window: tuple[float, float] | None = None,
    show_fov: bool = True,
) -> go.Figure:
    """Ground truth (grey) with each sensor's observations on top."""
    sensor_ids = sensor_ids if sensor_ids is not None else [s.sensor_id for s in sim.config.sensors]
    t0, t1 = time_window if time_window else (-np.inf, np.inf)
    fig = go.Figure()

    for object_id in gt.object_ids:
        track = gt.for_object(object_id)
        track = track[track["t"].between(t0, t1)]
        if track.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=track["x"], y=track["y"], mode="lines", line=dict(color=TRUTH_COLOR, width=1.5),
                name=object_id, legendgroup="truth", legendgrouptitle_text="Ground truth",
                hovertemplate=f"<b>truth {object_id}</b><br>t = %{{customdata:.2f}} s<br>"
                "x = %{x:.1f}, y = %{y:.1f}<extra></extra>",
                customdata=track["t"],
            )
        )
        first = track.iloc[0]
        fig.add_trace(
            go.Scatter(
                x=[first["x"]], y=[first["y"]], mode="text", text=[object_id], textposition="top center",
                textfont=dict(color=TRUTH_COLOR, size=11), showlegend=False, hoverinfo="skip", legendgroup="truth",
            )
        )

    obs_all = sim.observations
    links = sim.truth_links.set_index("observation_id")
    for sensor_id in sensor_ids:
        color = sensor_color(sim, sensor_id)
        group = dict(legendgroup=sensor_id, legendgrouptitle_text=sensor_id)
        obs = obs_all[(obs_all["sensor_id"] == sensor_id) & obs_all["measured_at"].between(t0, t1)]
        hover = (
            "<b>%{customdata[0]}</b><br>measured t = %{customdata[1]:.2f} s<br>delivered t = %{customdata[2]:.2f} s"
            "<br>x = %{x:.1f}, y = %{y:.1f}<br>σ reported = %{customdata[3]:.2f} m"
        )
        custom = np.column_stack(
            [obs["observation_id"], obs["measured_at"], obs["delivered_at"], np.sqrt(obs["cov_xx"].to_numpy(float))]
        )
        if reveal_truth:
            is_fa = links.loc[obs["observation_id"], "is_false_alarm"].to_numpy(bool)
            source = links.loc[obs["observation_id"], "object_id"].astype(object).fillna("false alarm").to_numpy()
            custom = np.column_stack([custom, source])
            parts = [(~is_fa, "detections", "circle", 6), (is_fa, "false alarms", "x", 8)]
            hover_extra = "<br>source (answer key): %{customdata[4]}<extra></extra>"
        else:
            parts = [(np.ones(len(obs), bool), "observations", "circle", 6)]
            hover_extra = "<extra></extra>"
        for mask, label, symbol, size in parts:
            fig.add_trace(
                go.Scatter(
                    x=obs["x"].to_numpy()[mask], y=obs["y"].to_numpy()[mask], mode="markers", name=label,
                    marker=dict(color=color, symbol=symbol, size=size, opacity=0.8,
                                line=dict(width=1.5 if symbol == "x" else 0, color=color)),
                    customdata=custom[mask], hovertemplate=hover + hover_extra, **group,
                )
            )
        if reveal_truth and show_missed:
            det = sim.detections
            missed = det[(det["sensor_id"] == sensor_id) & det["in_fov"].astype(bool) & ~det["detected"].astype(bool)
                         & det["scan_time"].between(t0, t1)]
            if len(missed):
                positions = _truth_positions(gt, missed["object_id"].to_numpy(), missed["scan_time"].to_numpy(float))
                fig.add_trace(
                    go.Scatter(
                        x=positions[:, 0], y=positions[:, 1], mode="markers", name="missed (true position)",
                        marker=dict(color=color, symbol="circle-open", size=9, line=dict(width=1.5)),
                        customdata=np.column_stack([missed["object_id"], missed["scan_time"]]),
                        hovertemplate="<b>missed</b> %{customdata[0]}<br>scan t = %{customdata[1]:.2f} s<extra></extra>",
                        **group,
                    )
                )
        if ellipse_sigma > 0 and len(obs):
            step = max(1, int(np.ceil(len(obs) / MAX_ELLIPSES_PER_SENSOR)))
            subset = obs.iloc[::step]
            ex, ey = ellipse_paths(subset[["x", "y"]].to_numpy(float), covariance_matrices(subset), ellipse_sigma)
            fig.add_trace(
                go.Scatter(
                    x=ex, y=ey, mode="lines", line=dict(color=color, width=1), opacity=0.45,
                    name=f"{ellipse_sigma:g}σ reported uncertainty" + (f" (every {step}th)" if step > 1 else ""),
                    hoverinfo="skip", **group,
                )
            )
        if show_fov:
            x0, x1, y0, y1 = sim.fields_of_view[sensor_id]
            fig.add_trace(
                go.Scatter(
                    x=[x0, x1, x1, x0, x0], y=[y0, y0, y1, y1, y0], mode="lines", name="field of view",
                    line=dict(color=color, width=1, dash="dash"), hoverinfo="skip", **group,
                )
            )
    title = "Sensor observations over ground truth" if reveal_truth else "What the algorithms will see (no answer key)"
    return _equal_axes(fig, title)


def _truth_positions(gt: GroundTruth, object_ids: np.ndarray, times: np.ndarray) -> np.ndarray:
    specs = {o.object_id: o for o in gt.config.objects}
    out = np.empty((len(times), 2))
    for object_id in np.unique(object_ids):
        mask = object_ids == object_id
        out[mask] = evaluate(specs[object_id], times[mask])[0]
    return out


def detection_timeline_figure(sim: SensorSimulation, object_ids: list[str]) -> go.Figure:
    """One row per (sensor, object): ● detected, ✕ missed; plus a row of
    false alarms per sensor. Shows update rates, offsets and gaps at a glance."""
    fig = go.Figure()
    rows: list[str] = []
    det = sim.detections
    links = sim.truth_links
    obs = sim.observations.set_index("observation_id")
    for sensor in sim.config.sensors:
        sid = sensor.sensor_id
        color = sensor_color(sim, sid)
        d = det[(det["sensor_id"] == sid) & det["in_fov"].astype(bool)]
        for label, mask, symbol in (("detected", d["detected"].astype(bool), "circle"),
                                    ("missed", ~d["detected"].astype(bool), "x-thin-open")):
            part = d[mask]
            fig.add_trace(
                go.Scatter(
                    x=part["scan_time"], y=[f"{sid} · {o}" for o in part["object_id"]], mode="markers",
                    name=f"{sid}: {label}", legendgroup=sid, legendgrouptitle_text=sid,
                    marker=dict(color=color, symbol=symbol, size=7 if symbol == "circle" else 9,
                                line=dict(width=1.5, color=color)),
                    hovertemplate=f"{sid} · %{{y}}<br>scan t = %{{x:.2f}} s<br>{label}<extra></extra>",
                )
            )
        fa_ids = links[(links["sensor_id"] == sid) & links["is_false_alarm"].astype(bool)]["observation_id"]
        fa_times = obs.loc[fa_ids, "measured_at"] if len(fa_ids) else []
        fig.add_trace(
            go.Scatter(
                x=fa_times, y=[f"{sid} · false alarms"] * len(fa_times), mode="markers",
                name=f"{sid}: false alarm", legendgroup=sid,
                marker=dict(color=color, symbol="diamond-open", size=8, line=dict(width=1.5)),
                hovertemplate=f"{sid} false alarm<br>t = %{{x:.2f}} s<extra></extra>",
            )
        )
        rows += [f"{sid} · {o}" for o in object_ids] + [f"{sid} · false alarms"]
    fig.update_yaxes(categoryorder="array", categoryarray=list(reversed(rows)), title=None)
    fig.update_layout(
        title="Detection timeline (● detected, ✕ missed, ◇ false alarm)", xaxis_title="scan time [s]",
        height=max(260, 28 * len(rows) + 120), margin=dict(l=10, r=10, t=50, b=10), hovermode="closest",
    )
    return fig


def error_cloud_figure(sim: SensorSimulation, sensor_id: str) -> go.Figure:
    """Measurement errors (measured - true) of one sensor, with 2σ ellipses
    of the *real* noise (grey, dashed) and of the *reported* covariance
    (sensor colour). Honest sensor: the two coincide and ~86% of points fall
    inside."""
    sensor = next(s for s in sim.config.sensors if s.sensor_id == sensor_id)
    color = sensor_color(sim, sensor_id)
    links = sim.truth_links
    true = links[(links["sensor_id"] == sensor_id) & ~links["is_false_alarm"].astype(bool)]
    ex, ey = true["error_x"].to_numpy(float), true["error_y"].to_numpy(float)
    rx, ry = sensor.effective_reported_std
    inside = float(np.mean(ex**2 / rx**2 + ey**2 / ry**2 <= 4.0)) if len(ex) else float("nan")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ex, y=ey, mode="markers", name="errors", marker=dict(color=color, size=5, opacity=0.6),
            hovertemplate="error x = %{x:.2f} m<br>error y = %{y:.2f} m<extra></extra>",
        )
    )
    origin = np.zeros((1, 2))
    sx, sy = sensor.noise_std
    for label, std, style in (("real noise 2σ", (sx, sy), dict(color=TRUTH_COLOR, dash="dash")),
                              ("reported 2σ", (rx, ry), dict(color=color))):
        cov = np.diag([max(std[0], 1e-9) ** 2, max(std[1], 1e-9) ** 2])[None]
        x, y = ellipse_paths(origin, cov, 2.0)
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", name=label, line=dict(width=2, **style), hoverinfo="skip"))
    title = (
        f"{sensor_id}: measurement errors — {inside:.0%} inside reported 2σ "
        f"(expected {TWO_SIGMA_COVERAGE:.0%} if honest)"
    )
    fig = _equal_axes(fig, title, height=480)
    fig.update_xaxes(title="error x [m]")
    fig.update_yaxes(title="error y [m]")
    return fig


def latency_figure(sim: SensorSimulation) -> go.Figure:
    """Distribution of delivery delay (delivered_at - measured_at) per sensor."""
    fig = go.Figure()
    for sensor in sim.config.sensors:
        obs = sim.for_sensor(sensor.sensor_id)
        fig.add_trace(
            go.Histogram(
                x=obs["delivered_at"] - obs["measured_at"], name=sensor.sensor_id, opacity=0.75,
                marker=dict(color=sensor_color(sim, sensor.sensor_id), line=dict(width=1, color="white")),
                hovertemplate=f"{sensor.sensor_id}<br>latency %{{x}} s<br>%{{y}} observations<extra></extra>",
            )
        )
    fig.update_layout(
        barmode="overlay", title="Delivery latency per sensor", xaxis_title="delivered_at − measured_at [s]",
        yaxis_title="observations", height=320, margin=dict(l=10, r=10, t=50, b=10),
    )
    return fig
