"""Plotly figures for Phase 4 (data association)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.stats import chi2

from sensor_fusion_lab.association import AssociationConfig
from sensor_fusion_lab.observations import covariance_matrices
from sensor_fusion_lab.tracking.tracker import ASSIGNED, CONFIRMED, LOST, OUTSIDE
from sensor_fusion_lab.visualization.ground_truth_plots import PALETTE
from sensor_fusion_lab.visualization.sensor_plots import TRUTH_COLOR, ellipse_paths
from sensor_fusion_lab.visualization.tracking_plots import TENTATIVE_COLOR, track_styles

ERROR_VERDICTS = ("wrong object", "false alarm used", "duplicate track started")
LINE_STYLES = {
    ASSIGNED: dict(width=3, dash="solid"),
    LOST: dict(width=1.5, dash="dash", color="#52514e"),
    OUTSIDE: dict(width=1, dash="dot", color="#b0afa8"),
}


def scan_times(predictions: pd.DataFrame, decisions: pd.DataFrame) -> list[float]:
    return sorted(set(predictions["t"].tolist()) | set(decisions["t"].tolist()))


def scan_figure(
    t: float,
    states: pd.DataFrame,
    predictions: pd.DataFrame,
    candidates: pd.DataFrame,
    decisions: pd.DataFrame,
    observations: pd.DataFrame,
    config: AssociationConfig,
    *,
    sources: pd.Series | None = None,
    verdicts: pd.DataFrame | None = None,
    truth_positions: dict[str, tuple[float, float]] | None = None,
    zoom: bool = True,
) -> go.Figure:
    """One scan: predicted tracks with their gates, the scan's observations,
    and every nearby pairing with its outcome. With ``sources`` (answer key)
    observations are labelled with their true origin."""
    styles = track_styles(states)
    pred = predictions[predictions["t"] == t]
    cand = candidates[candidates["t"] == t]
    obs = observations[observations["measured_at"] == t]
    dec = decisions[decisions["t"] == t]
    obs_xy = obs.set_index("observation_id")[["x", "y"]]
    fig = go.Figure()

    # Gates.
    R = covariance_matrices(obs).mean(axis=0) if len(obs) else np.zeros((2, 2))
    for row in pred.itertuples(index=False):
        color = styles.get(row.track_id, (TENTATIVE_COLOR, "solid"))[0]
        center = np.array([[row.x, row.y]])
        if config.gating == "euclidean":
            cov = np.eye(2)[None] * config.gate_distance_m**2
            gx, gy = ellipse_paths(center, cov, 1.0)
        else:
            S = np.array([[[row.pp_xx + R[0, 0], row.pp_xy + R[0, 1]], [row.pp_xy + R[1, 0], row.pp_yy + R[1, 1]]]])
            gx, gy = ellipse_paths(center, S, float(np.sqrt(config.gate_threshold_d2)))
        fig.add_trace(go.Scatter(x=gx, y=gy, mode="lines", line=dict(color=color, width=1), fill="toself",
                                 fillcolor=color, opacity=0.12, hoverinfo="skip", showlegend=False))

    # Candidate pairings.
    track_xy = pred.set_index("track_id")[["x", "y"]]
    for outcome in (OUTSIDE, LOST, ASSIGNED):
        rows = cand[cand["outcome"] == outcome]
        for row in rows.itertuples(index=False):
            if row.observation_id not in obs_xy.index or row.track_id not in track_xy.index:
                continue
            style = dict(LINE_STYLES[outcome])
            if outcome == ASSIGNED:
                style["color"] = styles.get(row.track_id, (TENTATIVE_COLOR, "solid"))[0]
            tx, ty = track_xy.loc[row.track_id]
            ox, oy = obs_xy.loc[row.observation_id]
            fig.add_trace(go.Scatter(
                x=[tx, ox], y=[ty, oy], mode="lines", line=style, showlegend=False,
                hovertemplate=f"{row.track_id} ↔ {row.observation_id}<br>{outcome}<br>distance {row.distance_m:.1f} m"
                              f"<br>d² = {row.d2:.2f}<extra></extra>",
            ))
    for outcome, label in ((ASSIGNED, "assigned"), (LOST, "in gate, lost to a better pair"),
                           (OUTSIDE, "rejected: outside gate")):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=label,
                                 line={**LINE_STYLES[outcome], "color": LINE_STYLES[outcome].get("color", PALETTE[0])}))

    # Predicted track positions.
    for row in pred.itertuples(index=False):
        confirmed = row.status == CONFIRMED
        color = styles.get(row.track_id, (TENTATIVE_COLOR, "solid"))[0]
        fig.add_trace(go.Scatter(
            x=[row.x], y=[row.y], mode="markers+text", text=[row.track_id], textposition="top center",
            marker=dict(symbol="diamond" if confirmed else "diamond-open", size=12, color=color, line=dict(width=1.5)),
            showlegend=False,
            hovertemplate=f"<b>{row.track_id}</b> ({row.status}) predicted<br>σ ≈ {np.sqrt(0.5 * (row.pp_xx + row.pp_yy)):.1f} m"
                          "<extra></extra>",
        ))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="track prediction (◇ tentative)",
                             marker=dict(symbol="diamond", size=10, color="#52514e")))

    # Observations.
    new_tracks = dec[dec["action"] == "new track"].set_index("observation_id")["track_id"]
    verdict_of = verdicts.set_index("observation_id")["verdict"] if verdicts is not None and len(verdicts) else pd.Series(dtype=str)
    labels, symbols, hovers = [], [], []
    for oid, (x, y) in obs_xy.iterrows():
        source = sources.get(oid) if sources is not None else None
        text = oid.rsplit("-", 1)[-1].lstrip("0") or "0"
        if source is not None:
            text = "FA" if source.startswith("<") else source
        if oid in new_tracks.index:
            text += f" → new {new_tracks[oid]}"
        labels.append(text)
        is_error = verdict_of.get(oid) in ERROR_VERDICTS
        symbols.append("star" if oid in new_tracks.index else ("x" if is_error else "circle"))
        hovers.append(f"{oid}" + (f"<br>true source: {source}" if source is not None else "")
                      + (f"<br>verdict: {verdict_of.get(oid)}" if oid in verdict_of.index else ""))
    fig.add_trace(go.Scatter(
        x=obs_xy["x"], y=obs_xy["y"], mode="markers+text", text=labels, textposition="bottom center",
        textfont=dict(size=10), name="observations (★ starts a track, ✕ association error)",
        marker=dict(symbol=symbols, size=11, color="#0b0b0b", line=dict(width=1, color="white")),
        hovertext=hovers, hoverinfo="text",
    ))
    if truth_positions:
        fig.add_trace(go.Scatter(
            x=[p[0] for p in truth_positions.values()], y=[p[1] for p in truth_positions.values()],
            mode="markers+text", text=list(truth_positions), textposition="top right",
            textfont=dict(color=TRUTH_COLOR, size=10), name="true positions",
            marker=dict(symbol="cross-thin-open", size=14, color=TRUTH_COLOR, line=dict(width=2)),
        ))
    fig.update_layout(
        title=f"Scan at t = {t:.2f} s — gates, candidate pairs and decisions",
        xaxis_title="x, east [m]", yaxis_title="y, north [m]", height=620, hovermode="closest",
        margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", yanchor="top", y=-0.15),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    region = focus_region(cand, pred, obs_xy, config) if zoom else None
    if region is not None:
        fig.update_xaxes(range=region[0])
        fig.update_yaxes(range=region[1])
    return fig


def focus_region(cand: pd.DataFrame, pred: pd.DataFrame, obs_xy: pd.DataFrame, config: AssociationConfig):
    """Axis ranges around the busiest part of a scan: pairs inside a gate,
    preferring observations that sit in two or more gates."""
    in_gate = cand[cand["in_gate"].astype(bool)]
    if in_gate.empty:
        return None
    shared = in_gate.groupby("observation_id")["track_id"].transform("nunique") > 1
    busy = in_gate[shared] if shared.any() else in_gate
    tracks = pred.set_index("track_id").loc[busy["track_id"].unique(), ["x", "y"]].to_numpy(float)
    points = np.vstack([tracks, obs_xy.loc[busy["observation_id"].unique()].to_numpy(float)])
    if config.gating == "euclidean":
        pad = config.gate_distance_m
    else:
        rows = pred.set_index("track_id").loc[busy["track_id"].unique()]
        pad = float(np.sqrt(config.gate_threshold_d2 * np.max(np.maximum(rows["pp_xx"], rows["pp_yy"]))))
    pad = max(pad * 1.3, 15.0)
    (x0, y0), (x1, y1) = points.min(axis=0) - pad, points.max(axis=0) + pad
    half = max(x1 - x0, y1 - y0) / 2  # square window: keeps the 1:1 scale readable
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (cx - half, cx + half), (cy - half, cy + half)


def ambiguity_timeline(per_scan: pd.DataFrame) -> go.Figure:
    """Ambiguous observations (inside 2+ gates) and association errors per scan."""
    fig = go.Figure()
    fig.add_trace(go.Bar(x=per_scan["t"], y=per_scan["ambiguous_observations"], name="ambiguous observations",
                         marker=dict(color=PALETTE[0]), opacity=0.7,
                         hovertemplate="t = %{x:.2f} s<br>%{y} observations inside 2+ gates<extra></extra>"))
    errors = per_scan[per_scan["errors"] > 0]
    fig.add_trace(go.Scatter(x=errors["t"], y=errors["errors"], mode="markers", name="association errors",
                             marker=dict(symbol="x", size=9, color=PALETTE[7], line=dict(width=2)),
                             hovertemplate="t = %{x:.2f} s<br>%{y} errors (answer key)<extra></extra>"))
    fig.update_layout(title="Where association is hard: ambiguity and errors over time", xaxis_title="t [s]",
                      yaxis_title="count per scan", height=320, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return fig


def d2_histogram(correct_d2: np.ndarray, gate_probability: float) -> go.Figure:
    """d² of correct assignments vs the chi-square(2) density the gate assumes."""
    threshold = float(chi2.ppf(gate_probability, 2))
    upper = max(threshold * 1.5, float(np.percentile(correct_d2, 99)) if len(correct_d2) else 10.0)
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=correct_d2, histnorm="probability density", name="correct assignments",
                               xbins=dict(start=0, end=upper, size=upper / 40), marker=dict(color=PALETTE[0]),
                               opacity=0.75))
    x = np.linspace(0, upper, 200)
    fig.add_trace(go.Scatter(x=x, y=chi2.pdf(x, 2), mode="lines", name="χ²(2) — what a correct model predicts",
                             line=dict(color="#0b0b0b", width=2)))
    fig.add_vline(x=threshold, line=dict(color=PALETTE[7], dash="dash"),
                  annotation_text=f"gate d² = {threshold:.2f} (P_G = {gate_probability:g})")
    fig.update_layout(title="Is the statistical gate calibrated? d² of correct pairs", xaxis_title="d²",
                      yaxis_title="density", height=340, margin=dict(l=10, r=10, t=50, b=10),
                      legend=dict(orientation="h", y=-0.25))
    return fig


COMPARISON_METRICS = {
    "id_switches": "ID switches",
    "fragmentation": "Fragmentation",
    "false_tracks": "False tracks",
    "wrong_object_updates": "Wrong-object updates",
    "false_alarm_updates": "False-alarm updates",
    "duplicate_tracks_started": "Duplicate tracks started",
}


def variant_comparison_figure(metrics: dict[str, dict], labels: dict[str, str]) -> go.Figure:
    """Error counts per variant (lower is better), one colour per variant."""
    fig = go.Figure()
    for index, (name, values) in enumerate(metrics.items()):
        fig.add_trace(go.Bar(
            x=list(COMPARISON_METRICS.values()), y=[values.get(k) or 0 for k in COMPARISON_METRICS],
            name=labels.get(name, name), marker=dict(color=PALETTE[index % len(PALETTE)]),
            hovertemplate=f"{labels.get(name, name)}<br>%{{x}}: %{{y}}<extra></extra>",
        ))
    fig.update_layout(barmode="group", title="Errors per variant (lower is better)", yaxis_title="count",
                      height=360, margin=dict(l=10, r=10, t=50, b=10), legend=dict(orientation="h", y=-0.2))
    return fig
