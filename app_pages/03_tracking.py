"""Phase 3 - Tracking. Run a constant-velocity Kalman tracker on one sensor's
observations and evaluate it against ground truth. Maths lives in
sensor_fusion_lab.tracking (algorithm) and sensor_fusion_lab.evaluation."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import streamlit as st

from sensor_fusion_lab.experiments import RunStatus, TrackingRun, run_tracking_experiment
from sensor_fusion_lab.experiments.tracking_runs import DEFAULT_MATCH_DISTANCE_M
from sensor_fusion_lab.tracking import TrackerConfig, TrackerConfigError
from sensor_fusion_lab.tracking.explain import explain_update, update_times
from sensor_fusion_lab.visualization.tracking_plots import (
    error_figure,
    lifecycle_figure,
    measurements_figure,
    shared_ranges,
    track_styles,
    tracks_figure,
)
from ui.common import fmt_metric, store, to_yaml
from ui.tracker_inputs import suggested_parameters
from ui.phases import PHASE_BY_KEY, phase_header, status_key

PHASE = PHASE_BY_KEY["tracking"]
S = st.session_state
W = "p3.w."
STATE_LABELS = ["px", "py", "vx", "vy"]

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).


def sensor_specs(record) -> dict[str, dict]:
    return {s["id"]: s for s in record.config["sensors"]}


def apply_suggestions() -> None:
    record = sensor_experiments[S[W + "sensor_exp"]]
    specs = sensor_specs(record)
    if S.get(W + "sensor_id") not in specs:
        S[W + "sensor_id"] = next(iter(specs))
    for key, value in suggested_parameters(specs[S[W + "sensor_id"]]).items():
        if key != "gate_p":  # Phase 3 uses the Euclidean baseline gate only
            S[W + key] = value


def build_tracker() -> TrackerConfig:
    return TrackerConfig(
        process_noise_q=float(S[W + "q"]), gate_distance_m=float(S[W + "gate"]),
        initial_velocity_std=float(S[W + "v_std"]), confirm_hits=int(S[W + "confirm"]),
        tentative_timeout_s=float(S[W + "tentative_timeout"]), confirmed_timeout_s=float(S[W + "confirmed_timeout"]),
    )


def on_run() -> None:
    S.pop("p3.errors", None)
    try:
        tracker = build_tracker().validate()
    except TrackerConfigError as error:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p3.errors"] = error.problems
        return
    S[status_key(PHASE.key)] = RunStatus.RUNNING
    run = run_tracking_experiment(store(), S[W + "sensor_exp"], S[W + "sensor_id"], tracker,
                                  float(S[W + "match_distance"]))
    S[status_key(PHASE.key)] = RunStatus(run.record.status)
    if run.record.status == RunStatus.COMPLETED:
        S["p3.run"] = run
    else:
        S["p3.errors"] = [run.record.error or "unknown error"]


# --------------------------------------------------------------------------- #

phase_header(PHASE)

sensor_experiments = {
    r.experiment_id: r for r in store().list_records() if r.phase == "sensors" and r.status == RunStatus.COMPLETED
}
def render() -> None:
    """Page body. Written as a function so it can end early with `return`
    instead of st.stop(): st.stop() would also cut off the previous/next
    links that app.py draws after every page."""
    if not sensor_experiments:
        st.warning("This phase needs a completed **sensor experiment**. Run one in *Phase 2 — Sensor Simulation* first.")
        st.button("Run Experiment", type="primary", disabled=True, help="Requires a completed Phase 2 experiment")
        return

    REQUIRED_KEYS = [W + k for k in ("sensor_exp", "sensor_id", "match_distance", "q", "gate", "v_std", "confirm",
                                      "tentative_timeout", "confirmed_timeout")]
    if ("p3.initialized" not in S or any(key not in S for key in REQUIRED_KEYS)
            or S[W + "sensor_exp"] not in sensor_experiments):
        phase2 = S.get("p2.run")
        S[W + "sensor_exp"] = phase2.record.experiment_id if phase2 and phase2.record.experiment_id in sensor_experiments \
            else next(iter(sensor_experiments))
        S[W + "match_distance"] = DEFAULT_MATCH_DISTANCE_M
        apply_suggestions()
        S["p3.initialized"] = True

    with st.expander("The Kalman filter in five ideas", expanded=False):
        st.markdown(
            r"""
    1. **State.** For each object the tracker keeps a guess of $x = [p_x, p_y, v_x, v_y]$ (position in m,
       velocity in m/s) and a **covariance** $P$ (4×4) saying how unsure it is. $\sqrt{P_{00}}$ is the
       1σ uncertainty of $p_x$ in metres.
    2. **Predict.** Between measurements, assume constant velocity: $x' = Fx$ (position += velocity · Δt).
       Uncertainty grows: $P' = FPF^\top + Q$. **Process noise** $Q$ (set by $q$) says how much the real
       object may deviate from a straight line — turns, accelerations.
    3. **Update.** A measurement $z$ with covariance $R$ (reported by the sensor) arrives. The
       **innovation** $y = z - Hx'$ is the surprise. The **Kalman gain** $K = P'H^\top S^{-1}$, with
       $S = HP'H^\top + R$, decides how far to move towards $z$: uncertain prediction / precise sensor →
       follow the measurement; confident prediction / noisy sensor → mostly ignore it.
    4. **Velocity is never measured**, yet it is estimated: consecutive position corrections reveal it
       through the off-diagonal terms of $P$.
    5. **Track lifecycle.** A single measurement may be a false alarm, so new tracks start *tentative* and
       are *confirmed* after several updates. Tracks without updates for too long are deleted.
    """
        )

    st.header("1. Choose the input")
    c1, c2 = st.columns([3, 2])
    c1.selectbox(
        "Sensor experiment (Phase 2)", list(sensor_experiments), key=W + "sensor_exp", on_change=apply_suggestions,
        format_func=lambda i: f"{sensor_experiments[i].name} · seed {sensor_experiments[i].seed} · {i}",
    )
    specs = sensor_specs(sensor_experiments[S[W + "sensor_exp"]])
    c2.selectbox("Sensor to track (one sensor only; fusion comes in Phase 5)", list(specs), key=W + "sensor_id",
                 on_change=apply_suggestions)
    spec = specs[S[W + "sensor_id"]]
    reported = spec["reported_std"] or spec["noise_std"]
    st.caption(
        f"Published sensor characteristics the tracker may use: rate {spec['rate_hz']:g} Hz "
        f"(period {1 / spec['rate_hz']:.2f} s), reported σ = {reported[0]:g} / {reported[1]:g} m. "
        "Ground truth, object IDs and the sensor's own track IDs are **not** given to the tracker."
    )

    st.header("2. Tracker parameters")
    p1, p2, p3 = st.columns(3)
    p1.number_input("Process noise q [m²/s³]", min_value=0.0001, step=0.5, format="%.4f", key=W + "q",
                    help="How much objects may deviate from constant velocity. Small: smooth, slow to react to "
                         "turns. Large: reacts fast, but noisier.")
    p2.number_input("Gate distance [m]", min_value=0.1, step=5.0, key=W + "gate",
                    help="Baseline association: a measurement can update a track only if it is closer than this to "
                         "the predicted position. Phase 4 replaces this with statistical gating.")
    p3.number_input("Initial velocity σ [m/s]", min_value=0.1, step=5.0, key=W + "v_std",
                    help="Uncertainty of the unknown velocity of a brand-new track")
    p4, p5, p6 = st.columns(3)
    p4.number_input("Confirm after N updates", min_value=1, max_value=20, step=1, key=W + "confirm")
    p5.number_input("Delete tentative after [s] without update", min_value=0.01, step=0.5, key=W + "tentative_timeout")
    p6.number_input("Delete confirmed after [s] without update", min_value=0.01, step=0.5, key=W + "confirmed_timeout")
    b1, b2 = st.columns([1, 3])
    b1.button("Reset to suggested values", on_click=apply_suggestions)
    with st.expander("Evaluation settings"):
        st.number_input("Match distance [m]", min_value=0.1, step=5.0, key=W + "match_distance",
                        help="Evaluator only: a confirmed track counts as following an object when closer than this.")

    st.button("Run Experiment", type="primary", on_click=on_run)
    for problem in S.get("p3.errors", []):
        st.error(problem)

    # --------------------------------------------------------------------------- #
    # Results
    # --------------------------------------------------------------------------- #

    run: TrackingRun | None = S.get("p3.run")
    if run is None:
        st.info("Choose a sensor and click **Run Experiment** to run the tracker.")
        return

    record, tracking, evaluation, sensor_run = run.record, run.tracking, run.evaluation, run.sensor_run
    gt = sensor_run.ground_truth
    sensor_id = record.config["sensor_id"]
    observations = sensor_run.simulation.for_sensor(sensor_id)
    metrics = record.metrics
    st.header("3. Results")
    st.caption(f"Experiment `{record.experiment_id}` · tracking `{sensor_id}` of `{record.parent_id}`")
    try:
        stale = (build_tracker().to_dict() != TrackerConfig.from_dict(record.config["tracker"]).to_dict() or S[W + "sensor_exp"] != record.parent_id
                 or S[W + "sensor_id"] != sensor_id
                 or float(S[W + "match_distance"]) != record.config["evaluation"]["match_distance_m"])
    except (TypeError, ValueError, KeyError):
        stale = True
    if stale:
        st.warning("The settings above differ from this result. Click **Run Experiment** to update it.")

    m = st.columns(6)
    m[0].metric("Confirmed tracks", metrics["tracks_confirmed"], help=f"{metrics['tracks_total']} tracks started in total")
    m[1].metric("False tracks", metrics["false_tracks"], help="Confirmed tracks that followed no object most of the time")
    m[2].metric("Coverage", fmt_metric(None if metrics["coverage"] is None else 100 * metrics["coverage"], " %"),
                help="Share of (object, time) pairs followed by a confirmed track")
    raw, est = metrics["measurement_rmse_m"], metrics["position_rmse_m"]
    delta = None if raw is None or est is None else f"{(est - raw) / raw:+.0%} vs raw"
    m[3].metric("Position RMSE", fmt_metric(est, " m", 2), delta=delta, delta_color="inverse",
                help=f"Raw measurement RMSE of this sensor: {fmt_metric(raw, ' m', 2)}")
    m[4].metric("Velocity RMSE", fmt_metric(metrics["velocity_rmse_mps"], " m/s", 2),
                help="The sensor never measures velocity - this is inferred by the filter")
    m[5].metric("Mean NEES (pos.)", fmt_metric(metrics["mean_position_nees"], "", 2),
                help="≈ 2 if the filter's uncertainty is realistic; ≫ 2 over-confident; ≪ 2 too cautious")
    st.caption(f"ID switches: {metrics['id_switches']} · fragmentation (extra tracks per object): "
               f"{metrics['fragmentation']} · mean NIS: {fmt_metric(metrics['mean_nis'], '', 2)} (≈ 2 expected)")

    # Honest, data-driven summary.
    notes = []
    if raw is not None and est is not None:
        notes.append(f"Filtered position error is **{abs(est - raw) / raw:.0%} {'lower' if est < raw else 'higher'}** "
                     f"than the raw measurements ({est:.2f} m vs {raw:.2f} m).")
    nees = metrics["mean_position_nees"]
    if nees is not None:
        if nees > 4:
            notes.append(f"Mean NEES {nees:.1f} ≫ 2: the filter is **over-confident** (errors larger than it believes). "
                         "Typical causes: q too small for the maneuvers, or a sensor reporting too small σ.")
        elif nees < 1:
            notes.append(f"Mean NEES {nees:.1f} ≪ 2: the filter is **too cautious** (q probably larger than needed).")
        else:
            notes.append(f"Mean NEES {nees:.1f} is close to 2: the filter's uncertainty is roughly realistic.")
    if metrics["id_switches"] or metrics["fragmentation"]:
        notes.append(f"{metrics['id_switches']} identity switches / {metrics['fragmentation']} extra tracks: objects "
                     "were confused or lost. Close objects and the greedy baseline association are the usual cause "
                     "(Phase 4 topic).")
    st.info("  \n".join(notes) if notes else "No matched estimates to summarise.")

    tabs = st.tabs(["Measurements vs tracks", "Error over time", "Track lifecycle", "Kalman step by step",
                    "Evaluation tables", "Track states (output)", "Configuration"])

    with tabs[0]:
        v1, v2, v3, v4 = st.columns(4)
        show_truth = v1.toggle("Ground truth on tracks", value=True, key="p3.view.truth")
        show_truth_input = v2.toggle("Ground truth on input", value=False, key="p3.view.truth_in")
        show_tentative = v3.toggle("Tentative tracks", value=False, key="p3.view.tentative")
        sigma = v4.selectbox("Uncertainty ellipses", [0.0, 2.0], key="p3.view.sigma",
                             format_func=lambda k: "off" if k == 0 else f"{k:g}σ")
        duration = float(gt.config.duration_s)
        window = st.slider("Time window [s]", 0.0, duration, (0.0, duration), key=f"p3.view.window.{record.experiment_id}")
        ranges = shared_ranges(gt, observations)
        left, right = st.columns(2)
        left.plotly_chart(measurements_figure(gt, observations, show_truth=show_truth_input, window=window, ranges=ranges))
        right.plotly_chart(tracks_figure(gt, tracking.states, show_truth=show_truth, show_tentative=show_tentative,
                                         ellipse_sigma=sigma, window=window, ranges=ranges))
        st.caption("Left: everything the tracker received. Right: what it concluded. Each colour is one confirmed "
                   "track; ● = updated with a measurement, ○ = coasting on prediction (missed detection).")

    confirmed_ids = list(track_styles(tracking.states))
    with tabs[1]:
        if not confirmed_ids:
            st.info("No confirmed tracks.")
        else:
            track_id = st.selectbox("Track", confirmed_ids, key=f"p3.view.err_track.{record.experiment_id}")
            st.plotly_chart(error_figure(tracking.states, evaluation.matches, track_id))
            st.caption(
                "Lines: the track's error against the true object it was matched to. Shaded: ±2σ from the filter's own "
                "covariance. If the filter is consistent, about 95% of points stay inside. The band widens while "
                "coasting (prediction only) and narrows after each update — the predict/update sawtooth."
            )

    with tabs[2]:
        include = st.toggle("Include tentative tracks", value=False, key="p3.view.lifecycle_tentative")
        st.plotly_chart(lifecycle_figure(tracking.states, tracking.events, evaluation.per_track, include))
        st.dataframe(tracking.events, hide_index=True)

    with tabs[3]:
        if not confirmed_ids:
            st.info("No confirmed tracks.")
        else:
            e1, e2 = st.columns(2)
            step_track = e1.selectbox("Track ", confirmed_ids, key=f"p3.view.step_track.{record.experiment_id}")
            times = update_times(tracking.states, step_track)
            if not times:
                st.info("This track has no updates after its creation.")
            else:
                t_step = e2.select_slider("Update at t [s]", options=times, format_func=lambda v: f"{v:.2f}",
                                          key=f"p3.view.step_t.{record.experiment_id}.{step_track}")
                ex = explain_update(tracking.states, observations, step_track, t_step, tracking.config.process_noise_q)

                def matrix(a, rows=STATE_LABELS, cols=STATE_LABELS) -> pd.DataFrame:
                    return pd.DataFrame(np.atleast_2d(a), index=rows, columns=cols)

                def vector(a, rows=STATE_LABELS, name="value") -> pd.DataFrame:
                    return pd.DataFrame({name: a}, index=rows)

                fmt = "{:.4g}"
                st.markdown(f"**Previous estimate** at t = {ex.t_prev:.2f} s → **predict** Δt = {ex.dt:.2f} s")
                a, b, c = st.columns([1, 2, 2])
                a.dataframe(vector(ex.x_prev, name="x").style.format(fmt))
                b.dataframe(matrix(ex.F).style.format(fmt))
                b.caption("F: position += velocity · Δt")
                c.dataframe(matrix(ex.Q).style.format(fmt))
                c.caption(f"Q for q = {tracking.config.process_noise_q:g}")
                a, b = st.columns([1, 3])
                a.dataframe(vector(ex.x_pred, name="x' = F x").style.format(fmt))
                b.dataframe(matrix(ex.P_pred).style.format(fmt))
                b.caption(f"P' = F P Fᵀ + Q. Predicted position σ ≈ {math.sqrt(ex.P_pred[0, 0]):.2f} / "
                          f"{math.sqrt(ex.P_pred[1, 1]):.2f} m")
                st.markdown(f"**Measurement** `{ex.observation_id}` → **update**")
                pos = ["px", "py"]
                a, b, c, d = st.columns(4)
                a.dataframe(vector(ex.z, pos, "z").style.format(fmt))
                b.dataframe(matrix(ex.R, pos, pos).style.format(fmt))
                b.caption("R: sensor's reported covariance")
                c.dataframe(vector(ex.update.innovation, pos, "y = z − Hx'").style.format(fmt))
                d.dataframe(matrix(ex.update.S, pos, pos).style.format(fmt))
                d.caption("S = H P' Hᵀ + R")
                a, b, c = st.columns([2, 1, 3])
                a.dataframe(matrix(ex.update.K, STATE_LABELS, pos).style.format(fmt))
                a.caption("K = P' Hᵀ S⁻¹ (velocity rows ≠ 0: velocity learns from position!)")
                b.dataframe(vector(ex.update.x, name="x = x' + K y").style.format(fmt))
                c.dataframe(matrix(ex.update.P).style.format(fmt))
                c.caption(f"Updated P. Position σ ≈ {math.sqrt(ex.update.P[0, 0]):.2f} / "
                          f"{math.sqrt(ex.update.P[1, 1]):.2f} m (was {math.sqrt(ex.P_pred[0, 0]):.2f} / "
                          f"{math.sqrt(ex.P_pred[1, 1]):.2f})")
                gain = ex.update.K[0, 0]
                st.info(
                    f"NIS = yᵀ S⁻¹ y = **{ex.update.nis:.2f}** (≈ 2 on average if the model is right; > 9.2 happens "
                    f"only 1% of the time). Kalman gain on x-position K₀₀ = {gain:.2f}: the estimate moved "
                    f"{gain:.0%} of the way from the prediction to the measurement."
                )

    with tabs[4]:
        st.subheader("Per object (uses ground truth)")
        st.dataframe(evaluation.per_object, hide_index=True)
        st.subheader("Per confirmed track")
        st.dataframe(evaluation.per_track, hide_index=True)
        st.caption("Matching: optimal one-to-one assignment at each time, within the match distance. Phase 6 will add "
                   "standard multi-target metrics.")

    with tabs[5]:
        st.markdown("Everything the tracker produced: one row per track per scan. `p00…p33` = covariance entries.")
        st.dataframe(tracking.states, hide_index=True, height=400)
        st.download_button("Download track states (CSV)", tracking.states.to_csv(index=False),
                           file_name=f"{record.experiment_id}_track_states.csv", mime="text/csv")
        st.subheader("Association decisions (baseline)")
        st.dataframe(tracking.decisions, hide_index=True, height=300)

    with tabs[6]:
        st.markdown(
            f"- Experiment ID: `{record.experiment_id}` (input: `{record.parent_id}`, sensor `{sensor_id}`)\n"
            f"- Algorithm: `{record.algorithm['name']}` — {record.algorithm['association']}\n"
            f"- Config hash: `{record.config_hash[:16]}…` · runtime {record.runtime_s:.3f} s\n"
            f"- Artifacts: " + ", ".join(f"`{p}`" for p in record.artifacts.values())
        )
        st.code(to_yaml(record.config), language="yaml")

    with st.expander("How to read these results"):
        st.markdown(
            """
    - **Lower RMSE than raw measurements** means the filter averages noise out by combining many measurements
      with a motion model. It is not guaranteed: during sharp turns a constant-velocity model lags behind.
    - **Velocity RMSE** is a result the sensor alone cannot give at all — it never measures velocity.
    - **NEES ≈ 2** means the filter knows how wrong it is. This matters later: fusion weights each source by its
      covariance, so an over-confident track will dominate wrongly.
    - **Try:** set q very small (0.01) on a maneuvering scenario → smooth tracks that lag at turns, NEES ≫ 2.
      Set q large (50) → tracks follow the noise, RMSE approaches the raw value.
    - **Try:** the `overconfident` sensor preset → NEES and NIS far above 2, because R is wrong.
    - **Try:** `close_pass` scenario with a noisy sensor → identity switches: the greedy nearest-neighbour
      association confuses close objects. That is the problem Phase 4 addresses.
    """
        )


render()
