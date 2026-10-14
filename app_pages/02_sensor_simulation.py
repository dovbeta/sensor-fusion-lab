"""Phase 2 - Sensor Simulation. Observe a stored ground truth with synthetic
sensors. All maths is in sensor_fusion_lab.sensors; this page only collects
parameters and shows results."""

from __future__ import annotations

import secrets

import pandas as pd
import streamlit as st

from sensor_fusion_lab.experiments import RunStatus, SensorRun, run_sensor_experiment
from sensor_fusion_lab.experiments.record import config_hash
from sensor_fusion_lab.observations import in_delivery_order
from sensor_fusion_lab.rng import MAX_SEED
from sensor_fusion_lab.sensors import suite_from_dict, suite_to_dict
from sensor_fusion_lab.sensors.config import MAX_SENSORS, SensorSuiteConfig
from sensor_fusion_lab.sensors.statistics import sensor_statistics
from sensor_fusion_lab.simulation import ConfigError
from sensor_fusion_lab.visualization.sensor_plots import (
    detection_timeline_figure,
    error_cloud_figure,
    latency_figure,
    sensor_map_figure,
)
from ui.common import fmt_metric, sensor_presets, store, to_yaml
from ui.phases import PHASE_BY_KEY, phase_header, status_key
from ui.sensor_tables import SENSOR_COLUMNS, sensors_table, suite_from_table

PHASE = PHASE_BY_KEY["sensors"]
S = st.session_state
W = "p2.w."
DEFAULT_PRESET = "two_contrasting"

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).


# --------------------------------------------------------------------------- #
# State helpers
# --------------------------------------------------------------------------- #


def _set_table(suite: SensorSuiteConfig) -> None:
    table = sensors_table(suite)
    S["p2.sensors_base"] = S["p2.sensors_current"] = table
    S["p2.editor_version"] = S.get("p2.editor_version", 0) + 1


def on_load_preset() -> None:
    data = sensor_presets()[S[W + "preset"]]
    _set_table(suite_from_dict({"seed": 0, **data}))


def on_new_seed() -> None:
    S[W + "seed"] = secrets.randbelow(MAX_SEED + 1)


def build_suite() -> SensorSuiteConfig:
    return suite_from_table(int(S[W + "seed"]), S["p2.sensors_current"])


def on_run() -> None:
    S.pop("p2.errors", None)
    try:
        suite = build_suite()
    except ConfigError as error:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p2.errors"] = error.problems
        return
    S[status_key(PHASE.key)] = RunStatus.RUNNING
    run = run_sensor_experiment(store(), S[W + "gt_id"], suite)
    S[status_key(PHASE.key)] = RunStatus(run.record.status)
    if run.record.status == RunStatus.COMPLETED:
        S["p2.run"] = run
    else:
        S["p2.errors"] = [run.record.error or "unknown error"]


def on_ground_truth_change() -> None:
    record = ground_truths.get(S[W + "gt_id"])
    if record is not None:
        S[W + "seed"] = record.seed


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

phase_header(PHASE)

ground_truths = {
    r.experiment_id: r for r in store().list_records() if r.phase == "ground_truth" and r.status == RunStatus.COMPLETED
}
def render() -> None:
    """Page body. Written as a function so it can end early with `return`
    instead of st.stop(): st.stop() would also cut off the previous/next
    links that app.py draws after every page."""
    if not ground_truths:
        st.warning(
            "This phase needs a completed **ground-truth experiment**. Run one in *Phase 1 — Ground Truth* "
            "(sidebar) first."
        )
        st.button("Run Experiment", type="primary", disabled=True, help="Requires a completed Phase 1 experiment")
        return

    REQUIRED_KEYS = [W + "gt_id", W + "seed", W + "preset", "p2.sensors_current", "p2.editor_version"]
    if "p2.initialized" not in S or any(key not in S for key in REQUIRED_KEYS):
        phase1_run = S.get("p1.run")
        default_gt = phase1_run.record.experiment_id if phase1_run and phase1_run.record.experiment_id in ground_truths \
            else next(iter(ground_truths))
        S[W + "gt_id"] = default_gt
        S[W + "seed"] = ground_truths[default_gt].seed
        S[W + "preset"] = DEFAULT_PRESET
        _set_table(suite_from_dict({"seed": 0, **sensor_presets()[DEFAULT_PRESET]}))
        S["p2.initialized"] = True
    if S[W + "gt_id"] not in ground_truths:  # deleted in the history page
        S[W + "gt_id"] = next(iter(ground_truths))

    st.header("1. Choose the ground truth to observe")
    st.selectbox(
        "Ground-truth experiment (newest first)",
        list(ground_truths),
        key=W + "gt_id",
        on_change=on_ground_truth_change,
        format_func=lambda i: f"{ground_truths[i].name} · {ground_truths[i].metrics.get('n_objects')} objects · "
        f"{ground_truths[i].config.get('duration_s')} s · {i}",
    )
    gt_record = ground_truths[S[W + "gt_id"]]

    st.header("2. Configure the sensors")
    preset_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
    preset_col.selectbox("Start from a preset (configs/sensors/*.yaml)", list(sensor_presets()), key=W + "preset")
    button_col.button("Load preset", on_click=on_load_preset, width="stretch")

    seed_col, dice_col, _ = st.columns([2, 1, 5], vertical_alignment="bottom")
    seed_col.number_input(
        "Random seed (sensor noise, misses, false alarms)", min_value=0, max_value=MAX_SEED, step=1, key=W + "seed",
        help="Defaults to the ground-truth seed. Change it to get a different noise realisation of the same scenario.",
    )
    dice_col.button("🎲", on_click=on_new_seed, help="Pick a new random seed", width="stretch")

    st.caption(
        "One row per sensor (up to %d). Blank **reported σ** = same as real noise σ (an honest sensor). "
        "Blank **field of view** = the whole scenario area. Simulation assumption: every sensor measures "
        "(x, y) directly in the shared world frame — real radars and cameras do not." % MAX_SENSORS
    )
    version = S["p2.editor_version"]
    editor_key = f"p2.sensors_editor.{version}"
    if editor_key not in S:
        S["p2.sensors_base"] = S["p2.sensors_current"]
    number = st.column_config.NumberColumn
    S["p2.sensors_current"] = st.data_editor(
        S["p2.sensors_base"],
        key=editor_key,
        num_rows="dynamic",
        hide_index=True,
        column_order=SENSOR_COLUMNS,
        column_config={
            "id": st.column_config.TextColumn("id", required=True, help="Unique sensor ID"),
            "rate_hz": number("rate [Hz]", min_value=0.0, format="%.2f", help="Scans per second"),
            "time_offset_s": number("offset [s]", min_value=0.0, format="%.2f", help="Time of the first scan"),
            "noise_std_x": number("noise σx [m]", min_value=0.0, format="%.2f", help="Real measurement noise, x"),
            "noise_std_y": number("noise σy [m]", min_value=0.0, format="%.2f", help="Real measurement noise, y"),
            "reported_std_x": number("reported σx [m]", min_value=0.0, format="%.2f",
                                     help="What the sensor claims; blank = real σ"),
            "reported_std_y": number("reported σy [m]", min_value=0.0, format="%.2f",
                                     help="What the sensor claims; blank = real σ"),
            "detection_probability": number("P detect", min_value=0.0, max_value=1.0, format="%.2f",
                                            help="Chance an object in view is reported at a scan"),
            "latency_s": number("latency [s]", min_value=0.0, format="%.2f", help="Fixed delivery delay"),
            "latency_jitter_s": number("jitter [s]", min_value=0.0, format="%.2f",
                                       help="Extra random delay, uniform in [0, jitter]"),
            "false_alarms_per_scan": number("false alarms / scan", min_value=0.0, format="%.2f",
                                            help="Mean of a Poisson count per scan"),
            "fov_x_min": number("FOV x min", format="%.0f"),
            "fov_x_max": number("FOV x max", format="%.0f"),
            "fov_y_min": number("FOV y min", format="%.0f"),
            "fov_y_max": number("FOV y max", format="%.0f"),
            "reports_track_ids": st.column_config.CheckboxColumn(
                "local track IDs", help="Sensor assigns its own track IDs (meaningful only within this sensor)"
            ),
        },
    )

    st.button("Run Experiment", type="primary", on_click=on_run)
    for problem in S.get("p2.errors", []):
        st.error(problem)

    # --------------------------------------------------------------------------- #
    # Results
    # --------------------------------------------------------------------------- #

    run: SensorRun | None = S.get("p2.run")
    if run is None:
        st.info("Configure the sensors and click **Run Experiment** to generate observations.")
        return

    record, sim, gt = run.record, run.simulation, run.ground_truth
    st.header("3. Results")
    st.caption(
        f"Experiment `{record.experiment_id}` observing ground truth `{record.parent_id}` · "
        f"saved under `{store().path_for(record.experiment_id)}`"
    )
    try:
        current = {"ground_truth_experiment": gt_record.experiment_id,
                   "ground_truth_config_hash": gt_record.config_hash, **suite_to_dict(build_suite())}
        stale = config_hash(current) != record.config_hash
    except (ConfigError, KeyError, TypeError, ValueError):
        stale = True
    if stale:
        st.warning("The settings above differ from this result. Click **Run Experiment** to regenerate.")

    metrics = record.metrics
    m = st.columns(4)
    m[0].metric("Sensors", metrics["n_sensors"])
    m[1].metric("Observations", f"{metrics['n_observations']:,}")
    m[2].metric("of which false alarms", f"{metrics['n_false_alarms']:,}")
    m[3].metric(
        "Out-of-order arrivals", f"{metrics['out_of_order_fraction']:.1%}",
        help="Share of observations that arrive after an observation measured later. "
        "A fusion engine must handle these (Phase 5).",
    )

    stats = sensor_statistics(sim, gt.config.duration_s)
    st.subheader("Per-sensor statistics")
    st.dataframe(
        stats,
        hide_index=True,
        column_config={
            "pd_configured": number("P detect (set)", format="%.2f"),
            "pd_empirical": number("P detect (measured)", format="%.3f",
                                   help="detections / opportunities; random, so close to but not equal to the setting"),
            "fa_per_scan_configured": number("FA/scan (set)", format="%.2f"),
            "fa_per_scan_empirical": number("FA/scan (measured)", format="%.3f"),
            "rmse_m": number("RMSE [m]", format="%.2f", help="Root-mean-square position error of true detections"),
            "rmse_expected_m": number("RMSE expected [m]", format="%.2f", help="sqrt(σx² + σy²) of the real noise"),
            "mean_nees": number("mean NEES", format="%.2f",
                                help="≈ 2 if the reported covariance is honest; ≫ 2 over-confident; ≪ 2 conservative"),
            "latency_mean_s": number("latency mean [s]", format="%.3f"),
            "latency_max_s": number("latency max [s]", format="%.3f"),
        },
    )

    tab_map, tab_timeline, tab_errors, tab_latency, tab_obs, tab_truth, tab_config = st.tabs(
        ["Map", "Detection timeline", "Measurement errors", "Latency", "Observations (algorithm view)",
         "Answer key (evaluation only)", "Configuration"]
    )
    sensor_ids = [s.sensor_id for s in sim.config.sensors]

    with tab_map:
        c1, c2, c3, c4 = st.columns([3, 2, 2, 2])
        chosen = c1.multiselect("Sensors", sensor_ids, default=sensor_ids, key=f"p2.view.sensors.{record.experiment_id}")
        reveal = c2.toggle("Reveal answer key", value=True, key="p2.view.reveal",
                           help="Off = exactly what the algorithms will receive: unlabeled points")
        show_missed = c3.toggle("Show missed detections", value=True, key="p2.view.missed", disabled=not reveal)
        sigma = c4.selectbox("Uncertainty ellipses", [0.0, 1.0, 2.0, 3.0], index=0, key="p2.view.sigma",
                             format_func=lambda k: "off" if k == 0 else f"{k:g}σ (reported)")
        duration = float(gt.config.duration_s)
        window = st.slider("Time window [s]", 0.0, duration, (0.0, duration), key=f"p2.view.window.{record.experiment_id}")
        st.plotly_chart(
            sensor_map_figure(gt, sim, chosen, reveal_truth=reveal, show_missed=show_missed, ellipse_sigma=sigma,
                              time_window=window)
        )
        st.caption(
            "Grey lines: true trajectories. ● detections, ✕ false alarms, ○ missed detections drawn at the true "
            "position, dashed rectangle: field of view. Click legend items to hide them. Narrow the time window "
            "to see individual scans."
        )

    with tab_timeline:
        st.plotly_chart(detection_timeline_figure(sim, gt.object_ids))
        st.caption(
            "Each row is one object as seen by one sensor. Dot spacing = the sensor's update rate; ✕ = missed "
            "detection; gaps without marks = object outside the field of view."
        )

    with tab_errors:
        error_sensor = st.selectbox("Sensor", sensor_ids, key=f"p2.view.error_sensor.{record.experiment_id}")
        st.plotly_chart(error_cloud_figure(sim, error_sensor))
        st.caption(
            "Each dot is (measured − true) for one detection. Grey dashed ellipse: 2σ of the real noise. Coloured "
            "ellipse: 2σ of what the sensor reports. For an honest sensor they coincide and about 86% of dots "
            "fall inside. If the coloured ellipse is much smaller, the sensor is over-confident: a filter would "
            "trust it too much."
        )

    with tab_latency:
        st.plotly_chart(latency_figure(sim))
        st.caption(
            "Latency = delivered_at − measured_at. A measurement taken at time t is only *available* later. "
            "Different latencies between sensors mean observations arrive out of time order."
        )

    with tab_obs:
        st.markdown(
            "This table is **everything tracking, association and fusion will receive**: no object IDs, no "
            "false-alarm flag. Telling objects and false alarms apart is their job."
        )
        o1, o2 = st.columns([2, 2])
        obs_sensors = o1.multiselect("Sensors ", sensor_ids, default=sensor_ids)
        delivery = o2.toggle("Show in delivery (arrival) order", value=False)
        view = sim.observations[sim.observations["sensor_id"].isin(obs_sensors)]
        view = in_delivery_order(view) if delivery else view
        st.dataframe(view, hide_index=True, height=420,
                     column_config={c: number(format="%.3f") for c in
                                    ["measured_at", "delivered_at", "x", "y", "cov_xx", "cov_xy", "cov_yy"]})
        st.caption(f"{len(view):,} observations. Units: s, m, m².")
        st.download_button("Download observations (CSV)", sim.observations.to_csv(index=False),
                           file_name=f"{record.experiment_id}_observations.csv", mime="text/csv")

    with tab_truth:
        st.warning(
            "Answer key: produced by the simulator for **evaluation only**. It is stored under `truth/` and is "
            "never passed to the algorithms."
        )
        st.subheader("Observation → object")
        st.dataframe(sim.truth_links, hide_index=True, height=300)
        st.subheader("Every detection opportunity (including misses)")
        st.dataframe(sim.detections, hide_index=True, height=300)

    with tab_config:
        st.markdown(
            f"- Experiment ID: `{record.experiment_id}`\n"
            f"- Ground truth: `{record.parent_id}` (config hash `{record.config['ground_truth_config_hash'][:16]}…`)\n"
            f"- Seed: `{record.seed}`\n"
            f"- Config hash: `{record.config_hash[:16]}…`\n"
            f"- Measurement model: `{record.algorithm['measurement_model']}`\n"
            f"- Runtime: {record.runtime_s:.3f} s\n"
            f"- Artifacts: " + ", ".join(f"`{p}`" for p in record.artifacts.values())
        )
        st.code(to_yaml(record.config), language="yaml")

    with st.expander("How to read these results"):
        st.markdown(
            """
    - **Observation = truth + noise, sometimes.** A detected object is reported at its true position plus
      Gaussian noise. Missed detections produce nothing; false alarms produce points unrelated to any object.
    - **RMSE vs expected:** with enough detections the measured RMSE approaches sqrt(σx² + σy²). It is a
      random sample, so small differences are normal.
    - **P detect measured vs set:** also random. With n opportunities the spread is about sqrt(p(1−p)/n).
    - **Reported covariance and NEES:** the covariance tells algorithms how much to trust each point. NEES ≈ 2
      means the claim is honest. An over-confident sensor (NEES ≫ 2) will pull a fused estimate towards its
      bad measurements — one reason fusion does not automatically improve results.
    - **Two timestamps:** `measured_at` is when the position was true; `delivered_at` is when the system gets
      it. Algorithms must use `measured_at` for the physics and can only act at `delivered_at`.
    - **Same seed → identical observations.** Changing σ with the same seed rescales the same noise; changing
      P detect only adds/removes detections; false alarms do not change. Verify with *Check reproducibility*
      in Experiments History.
    """
        )


render()
