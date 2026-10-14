"""Phase 5 - Sensor Fusion. Centralized observation-level fusion compared with
single-sensor baselines. Engine: sensor_fusion_lab.fusion; runner and fair
evaluation: sensor_fusion_lab.experiments.fusion_runs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.experiments import FusionRun, RunStatus, TrackerPolicy, run_fusion_experiment
from sensor_fusion_lab.experiments.fusion_runs import DEFAULT_MATCH_DISTANCE_M, FUSED
from sensor_fusion_lab.fusion import SensorAdapterConfig, TimeHandling
from sensor_fusion_lab.visualization.fusion_plots import (
    configuration_colors,
    contribution_figure,
    error_over_time_figure,
    sensor_colors,
    summary_figure,
    timing_figure,
)
from sensor_fusion_lab.visualization.tracking_plots import tracks_figure
from ui.common import fmt_metric, store, to_yaml
from ui.phases import PHASE_BY_KEY, phase_header, status_key

PHASE = PHASE_BY_KEY["fusion"]
S = st.session_state
W = "p5.w."
MODE_LABELS = {
    "offline": "Offline — all data first, then process in measurement order (reference)",
    "buffer": "Real-time with a reorder buffer — late data is dropped",
    "naive": "Naive — treat arrival time as measurement time (what not to do)",
}
DEFAULT_POLICY = TrackerPolicy()

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).

phase_header(PHASE)
sensor_experiments = {
    r.experiment_id: r for r in store().list_records() if r.phase == "sensors" and r.status == RunStatus.COMPLETED
}


def adapter_table(record) -> pd.DataFrame:
    stats = record.metrics.get("per_sensor", {})
    rows = []
    for s in record.config["sensors"]:
        reported = s["reported_std"] or s["noise_std"]
        nees = stats.get(s["id"], {}).get("mean_nees")
        rows.append({"sensor_id": s["id"], "use": True, "covariance_scale": 1.0, "rate_hz": s["rate_hz"],
                     "reported_sigma_m": max(reported), "latency_s": s["latency_s"],
                     "phase2_nees": nees, "suggested_scale": round(nees / 2.0, 2) if nees else None})
    return pd.DataFrame(rows)


def reset_adapters() -> None:
    table = adapter_table(sensor_experiments[S[W + "sensor_exp"]])
    S["p5.adapters_base"] = S["p5.adapters_current"] = table
    S["p5.editor_version"] = S.get("p5.editor_version", 0) + 1
    S[W + "copy"] = "none"


def apply_suggested_scales() -> None:
    table = S["p5.adapters_current"].copy()
    table["covariance_scale"] = table["suggested_scale"].fillna(1.0).clip(lower=0.01)
    S["p5.adapters_base"] = S["p5.adapters_current"] = table
    S["p5.editor_version"] = S.get("p5.editor_version", 0) + 1


def build_inputs() -> dict:
    table = S["p5.adapters_current"]
    adapters = [SensorAdapterConfig(str(r.sensor_id), bool(r.use), float(r.covariance_scale))
                for r in table.itertuples(index=False)]
    policy = TrackerPolicy(
        process_noise_q=float(S[W + "q"]), initial_velocity_std=float(S[W + "v_std"]),
        confirm_hits=int(S[W + "confirm"]), gate_sigmas=float(S[W + "gate_sigmas"]),
        gate_probability=float(S[W + "gate_p"]), tentative_periods=float(S[W + "tent_p"]),
        confirmed_periods=float(S[W + "conf_p"]),
    )
    return dict(
        adapters=adapters, timing=TimeHandling(S[W + "mode"], float(S[W + "buffer"])),
        association_variant=S[W + "variant"], policy=policy,
        correlated_copy_of=None if S[W + "copy"] == "none" else S[W + "copy"],
        compare_single_sensors=bool(S[W + "compare"]), match_distance_m=float(S[W + "match_distance"]),
        grid_dt_s=float(S[W + "grid_dt"]) if float(S[W + "grid_dt"]) > 0 else None,
    )


def on_run() -> None:
    S.pop("p5.errors", None)
    try:
        inputs = build_inputs()
        S[status_key(PHASE.key)] = RunStatus.RUNNING
        run = run_fusion_experiment(store(), S[W + "sensor_exp"], **inputs)
    except (ValueError, TypeError) as error:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p5.errors"] = [str(error)]
        return
    S[status_key(PHASE.key)] = RunStatus(run.record.status)
    if run.record.status == RunStatus.COMPLETED:
        S["p5.run"] = run
    else:
        S["p5.errors"] = [run.record.error or "unknown error"]


def comparison_rows(run: FusionRun) -> pd.DataFrame:
    rows = []
    for name, result in run.configurations.items():
        m = result.metrics
        rows.append({
            "configuration": name, "sensors": ", ".join(m["sensors"]),
            "position RMSE [m]": m["position_rmse_m"], "velocity RMSE [m/s]": m["velocity_rmse_mps"],
            "mean NEES": m["mean_position_nees"], "coverage": m["coverage"], "ID switches": m["id_switches"],
            "fragmentation": m["fragmentation"], "false tracks": m["false_tracks"],
            "association accuracy": m["association_accuracy"], "obs. processed": m["observations_processed"],
            "obs. dropped": m["observations_dropped"], "mean delay [s]": m["mean_processing_delay_s"],
            "gate [m]": m["tracker_gate_m"], "timeouts [s]": f"{m['tracker_tentative_timeout_s']:.2f} / "
                                                            f"{m['tracker_confirmed_timeout_s']:.2f}",
        })
    return pd.DataFrame(rows)


def verdict_sentences(run: FusionRun) -> list[str]:
    """Fused vs the best single-sensor baseline, per metric. Numbers only."""
    singles = {n: r.metrics for n, r in run.configurations.items() if n != FUSED}
    if not singles or FUSED not in run.configurations:
        return ["Only the fused configuration was run — no baseline to compare against."]
    fused = run.configurations[FUSED].metrics
    better, worse, same = [], [], []

    def judge(label, key, best_fn, distance=lambda v: v):
        candidates = {n: m[key] for n, m in singles.items() if m[key] is not None}
        if fused[key] is None or not candidates:
            return
        best_name = best_fn(candidates, key=lambda n: distance(candidates[n]))
        b, f = candidates[best_name], fused[key]
        show = lambda v: f"{v:g}" if float(v).is_integer() else f"{v:.2f}"  # noqa: E731
        text = f"{label}: fused {show(f)} vs best single {show(b)} ({best_name})"
        if abs(distance(f) - distance(b)) < 1e-9:
            same.append(text)
        elif distance(f) < distance(b):
            better.append(text)
        else:
            worse.append(text)

    judge("position RMSE", "position_rmse_m", min)
    judge("velocity RMSE", "velocity_rmse_mps", min)
    judge("NEES (distance from 2)", "mean_position_nees", min, distance=lambda v: abs(v - 2.0))
    judge("coverage", "coverage", min, distance=lambda v: -v)
    judge("ID switches", "id_switches", min)
    judge("false tracks", "false_tracks", min)
    out = []
    if better:
        out.append("**Fusion better:** " + "; ".join(better) + ".")
    if worse:
        out.append("**Fusion worse:** " + "; ".join(worse) + ".")
    if same:
        out.append("No difference: " + "; ".join(same) + ".")
    out.append("One random seed: differences of a few percent may be noise. Phase 6 repeats runs over many seeds.")
    return out


def render() -> None:
    """Page body; ends early with `return` (see app.py footer)."""
    if not sensor_experiments:
        st.warning("This phase needs a completed **sensor experiment** with at least two sensors. Run one in "
                   "*Phase 2 — Sensor Simulation* first.")
        st.button("Run Experiment", type="primary", disabled=True, help="Requires a completed Phase 2 experiment")
        return

    required = [W + k for k in ("sensor_exp", "copy", "mode", "buffer", "variant", "q", "v_std", "confirm",
                                "gate_sigmas", "gate_p", "tent_p", "conf_p", "compare", "match_distance", "grid_dt")]
    required += ["p5.adapters_current", "p5.editor_version"]
    if any(k not in S for k in required) or S[W + "sensor_exp"] not in sensor_experiments:
        phase2 = S.get("p2.run")
        latest = phase2.record.experiment_id if phase2 else None
        S[W + "sensor_exp"] = latest if latest in sensor_experiments else next(iter(sensor_experiments))
        S[W + "mode"], S[W + "buffer"], S[W + "variant"], S[W + "compare"] = "offline", 0.5, "gnn_euclidean", True
        S[W + "q"], S[W + "v_std"], S[W + "confirm"] = DEFAULT_POLICY.process_noise_q, \
            DEFAULT_POLICY.initial_velocity_std, DEFAULT_POLICY.confirm_hits
        S[W + "gate_sigmas"], S[W + "gate_p"] = DEFAULT_POLICY.gate_sigmas, DEFAULT_POLICY.gate_probability
        S[W + "tent_p"], S[W + "conf_p"] = DEFAULT_POLICY.tentative_periods, DEFAULT_POLICY.confirmed_periods
        S[W + "match_distance"], S[W + "grid_dt"] = DEFAULT_MATCH_DISTANCE_M, 0.0
        reset_adapters()

    with st.expander("Sensor fusion in six ideas", expanded=False):
        st.markdown(
            r"""
1. **Observation-level (central) fusion.** All sensors' observations go into *one* tracker. A track is
   updated by whichever sensor saw the object; each update is weighted by that observation's covariance $R$.
   That is the whole fusion rule — the Kalman update from Phase 3.
2. **Track-level fusion** (the alternative, not implemented): each sensor runs its own tracker and only
   tracks are combined. Less data to send, works with sensors that only output tracks — but track
   estimates are correlated (shared motion model, shared history), so naive combination double-counts.
3. **Covariances must be honest.** The update trusts $R$. A sensor that claims to be more precise than it
   is pulls fused tracks towards its errors. Sensor-specific fixes (here: a covariance scale) belong in
   the sensor's adapter, outside the common engine.
4. **Errors must be independent.** Two inputs with shared errors (same feed relayed, common calibration
   bias) are not two pieces of evidence. Treated as independent, they make the fused estimate
   over-confident. Try the *correlated copy*.
5. **Time.** Each observation is applied at `measured_at`, not when it arrives. In real time, late data must
   be buffered (costs delay) or dropped (costs information); ignoring the timestamp costs accuracy.
6. **Fusion is not automatically better.** Compare against each sensor alone, on the same time grid, and
   look at every metric: position, velocity, consistency, continuity, false tracks.
"""
        )

    st.header("1. Input and sensor adapters")
    st.selectbox("Sensor experiment (Phase 2)", list(sensor_experiments), key=W + "sensor_exp",
                 on_change=reset_adapters,
                 format_func=lambda i: f"{sensor_experiments[i].name} · seed {sensor_experiments[i].seed} · "
                                       f"{len(sensor_experiments[i].config['sensors'])} sensors · {i}")
    st.caption(
        "One row per sensor. **use** = include it; **covariance_scale** multiplies its reported covariance "
        "(sensor-specific correction, applied before the common engine). `phase2_nees` is a diagnostic from the "
        "simulator's answer key (≈ 2 = honest); `suggested_scale` = NEES / 2. In a real system you would get "
        "it from calibration data."
    )
    version = S["p5.editor_version"]
    editor_key = f"p5.adapters_editor.{version}"
    if editor_key not in S:
        S["p5.adapters_base"] = S["p5.adapters_current"]
    number = st.column_config.NumberColumn
    S["p5.adapters_current"] = st.data_editor(
        S["p5.adapters_base"], key=editor_key, hide_index=True, num_rows="fixed",
        disabled=["sensor_id", "rate_hz", "reported_sigma_m", "latency_s", "phase2_nees", "suggested_scale"],
        column_config={
            "use": st.column_config.CheckboxColumn("use"),
            "covariance_scale": number("covariance scale", min_value=0.01, max_value=10000.0, format="%.2f"),
            "rate_hz": number("rate [Hz]", format="%.2f"), "reported_sigma_m": number("reported σ [m]", format="%.2f"),
            "latency_s": number("latency [s]", format="%.2f"), "phase2_nees": number("Phase 2 NEES", format="%.2f"),
            "suggested_scale": number("suggested scale", format="%.2f"),
        },
    )
    a1, a2 = st.columns([1, 1])
    a1.button("Apply suggested scales", on_click=apply_suggested_scales,
              help="Set each covariance scale to Phase 2 NEES / 2")
    a2.button("Reset adapters", on_click=reset_adapters)
    sensor_ids = S["p5.adapters_current"]["sensor_id"].tolist()
    st.selectbox("Add a perfectly correlated copy of a sensor (experiment)", ["none", *sensor_ids], key=W + "copy",
                 help="Feeds the same measurements twice as if from two independent sensors.")

    st.header("2. Time handling and tracker")
    st.radio("How are observations ordered?", list(MODE_LABELS), key=W + "mode", format_func=MODE_LABELS.get)
    st.number_input("Reorder buffer [s]", min_value=0.0, step=0.1, key=W + "buffer",
                    disabled=S[W + "mode"] != "buffer",
                    help="Hold data this long to wait for slower sensors. 0 = process on arrival, drop late data.")
    t1, t2 = st.columns([2, 1])
    t1.selectbox("Association (from Phase 4)", list(VARIANTS), key=W + "variant", format_func=lambda n: VARIANTS[n].label)
    t2.checkbox("Also run each sensor alone (baselines)", key=W + "compare")
    with st.expander("Tracker parameter policy (same rules for every configuration)"):
        st.caption("Gate and timeouts depend on the sensors in each configuration, by these fixed rules — so "
                   "differences between configurations come from the data, not from hand-tuning.")
        p1, p2, p3, p4 = st.columns(4)
        p1.number_input("q [m²/s³]", min_value=0.0001, step=0.5, format="%.4f", key=W + "q")
        p2.number_input("Initial velocity σ [m/s]", min_value=0.1, step=5.0, key=W + "v_std")
        p3.number_input("Confirm after N", min_value=1, max_value=20, step=1, key=W + "confirm")
        p4.number_input("Mahalanobis P_G", min_value=0.5, max_value=0.999999, step=0.005, format="%.4f",
                        key=W + "gate_p")
        p5, p6, p7 = st.columns(3)
        p5.number_input("Euclidean gate = k × largest σ, k =", min_value=0.5, step=0.5, key=W + "gate_sigmas")
        p6.number_input("Tentative timeout [× longest period]", min_value=0.1, step=0.5, key=W + "tent_p")
        p7.number_input("Confirmed timeout [× longest period]", min_value=0.1, step=0.5, key=W + "conf_p")
    with st.expander("Evaluation settings"):
        e1, e2 = st.columns(2)
        e1.number_input("Match distance [m]", min_value=0.1, step=5.0, key=W + "match_distance")
        e2.number_input("Common time grid step [s] (0 = scenario dt)", min_value=0.0, step=0.1, key=W + "grid_dt")

    st.button("Run Experiment", type="primary", on_click=on_run)
    for problem in S.get("p5.errors", []):
        st.error(problem)

    run: FusionRun | None = S.get("p5.run")
    if run is None:
        st.info("Configure the adapters and click **Run Experiment**.")
        return

    record, sensor_run = run.record, run.sensor_run
    gt = sensor_run.ground_truth
    order = [s.sensor_id for s in sensor_run.simulation.config.sensors]
    names = list(run.configurations)
    colors = configuration_colors(names, order)
    st.header("3. Results")
    st.caption(f"Experiment `{record.experiment_id}` · input `{record.parent_id}` · "
               f"time handling: {record.config['timing']['mode']}"
               + (f" ({record.config['timing']['buffer_s']:g} s)" if record.config['timing']['mode'] == "buffer" else "")
               + f" · association: {VARIANTS[record.config['association_variant']].label}")
    try:
        inputs = build_inputs()
        current = (S[W + "sensor_exp"], [a.to_dict() for a in inputs["adapters"]], inputs["timing"].to_dict(),
                   inputs["association_variant"], inputs["policy"].to_dict(), inputs["correlated_copy_of"])
        stored = (record.parent_id, record.config["adapters"], record.config["timing"],
                  record.config["association_variant"], record.config["tracker_policy"],
                  record.config["correlated_copy_of"])
        if current != stored:
            st.warning("The settings above differ from this result. Click **Run Experiment** to update it.")
    except (TypeError, ValueError, KeyError):
        pass

    st.dataframe(comparison_rows(run), hide_index=True, column_config={
        c: st.column_config.NumberColumn(format="%.3f") for c in
        ("position RMSE [m]", "velocity RMSE [m/s]", "mean NEES", "coverage", "association accuracy",
         "mean delay [s]")})
    st.plotly_chart(summary_figure({n: r.metrics for n, r in run.configurations.items()}, colors))
    st.info("  \n".join(verdict_sentences(run)))
    st.caption("All configurations are scored on the same time grid: at each grid time, each track's latest "
               "estimate is predicted forward to that time. So a 1 Hz sensor is judged between its updates too.")

    tabs = st.tabs(["Tracks", "Error over time", "Sensor contributions", "Timing", "Configuration"])
    with tabs[0]:
        chosen = st.selectbox("Configuration", names, key=f"p5.view.tracks.{record.experiment_id}")
        st.plotly_chart(tracks_figure(gt, run.configurations[chosen].tracking.states))
    with tabs[1]:
        object_id = st.selectbox("Object", gt.object_ids, key=f"p5.view.object.{record.experiment_id}")
        st.plotly_chart(error_over_time_figure(
            {n: r.tracking_eval.matches for n, r in run.configurations.items()}, object_id, colors))
        st.caption("Thick black = fused. Where the fused line is below every coloured line, fusion helped at that "
                   "moment; spikes usually follow maneuvers or association errors.")
    with tabs[2]:
        fused = run.configurations.get(FUSED)
        if fused is not None:
            ids = fused.metrics["sensors"]
            st.plotly_chart(contribution_figure(fused.tracking.states, fused.tracking.decisions,
                                                fused.fusion.stream.processed, sensor_colors(ids, order)))
            st.caption("A fused track should show ticks from every sensor that can see its object. Ticks from only "
                       "one sensor mean the other sensor's observations were not associated with it (gate, timing, "
                       "or field of view).")
    with tabs[3]:
        chosen_t = st.selectbox("Configuration ", names, key=f"p5.view.timing.{record.experiment_id}")
        result = run.configurations[chosen_t]
        st.plotly_chart(timing_figure(result.fusion.stream.processed, result.fusion.stream.dropped,
                                      sensor_colors(result.metrics["sensors"], order)))
        st.caption(f"Dropped as late: {result.metrics['observations_dropped']}. In offline mode everything is processed "
                   "after the last observation arrives, so the delay is not meaningful there.")
    with tabs[4]:
        st.markdown(f"- Experiment ID: `{record.experiment_id}` · config hash `{record.config_hash[:16]}…` · "
                    f"runtime {record.runtime_s:.2f} s")
        st.code(to_yaml(record.config), language="yaml")

    with st.expander("How to read these results"):
        st.markdown(
            """
- **Try `two_contrasting`:** fused position error is usually below both sensors; velocity may not be — the
  precise slow sensor alone can estimate velocity better than a mix with the noisy fast one.
- **Try `overconfident`:** with scale 1 the over-confident sensor drags the fused estimate (NEES ≫ 2).
  Click *Apply suggested scales* and run again.
- **Try a correlated copy:** RMSE barely changes, but NEES rises — the engine counts the same evidence twice.
- **Try real-time with buffer 0:** sensors with latency lose most of their data (dropped as late); with a
  buffer longer than their latency nothing is lost, at the price of that delay.
- **Try naive timing:** positions are applied at arrival time — systematic lag error, NEES far above 2.
"""
        )


render()
