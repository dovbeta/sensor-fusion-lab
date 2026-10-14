"""Phase 6 - Evaluation. Monte Carlo study: sensor A only vs B only vs fused,
over many seeds and an optional sweep of noise or detection probability,
scored with established multi-target metrics and confidence intervals."""

from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.evaluation.statistics import METRIC_DIRECTIONS
from sensor_fusion_lab.experiments import RunStatus, StudyRun, TrackerPolicy, run_study, study_config
from sensor_fusion_lab.experiments.evaluation_runs import SWEEP_PARAMETERS, modified_sensors, with_display_columns
from sensor_fusion_lab.fusion import TimeHandling
from sensor_fusion_lab.visualization.evaluation_plots import (
    METRIC_LABELS,
    direction_note,
    distribution_figure,
    gospa_decomposition_figure,
    paired_figure,
    sweep_figure,
)
from sensor_fusion_lab.visualization.fusion_plots import configuration_colors
from ui.common import store, to_yaml
from ui.phases import PHASE_BY_KEY, phase_header, status_key

PHASE = PHASE_BY_KEY["evaluation"]
S = st.session_state
W = "p6.w."
DEFAULT_VALUES = {"noise_scale": "0.5, 1, 2, 4", "detection_probability": "0.5, 0.7, 0.9, 1.0", "none": ""}
SECONDS_PER_RUN = 0.6  # rough, measured on a laptop for the bundled scenarios

METRIC_GUIDE = {
    "gospa_mean_m": "One number combining localisation error, missed objects and false tracks (cut-off c). Ignores "
                    "identity: swapping two tracks costs nothing.",
    "mota": "1 − (misses + false positives + ID switches) / true object presences. Dominated by detection errors; "
            "can be negative.",
    "motp_m": "Average distance of matched pairs. Says nothing about what was missed or false.",
    "idf1": "Share of time each object is followed by *its* track (one global pairing). The identity metric.",
    "position_rmse_m": "Root-mean-square position error of matched estimates (Phase 3 matching).",
    "velocity_rmse_mps": "Same for velocity — never measured directly, only inferred.",
    "mean_position_nees": "Consistency: ≈ 2 if the tracks' own uncertainty is realistic.",
    "coverage": "Share of (object, time) pairs with a matched confirmed track.",
    "clear_id_switches": "Times an object's matched track changes (CLEAR MOT rule with persistent matches).",
    "fragmentations": "Times an object's tracking is interrupted and later resumed.",
    "duplicate_tracks": "Confirmed tracks that sat next to an object already followed by another track.",
    "false_tracks": "Confirmed tracks that followed no object most of the time.",
    "mostly_tracked": "Objects tracked at least 80 % of their visible time.",
    "mostly_lost": "Objects tracked less than 20 % of their visible time.",
    "association_accuracy": "Share of track updates that used an observation of the track's own object.",
}

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).

phase_header(PHASE)
sensor_experiments = {
    r.experiment_id: r for r in store().list_records()
    if r.phase == "sensors" and r.status == RunStatus.COMPLETED and len(r.config.get("sensors", [])) >= 2
}


def parse_values(text: str) -> list[float]:
    return [float(v) for v in text.replace(";", ",").split(",") if v.strip()]


def on_parameter_change() -> None:
    S[W + "values"] = DEFAULT_VALUES[S[W + "parameter"]]


def build_config() -> dict:
    record = sensor_experiments[S[W + "sensor_exp"]]
    return study_config(
        record, seeds=int(S[W + "seeds"]), base_seed=int(S[W + "base_seed"]),
        sweep_parameter=S[W + "parameter"], sweep_values=parse_values(S[W + "values"]),
        sweep_target=S[W + "target"], timing=TimeHandling(S[W + "mode"], float(S[W + "buffer"])),
        association_variant=S[W + "variant"], policy=TrackerPolicy(process_noise_q=float(S[W + "q"])),
        match_distance_m=float(S[W + "match_distance"]), gospa_cutoff_m=float(S[W + "cutoff"]),
    )


def verdict_table(paired: pd.DataFrame, sweep_value) -> pd.DataFrame:
    data = paired[paired["sweep_value"].astype(str) == str(sweep_value)]
    return pd.DataFrame({
        "metric": [METRIC_LABELS.get(m, m) for m in data["metric"]],
        "fused (mean)": data["fused_mean"].to_numpy(),
        "best single (mean)": data["best_single_mean"].to_numpy(),
        "best single": data["best_single"].to_numpy(),
        "fused − best, mean": data["diff_mean"].to_numpy(),
        "fused − best, 95 % CI": [f"{lo:+.3g} … {hi:+.3g}" for lo, hi in zip(data["diff_ci_low"], data["diff_ci_high"])],
        "verdict": data["verdict"].to_numpy(),
    })


def render() -> None:
    """Page body; ends early with `return` (see app.py footer)."""
    if not sensor_experiments:
        st.warning("This phase needs a completed **sensor experiment with at least two sensors** (Phase 2), e.g. the "
                   "`two_contrasting` preset.")
        st.button("Run Experiment", type="primary", disabled=True, help="Requires a Phase 2 experiment with 2+ sensors")
        return

    required = [W + k for k in ("sensor_exp", "seeds", "base_seed", "parameter", "values", "target", "mode", "buffer",
                                "variant", "q", "match_distance", "cutoff")]
    if any(k not in S for k in required) or S[W + "sensor_exp"] not in sensor_experiments:
        phase2 = S.get("p2.run")
        latest = phase2.record.experiment_id if phase2 else None
        S[W + "sensor_exp"] = latest if latest in sensor_experiments else next(iter(sensor_experiments))
        S[W + "seeds"], S[W + "base_seed"] = 10, 1
        S[W + "parameter"], S[W + "values"], S[W + "target"] = "none", "", "all"
        S[W + "mode"], S[W + "buffer"], S[W + "variant"], S[W + "q"] = "offline", 0.5, "gnn_euclidean", 1.0
        S[W + "match_distance"], S[W + "cutoff"] = 25.0, 25.0

    with st.expander("Evaluating trackers honestly — five ideas", expanded=False):
        st.markdown(
            """
1. **One run proves little.** A run is one draw of noise, misses and false alarms. Repeat with many seeds and
   report the mean with a **95 % confidence interval**.
2. **Compare on the same seeds (paired).** Fused and single-sensor configurations see the same noise draws,
   so look at the per-seed *difference*. Shared luck cancels; real differences become visible.
3. **Claim only what the interval supports.** "Fusion better" only if the whole interval of the difference is
   on the better side of zero. Otherwise: no significant difference — not "the same", just "not shown".
4. **Use established metrics, know their blind spots.** GOSPA (accuracy + misses + false tracks, no identity),
   CLEAR MOT (MOTA/MOTP, detection-dominated), IDF1 (identity). No single number tells the whole story.
5. **Sweep conditions.** A method can win with good sensors and lose with poor ones. Vary noise or detection
   probability to see *where* fusion helps.
"""
        )

    st.header("1. Study design")
    c1, c2, c3 = st.columns([3, 1, 1])
    c1.selectbox("Sensor experiment (Phase 2, 2+ sensors) — provides the scenario and the sensors",
                 list(sensor_experiments), key=W + "sensor_exp",
                 format_func=lambda i: f"{sensor_experiments[i].name} · "
                                       f"{', '.join(s['id'] for s in sensor_experiments[i].config['sensors'])} · {i}")
    c2.number_input("Seeds (runs per setting)", min_value=1, max_value=200, step=1, key=W + "seeds")
    c3.number_input("First seed", min_value=0, step=1, key=W + "base_seed")
    record = sensor_experiments[S[W + "sensor_exp"]]
    sensor_ids = [s["id"] for s in record.config["sensors"]]

    s1, s2, s3 = st.columns([2, 2, 1])
    s1.selectbox("Sweep", list(SWEEP_PARAMETERS), key=W + "parameter", format_func=SWEEP_PARAMETERS.get,
                 on_change=on_parameter_change)
    s2.text_input("Values (comma-separated)", key=W + "values", disabled=S[W + "parameter"] == "none")
    if S[W + "target"] not in ["all", *sensor_ids]:
        S[W + "target"] = "all"
    s3.selectbox("Applied to", ["all", *sensor_ids], key=W + "target", disabled=S[W + "parameter"] == "none")

    f1, f2, f3, f4 = st.columns(4)
    f1.selectbox("Association", list(VARIANTS), key=W + "variant", format_func=lambda n: VARIANTS[n].label)
    f2.selectbox("Time handling", ["offline", "buffer", "naive"], key=W + "mode")
    f3.number_input("Buffer [s]", min_value=0.0, step=0.1, key=W + "buffer", disabled=S[W + "mode"] != "buffer")
    f4.number_input("q [m²/s³]", min_value=0.0001, step=0.5, format="%.4f", key=W + "q")
    with st.expander("Metric settings"):
        m1, m2 = st.columns(2)
        m1.number_input("Match distance T [m] (CLEAR MOT, IDF1, coverage)", min_value=0.1, step=5.0,
                        key=W + "match_distance")
        m2.number_input("GOSPA cut-off c [m]", min_value=0.1, step=5.0, key=W + "cutoff")

    try:
        values = parse_values(S[W + "values"]) if S[W + "parameter"] != "none" else [None]
        runs = int(S[W + "seeds"]) * max(1, len(values)) * (len(sensor_ids) + 1)
        st.caption(f"{runs} tracker runs ({len(sensor_ids)} single-sensor + fused configurations × "
                   f"{max(1, len(values))} setting(s) × {int(S[W + 'seeds'])} seeds), roughly "
                   f"{runs * SECONDS_PER_RUN / 60:.1f} min. The page waits until it is done.")
        if S[W + "parameter"] != "none":
            preview = modified_sensors(record.config["sensors"], S[W + "parameter"], values[0], S[W + "target"])
            st.caption("First setting applied: " + "; ".join(
                f"{s['id']}: σ = {max(s['noise_std']):g} m, P detect = {s['detection_probability']:g}" for s in preview))
    except ValueError:
        st.error("Sweep values must be numbers separated by commas.")

    if st.button("Run Experiment", type="primary"):
        S.pop("p6.errors", None)
        try:
            cfg = build_config()
        except ValueError as error:
            S["p6.errors"] = [str(error)]
            S[status_key(PHASE.key)] = RunStatus.FAILED
        else:
            S[status_key(PHASE.key)] = RunStatus.RUNNING
            bar = st.progress(0.0, text="starting…")
            started = time.perf_counter()
            try:
                study = run_study(store(), cfg, progress=lambda f, text: bar.progress(
                    f, text=f"{text} · {time.perf_counter() - started:.0f} s"))
            except ValueError as error:
                S["p6.errors"] = [str(error)]
                S[status_key(PHASE.key)] = RunStatus.FAILED
            else:
                S[status_key(PHASE.key)] = RunStatus(study.record.status)
                if study.record.status == RunStatus.COMPLETED:
                    S["p6.run"] = study
                else:
                    S["p6.errors"] = [study.record.error or "unknown error"]
        st.rerun()
    for problem in S.get("p6.errors", []):
        st.error(problem)

    study: StudyRun | None = S.get("p6.run")
    if study is None:
        st.info("Design the study and click **Run Experiment**.")
        return
    study = with_display_columns(study)

    rec = study.record
    cfg = rec.config
    order = [s["id"] for s in store().load_record(cfg["sensor_experiment"]).config["sensors"]] \
        if cfg["sensor_experiment"] in sensor_experiments else []
    configs = list(dict.fromkeys(study.results["configuration"]))
    colors = configuration_colors(configs, order)
    sweep = cfg["sweep"]
    x_label = SWEEP_PARAMETERS[sweep["parameter"]] + ("" if sweep["parameter"] == "none" else f" ({sweep['target']})")
    settings = list(dict.fromkeys(study.results["sweep_value"]))

    st.header("2. Results")
    st.caption(f"Experiment `{rec.experiment_id}` · {rec.metrics['runs']} runs · seeds {cfg['seeds']['base']}–"
               f"{cfg['seeds']['base'] + cfg['seeds']['count'] - 1} · runtime {rec.runtime_s:.0f} s · "
               f"association {VARIANTS[cfg['fusion']['association_variant']].label} · timing {cfg['fusion']['timing']['mode']}")

    verdicts = study.paired["verdict"].value_counts()
    st.info(
        f"Across {len(study.paired)} metric × setting comparisons of fused vs the best single sensor: "
        f"**{verdicts.get('fusion better', 0)} better**, **{verdicts.get('fusion worse', 0)} worse**, "
        f"{verdicts.get('no significant difference', 0)} without a significant difference"
        + (f", {verdicts.get('too few runs', 0)} with too few runs" if verdicts.get("too few runs") else "")
        + ". With many comparisons at 95 %, about 1 in 20 can look significant by chance. Results hold for this "
          "scenario and these synthetic sensors only."
    )

    setting = st.selectbox("Setting", settings, key=f"p6.view.setting.{rec.experiment_id}") if len(settings) > 1 \
        else settings[0]
    st.subheader(f"Fused vs best single sensor — setting: {setting}")
    st.dataframe(verdict_table(study.paired, setting), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.3f")
                                for c in ("fused (mean)", "best single (mean)", "fused − best, mean")})
    st.caption("Verdicts take the metric's direction into account (lower / higher / closer to 2 is better).")

    metric = st.selectbox("Metric", [m for m in METRIC_DIRECTIONS if m in study.results.columns],
                          format_func=lambda m: f"{METRIC_LABELS.get(m, m)} ({direction_note(m)})",
                          key=f"p6.view.metric.{rec.experiment_id}")
    st.caption(METRIC_GUIDE.get(metric, ""))
    left, right = st.columns(2)
    left.plotly_chart(sweep_figure(study.summary, metric, colors, x_label))
    right.plotly_chart(paired_figure(study.paired, metric, x_label))

    tabs = st.tabs(["Per-seed distribution", "GOSPA decomposition", "Summary table", "All runs", "Metric guide",
                    "Configuration"])
    with tabs[0]:
        st.plotly_chart(distribution_figure(study.results, metric, setting, colors))
        st.caption("Each dot is one seed. Lines connect the same seed across configurations: if most lines slope the "
                   "same way, the difference is consistent even when the clouds overlap.")
    with tabs[1]:
        st.plotly_chart(gospa_decomposition_figure(study.results, setting))
        st.caption("GOSPA² = localisation + c²/2 × misses + c²/2 × false tracks. Shows *why* a configuration scores "
                   "as it does: imprecise, missing objects, or inventing them.")
    with tabs[2]:
        st.dataframe(study.summary, hide_index=True)
    with tabs[3]:
        st.dataframe(study.results, hide_index=True, height=400)
        st.download_button("Download all runs (CSV)", study.results.to_csv(index=False),
                           file_name=f"{rec.experiment_id}_results.csv", mime="text/csv")
    with tabs[4]:
        st.dataframe(pd.DataFrame({"metric": [METRIC_LABELS.get(m, m) for m in METRIC_GUIDE],
                                   "better": [direction_note(m) for m in METRIC_GUIDE],
                                   "what it measures / blind spots": list(METRIC_GUIDE.values())}),
                     hide_index=True)
    with tabs[5]:
        st.code(to_yaml(cfg), language="yaml")

    with st.expander("How to read these results"):
        st.markdown(
            """
- **Start with the verdict table**, then open the metric that interests you. A verdict is about the
  *difference* fused − best single sensor, per seed; "best single" is chosen separately for each metric.
- **Overlapping intervals in the left plot do not mean "no difference".** The paired plot on the right is the
  right test: same seeds, difference per seed.
- **Try a noise sweep** applied to one sensor: fusion typically helps most when sensors are comparable, and
  little when one sensor is far better than the other.
- **Try detection probability** on one sensor: fusion keeps coverage and continuity up when one sensor misses
  a lot — visible in MOTA, IDF1 and "mostly lost".
- Remember the scope: one scenario, synthetic sensors with known, independent Gaussian noise.
"""
        )


render()
