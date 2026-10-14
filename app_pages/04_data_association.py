"""Phase 4 - Data Association. Compare association variants on the same
sensor data and inspect individual decisions. Algorithms live in
sensor_fusion_lab.association / .tracking; scoring in .evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.evaluation.association import FALSE_ALARM
from sensor_fusion_lab.experiments import AssociationRun, RunStatus, run_association_experiment
from sensor_fusion_lab.experiments.association_runs import DEFAULT_MATCH_DISTANCE_M
from sensor_fusion_lab.simulation.motion import evaluate
from sensor_fusion_lab.tracking import TrackerConfig, TrackerConfigError
from sensor_fusion_lab.visualization.association_plots import (
    ambiguity_timeline,
    d2_histogram,
    scan_figure,
    scan_times,
    variant_comparison_figure,
)
from sensor_fusion_lab.visualization.tracking_plots import lifecycle_figure, tracks_figure
from ui.common import fmt_metric, store, to_yaml
from ui.phases import PHASE_BY_KEY, phase_header, status_key
from ui.tracker_inputs import suggested_parameters

PHASE = PHASE_BY_KEY["association"]
S = st.session_state
W = "p4.w."
LABELS = {name: v.label for name, v in VARIANTS.items()}

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).


def sensor_specs(record) -> dict[str, dict]:
    return {s["id"]: s for s in record.config["sensors"]}


def apply_suggestions() -> None:
    specs = sensor_specs(sensor_experiments[S[W + "sensor_exp"]])
    if S.get(W + "sensor_id") not in specs:
        S[W + "sensor_id"] = next(iter(specs))
    for key, value in suggested_parameters(specs[S[W + "sensor_id"]]).items():
        S[W + key] = value


def build_base() -> TrackerConfig:
    return TrackerConfig(
        process_noise_q=float(S[W + "q"]), gate_distance_m=float(S[W + "gate"]),
        gate_probability=float(S[W + "gate_p"]), initial_velocity_std=float(S[W + "v_std"]),
        confirm_hits=int(S[W + "confirm"]), tentative_timeout_s=float(S[W + "tentative_timeout"]),
        confirmed_timeout_s=float(S[W + "confirmed_timeout"]),
    )


def on_run() -> None:
    S.pop("p4.errors", None)
    if not S[W + "variants"]:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p4.errors"] = ["choose at least one association variant"]
        return
    try:
        base = build_base().validate()
    except TrackerConfigError as error:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p4.errors"] = error.problems
        return
    S[status_key(PHASE.key)] = RunStatus.RUNNING
    run = run_association_experiment(store(), S[W + "sensor_exp"], S[W + "sensor_id"], base, S[W + "variants"],
                                     match_distance_m=float(S[W + "match_distance"]))
    S[status_key(PHASE.key)] = RunStatus(run.record.status)
    if run.record.status == RunStatus.COMPLETED:
        S["p4.run"] = run
    else:
        S["p4.errors"] = [run.record.error or "unknown error"]


phase_header(PHASE)
sensor_experiments = {
    r.experiment_id: r for r in store().list_records() if r.phase == "sensors" and r.status == RunStatus.COMPLETED
}


def comparison_table(run: AssociationRun) -> pd.DataFrame:
    rows = []
    for name, result in run.variants.items():
        m = result.metrics
        rows.append({
            "variant": LABELS[name], "confirmed tracks": m["tracks_confirmed"], "false tracks": m["false_tracks"],
            "coverage": m["coverage"], "ID switches": m["id_switches"], "fragmentation": m["fragmentation"],
            "association accuracy": m["association_accuracy"], "wrong-object updates": m["wrong_object_updates"],
            "false-alarm updates": m["false_alarm_updates"], "duplicate tracks started": m["duplicate_tracks_started"],
            "correct pair outside gate": m["correct_pair_outside_gate"], "position RMSE [m]": m["position_rmse_m"],
        })
    return pd.DataFrame(rows)


def summary_sentences(run: AssociationRun) -> list[str]:
    """Data-driven comparison against the baseline; no claim without numbers."""
    if "nearest_neighbour" not in run.variants or len(run.variants) < 2:
        return []
    base = run.variants["nearest_neighbour"].metrics
    keys = [("id_switches", "ID switches"), ("false_tracks", "false tracks"),
            ("duplicate_tracks_started", "duplicate tracks started"), ("false_alarm_updates", "false-alarm updates")]
    sentences = []
    for name, result in run.variants.items():
        if name == "nearest_neighbour":
            continue
        m = result.metrics
        better = [f"{label} {base[k]} → {m[k]}" for k, label in keys if m[k] < base[k]]
        worse = [f"{label} {base[k]} → {m[k]}" for k, label in keys if m[k] > base[k]]
        text = f"**{LABELS[name]}** vs baseline: "
        if better:
            text += "better on " + ", ".join(better)
        if worse:
            text += ("; " if better else "") + "**worse** on " + ", ".join(worse)
        if not better and not worse:
            text += "no difference on these counts"
        sentences.append(text + ".")
    return sentences


def render() -> None:
    """Page body; ends early with `return` (see app.py footer)."""
    if not sensor_experiments:
        st.warning("This phase needs a completed **sensor experiment**. Run one in *Phase 2 — Sensor Simulation* "
                   "first.")
        st.button("Run Experiment", type="primary", disabled=True, help="Requires a completed Phase 2 experiment")
        return

    required = [W + k for k in ("sensor_exp", "sensor_id", "q", "gate", "gate_p", "v_std", "confirm",
                                "tentative_timeout", "confirmed_timeout", "variants", "match_distance")]
    if any(k not in S for k in required) or S[W + "sensor_exp"] not in sensor_experiments:
        latest = S.get("p3.run") or S.get("p2.run")
        parent = getattr(getattr(latest, "record", None), "parent_id", None) if S.get("p3.run") else \
            getattr(getattr(latest, "record", None), "experiment_id", None)
        S[W + "sensor_exp"] = parent if parent in sensor_experiments else next(iter(sensor_experiments))
        S[W + "variants"] = list(VARIANTS)
        S[W + "match_distance"] = DEFAULT_MATCH_DISTANCE_M
        apply_suggestions()

    with st.expander("Data association in six ideas", expanded=False):
        st.markdown(
            r"""
1. **The problem.** A scan brings several unlabeled points; several tracks are waiting. Which point
   belongs to which track — or to none (a false alarm, or a new object)? A wrong answer feeds a track
   another object's position: it drifts, swaps identity, or is lost.
2. **Gating** removes impossible pairs first. A *Euclidean* gate is a fixed circle in metres. A
   *Mahalanobis* gate measures distance in units of expected spread: $d^2 = y^\top S^{-1} y$ with
   $S = HP'H^\top + R$ (track uncertainty + sensor noise) — an ellipse, large for uncertain tracks.
3. **Calibration.** If the models are right, $d^2$ of correct pairs follows $\chi^2$ with 2 degrees of
   freedom, so a gate at $\chi^2_{0.99}=9.21$ keeps the true point 99% of the time. If the motion model is
   wrong (e.g. constant velocity during a turn), correct pairs fall outside → the track loses its object.
4. **Assignment.** *Greedy* takes the closest pair first — locally best, sometimes globally bad.
   *Global nearest neighbour (GNN)* solves the whole scan at once (Hungarian algorithm): as many in-gate
   pairs as possible, then minimum total cost.
5. **Priority & cost.** New tracks have huge uncertainty, so their gates swallow everything. Letting
   *confirmed tracks choose first* stops them stealing. The *likelihood cost* $d^2 + \ln|S|$ also stops a
   vague prediction from winning just by being vague.
6. **Ambiguity is physical.** If two objects are closer than the sensor's noise, no algorithm can always
   tell them apart from position alone. Better association reduces errors; it cannot remove them.
"""
        )

    st.header("1. Choose the input")
    c1, c2 = st.columns([3, 2])
    c1.selectbox("Sensor experiment (Phase 2)", list(sensor_experiments), key=W + "sensor_exp",
                 on_change=apply_suggestions,
                 format_func=lambda i: f"{sensor_experiments[i].name} · seed {sensor_experiments[i].seed} · {i}")
    specs = sensor_specs(sensor_experiments[S[W + "sensor_exp"]])
    c2.selectbox("Sensor", list(specs), key=W + "sensor_id", on_change=apply_suggestions)
    st.caption("Tip: the `close_pass` scenario with a noisy sensor (σ ≥ 6 m) or with the `cluttered` preset shows "
               "the differences best. On well-separated objects all variants behave almost the same.")

    st.header("2. Variants and shared parameters")
    st.multiselect("Association variants to compare", list(VARIANTS), key=W + "variants",
                   format_func=lambda n: LABELS[n])
    with st.container(border=True):
        for name in S[W + "variants"]:
            st.markdown(f"**{LABELS[name]}** — {VARIANTS[name].description}")
    g1, g2 = st.columns(2)
    g1.number_input("Euclidean gate [m]", min_value=0.1, step=5.0, key=W + "gate",
                    help="Used by the Euclidean variants")
    g2.number_input("Mahalanobis gate probability P_G", min_value=0.5, max_value=0.999999, step=0.005,
                    format="%.4f", key=W + "gate_p",
                    help="Chance that a correct pair falls inside the gate if the models are right")
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.number_input("q [m²/s³]", min_value=0.0001, step=0.5, format="%.4f", key=W + "q")
    p2.number_input("Initial velocity σ [m/s]", min_value=0.1, step=5.0, key=W + "v_std")
    p3.number_input("Confirm after N", min_value=1, max_value=20, step=1, key=W + "confirm")
    p4.number_input("Tentative timeout [s]", min_value=0.01, step=0.5, key=W + "tentative_timeout")
    p5.number_input("Confirmed timeout [s]", min_value=0.01, step=0.5, key=W + "confirmed_timeout")
    b1, _ = st.columns([1, 3])
    b1.button("Reset to suggested values", on_click=apply_suggestions)
    with st.expander("Evaluation settings"):
        st.number_input("Match distance [m]", min_value=0.1, step=5.0, key=W + "match_distance")

    st.button("Run Experiment", type="primary", on_click=on_run)
    for problem in S.get("p4.errors", []):
        st.error(problem)

    run: AssociationRun | None = S.get("p4.run")
    if run is None:
        st.info("Choose the variants and click **Run Experiment**.")
        return

    record, sensor_run = run.record, run.sensor_run
    gt = sensor_run.ground_truth
    sensor_id = record.config["sensor_id"]
    observations = sensor_run.simulation.for_sensor(sensor_id)
    st.header("3. Results")
    st.caption(f"Experiment `{record.experiment_id}` · sensor `{sensor_id}` of `{record.parent_id}` · "
               f"{len(run.variants)} variant(s) on identical input")
    try:
        stale = (build_base().to_dict() != TrackerConfig.from_dict(record.config["tracker"]).to_dict()
                 or S[W + "sensor_exp"] != record.parent_id or S[W + "sensor_id"] != sensor_id
                 or [v for v in VARIANTS if v in S[W + "variants"]] != record.config["variants"])
    except (TypeError, ValueError, KeyError):
        stale = True
    if stale:
        st.warning("The settings above differ from this result. Click **Run Experiment** to update it.")

    st.subheader("Variant comparison")
    st.dataframe(comparison_table(run), hide_index=True, column_config={
        "coverage": st.column_config.NumberColumn(format="%.3f"),
        "association accuracy": st.column_config.NumberColumn(format="%.3f",
                                                              help="Updates with the track's own object"),
        "position RMSE [m]": st.column_config.NumberColumn(format="%.2f"),
    })
    st.plotly_chart(variant_comparison_figure({n: r.metrics for n, r in run.variants.items()}, LABELS))
    sentences = summary_sentences(run)
    if sentences:
        st.info("  \n".join(sentences))

    st.subheader("Inspect one variant")
    names = list(run.variants)
    view = st.selectbox("Variant", names, index=names.index(record.config["focus_variant"]),
                        format_func=lambda n: LABELS[n], key=f"p4.view.variant.{record.experiment_id}")
    result = run.variants[view]
    tracking, assoc_eval = result.tracking, result.association_eval
    links = sensor_run.simulation.truth_links.set_index("observation_id")
    sources = links["object_id"].astype(object).where(~links["is_false_alarm"].astype(bool), FALSE_ALARM)

    tabs = st.tabs(["Scan inspector", "Ambiguity over time", "Gate calibration", "Tracks", "Decisions",
                    "Configuration"])
    with tabs[0]:
        times = scan_times(tracking.predictions, tracking.decisions)
        slider_key = f"p4.view.scan.{record.experiment_id}.{view}"
        hard = assoc_eval.per_scan.sort_values(["errors", "ambiguous_observations", "t"],
                                               ascending=[False, False, True])
        hard = hard[(hard["errors"] > 0) | (hard["ambiguous_observations"] > 0)].head(20)

        def jump() -> None:
            choice = S.get(f"p4.view.jump.{record.experiment_id}.{view}")
            if choice is not None:
                S[slider_key] = choice

        j1, j2 = st.columns([2, 3])
        j1.selectbox(
            "Jump to a hard scan", hard["t"].tolist(), index=None, placeholder="errors / ambiguity first",
            key=f"p4.view.jump.{record.experiment_id}.{view}", on_change=jump,
            format_func=lambda t: (f"t = {t:.2f} s · {int(hard.set_index('t').loc[t, 'errors'])} errors · "
                                   f"{int(hard.set_index('t').loc[t, 'ambiguous_observations'])} ambiguous"),
        )
        reveal = j2.toggle("Reveal answer key (true sources and positions)", value=True,
                           key="p4.view.reveal")
        zoom = j2.toggle("Zoom to the busiest part of the scan", value=True, key="p4.view.zoom",
                         help="Off: show the whole scene. Plotly's own zoom (drag a box) works too.")
        if slider_key not in S or S[slider_key] not in times:
            S[slider_key] = hard["t"].iloc[0] if len(hard) else times[0]
        t = st.select_slider("Scan time [s]", options=times, key=slider_key, format_func=lambda v: f"{v:.2f}")
        truth_positions = None
        if reveal:
            truth_positions = {o.object_id: tuple(evaluate(o, np.array([t]))[0][0]) for o in gt.config.objects}
        st.plotly_chart(scan_figure(
            t, tracking.states, tracking.predictions, tracking.candidates, tracking.decisions, observations,
            result.tracker.association, sources=sources if reveal else None,
            verdicts=assoc_eval.decisions if reveal else None, truth_positions=truth_positions, zoom=zoom,
        ))
        st.caption(
            "◆ = where each track expected its object (prediction), shaded area = its gate. Lines: solid = assigned, "
            "dashed = inside the gate but lost to a better pair, dotted = rejected by the gate. ★ = the "
            "observation started a new track."
        )
        scan_candidates = tracking.candidates[tracking.candidates["t"] == t]
        if reveal:
            scan_candidates = scan_candidates.assign(true_source=scan_candidates["observation_id"].map(sources))
        st.dataframe(scan_candidates.drop(columns=["t"]), hide_index=True,
                     column_config={"distance_m": st.column_config.NumberColumn(format="%.2f"),
                                    "d2": st.column_config.NumberColumn(format="%.2f")})

    with tabs[1]:
        st.plotly_chart(ambiguity_timeline(assoc_eval.per_scan))
        st.caption("Bars: observations that fell inside two or more gates (a choice had to be made). Crosses: "
                   "decisions the answer key marks as wrong. Errors cluster where objects come close.")

    with tabs[2]:
        if result.tracker.gating != "mahalanobis":
            st.info("This variant uses a Euclidean gate. The plot still shows d² of its correct pairs, which tells "
                    "you how a statistical gate *would* have treated them.")
        st.plotly_chart(d2_histogram(assoc_eval.correct_pair_d2, result.tracker.gate_probability))
        d2 = assoc_eval.correct_pair_d2
        if len(d2):
            outside = float(np.mean(d2 > result.tracker.association.gate_threshold_d2))
            st.caption(
                f"Mean d² of correct pairs: {d2.mean():.2f} (χ²(2) mean is 2). Share above the gate: {outside:.1%} "
                f"(expected {1 - result.tracker.gate_probability:.1%}). Only *assigned* correct pairs are shown; "
                f"correct pairs rejected by the gate: {result.metrics['correct_pair_outside_gate']} (among nearby "
                "pairs). A heavy right tail means the motion model underestimates real motion (maneuvers)."
            )

    with tabs[3]:
        st.plotly_chart(tracks_figure(gt, tracking.states))
        st.plotly_chart(lifecycle_figure(tracking.states, tracking.events, result.tracking_eval.per_track))

    with tabs[4]:
        verdict_counts = assoc_eval.decisions["verdict"].value_counts().rename_axis("verdict").reset_index()
        st.dataframe(verdict_counts, hide_index=True)
        st.dataframe(assoc_eval.decisions, hide_index=True, height=360)
        st.caption("`source` and `track_label` come from the answer key (evaluation only). `track_label` = the true "
                   "object that produced most of the track's observations.")

    with tabs[5]:
        st.markdown(
            f"- Experiment ID: `{record.experiment_id}` (input `{record.parent_id}`, sensor `{sensor_id}`)\n"
            f"- Config hash: `{record.config_hash[:16]}…` · runtime {record.runtime_s:.3f} s\n"
            f"- Variant `{view}` tracker: `{result.tracker.to_dict()}`"
        )
        st.code(to_yaml(record.config), language="yaml")

    with st.expander("How to read these results"):
        st.markdown(
            """
- **Compare one ingredient at a time.** *GNN, Euclidean gate* differs from the baseline only in the
  assignment (optimal + confirmed tracks first). The Mahalanobis variants then change the gate and the cost.
- **Lower error counts are better, but read them together.** A tighter gate can cut false-alarm updates and
  at the same time start duplicate tracks when real maneuvers fall outside it.
- **Gate calibration** checks the assumption behind the statistical gate. If correct pairs often exceed the
  gate, the problem is the motion model or q, not the gate formula.
- **No variant can resolve objects closer than the sensor noise.** Remaining errors there are expected; later
  phases add more information (a second sensor in Phase 5).
"""
        )


render()
