"""Experiments History: browse stored runs, check reproducibility, compare two
runs of the same phase."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from sensor_fusion_lab.association import VARIANTS
from sensor_fusion_lab.experiments import (
    GroundTruthRun,
    check_association_reproduction,
    check_fusion_reproduction,
    check_study_reproduction,
    load_association_run,
    load_fusion_run,
    load_study,
    RunStatus,
    check_reproduction,
    check_sensor_reproduction,
    check_tracking_reproduction,
    load_ground_truth,
    load_sensor_run,
    load_tracking_run,
)
from sensor_fusion_lab.experiments.record import ExperimentRecord
from sensor_fusion_lab.sensors.statistics import sensor_statistics
from sensor_fusion_lab.visualization.ground_truth_plots import comparison_figure, trajectory_figure
from sensor_fusion_lab.visualization.sensor_plots import sensor_map_figure
from sensor_fusion_lab.visualization.tracking_plots import tracks_figure
from ui.common import store, to_yaml
from ui.phases import PHASE_BY_KEY, status_key

S = st.session_state
st.title("🗂️ Experiments History")
st.markdown(
    "Every **Run Experiment** click is stored as a folder under "
    f"`{store().experiments_dir}` with its configuration, seed, artifacts and metrics."
)

def render() -> None:
    """Page body. Written as a function so it can end early with `return`
    instead of st.stop(): st.stop() would also cut off the previous/next
    links that app.py draws after every page."""
    records = store().list_records()
    if not records:
        st.info("No experiments yet. Run one in *Phase 1 — Ground Truth*.")
        return


    def phase_label(phase: str) -> str:
        return PHASE_BY_KEY[phase].label if phase in PHASE_BY_KEY else phase


    table = pd.DataFrame(
        [
            {
                "experiment_id": r.experiment_id,
                "created (UTC)": r.created_at.replace("T", " ").removesuffix("+00:00"),
                "phase": phase_label(r.phase),
                "name": r.name,
                "seed": r.seed,
                "status": r.status,
                "based on": r.parent_id or "",
                "config hash": r.config_hash[:10],
            }
            for r in records
        ]
    )
    st.dataframe(table, hide_index=True)
    st.caption("Equal *config hash* = identical inputs, so the outputs must be identical too.")

    by_id = {r.experiment_id: r for r in records}

    # --------------------------------------------------------------------------- #
    st.header("Inspect one experiment")
    selected = st.selectbox(
        "Experiment", list(by_id), key="hist.selected",
        format_func=lambda i: f"{i} · {phase_label(by_id[i].phase)} · {by_id[i].name}",
    )
    record = by_id[selected]
    st.markdown(f"Status: **{record.status}**" + (f" — `{record.error}`" if record.error else ""))


    def show_reproduction(check) -> None:
        if check.identical and check.config_hash_matches:
            st.success("Reproduced exactly: byte-identical outputs and identical config hash.")
        else:
            st.error(
                f"Not identical. Config hash matches: {check.config_hash_matches}; "
                f"max |difference| = {check.max_abs_difference:g}"
            )


    def inspect_ground_truth(record: ExperimentRecord) -> None:
        gt = load_ground_truth(store(), record.experiment_id)
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-simulate from the stored config and compare"):
            show_reproduction(check_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 1"):
            S["p1.run"] = GroundTruthRun(record=record, ground_truth=gt)
            S[status_key("ground_truth")] = RunStatus.COMPLETED
            S["p1.w.step"] = 0
            st.switch_page("app_pages/01_ground_truth.py")
        left, right = st.columns([3, 2])
        left.plotly_chart(trajectory_figure(gt))
        right.markdown("**Metrics**")
        right.json(record.metrics, expanded=False)
        right.markdown("**Configuration**")
        right.code(to_yaml(record.config), language="yaml")


    def inspect_sensors(record: ExperimentRecord) -> None:
        run = load_sensor_run(store(), record.experiment_id)
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-simulate from the stored config and ground truth and compare"):
            show_reproduction(check_sensor_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 2"):
            S["p2.run"] = run
            S[status_key("sensors")] = RunStatus.COMPLETED
            st.switch_page("app_pages/02_sensor_simulation.py")
        st.dataframe(sensor_statistics(run.simulation, run.ground_truth.config.duration_s), hide_index=True)
        left, right = st.columns([3, 2])
        left.plotly_chart(sensor_map_figure(run.ground_truth, run.simulation))
        right.markdown("**Configuration**")
        right.code(to_yaml(record.config), language="yaml")


    def association_table(run) -> pd.DataFrame:
        keys = ["id_switches", "fragmentation", "false_tracks", "association_accuracy", "wrong_object_updates",
                "false_alarm_updates", "duplicate_tracks_started", "position_rmse_m"]
        return pd.DataFrame([{"variant": VARIANTS[n].label, **{k: r.metrics.get(k) for k in keys}}
                             for n, r in run.variants.items()])

    def inspect_association(record: ExperimentRecord) -> None:
        run = load_association_run(store(), record.experiment_id)
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-run every variant and compare all files"):
            show_reproduction(check_association_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 4"):
            S["p4.run"] = run
            S[status_key("association")] = RunStatus.COMPLETED
            st.switch_page("app_pages/04_data_association.py")
        st.dataframe(association_table(run), hide_index=True)
        st.code(to_yaml(record.config), language="yaml")

    def fusion_table(record: ExperimentRecord) -> pd.DataFrame:
        keys = ["position_rmse_m", "velocity_rmse_mps", "mean_position_nees", "coverage", "id_switches",
                "false_tracks", "observations_dropped"]
        return pd.DataFrame([{"configuration": name, **{k: m.get(k) for k in keys}}
                             for name, m in record.metrics["configurations"].items()])

    def inspect_fusion(record: ExperimentRecord) -> None:
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-run every configuration and compare all files"):
            show_reproduction(check_fusion_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 5"):
            S["p5.run"] = load_fusion_run(store(), record.experiment_id)
            S[status_key("fusion")] = RunStatus.COMPLETED
            st.switch_page("app_pages/05_sensor_fusion.py")
        st.dataframe(fusion_table(record), hide_index=True)
        st.code(to_yaml(record.config), language="yaml")

    def study_table(record: ExperimentRecord) -> pd.DataFrame:
        study = load_study(store(), record.experiment_id)
        return study.paired[["sweep_value", "metric", "best_single", "fused_mean", "best_single_mean", "diff_ci_low",
                             "diff_ci_high", "verdict"]]

    def inspect_study(record: ExperimentRecord) -> None:
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-runs the whole study - as slow as the original"):
            with st.spinner("Re-running the study..."):
                show_reproduction(check_study_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 6"):
            S["p6.run"] = load_study(store(), record.experiment_id)
            S[status_key("evaluation")] = RunStatus.COMPLETED
            st.switch_page("app_pages/06_evaluation.py")
        st.dataframe(study_table(record), hide_index=True)
        st.code(to_yaml(record.config), language="yaml")

    def inspect_tracking(record: ExperimentRecord) -> None:
        run = load_tracking_run(store(), record.experiment_id)
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Check reproducibility", help="Re-run tracker and evaluation from the stored config and compare"):
            show_reproduction(check_tracking_reproduction(store(), record.experiment_id))
        if b2.button("Open in Phase 3"):
            S["p3.run"] = run
            S[status_key("tracking")] = RunStatus.COMPLETED
            st.switch_page("app_pages/03_tracking.py")
        st.dataframe(pd.DataFrame([record.metrics]), hide_index=True)
        left, right = st.columns([3, 2])
        left.plotly_chart(tracks_figure(run.sensor_run.ground_truth, run.tracking.states))
        right.markdown("**Configuration**")
        right.code(to_yaml(record.config), language="yaml")


    if record.status == RunStatus.COMPLETED:
        try:
            {"ground_truth": inspect_ground_truth, "sensors": inspect_sensors, "tracking": inspect_tracking,
             "association": inspect_association, "fusion": inspect_fusion,
             "evaluation": inspect_study}.get(
                record.phase, lambda r: st.json(r.to_dict())
            )(record)
        except (OSError, KeyError, ValueError) as error:
            st.error(f"Could not load this experiment's artifacts: {error}")

    dependents = [r.experiment_id for r in records if r.parent_id == selected]
    with st.expander("Delete this experiment"):
        if dependents:
            st.warning(f"{len(dependents)} experiment(s) are based on this one and will no longer load: "
                       + ", ".join(f"`{d}`" for d in dependents))
        confirm = st.checkbox(f"Yes, permanently delete `{selected}` and its files")
        if st.button("Delete", disabled=not confirm, type="secondary"):
            store().delete(selected)
            st.rerun()

    # --------------------------------------------------------------------------- #
    st.header("Compare two experiments")
    phases = sorted({r.phase for r in records if r.status == RunStatus.COMPLETED})
    if not phases:
        st.info("No completed experiments to compare.")
        return
    phase = st.radio("Phase", phases, format_func=phase_label, horizontal=True, key="hist.compare_phase")
    completed = [r.experiment_id for r in records if r.status == RunStatus.COMPLETED and r.phase == phase]
    if len(completed) < 2:
        st.info("Run at least two completed experiments of this phase to compare them.")
        return

    c1, c2 = st.columns(2)
    id_a = c1.selectbox("Experiment A", completed, index=0, key=f"hist.a.{phase}")
    id_b = c2.selectbox("Experiment B", completed, index=1, key=f"hist.b.{phase}")
    rec_a, rec_b = by_id[id_a], by_id[id_b]

    if rec_a.config_hash == rec_b.config_hash:
        st.success("Same config hash: these runs had identical inputs.")
    else:
        differing = sorted(k for k in set(rec_a.config) | set(rec_b.config) if rec_a.config.get(k) != rec_b.config.get(k))
        st.info("Configurations differ in: " + ", ".join(f"`{k}`" for k in differing))

    if phase == "ground_truth":
        keys = [k for k, v in rec_a.metrics.items() if isinstance(v, (int, float)) or v is None]
        comparison = pd.DataFrame({"metric": keys, "A": [rec_a.metrics.get(k) for k in keys],
                                   "B": [rec_b.metrics.get(k) for k in keys]})
        comparison["B − A"] = [
            (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
            for a, b in zip(comparison["A"], comparison["B"])
        ]
        st.dataframe(comparison.astype(object), hide_index=True)
        st.plotly_chart(comparison_figure(load_ground_truth(store(), id_a), load_ground_truth(store(), id_b),
                                          "A (solid)", "B (dotted)"))
    elif phase == "sensors":
        runs = {"A": load_sensor_run(store(), id_a), "B": load_sensor_run(store(), id_b)}
        stats = pd.concat(
            [sensor_statistics(r.simulation, r.ground_truth.config.duration_s).assign(experiment=label)
             for label, r in runs.items()],
            ignore_index=True,
        )
        st.dataframe(stats[["experiment", *[c for c in stats.columns if c != "experiment"]]], hide_index=True)
        st.caption("Same sensor in A and B: compare the measured columns. Different seeds give different random "
                   "samples even with identical settings.")
        left, right = st.columns(2)
        for column, (label, r) in zip((left, right), runs.items()):
            column.markdown(f"**{label}** — `{r.record.experiment_id}`")
            column.plotly_chart(sensor_map_figure(r.ground_truth, r.simulation), key=f"hist.map.{label}")
    elif phase == "evaluation":
        for label, rec in (("A", rec_a), ("B", rec_b)):
            st.markdown(f"**{label}** — `{rec.experiment_id}` · sweep {rec.config['sweep']} · "
                        f"{rec.config['seeds']['count']} seeds")
            st.dataframe(study_table(rec), hide_index=True)
    elif phase == "fusion":
        for label, rec in (("A", rec_a), ("B", rec_b)):
            st.markdown(f"**{label}** — `{rec.experiment_id}` · timing {rec.config['timing']['mode']} · "
                        f"adapters {[(a['sensor_id'], a['enabled'], a['covariance_scale']) for a in rec.config['adapters']]}")
            st.dataframe(fusion_table(rec), hide_index=True)
    elif phase == "association":
        for label, experiment_id in (("A", id_a), ("B", id_b)):
            st.markdown(f"**{label}** — `{experiment_id}`")
            st.dataframe(association_table(load_association_run(store(), experiment_id)), hide_index=True)
    elif phase == "tracking":
        runs = {"A": load_tracking_run(store(), id_a), "B": load_tracking_run(store(), id_b)}
        keys = [k for k, v in rec_a.metrics.items() if isinstance(v, (int, float)) or v is None]
        comparison = pd.DataFrame({"metric": keys, "A": [rec_a.metrics.get(k) for k in keys],
                                   "B": [rec_b.metrics.get(k) for k in keys]})
        comparison["B − A"] = [
            (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None
            for a, b in zip(comparison["A"], comparison["B"])
        ]
        st.dataframe(comparison.astype(object), hide_index=True)
        tracker_diff = {k: (rec_a.config["tracker"][k], rec_b.config["tracker"][k]) for k in rec_a.config["tracker"]
                        if rec_a.config["tracker"][k] != rec_b.config["tracker"].get(k)}
        if tracker_diff:
            st.caption("Tracker parameters A → B: " + ", ".join(f"{k}: {a} → {b}" for k, (a, b) in tracker_diff.items()))
        left, right = st.columns(2)
        for column, (label, r) in zip((left, right), runs.items()):
            column.markdown(f"**{label}** — `{r.record.experiment_id}`")
            column.plotly_chart(tracks_figure(r.sensor_run.ground_truth, r.tracking.states), key=f"hist.tracks.{label}")


render()
