"""Phase 1 - Ground Truth. Configure a scenario, simulate it, inspect it.

All maths happens in sensor_fusion_lab.simulation; this page only collects
parameters, calls the runner and displays results.
"""

from __future__ import annotations

import secrets

import pandas as pd
import streamlit as st

from sensor_fusion_lab.experiments import GroundTruthRun, RunStatus, run_ground_truth_experiment
from sensor_fusion_lab.experiments.record import config_hash
from sensor_fusion_lab.rng import MAX_SEED
from sensor_fusion_lab.simulation import (
    ConfigError,
    RandomScenarioSpec,
    ScenarioConfig,
    generate_random_scenario,
    scenario_from_dict,
    scenario_to_dict,
)
from sensor_fusion_lab.simulation.config import MANEUVER_KINDS, MAX_OBJECTS, MOTION_MODELS
from sensor_fusion_lab.simulation.summary import object_summary, pairwise_separation
from sensor_fusion_lab.visualization.ground_truth_plots import animated_figure, speed_figure, trajectory_figure
from ui.common import fmt_metric, presets, store, to_yaml
from ui.phases import PHASE_BY_KEY, phase_header, status_key
from ui.scenario_tables import MANEUVER_COLUMNS, config_from_tables, maneuvers_table, objects_table

PHASE = PHASE_BY_KEY["ground_truth"]
S = st.session_state
W = "p1.w."  # prefix of widget keys whose values must survive page switches
DEFAULT_PRESET = "two_crossing"
RANDOM_DEFAULTS = RandomScenarioSpec()

# Widget values survive page switches thanks to app.py (see PERSISTENT_KEY there).


# --------------------------------------------------------------------------- #
# State helpers (callbacks run before the page is drawn)
# --------------------------------------------------------------------------- #


def _set_tables(config: ScenarioConfig) -> None:
    objects = objects_table(config)
    maneuvers = maneuvers_table(config).astype({"time": float, "value_x": float, "value_y": float})
    S["p1.objects_base"] = S["p1.objects_current"] = objects
    S["p1.maneuvers_base"] = S["p1.maneuvers_current"] = maneuvers
    S["p1.editor_version"] = S.get("p1.editor_version", 0) + 1  # fresh editors


def _set_random_widgets(spec: RandomScenarioSpec) -> None:
    S[W + "n_objects"] = spec.n_objects
    S[W + "x_min"], S[W + "x_max"] = spec.x_range
    S[W + "y_min"], S[W + "y_max"] = spec.y_range
    S[W + "speed"] = tuple(spec.speed_range)
    S[W + "heading"] = tuple(spec.heading_range_deg)
    S[W + "maneuver_p"] = spec.maneuver_probability
    S[W + "max_maneuvers"] = spec.max_maneuvers
    S[W + "allow_velocity"] = spec.allow_velocity_changes
    S[W + "allow_accel"] = spec.allow_accelerations
    S[W + "max_accel"] = spec.max_acceleration


def load_scenario_dict(data: dict) -> None:
    S[W + "name"] = str(data.get("name", "scenario"))
    S[W + "seed"] = int(data.get("seed", 0))
    S[W + "duration"] = float(data["duration_s"])
    S[W + "dt"] = float(data["dt_s"])
    if "random" in data:
        S[W + "mode"] = "Random"
        _set_random_widgets(RandomScenarioSpec.from_dict(data["random"]))
    else:
        S[W + "mode"] = "Manual"
        _set_tables(scenario_from_dict(data))


def on_load_preset() -> None:
    load_scenario_dict(presets()[S[W + "preset"]])


def on_new_seed() -> None:
    S[W + "seed"] = secrets.randbelow(MAX_SEED + 1)


def on_copy_to_manual() -> None:
    run: GroundTruthRun = S["p1.run"]
    load_scenario_dict({k: v for k, v in run.record.config.items() if k != "generated_by"})


def build_config() -> ScenarioConfig:
    common = dict(
        name=S[W + "name"].strip(),
        seed=int(S[W + "seed"]),
        duration_s=float(S[W + "duration"]),
        dt_s=float(S[W + "dt"]),
    )
    if S[W + "mode"] == "Random":
        spec = RandomScenarioSpec(
            n_objects=int(S[W + "n_objects"]),
            x_range=(float(S[W + "x_min"]), float(S[W + "x_max"])),
            y_range=(float(S[W + "y_min"]), float(S[W + "y_max"])),
            speed_range=tuple(float(v) for v in S[W + "speed"]),
            heading_range_deg=tuple(float(v) for v in S[W + "heading"]),
            maneuver_probability=float(S[W + "maneuver_p"]),
            max_maneuvers=int(S[W + "max_maneuvers"]),
            allow_velocity_changes=bool(S[W + "allow_velocity"]),
            allow_accelerations=bool(S[W + "allow_accel"]),
            max_acceleration=float(S[W + "max_accel"]),
        )
        return generate_random_scenario(spec=spec, **common)
    return config_from_tables(
        objects=S["p1.objects_current"], maneuvers=S["p1.maneuvers_current"], **common
    )


def on_run() -> None:
    S.pop("p1.errors", None)
    try:
        config = build_config()
    except ConfigError as error:
        S[status_key(PHASE.key)] = RunStatus.FAILED
        S["p1.errors"] = error.problems
        return
    S[status_key(PHASE.key)] = RunStatus.RUNNING
    run = run_ground_truth_experiment(config, store())
    S[status_key(PHASE.key)] = RunStatus(run.record.status)
    if run.record.status == RunStatus.COMPLETED:
        S["p1.run"] = run
        S[W + "step"] = 0
    else:
        S["p1.errors"] = [run.record.error or "unknown error"]


REQUIRED_KEYS = [W + k for k in ("name", "seed", "duration", "dt", "mode", "preset")] + [
    "p1.objects_current", "p1.maneuvers_current", "p1.editor_version"]
if "p1.initialized" not in S or any(key not in S for key in REQUIRED_KEYS):
    load_scenario_dict(presets()[DEFAULT_PRESET])
    S[W + "preset"] = DEFAULT_PRESET
    if S[W + "mode"] != "Random":
        _set_random_widgets(RANDOM_DEFAULTS)
    S["p1.initialized"] = True
if W + "n_objects" not in S:  # random-mode widgets are created lazily
    _set_random_widgets(RANDOM_DEFAULTS)


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

phase_header(PHASE)

st.header("1. Configure the scenario")

preset_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
preset_col.selectbox(
    "Start from a preset (configs/scenarios/*.yaml)", options=list(presets()), key=W + "preset"
)
button_col.button("Load preset", on_click=on_load_preset, width="stretch")

st.radio(
    "Mode", ["Manual", "Random"], key=W + "mode", horizontal=True,
    help="Manual: you type every object's initial state and maneuvers. "
    "Random: objects are drawn from ranges using the seed; same seed + same ranges = same scenario.",
)

c1, c2, c3, c4, c5 = st.columns([3, 2, 1, 2, 2], vertical_alignment="bottom")
c1.text_input("Scenario name", key=W + "name")
c2.number_input("Random seed", min_value=0, max_value=MAX_SEED, step=1, key=W + "seed")
c3.button("🎲", on_click=on_new_seed, help="Pick a new random seed", width="stretch")
c4.number_input("Duration [s]", min_value=0.1, step=10.0, key=W + "duration")
c5.number_input("Time step dt [s]", min_value=0.001, step=0.1, format="%.3f", key=W + "dt")

if S[W + "mode"] == "Manual":
    st.caption(
        "In manual mode the trajectories are fully determined by the table, so the seed does not change "
        "them. It is still recorded: later phases use it for sensor noise. "
        "x = east, y = north (metres); velocities in m/s."
    )
    version = S["p1.editor_version"]
    objects_key, maneuvers_key = f"p1.objects_editor.{version}", f"p1.maneuvers_editor.{version}"
    # The editors' own state is dropped when the page is left; rebuild them
    # from the last edited tables so edits are not lost.
    if objects_key not in S:
        S["p1.objects_base"] = S["p1.objects_current"]
    if maneuvers_key not in S:
        S["p1.maneuvers_base"] = S["p1.maneuvers_current"]

    st.subheader("Objects")
    number = st.column_config.NumberColumn
    S["p1.objects_current"] = st.data_editor(
        S["p1.objects_base"],
        key=objects_key,
        num_rows="dynamic",
        hide_index=True,
        column_config={
            "id": st.column_config.TextColumn("id", required=True, help="Unique object ID"),
            "motion_model": st.column_config.SelectboxColumn(
                "motion model", options=list(MOTION_MODELS), required=True,
                help="constant_velocity: straight line, no maneuvers. maneuvering: may have maneuvers.",
            ),
            "x0": number("x0 [m]", format="%.2f", required=True),
            "y0": number("y0 [m]", format="%.2f", required=True),
            "vx0": number("vx0 [m/s]", format="%.2f", required=True),
            "vy0": number("vy0 [m/s]", format="%.2f", required=True),
        },
    )
    st.subheader("Maneuvers (optional)")
    st.caption(
        "`set_velocity`: at `time`, jump to velocity (value_x, value_y) m/s and stop accelerating.  "
        "`set_acceleration`: from `time`, accelerate at (value_x, value_y) m/s² - use 0, 0 to stop. "
        "Only objects with motion model *maneuvering* may have maneuvers."
    )
    ids = [str(v) for v in S["p1.objects_current"]["id"].dropna() if str(v).strip()]
    S["p1.maneuvers_current"] = st.data_editor(
        S["p1.maneuvers_base"],
        key=maneuvers_key,
        num_rows="dynamic",
        hide_index=True,
        column_order=MANEUVER_COLUMNS,
        column_config={
            "object_id": st.column_config.SelectboxColumn("object_id", options=ids, required=True),
            "time": number("time [s]", min_value=0.0, format="%.2f", required=True),
            "kind": st.column_config.SelectboxColumn("kind", options=list(MANEUVER_KINDS), required=True),
            "value_x": number("value_x", format="%.3f", required=True),
            "value_y": number("value_y", format="%.3f", required=True),
        },
    )
else:
    st.caption(
        "Objects are drawn uniformly from these ranges with the seed above. Headings are degrees "
        "counter-clockwise from east (0 = east, 90 = north)."
    )
    r1, r2, r3 = st.columns(3)
    r1.slider("Number of objects", 1, MAX_OBJECTS, key=W + "n_objects")
    r2.slider("Speed range [m/s]", 0.0, 100.0, key=W + "speed", step=0.5)
    r3.slider("Heading range [deg]", 0.0, 360.0, key=W + "heading", step=5.0)
    a1, a2, a3, a4 = st.columns(4)
    a1.number_input("Start area x min [m]", step=100.0, key=W + "x_min")
    a2.number_input("Start area x max [m]", step=100.0, key=W + "x_max")
    a3.number_input("Start area y min [m]", step=100.0, key=W + "y_min")
    a4.number_input("Start area y max [m]", step=100.0, key=W + "y_max")
    m1, m2, m3 = st.columns(3)
    m1.slider("Probability an object maneuvers", 0.0, 1.0, step=0.05, key=W + "maneuver_p")
    m2.number_input("Max maneuvers per object", min_value=0, max_value=10, step=1, key=W + "max_maneuvers")
    m3.number_input("Max acceleration [m/s²]", min_value=0.0, step=0.1, key=W + "max_accel")
    k1, k2 = st.columns(2)
    k1.checkbox("Allow velocity changes (sharp turns)", key=W + "allow_velocity")
    k2.checkbox("Allow accelerations", key=W + "allow_accel")

st.button("Run Experiment", type="primary", on_click=on_run)

for problem in S.get("p1.errors", []):
    st.error(problem)

# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #

def render() -> None:
    """Page body. Written as a function so it can end early with `return`
    instead of st.stop(): st.stop() would also cut off the previous/next
    links that app.py draws after every page."""
    run: GroundTruthRun | None = S.get("p1.run")
    if run is None:
        st.info("Configure a scenario and click **Run Experiment** to generate ground truth.")
        return

    gt = run.ground_truth
    record = run.record
    st.header("2. Results")
    st.caption(f"Experiment `{record.experiment_id}` · saved under `{store().path_for(record.experiment_id)}`")
    try:
        current_hash = config_hash(scenario_to_dict(build_config()))
    except (ConfigError, KeyError, TypeError, ValueError):
        current_hash = None
    if current_hash != record.config_hash:
        st.warning("The settings above differ from this result. Click **Run Experiment** to regenerate.")

    metrics = record.metrics
    m = st.columns(6)
    m[0].metric("Objects", metrics["n_objects"])
    m[1].metric("Time steps", metrics["n_steps"])
    m[2].metric("Samples (rows)", metrics["n_samples"])
    m[3].metric("Maneuvers", metrics["n_maneuvers"])
    m[4].metric("Max speed", fmt_metric(metrics["max_speed_mps"], " m/s"))
    m[5].metric(
        "Closest approach", fmt_metric(metrics["min_separation_m"], " m"),
        help="Smallest sampled distance between any two objects"
        + (f": {' & '.join(metrics['min_separation_pair'])} at t = {metrics['min_separation_t']:.2f} s"
           if metrics["min_separation_pair"] else ""),
    )

    tab_traj, tab_anim, tab_speed, tab_table, tab_objects, tab_config = st.tabs(
        ["Trajectories", "Animation", "Speed", "Ground-truth table", "Objects & separation", "Configuration"]
    )

    with tab_traj:
        n_steps = gt.config.n_steps
        if S.get(W + "step", 0) > n_steps - 1:
            S[W + "step"] = 0
        left, right = st.columns([4, 1], vertical_alignment="bottom")
        step = left.slider("Time step", 0, n_steps - 1, key=W + "step")
        right.markdown(f"**t = {gt.times[step]:.2f} s**")
        st.plotly_chart(trajectory_figure(gt, step=step), width="stretch")
        snapshot = gt.at_step(step).drop(columns=["step"])
        st.dataframe(snapshot, hide_index=True, width="stretch")

    with tab_anim:
        st.caption("Press ▶ Play. Long scenarios are shown with at most 200 frames; the label shows true time.")
        st.plotly_chart(animated_figure(gt), width="stretch")

    with tab_speed:
        st.plotly_chart(speed_figure(gt), width="stretch")
        st.caption(
            "Flat line = constant velocity. A vertical jump = `set_velocity` maneuver. "
            "A slope = acceleration (a curve if the acceleration is not along the velocity)."
        )

    with tab_table:
        f1, f2 = st.columns([2, 3])
        chosen = f1.multiselect("Objects", gt.object_ids, default=gt.object_ids)
        t_min, t_max = f2.slider(
            "Time window [s]", 0.0, float(gt.config.duration_s), (0.0, float(gt.config.duration_s))
        )
        states = gt.states
        view = states[states["object_id"].isin(chosen) & states["t"].between(t_min, t_max)]
        st.dataframe(
            view, hide_index=True, height=420,
            column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["t", "x", "y", "vx", "vy", "ax", "ay"]},
        )
        st.caption(f"{len(view):,} of {len(states):,} rows. Units: t [s], x/y [m], vx/vy [m/s], ax/ay [m/s²].")
        st.download_button(
            "Download full ground truth (CSV)", states.to_csv(index=False),
            file_name=f"{record.experiment_id}_ground_truth.csv", mime="text/csv",
        )

    with tab_objects:
        st.subheader("Per-object summary")
        st.dataframe(object_summary(gt), hide_index=True, width="stretch")
        st.subheader("Closest approach per pair")
        pairs = pairwise_separation(gt).sort_values("min_separation_m")
        if pairs.empty:
            st.caption("Only one object - no pairs.")
        else:
            st.dataframe(pairs, hide_index=True, width="stretch")
            st.caption(
                "Measured on the sampled grid, so the true minimum can be slightly smaller. Pairs closer than "
                "a sensor's noise level will be hard to tell apart in later phases."
            )

    with tab_config:
        st.markdown(
            f"- Experiment ID: `{record.experiment_id}`\n"
            f"- Seed: `{record.seed}`\n"
            f"- Config hash (SHA-256): `{record.config_hash[:16]}…`\n"
            f"- Algorithm: `{record.algorithm['name']}` (package {record.algorithm['package_version']})\n"
            f"- Runtime: {record.runtime_s:.3f} s\n"
            f"- Artifacts: " + ", ".join(f"`{path}`" for path in record.artifacts.values())
        )
        if record.config.get("generated_by"):
            st.button(
                "Copy this generated scenario into the manual editor", on_click=on_copy_to_manual,
                help="Lets you tweak individual objects of a random scenario.",
            )
        config_yaml = to_yaml(record.config)
        st.code(config_yaml, language="yaml")
        st.download_button(
            "Download configuration (YAML)", config_yaml, file_name=f"{record.name}.yaml", mime="application/yaml"
        )

    with st.expander("How to read these results", expanded=False):
        st.markdown(
            """
    - **This is the truth, not a measurement.** No noise, no gaps. Every later phase will try to recover
      these trajectories from imperfect sensor data, and will be scored against this table.
    - **Trajectories:** circle = start, square = end, arrows = direction of motion. Hover any point for
      the exact state. Axes use the same scale, so angles and distances are not distorted.
    - **Constant velocity** objects draw straight lines with evenly spaced samples. **Maneuvering**
      objects show corners (`set_velocity`) or curves / changing spacing (`set_acceleration`).
    - **Closest approach** tells you how hard association will be: two objects 5 m apart look like one
      object to a sensor with 10 m noise.
    - **Reproducibility:** same configuration + same seed gives a byte-identical table. Verify it in
      *Experiments History* with *Check reproducibility*.
    """
        )


render()
