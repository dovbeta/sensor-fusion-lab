"""Phase catalogue and status logic shared by all pages.

Status of a phase:
* ``not implemented`` - the code does not exist yet;
* ``ready``           - implemented and all upstream results are available;
* ``running`` / ``completed`` / ``failed`` - state of the last run in this session.
An implemented phase whose upstream results are missing is shown as
``not implemented``-style "blocked" with the missing prerequisite named.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from sensor_fusion_lab.experiments.record import RunStatus


@dataclass(frozen=True)
class Phase:
    key: str
    number: str
    title: str
    purpose: str
    inputs: list[str]
    outputs: list[str]
    implemented: bool = False
    requires: list[str] = field(default_factory=list)
    later: bool = False

    @property
    def label(self) -> str:
        return f"Phase {self.number} — {self.title}"


PHASES: list[Phase] = [
    Phase(
        "ground_truth", "1", "Ground Truth",
        "Generate a synthetic scenario of moving objects whose exact trajectories are known. "
        "This is the answer key every later phase is scored against.",
        ["number of objects", "duration and time step", "random seed", "initial positions and velocities",
         "motion model", "optional maneuvers (velocity changes, accelerations)", "or: random-generation ranges"],
        ["true state (x, y, vx, vy, ax, ay) of every object at every time step", "object IDs and timestamps",
         "resolved scenario configuration", "scenario statistics"],
        implemented=True,
    ),
    Phase(
        "sensors", "2", "Sensor Simulation",
        "Simulate several imperfect sensors observing the same objects: noise, missed detections, "
        "latency, false alarms, different update rates.",
        ["ground-truth experiment to observe", "random seed", "sensor list: rate and time offset",
         "real noise σ and reported σ", "detection probability", "latency and jitter",
         "false alarms per scan", "field of view", "sensor-local track IDs on/off"],
        ["observations (sensor ID, measured/delivered time, position, covariance)",
         "answer key for evaluation (observation -> object, missed detections)", "per-sensor statistics"],
        implemented=True,
        requires=["ground_truth"],
    ),
    Phase(
        "tracking", "3", "Tracking",
        "Estimate object states from one sensor's observations with a constant-velocity Kalman filter "
        "and a simple track lifecycle, then score the tracks against ground truth.",
        ["sensor experiment and sensor", "process noise q", "gate distance (baseline association)",
         "initial velocity uncertainty", "confirmation and deletion rules", "evaluation match distance"],
        ["track states with covariance at every scan", "track lifecycle events", "association decisions",
         "evaluation: RMSE, NEES, coverage, false tracks, ID switches"],
        implemented=True,
        requires=["sensors"],
    ),
    Phase(
        "association", "4", "Data Association",
        "Decide which observation belongs to which track. Compare gating (Euclidean vs statistical) and "
        "assignment (greedy vs optimal) on the same data, and inspect every decision.",
        ["sensor experiment and sensor", "association variants to compare", "Euclidean gate [m]",
         "Mahalanobis gate probability P_G", "shared tracker parameters"],
        ["per-variant tracks and evaluation", "association decisions with verdicts (answer key)",
         "candidate pairs per scan: assigned / lost / outside gate", "ambiguity and gate-calibration statistics"],
        implemented=True,
        requires=["sensors"],
    ),
    Phase(
        "fusion", "5", "Sensor Fusion",
        "Combine the observations of several sensors in one tracker (centralized observation-level fusion) and "
        "compare it, on a common time grid, with each sensor alone.",
        ["sensor experiment", "per-sensor adapters (use, covariance scale)", "optional correlated copy",
         "time handling: offline / reorder buffer / naive", "association variant", "tracker parameter policy"],
        ["fused and single-sensor tracks", "comparison: RMSE, velocity, NEES, coverage, continuity",
         "sensor contributions per track", "timing: processing delay and dropped late data"],
        implemented=True,
        requires=["sensors"],
    ),
    Phase(
        "evaluation", "6", "Evaluation",
        "Repeat the comparison A only / B only / A + B over many seeds and across noise or detection settings, "
        "score it with established metrics (GOSPA, CLEAR MOT, IDF1) and report confidence intervals.",
        ["sensor experiment (scenario + sensors)", "number of seeds", "sweep: noise scale or detection probability",
         "fusion settings", "metric settings (match distance, GOSPA cut-off)"],
        ["per-run metrics", "means with 95 % confidence intervals", "paired fused-vs-best-single verdicts",
         "GOSPA decomposition"],
        implemented=True,
        requires=["sensors"],
    ),
    Phase(
        "rtsp_cv", "7", "RTSP and Computer Vision",
        "Consume recorded video / RTSP, detect objects with YOLO and convert detections into the "
        "observation model via a calibrated camera adapter.",
        ["video source", "detector settings", "camera calibration"],
        ["camera observations in world coordinates"],
        requires=["fusion"], later=True,
    ),
    Phase(
        "external_data", "8", "External Dataset Integration",
        "Import external datasets (e.g. the NATO C-UAS challenge data once available) through "
        "dataset-specific adapters, after inspecting the real schema.",
        ["dataset location", "adapter"],
        ["observations and reference data in the internal model"],
        requires=["fusion"], later=True,
    ),
]

PHASE_BY_KEY = {phase.key: phase for phase in PHASES}

_BADGE_COLORS = {
    RunStatus.NOT_IMPLEMENTED: "gray",
    RunStatus.READY: "blue",
    RunStatus.RUNNING: "orange",
    RunStatus.COMPLETED: "green",
    RunStatus.FAILED: "red",
}


def status_key(phase_key: str) -> str:
    return f"status:{phase_key}"


def phase_status(phase: Phase) -> RunStatus:
    if not phase.implemented:
        return RunStatus.NOT_IMPLEMENTED
    return st.session_state.get(status_key(phase.key), RunStatus.READY)


def missing_prerequisites(phase: Phase) -> list[Phase]:
    return [
        PHASE_BY_KEY[key]
        for key in phase.requires
        if phase_status(PHASE_BY_KEY[key]) != RunStatus.COMPLETED
    ]


def badge(status: RunStatus) -> str:
    """Markdown badge; the text label carries the meaning, colour only helps."""
    return f":{_BADGE_COLORS[status]}-badge[{status}]"


def phase_header(phase: Phase) -> None:
    st.title(phase.label)
    st.markdown(f"Status: {badge(phase_status(phase))}")
    st.markdown(phase.purpose)
    with st.expander("Inputs and outputs of this phase", expanded=not phase.implemented):
        left, right = st.columns(2)
        left.markdown("**Parameters**\n\n" + "\n".join(f"- {item}" for item in phase.inputs))
        right.markdown("**Outputs**\n\n" + "\n".join(f"- {item}" for item in phase.outputs))


def placeholder_page(phase: Phase) -> None:
    """Page for a phase that is not implemented yet."""
    phase_header(phase)
    missing = missing_prerequisites(phase)
    st.info(
        "This phase is **not implemented yet**. It will be built after the earlier phases are "
        "working, tested and approved."
        + (" It is planned for a later stage of the project." if phase.later else "")
    )
    if missing:
        st.caption("Requires completed: " + ", ".join(p.label for p in missing))
    st.button("Run Experiment", disabled=True, help="Not implemented yet", key=f"run:{phase.key}")


def make_placeholder(phase_key: str):
    phase = PHASE_BY_KEY[phase_key]

    def page() -> None:
        placeholder_page(phase)

    page.__name__ = f"placeholder_{phase_key}"
    return page
