"""Overview: what the lab is, how data flows, where each phase stands."""

import pandas as pd
import streamlit as st

from sensor_fusion_lab.experiments.record import RunStatus
from ui.phases import PHASES, badge, missing_prerequisites, phase_status

st.title("🛰️ Sensor Fusion Lab")
st.markdown(
    """
An interactive lab for learning **multi-sensor tracking and data fusion** through reproducible
experiments on synthetic data with known ground truth. Work through the phases in order; each one
builds on the results of the previous ones.

> This is a learning prototype. It makes no claim of meeting the NATO C-UAS Data Challenge
> requirements; that can only be judged on the official dataset and evaluation method.
"""
)

st.subheader("Phases")
rows = []
for phase in PHASES:
    missing = missing_prerequisites(phase)
    rows.append(
        {
            "Phase": phase.label,
            "Status": str(phase_status(phase)),
            "Purpose": phase.purpose,
            "Needs": ", ".join(p.label for p in missing) if missing and phase.implemented else "",
        }
    )
st.dataframe(pd.DataFrame(rows), hide_index=True)

st.subheader("Data flow")
st.code(
    """
 configuration + seed
        │
        ▼
 ┌───────────────┐  ground truth (answer key) ───────────────────────────┐
 │ 1 Simulation  │                                                       │
 └───────┬───────┘                                                       │
         │ ground truth                                                  │
         ▼                                                               │
 ┌───────────────┐                                                       │
 │ 2 Sensors     │──► observations ──► 3 Tracking / 4 Association ──►    │
 └───────────────┘                     5 Fusion ──► tracks ──────────┐   │
                                                                     ▼   ▼
                                                              ┌──────────────┐
                                                              │ 6 Evaluation │
                                                              └──────────────┘
""",
    language=None,
)
st.markdown(
    """
**The one rule: ground truth never reaches the algorithms.** Only the sensor simulator (to create
observations) and the evaluator (to score results) read it. Tracking, association and fusion see
observations only - exactly like a real system. Ground truth is stored in each experiment's
`truth/` folder, and an automated test fails if an algorithm package imports the simulation package.

**Every run is an experiment** with an ID, its resolved configuration, seed, config hash, algorithm
version, artifacts and metrics, stored under `artifacts/experiments/`. See *Experiments History*.
"""
)

st.subheader("Status legend")
st.markdown("  ".join(badge(status) for status in RunStatus))
