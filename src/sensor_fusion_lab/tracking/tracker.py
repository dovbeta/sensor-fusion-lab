"""Multi-target tracker: one Kalman filter per track, plus a simple track
lifecycle.

Input: observations (see ``sensor_fusion_lab.observations``) of one sensor
(Phases 3-4) or of several sensors (Phase 5, via the fusion engine). No ground
truth, no object IDs, no false-alarm flags - and sensor-local track IDs are
deliberately ignored, so the tracker must work out on its own which
observation belongs to which track.

Processing
----------
A *scan* is all observations of one sensor with the same ``measured_at``
(one sensor reports each object at most once per scan; two sensors may of
course both report it). Scans are processed in ``measured_at`` order, or in
the order given when ``presorted=True`` (the fusion engine decides the order
from arrival times). For each scan:

1. **Predict** every live track to the scan time.
2. **Associate** observations with tracks (``sensor_fusion_lab.association``).
   The default is the Phase 3 baseline: greedy nearest neighbour with a
   Euclidean gate of ``gate_distance_m``. Phase 4 adds a statistical
   (Mahalanobis) gate, optimal assignment and a likelihood cost.
3. **Update** each matched track with its observation (Kalman update).
4. **Start** a new *tentative* track from every unmatched observation.
5. **Lifecycle**: a tentative track becomes *confirmed* after
   ``confirm_hits`` updates. A track that has not been updated for longer
   than its timeout (``tentative_timeout_s`` / ``confirmed_timeout_s``) is
   deleted. Tentative tracks die quickly: most of them are false alarms.

Processing in ``measured_at`` order assumes all data is available (offline).
A real-time system receives data in arrival order and must handle late data;
see ``sensor_fusion_lab.fusion.timing``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from sensor_fusion_lab.association import AssociationConfig, associate_scan, greedy_assignment
from sensor_fusion_lab.observations import covariance_matrices
from sensor_fusion_lab.tracking import kalman

TENTATIVE = "tentative"
CONFIRMED = "confirmed"
COV_INDEX = [(i, j) for i in range(4) for j in range(i, 4)]
COV_COLUMNS = [f"p{i}{j}" for i, j in COV_INDEX]
STATE_COLUMNS = ["track_id", "t", "status", "updated", "observation_id", "hits", "x", "y", "vx", "vy",
                 *COV_COLUMNS, "nis"]
EVENT_COLUMNS = ["track_id", "created_at", "confirmed_at", "last_update_at", "ended_at", "end_reason", "n_updates"]
DECISION_COLUMNS = ["observation_id", "t", "action", "track_id", "distance_m"]
CANDIDATE_COLUMNS = ["t", "track_id", "track_status", "observation_id", "distance_m", "d2", "in_gate", "assigned",
                     "outcome"]
PREDICTION_COLUMNS = ["t", "track_id", "status", "x", "y", "pp_xx", "pp_xy", "pp_yy"]
ASSIGNED, LOST, OUTSIDE = "assigned", "in gate, not chosen", "outside gate"


class TrackerConfigError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("Invalid tracker configuration:\n- " + "\n- ".join(problems))


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    """Tracker parameters. Units: m, s, m/s, m^2/s^3."""

    process_noise_q: float = 1.0
    gate_distance_m: float = 30.0
    initial_velocity_std: float = 20.0
    confirm_hits: int = 3
    tentative_timeout_s: float = 2.0
    confirmed_timeout_s: float = 5.0
    # Association (Phase 4). Defaults = the Phase 3 baseline.
    gating: str = "euclidean"
    gate_probability: float = 0.99
    assignment: str = "greedy"
    cost: str = "distance"
    confirmed_first: bool = False

    @property
    def association(self) -> AssociationConfig:
        return AssociationConfig(gating=self.gating, gate_distance_m=self.gate_distance_m,
                                 gate_probability=self.gate_probability, assignment=self.assignment, cost=self.cost,
                                 confirmed_first=self.confirmed_first)

    def validate(self) -> "TrackerConfig":
        problems = []
        for name in ("process_noise_q", "gate_distance_m", "initial_velocity_std", "tentative_timeout_s",
                     "confirmed_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                problems.append(f"{name} must be a positive number, got {value!r}")
        if isinstance(self.confirm_hits, bool) or not isinstance(self.confirm_hits, int) or self.confirm_hits < 1:
            problems.append(f"confirm_hits must be an integer >= 1, got {self.confirm_hits!r}")
        if not problems:
            problems.extend(p for p in self.association.problems() if not p.startswith("gate_distance_m"))
        if problems:
            raise TrackerConfigError(problems)
        return self

    def to_dict(self) -> dict:
        return {
            "process_noise_q": float(self.process_noise_q),
            "gate_distance_m": float(self.gate_distance_m),
            "initial_velocity_std": float(self.initial_velocity_std),
            "confirm_hits": int(self.confirm_hits),
            "tentative_timeout_s": float(self.tentative_timeout_s),
            "confirmed_timeout_s": float(self.confirmed_timeout_s),
            "gating": self.gating,
            "gate_probability": float(self.gate_probability),
            "assignment": self.assignment,
            "cost": self.cost,
            "confirmed_first": bool(self.confirmed_first),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrackerConfig":
        unknown = sorted(set(data) - set(cls.__dataclass_fields__))
        if unknown:
            raise TrackerConfigError([f"unknown tracker parameter(s): {', '.join(unknown)}"])
        return cls(**data).validate()


@dataclass
class _Track:
    track_id: str
    x: np.ndarray
    P: np.ndarray
    t: float
    created_at: float
    last_update_at: float
    hits: int = 1
    status: str = TENTATIVE
    confirmed_at: float = math.nan


@dataclass(frozen=True, slots=True)
class TrackingResult:
    config: TrackerConfig
    states: pd.DataFrame  # one row per (track, scan) while the track is alive
    events: pd.DataFrame  # one row per track: lifecycle summary
    decisions: pd.DataFrame  # one row per observation: what the tracker did with it
    # Association diagnostics (Phase 4): nearby (track, observation) pairs per scan
    # with gate / assignment outcome, and every track's prediction before update.
    candidates: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=CANDIDATE_COLUMNS))
    predictions: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=PREDICTION_COLUMNS))

    def track(self, track_id: str) -> pd.DataFrame:
        return self.states[self.states["track_id"] == track_id]


def greedy_nearest_neighbour(predicted: np.ndarray, measured: np.ndarray, gate: float) -> list[tuple[int, int, float]]:
    """Phase 3 baseline: pairs (track index, observation index, distance),
    closest first, each track/observation used once, never beyond ``gate``."""
    if len(predicted) == 0 or len(measured) == 0:
        return []
    distance = np.linalg.norm(predicted[:, None, :] - measured[None, :, :], axis=2)
    return [(i, j, float(distance[i, j])) for i, j in greedy_assignment(distance, distance <= gate)]


def _state_row(track: _Track, updated: bool, observation_id: str | None, nis: float) -> dict:
    row = {
        "track_id": track.track_id, "t": track.t, "status": track.status, "updated": updated,
        "observation_id": observation_id, "hits": track.hits,
        "x": track.x[0], "y": track.x[1], "vx": track.x[2], "vy": track.x[3], "nis": nis,
    }
    row.update({name: track.P[i, j] for name, (i, j) in zip(COV_COLUMNS, COV_INDEX)})
    return row


def _event_row(track: _Track, ended_at: float, reason: str) -> dict:
    return {
        "track_id": track.track_id, "created_at": track.created_at, "confirmed_at": track.confirmed_at,
        "last_update_at": track.last_update_at, "ended_at": ended_at, "end_reason": reason, "n_updates": track.hits,
    }


def run_tracker(observations: pd.DataFrame, config: TrackerConfig, *, presorted: bool = False) -> TrackingResult:
    """Track all objects seen by a single sensor. Deterministic."""
    config.validate()
    if presorted:
        obs = observations.reset_index(drop=True)
        if (np.diff(obs["measured_at"].to_numpy(float)) < 0).any():
            raise ValueError("presorted observations must have non-decreasing measured_at")
    else:
        obs = observations.sort_values(["measured_at", "sensor_id", "observation_id"], kind="stable")
        obs = obs.reset_index(drop=True)
    positions = obs[["x", "y"]].to_numpy(float)
    covariances = covariance_matrices(obs)
    times = obs["measured_at"].to_numpy(float)
    ids = obs["observation_id"].to_numpy(object)

    assoc_config = config.association
    live: list[_Track] = []
    candidates: list[dict] = []
    predictions: list[dict] = []
    states: list[dict] = []
    events: list[dict] = []
    decisions: list[dict] = []
    next_id = 1

    sensor_codes = pd.factorize(obs["sensor_id"])[0]
    new_scan = (np.diff(times) != 0) | (np.diff(sensor_codes) != 0)
    boundaries = np.flatnonzero(new_scan) + 1 if len(times) else np.array([], int)
    for scan in np.split(np.arange(len(times)), boundaries) if len(times) else []:
        t = float(times[scan[0]])

        # 1. predict
        for track in live:
            track.x, track.P = kalman.predict(track.x, track.P, t - track.t, config.process_noise_q)
            track.t = t

        # 2. associate
        predicted = np.array([track.x[:2] for track in live]).reshape(-1, 2)
        predicted_cov = np.array([track.P[:2, :2] for track in live]).reshape(-1, 2, 2)
        confirmed = np.array([track.status == CONFIRMED for track in live], bool)
        association = associate_scan(predicted, predicted_cov, positions[scan], covariances[scan], assoc_config,
                                     confirmed)
        pairs = [(i, j, float(association.distance_m[i, j])) for i, j in association.pairs]
        _record_diagnostics(t, live, scan, ids, association, assoc_config, candidates, predictions)

        # 3. update matched tracks
        updated: dict[int, tuple[str, float]] = {}
        matched_obs = set()
        for ti, oj, distance in pairs:
            k = scan[oj]
            track = live[ti]
            result = kalman.update(track.x, track.P, positions[k], covariances[k])
            track.x, track.P = result.x, result.P
            track.hits += 1
            track.last_update_at = t
            if track.status == TENTATIVE and track.hits >= config.confirm_hits:
                track.status, track.confirmed_at = CONFIRMED, t
            updated[ti] = (ids[k], result.nis)
            matched_obs.add(oj)
            decisions.append({"observation_id": ids[k], "t": t, "action": "update", "track_id": track.track_id,
                              "distance_m": distance})

        # 5. lifecycle: delete tracks that have coasted too long (before births,
        # so a new track is never deleted in the scan that created it)
        survivors = []
        for ti, track in enumerate(live):
            timeout = config.confirmed_timeout_s if track.status == CONFIRMED else config.tentative_timeout_s
            if ti not in updated and t - track.last_update_at > timeout:
                events.append(_event_row(track, t, "timeout"))
            else:
                survivors.append((ti, track))

        for ti, track in survivors:
            observation_id, nis = updated.get(ti, (None, math.nan))
            states.append(_state_row(track, ti in updated, observation_id, nis))
        live = [track for _, track in survivors]

        # 4. new tentative tracks from unmatched observations
        for oj, k in enumerate(scan):
            if oj in matched_obs:
                continue
            x, P = kalman.initial_state(positions[k], covariances[k], config.initial_velocity_std)
            track = _Track(f"T{next_id}", x, P, t, created_at=t, last_update_at=t)
            if config.confirm_hits <= 1:
                track.status, track.confirmed_at = CONFIRMED, t
            next_id += 1
            live.append(track)
            states.append(_state_row(track, True, ids[k], math.nan))
            decisions.append({"observation_id": ids[k], "t": t, "action": "new track", "track_id": track.track_id,
                              "distance_m": math.nan})

    events.extend(_event_row(track, math.nan, "end of data") for track in live)
    states_df = pd.DataFrame(states, columns=STATE_COLUMNS)
    states_df = states_df.sort_values(["t", "track_id"], key=_natural_track_order, kind="stable").reset_index(drop=True)
    events_df = pd.DataFrame(events, columns=EVENT_COLUMNS)
    events_df = events_df.sort_values("track_id", key=_natural_track_order).reset_index(drop=True)
    return TrackingResult(
        config=config,
        states=states_df.astype({"updated": bool, "hits": int}),
        events=events_df.astype({"n_updates": int}),
        decisions=pd.DataFrame(decisions, columns=DECISION_COLUMNS),
        candidates=pd.DataFrame(candidates, columns=CANDIDATE_COLUMNS).astype({"in_gate": bool, "assigned": bool}),
        predictions=pd.DataFrame(predictions, columns=PREDICTION_COLUMNS),
    )


def _record_diagnostics(t, live, scan, ids, association, config: AssociationConfig, candidates, predictions) -> None:
    """Keep the pairs worth looking at: inside the gate, or close to it
    (within 2x the Euclidean gate / 4x the chi-square threshold)."""
    assigned = set(association.pairs)
    near = association.in_gate | (
        association.distance_m <= 2 * config.gate_distance_m if config.gating == "euclidean"
        else association.d2 <= 4 * config.gate_threshold_d2
    )
    for i, track in enumerate(live):
        predictions.append({"t": t, "track_id": track.track_id, "status": track.status, "x": track.x[0],
                            "y": track.x[1], "pp_xx": track.P[0, 0], "pp_xy": track.P[0, 1], "pp_yy": track.P[1, 1]})
        for j in np.flatnonzero(near[i]):
            j = int(j)
            is_assigned = (i, j) in assigned
            candidates.append({
                "t": t, "track_id": track.track_id, "track_status": track.status, "observation_id": ids[scan[j]],
                "distance_m": float(association.distance_m[i, j]), "d2": float(association.d2[i, j]),
                "in_gate": bool(association.in_gate[i, j]), "assigned": is_assigned,
                "outcome": ASSIGNED if is_assigned else (LOST if association.in_gate[i, j] else OUTSIDE),
            })


def _natural_track_order(column: pd.Series) -> pd.Series:
    """Sort T2 before T10."""
    if column.name == "track_id":
        return column.str.slice(1).astype(int)
    return column


def covariance_from_row(row: pd.Series | dict) -> np.ndarray:
    """Rebuild the full 4x4 covariance from a stored state row."""
    P = np.zeros((4, 4))
    for name, (i, j) in zip(COV_COLUMNS, COV_INDEX):
        P[i, j] = P[j, i] = float(row[name])
    return P
