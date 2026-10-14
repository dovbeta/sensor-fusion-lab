"""Experiment records: everything needed to understand and reproduce a run.

A record is the metadata of one experiment run. Large data (ground-truth
tables, later observations and tracks) live in separate artifact files that
the record references by relative path.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any


class RunStatus(StrEnum):
    NOT_IMPLEMENTED = "not implemented"
    READY = "ready"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


def canonical_json(data: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace variation."""
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def config_hash(config_dict: dict[str, Any]) -> str:
    """SHA-256 of the canonical configuration. Same config -> same hash."""
    return hashlib.sha256(canonical_json(config_dict).encode("utf-8")).hexdigest()


def new_experiment_id(phase: str, now: datetime | None = None) -> str:
    """Sortable, unique ID such as ``20261014-153012-ground_truth-a1b2c3``."""
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%d-%H%M%S}-{phase}-{secrets.token_hex(3)}"


@dataclass(slots=True)
class ExperimentRecord:
    """Metadata of one experiment run (stored as ``experiment.json``).

    Attributes:
        experiment_id: Unique ID, also the directory name.
        phase: Which pipeline stage produced it (e.g. ``ground_truth``).
        name: Human-readable scenario name.
        seed: The experiment's random seed.
        config: The resolved, explicit configuration that was run.
        config_hash: SHA-256 of ``config``; equal hashes mean identical inputs.
        algorithm: Name/version/parameters of the code that produced the
            outputs, so results can be traced to an implementation.
        status: A ``RunStatus`` value.
        created_at: ISO-8601 UTC timestamp.
        runtime_s: Wall-clock execution time.
        artifacts: Artifact name -> path relative to the experiment directory.
        metrics: Numbers describing the result.
        error: Error message if the run failed.
        parent_id: The upstream experiment this run builds on (e.g. the
            ground-truth experiment a sensor simulation observed).
    """

    experiment_id: str
    phase: str
    name: str
    seed: int
    config: dict[str, Any]
    config_hash: str
    algorithm: dict[str, Any]
    status: str = RunStatus.READY
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    runtime_s: float | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    parent_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = str(self.status)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentRecord":
        return cls(**data)
