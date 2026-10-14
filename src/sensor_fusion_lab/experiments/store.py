"""File-based experiment storage. No database needed at this scale.

Layout under the artifacts root::

    experiments/<experiment_id>/
        experiment.json          record: config, seed, status, metrics, artifact paths
        config.yaml              the resolved scenario, loadable again as input
        truth/ground_truth.csv   ground truth (answer key) - never an algorithm input

Later phases will add sibling directories such as ``observations/``,
``tracks/`` and ``evaluation/``. Keeping truth in its own directory makes the
boundary visible on disk, too.

The root defaults to ``./artifacts`` and can be changed with the
``SFL_ARTIFACTS_DIR`` environment variable (the container sets it to the
mounted volume).
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pandas as pd
import yaml

from sensor_fusion_lab.experiments.record import ExperimentRecord

ENV_VAR = "SFL_ARTIFACTS_DIR"
RECORD_FILE = "experiment.json"
CONFIG_FILE = "config.yaml"
GROUND_TRUTH_FILE = "truth/ground_truth.csv"
OBSERVATIONS_FILE = "observations/observations.csv"
OBSERVATION_LINKS_FILE = "truth/observation_links.csv"
DETECTIONS_FILE = "truth/detections.csv"

# Columns that hold identifiers or labels: always read back as strings.
STRING_COLUMNS = ("object_id", "observation_id", "sensor_id", "class_label", "sensor_track_id")


def table_to_csv(table: pd.DataFrame) -> str:
    """Canonical CSV text: shortest round-trip floats and LF line endings on
    every OS, so identical tables give byte-identical files."""
    return table.to_csv(index=False, lineterminator="\n")


def default_root() -> Path:
    return Path(os.environ.get(ENV_VAR, "artifacts"))


class ExperimentStore:
    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else default_root()
        self.experiments_dir = self.root / "experiments"

    def path_for(self, experiment_id: str) -> Path:
        if not experiment_id or "/" in experiment_id or "\\" in experiment_id or experiment_id.startswith("."):
            raise ValueError(f"invalid experiment id {experiment_id!r}")
        return self.experiments_dir / experiment_id

    # -- writing -------------------------------------------------------------

    def save_record(self, record: ExperimentRecord) -> Path:
        directory = self.path_for(record.experiment_id)
        directory.mkdir(parents=True, exist_ok=True)
        # Write to a temporary file and rename, so a crash never leaves a
        # half-written experiment.json behind.
        target = directory / RECORD_FILE
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(target)
        return target

    def save_config(self, experiment_id: str, config: dict) -> str:
        path = self.path_for(experiment_id) / CONFIG_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
        return CONFIG_FILE

    def save_table(self, experiment_id: str, relative_path: str, table: pd.DataFrame) -> str:
        path = self.path_for(experiment_id) / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written as bytes so Windows does not translate the line endings.
        path.write_bytes(table_to_csv(table).encode("utf-8"))
        return relative_path

    def read_text(self, experiment_id: str, relative_path: str) -> str:
        return (self.path_for(experiment_id) / relative_path).read_bytes().decode("utf-8")

    def delete(self, experiment_id: str) -> None:
        shutil.rmtree(self.path_for(experiment_id))

    # -- reading -------------------------------------------------------------

    def load_record(self, experiment_id: str) -> ExperimentRecord:
        data = json.loads((self.path_for(experiment_id) / RECORD_FILE).read_text(encoding="utf-8"))
        return ExperimentRecord.from_dict(data)

    def load_table(self, experiment_id: str, relative_path: str) -> pd.DataFrame:
        path = self.path_for(experiment_id) / relative_path
        dtype = {column: str for column in STRING_COLUMNS}
        return pd.read_csv(path, float_precision="round_trip", dtype=dtype)

    def list_records(self) -> list[ExperimentRecord]:
        """All readable records, newest first. Unreadable ones are skipped."""
        if not self.experiments_dir.is_dir():
            return []
        records = []
        for directory in self.experiments_dir.iterdir():
            if not (directory / RECORD_FILE).is_file():
                continue
            try:
                records.append(self.load_record(directory.name))
            except (OSError, ValueError, TypeError):
                continue
        return sorted(records, key=lambda r: (r.created_at, r.experiment_id), reverse=True)
