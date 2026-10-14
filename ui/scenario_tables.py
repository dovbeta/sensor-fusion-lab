"""Convert between a ``ScenarioConfig`` and the editable tables on the
Phase 1 page. Pure pandas, no Streamlit, so it is unit-tested directly.

The UI edits two tables:
* objects:   id, motion_model, x0, y0, vx0, vy0
* maneuvers: object_id, time, kind, value_x, value_y
"""

from __future__ import annotations

import math

import pandas as pd

from sensor_fusion_lab.simulation.config import (
    ConfigError,
    Maneuver,
    ObjectSpec,
    ScenarioConfig,
)

OBJECT_COLUMNS = ["id", "motion_model", "x0", "y0", "vx0", "vy0"]
MANEUVER_COLUMNS = ["object_id", "time", "kind", "value_x", "value_y"]


def objects_table(config: ScenarioConfig) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": o.object_id,
                "motion_model": o.motion_model,
                "x0": o.position[0],
                "y0": o.position[1],
                "vx0": o.velocity[0],
                "vy0": o.velocity[1],
            }
            for o in config.objects
        ],
        columns=OBJECT_COLUMNS,
    )


def maneuvers_table(config: ScenarioConfig) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"object_id": o.object_id, "time": m.time, "kind": m.kind, "value_x": m.value[0], "value_y": m.value[1]}
            for o in config.objects
            for m in o.maneuvers
        ],
        columns=MANEUVER_COLUMNS,
    )


def _blank(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or (
        isinstance(value, str) and not value.strip()
    )


def _number(value, what: str, problems: list[str]) -> float:
    if _blank(value):
        problems.append(f"{what} is empty")
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        problems.append(f"{what} is not a number: {value!r}")
        return math.nan


def config_from_tables(
    *, name: str, seed: int, duration_s: float, dt_s: float, objects: pd.DataFrame, maneuvers: pd.DataFrame
) -> ScenarioConfig:
    """Build and validate a scenario from the two edited tables.

    Completely empty rows (as left behind by the table editor) are ignored.
    Raises ``ConfigError`` listing every problem.
    """
    problems: list[str] = []
    objects = objects.dropna(how="all")
    maneuvers = maneuvers.dropna(how="all")

    by_object: dict[str, list[Maneuver]] = {}
    known_ids = {str(v).strip() for v in objects["id"] if not _blank(v)}
    for row_number, row in enumerate(maneuvers.itertuples(index=False), start=1):
        where = f"maneuver row {row_number}"
        object_id = "" if _blank(row.object_id) else str(row.object_id).strip()
        if object_id not in known_ids:
            problems.append(f"{where}: object_id {row.object_id!r} does not match any object")
            continue
        kind = row.kind if not _blank(row.kind) else ""
        by_object.setdefault(object_id, []).append(
            Maneuver(
                time=_number(row.time, f"{where}: time", problems),
                kind=kind,
                value=(_number(row.value_x, f"{where}: value_x", problems),
                       _number(row.value_y, f"{where}: value_y", problems)),
            )
        )

    specs = []
    for row_number, row in enumerate(objects.itertuples(index=False), start=1):
        where = f"object row {row_number}"
        object_id = "" if _blank(row.id) else str(row.id).strip()
        own = sorted(by_object.get(object_id, []), key=lambda m: (math.isnan(m.time), m.time))
        model = row.motion_model if not _blank(row.motion_model) else ("maneuvering" if own else "constant_velocity")
        specs.append(
            ObjectSpec(
                object_id=object_id,
                position=(_number(row.x0, f"{where}: x0", problems), _number(row.y0, f"{where}: y0", problems)),
                velocity=(_number(row.vx0, f"{where}: vx0", problems), _number(row.vy0, f"{where}: vy0", problems)),
                motion_model=model,
                maneuvers=tuple(own),
            )
        )

    config = ScenarioConfig(
        name=name, seed=int(seed), duration_s=float(duration_s), dt_s=float(dt_s), objects=tuple(specs)
    )
    if problems:  # parse errors first; validation would only repeat them
        raise ConfigError(problems)
    return config.validate()
