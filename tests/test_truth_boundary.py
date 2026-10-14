"""Guard the ground-truth boundary in the source code itself.

Algorithm packages (tracking, association, fusion) must consume observations
only. Importing the simulation package - where ground truth lives - from them
would make truth leakage possible, so this test forbids it. The packages do
not exist yet in Phase 1; the test is in place before they are written.
"""

import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parent.parent / "src" / "sensor_fusion_lab"
ALGORITHM_PACKAGES = ("tracking", "association", "fusion")
# Both packages handle ground truth: simulation creates it, sensors read it to
# create observations (and the answer key). Algorithms use observations.py.
FORBIDDEN = ("sensor_fusion_lab.simulation", "sensor_fusion_lab.sensors")


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


def algorithm_files() -> list[Path]:
    return [f for name in ALGORITHM_PACKAGES for f in (PACKAGE / name).rglob("*.py")]


@pytest.mark.parametrize("path", algorithm_files() or [None], ids=lambda p: p.name if p else "none-yet")
def test_algorithms_do_not_import_simulation(path):
    if path is None:
        pytest.skip("no algorithm packages exist yet (Phase 1)")
    bad = [m for m in imported_modules(path) if m.startswith(FORBIDDEN)]
    assert not bad, f"{path} imports {bad}: algorithms must not see ground truth"


def test_observation_model_has_no_path_to_truth():
    imports = imported_modules(PACKAGE / "observations.py")
    assert not [m for m in imports if m.startswith(FORBIDDEN)]


def test_checker_detects_a_forbidden_import(tmp_path):
    sample = tmp_path / "leaky.py"
    sample.write_text("from sensor_fusion_lab.simulation.ground_truth import GroundTruth\n", encoding="utf-8")
    assert any(m.startswith(FORBIDDEN) for m in imported_modules(sample))


def test_science_package_does_not_depend_on_streamlit():
    offenders = [p for p in PACKAGE.rglob("*.py") if any(m.split(".")[0] == "streamlit" for m in imported_modules(p))]
    assert not offenders, f"scientific code must not import Streamlit: {offenders}"
