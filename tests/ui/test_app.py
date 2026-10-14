"""Headless UI tests with Streamlit's AppTest: pages render and the Phase 1
workflow runs end to end. Slower than the numerical tests; kept separate.
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
TIMEOUT = 60


@pytest.fixture(autouse=True)
def isolated_artifacts(monkeypatch, tmp_path):
    monkeypatch.setenv("SFL_ARTIFACTS_DIR", str(tmp_path))
    monkeypatch.chdir(ROOT)
    return tmp_path


def page(name: str) -> AppTest:
    return AppTest.from_file(str(ROOT / name), default_timeout=TIMEOUT)


def button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def test_app_entry_point_renders_overview():
    at = page("app.py").run()
    assert not at.exception
    assert any("Sensor Fusion Lab" in t.value for t in at.title)


def test_phase1_run_experiment_end_to_end(isolated_artifacts):
    at = page("app_pages/01_ground_truth.py").run()
    assert not at.exception

    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:ground_truth"]) == "completed"
    run = at.session_state["p1.run"]
    assert run.record.name == "two_crossing"
    assert (isolated_artifacts / "experiments" / run.record.experiment_id / "truth" / "ground_truth.csv").is_file()
    assert any(m.label == "Objects" and m.value == "2" for m in at.metric)


def test_phase1_random_mode_and_seed_reproducibility():
    at = page("app_pages/01_ground_truth.py").run()
    at.radio(key="p1.w.mode").set_value("Random").run()
    at.number_input(key="p1.w.seed").set_value(123).run()
    button(at, "Run Experiment").click().run()
    assert not at.exception and not at.error
    first = at.session_state["p1.run"]
    button(at, "Run Experiment").click().run()
    second = at.session_state["p1.run"]
    assert first.record.experiment_id != second.record.experiment_id
    assert first.record.config_hash == second.record.config_hash
    assert first.ground_truth.states.equals(second.ground_truth.states)


def test_phase1_invalid_config_shows_errors():
    at = page("app_pages/01_ground_truth.py").run()
    at.number_input(key="p1.w.dt").set_value(7.0).run()  # 60 s is not a multiple of 7 s
    button(at, "Run Experiment").click().run()
    assert not at.exception
    assert str(at.session_state["status:ground_truth"]) == "failed"
    assert any("whole number of time steps" in e.value for e in at.error)


def test_experiments_page_lists_and_compares():
    at = page("app_pages/01_ground_truth.py").run()
    button(at, "Run Experiment").click().run()
    at.number_input(key="p1.w.seed").set_value(7).run()
    button(at, "Run Experiment").click().run()

    history = page("app_pages/07_experiments.py").run()
    assert not history.exception, history.exception
    assert len(history.dataframe[0].value) == 2
    button(history, "Check reproducibility").click().run()
    assert any("Reproduced exactly" in s.value for s in history.success)


def test_experiments_page_empty_state():
    at = page("app_pages/07_experiments.py").run()
    assert not at.exception
    assert any("No experiments yet" in i.value for i in at.info)


def test_phase2_blocked_without_ground_truth():
    at = page("app_pages/02_sensor_simulation.py").run()
    assert not at.exception
    assert any("needs a completed" in w.value for w in at.warning)
    assert button(at, "Run Experiment").disabled


def test_phase2_run_end_to_end(isolated_artifacts):
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    gt_id = phase1.session_state["p1.run"].record.experiment_id

    at = page("app_pages/02_sensor_simulation.py").run()
    assert not at.exception, at.exception
    assert at.session_state["p2.w.gt_id"] == gt_id
    assert at.session_state["p2.w.seed"] == 42  # inherits the ground-truth seed
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:sensors"]) == "completed"
    run = at.session_state["p2.run"]
    assert run.record.parent_id == gt_id
    assert (isolated_artifacts / "experiments" / run.record.experiment_id / "observations" / "observations.csv").is_file()

    history = page("app_pages/07_experiments.py").run()
    assert not history.exception, history.exception
    history.selectbox(key="hist.selected").set_value(run.record.experiment_id).run()
    button(history, "Check reproducibility").click().run()
    assert not history.exception, history.exception
    assert any("Reproduced exactly" in s.value for s in history.success)


def test_phase2_invalid_sensor_shows_errors():
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    at = page("app_pages/02_sensor_simulation.py").run()
    table = at.session_state["p2.sensors_current"].copy()
    table.loc[0, "detection_probability"] = 1.7
    at.session_state["p2.sensors_current"] = table
    at.session_state["p2.sensors_base"] = table
    at.session_state["p2.editor_version"] = at.session_state["p2.editor_version"] + 1
    at.run()
    button(at, "Run Experiment").click().run()
    assert not at.exception
    assert str(at.session_state["status:sensors"]) == "failed"
    assert any("detection_probability" in e.value for e in at.error)


def test_phase3_blocked_without_sensor_experiment():
    at = page("app_pages/03_tracking.py").run()
    assert not at.exception
    assert any("needs a completed" in w.value for w in at.warning)


def test_phase3_run_end_to_end(isolated_artifacts):
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    phase2 = page("app_pages/02_sensor_simulation.py").run()
    button(phase2, "Run Experiment").click().run()
    sensors_id = phase2.session_state["p2.run"].record.experiment_id

    at = page("app_pages/03_tracking.py").run()
    assert not at.exception, at.exception
    assert at.session_state["p3.w.sensor_exp"] == sensors_id
    # Suggested parameters come from the sensor's published rate (5 Hz -> 0.2 s period).
    assert at.session_state["p3.w.tentative_timeout"] == pytest.approx(0.5)
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:tracking"]) == "completed"
    run = at.session_state["p3.run"]
    assert run.record.parent_id == sensors_id
    assert any(m.label == "Confirmed tracks" for m in at.metric)

    at.selectbox(key="p3.w.sensor_id").set_value("sensor-b").run()
    assert at.session_state["p3.w.tentative_timeout"] == pytest.approx(2.5)
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception

    history = page("app_pages/07_experiments.py").run()
    history.selectbox(key="hist.selected").set_value(at.session_state["p3.run"].record.experiment_id).run()
    button(history, "Check reproducibility").click().run()
    assert not history.exception, history.exception
    assert any("Reproduced exactly" in s.value for s in history.success)
    history.radio(key="hist.compare_phase").set_value("tracking").run()
    assert not history.exception, history.exception



def test_page_settings_survive_navigation_between_pages():
    """Regression: leaving a page made Streamlit drop its widget state; coming
    back raised KeyError (p2.w.gt_id). Visit every implemented page, leave,
    and come back through the real navigation in app.py."""
    at = page("app.py").run()
    pages = ["app_pages/01_ground_truth.py", "app_pages/02_sensor_simulation.py", "app_pages/03_tracking.py"]
    for path in pages:  # create the upstream experiments each page needs
        at.switch_page(path).run()
        assert not at.exception, (path, at.exception)
        button(at, "Run Experiment").click().run()
        assert not at.exception, (path, at.exception)
    seed_before = at.session_state["p2.w.seed"]
    for path in ["app_pages/00_overview.py", *pages, "app_pages/07_experiments.py", *reversed(pages)]:
        at.switch_page(path).run()
        assert not at.exception, (path, at.exception)
    assert at.session_state["p2.w.seed"] == seed_before


def page_links(at: AppTest) -> list[str]:
    """Labels of all st.page_link elements on the rendered page."""
    found = []

    def walk(node):
        children = getattr(node, "children", None)
        for child in (children.values() if isinstance(children, dict) else []):
            if getattr(child, "type", None) == "page_link":
                found.append(child.proto.label)
            walk(child)

    walk(at._tree)
    return found


@pytest.mark.parametrize(
    "path, expected",
    [
        ("app_pages/00_overview.py", ["Phase 1 — Ground Truth →"]),
        # No ground truth yet: the page ends early with st.stop(), links must still be there.
        ("app_pages/02_sensor_simulation.py", ["← Phase 1 — Ground Truth", "Phase 3 — Tracking →"]),
        ("app_pages/03_tracking.py",
         ["← Phase 2 — Sensor Simulation", "Phase 4 — Data Association →"]),
        ("app_pages/07_experiments.py",
         ["← Phase 6 — Evaluation", "Phase 7 — RTSP and Computer Vision (not implemented yet) →"]),
    ],
)
def test_previous_next_links(path, expected):
    at = page("app.py").run()
    at.switch_page(path).run()
    assert not at.exception, at.exception
    assert page_links(at) == expected



def test_phase4_run_end_to_end(isolated_artifacts):
    phase1 = page("app_pages/01_ground_truth.py").run()
    phase1.selectbox(key="p1.w.preset").set_value("close_pass").run()
    button(phase1, "Load preset").click().run()
    button(phase1, "Run Experiment").click().run()
    phase2 = page("app_pages/02_sensor_simulation.py").run()
    button(phase2, "Run Experiment").click().run()

    at = page("app_pages/04_data_association.py").run()
    assert not at.exception, at.exception
    assert at.session_state["p4.w.variants"] == ["nearest_neighbour", "gnn_euclidean", "gnn_mahalanobis",
                                                 "gnn_likelihood"]
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:association"]) == "completed"
    run = at.session_state["p4.run"]
    assert len(run.variants) == 4
    # Every variant's inspector renders, including a jump to a hard scan.
    for name in run.variants:
        at.selectbox(key=f"p4.view.variant.{run.record.experiment_id}").set_value(name).run()
        assert not at.exception, (name, at.exception)
    jump = at.selectbox(key=f"p4.view.jump.{run.record.experiment_id}.gnn_likelihood")
    if jump.options:
        jump.select_index(0).run()
        assert not at.exception, at.exception

    history = page("app_pages/07_experiments.py").run()
    history.selectbox(key="hist.selected").set_value(run.record.experiment_id).run()
    button(history, "Check reproducibility").click().run()
    assert not history.exception, history.exception
    assert any("Reproduced exactly" in s.value for s in history.success)


def test_phase4_no_variant_selected():
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    phase2 = page("app_pages/02_sensor_simulation.py").run()
    button(phase2, "Run Experiment").click().run()
    at = page("app_pages/04_data_association.py").run()
    at.multiselect(key="p4.w.variants").set_value([]).run()
    button(at, "Run Experiment").click().run()
    assert str(at.session_state["status:association"]) == "failed"
    assert any("at least one" in e.value for e in at.error)


def test_phase5_run_end_to_end(isolated_artifacts):
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    phase2 = page("app_pages/02_sensor_simulation.py").run()
    button(phase2, "Run Experiment").click().run()

    at = page("app_pages/05_sensor_fusion.py").run()
    assert not at.exception, at.exception
    assert at.session_state["p5.adapters_current"]["sensor_id"].tolist() == ["sensor-a", "sensor-b"]
    button(at, "Apply suggested scales").click().run()
    assert not at.exception, at.exception
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:fusion"]) == "completed"
    run = at.session_state["p5.run"]
    assert list(run.configurations) == ["fused", "only-sensor-a", "only-sensor-b"]
    assert any("Fusion" in i.value or "No difference" in i.value for i in at.info)

    at.radio(key="p5.w.mode").set_value("buffer").run()
    at.number_input(key="p5.w.buffer").set_value(0.0).run()
    at.selectbox(key="p5.w.copy").set_value("sensor-b").run()
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    fused = at.session_state["p5.run"].record.metrics["configurations"]["fused"]
    assert fused["observations_dropped"] > 0  # sensor-b has 0.4-0.6 s latency

    history = page("app_pages/07_experiments.py").run()
    history.selectbox(key="hist.selected").set_value(run.record.experiment_id).run()
    button(history, "Check reproducibility").click().run()
    assert not history.exception, history.exception
    assert any("Reproduced exactly" in s.value for s in history.success)


def test_phase6_study_end_to_end(isolated_artifacts):
    phase1 = page("app_pages/01_ground_truth.py").run()
    button(phase1, "Run Experiment").click().run()
    phase2 = page("app_pages/02_sensor_simulation.py").run()
    button(phase2, "Run Experiment").click().run()

    at = page("app_pages/06_evaluation.py").run()
    assert not at.exception, at.exception
    at.number_input(key="p6.w.seeds").set_value(2).run()
    at.selectbox(key="p6.w.parameter").set_value("detection_probability").run()
    assert at.session_state["p6.w.values"] == "0.5, 0.7, 0.9, 1.0"
    at.text_input(key="p6.w.values").input("0.6, 1.0").run()
    at.selectbox(key="p6.w.target").set_value("sensor-b").run()
    button(at, "Run Experiment").click().run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    assert str(at.session_state["status:evaluation"]) == "completed"
    study = at.session_state["p6.run"]
    assert len(study.results) == 2 * 2 * 3
    for metric in ("mota", "idf1", "mean_position_nees"):
        at.selectbox(key=f"p6.view.metric.{study.record.experiment_id}").set_value(metric).run()
        assert not at.exception, (metric, at.exception)


def test_phase6_needs_two_sensors():
    at = page("app_pages/06_evaluation.py").run()
    assert not at.exception
    assert any("at least two sensors" in w.value for w in at.warning)
