"""Sensor Fusion Lab - Streamlit entry point.

Run with:  streamlit run app.py
This file only wires up navigation (sidebar + previous/next links); each page lives in app_pages/ and all
scientific code lives in src/sensor_fusion_lab/.
"""

import re

import streamlit as st

from ui.navigation import NavItem, footer
from ui.phases import PHASE_BY_KEY, make_placeholder

PERSISTENT_KEY = re.compile(r"^p\d+\.w\.")  # widget keys of the phase pages, e.g. "p2.w.seed"

st.set_page_config(page_title="Sensor Fusion Lab", page_icon="🛰️", layout="wide")

# Streamlit deletes a widget's value at the end of any run in which the widget
# is not drawn - i.e. as soon as the user opens another page. Re-assigning the
# keys here, in the entry point that runs for *every* page, keeps each page's
# settings while the user is elsewhere. (Doing this inside the page itself is
# not enough: that code does not run while another page is open.)
for _key in [k for k in st.session_state.keys() if isinstance(k, str) and PERSISTENT_KEY.match(k)]:
    st.session_state[_key] = st.session_state[_key]


def phase_page(key: str, icon: str, path: str | None = None) -> NavItem:
    """A phase page: its own file once implemented, a placeholder before that."""
    phase = PHASE_BY_KEY[key]
    url_path = key.replace("_", "-")
    if path is None:
        return NavItem(st.Page(make_placeholder(key), title=phase.label, icon=icon, url_path=url_path), key)
    return NavItem(st.Page(path, title=phase.label, icon=icon, url_path=url_path), key)


workflow = [
    NavItem(st.Page("app_pages/00_overview.py", title="Overview", icon="🧭", default=True)),
    phase_page("ground_truth", "📍", "app_pages/01_ground_truth.py"),
    phase_page("sensors", "📡", "app_pages/02_sensor_simulation.py"),
    phase_page("tracking", "🎯", "app_pages/03_tracking.py"),
    phase_page("association", "🔗", "app_pages/04_data_association.py"),
    phase_page("fusion", "🧩", "app_pages/05_sensor_fusion.py"),
    phase_page("evaluation", "📊", "app_pages/06_evaluation.py"),
    NavItem(st.Page("app_pages/07_experiments.py", title="Experiments History", icon="🗂️", url_path="experiments")),
]
later = [phase_page("rtsp_cv", "🎥"), phase_page("external_data", "📦")]

current = st.navigation(
    {"Learning workflow": [item.page for item in workflow], "Later": [item.page for item in later]}
)
try:
    current.run()
finally:
    # Drawn here rather than inside each page: pages end early with st.stop()
    # until they have results, and the links must be there anyway. (A stop
    # passes through this block, so the footer is still drawn.)
    footer(workflow + later, current)
