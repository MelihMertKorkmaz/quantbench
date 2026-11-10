"""quantbench dashboard (Streamlit). Talks only to the demo API.

  .venv/bin/python scripts/demo.py          # starts the API and this dashboard
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # `streamlit run` puts only dashboard/ on the path

from dashboard import widgets  # noqa: E402

st.set_page_config(page_title="quantbench", page_icon=":material/memory:", layout="wide")

VIEWS = Path(__file__).with_name("views")
nav = st.navigation([
    st.Page(VIEWS / "live.py", title="Live", icon=":material/bolt:", default=True),
    st.Page(VIEWS / "compare.py", title="Compare levels", icon=":material/compare:"),
    st.Page(VIEWS / "results.py", title="Results", icon=":material/monitoring:"),
    st.Page(VIEWS / "failures.py", title="Failures", icon=":material/bug_report:"),
])
st.session_state["status"] = widgets.status_panel()
nav.run()
