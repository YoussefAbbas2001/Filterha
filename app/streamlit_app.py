"""Filterha studio - entry point.

Run with:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(__file__).resolve().parent
for p in (str(ROOT), str(APP)):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402
from ui import theme  # noqa: E402

st.set_page_config(page_title="Filterha · filter studio", page_icon="〰️", layout="wide", initial_sidebar_state="expanded")
theme.inject()

# Keep widget values alive when the user switches pages (Streamlit drops the
# state of widgets that are not rendered; re-assigning keeps it).
for k in list(st.session_state.keys()):
    if isinstance(k, str) and k.startswith("p_"):
        st.session_state[k] = st.session_state[k]

V = APP / "views"
pages = {
    "": [st.Page(V / "home.py", title="Home", icon=":material/home:", default=True)],
    "Work": [
        st.Page(V / "playground.py", title="Playground", icon=":material/tune:", url_path="playground"),
        st.Page(V / "compare.py", title="Compare & auto-select", icon=":material/leaderboard:", url_path="compare"),
        st.Page(V / "tuner.py", title="Tuner", icon=":material/target:", url_path="tuner"),
    ],
    "Learn": [
        st.Page(V / "guide.py", title="Which filter?", icon=":material/alt_route:", url_path="guide"),
        st.Page(V / "kalman_lab.py", title="Kalman lab", icon=":material/science:", url_path="kalman-lab"),
        st.Page(V / "frequency.py", title="Frequency response", icon=":material/graphic_eq:", url_path="frequency"),
        st.Page(V / "docs.py", title="Docs", icon=":material/menu_book:", url_path="docs"),
    ],
}
nav = st.navigation(pages)
st.sidebar.caption("Filterha 2.0, [source on GitHub](https://github.com/YoussefAbbas2001/Filterha)")
nav.run()
