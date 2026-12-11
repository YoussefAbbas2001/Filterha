"""Visual identity: graph-paper lab notebook, navy ink, cobalt signal trace."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

INK = "#14213D"
PAPER = "#F6F8FB"
GRID = "#DCE3EE"
COBALT = "#2B59C3"
AMBER = "#D98E04"
SAMPLE = "#8A94A6"
TRUTH = "#14213D"
GOOD = "#1F8A5B"
BAD = "#C2410C"

# categorical palette for comparing several filters (distinct in hue & lightness)
SERIES = ["#2B59C3", "#D98E04", "#1F8A5B", "#B4235A", "#6D4BC3", "#0E8C9A", "#7A5C2E", "#C2410C"]

FONT = "Instrument Sans, system-ui, sans-serif"

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600;700&family=Instrument+Serif:ital@0;1&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: {FONT};
}}
[data-testid="stAppViewContainer"] > .main, [data-testid="stMain"] {{
  background-color: {PAPER};
  background-image:
    linear-gradient({GRID}55 1px, transparent 1px),
    linear-gradient(90deg, {GRID}55 1px, transparent 1px);
  background-size: 24px 24px;
}}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1 {{
  font-family: 'Instrument Serif', Georgia, serif !important;
  font-weight: 400 !important; font-size: 2.9rem !important;
  letter-spacing: -0.01em; color: {INK}; line-height: 1.05 !important;
}}
h2, h3 {{ color: {INK}; font-weight: 600 !important; letter-spacing: -0.01em; }}
.fh-lede {{ font-size: 1.12rem; color: #3A4660; max-width: 68ch; line-height: 1.55; margin: -0.4rem 0 1.4rem 0; }}
.fh-card {{
  background: white; border: 1px solid {GRID}; border-radius: 10px;
  padding: 1rem 1.1rem; height: 100%;
}}
.fh-card h4 {{ margin: 0 0 .35rem 0; font-size: 1.02rem; color: {INK}; }}
.fh-card p {{ margin: 0; color: #4A5672; font-size: .93rem; line-height: 1.45; }}
.fh-chip {{
  display: inline-block; padding: 1px 8px; margin: 2px 4px 2px 0; border-radius: 999px;
  border: 1px solid {GRID}; background: white; font-size: .78rem; color: #3A4660;
}}
.fh-chip.on {{ border-color: {COBALT}; color: {COBALT}; }}
[data-testid="stMetric"] {{
  background: white; border: 1px solid {GRID}; border-radius: 10px; padding: .6rem .8rem;
}}
[data-testid="stMetricLabel"] p {{ color: #4A5672; font-size: .85rem; }}
[data-testid="stMetricValue"] {{ color: {INK}; font-size: 1.4rem; }}
[data-testid="stSidebar"] {{ background: #EDF1F7; border-right: 1px solid {GRID}; }}
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ font-size: 1rem; }}
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; }}
.stTabs [data-baseweb="tab"] {{ padding: 6px 14px; }}
a {{ color: {COBALT}; }}
:focus-visible {{ outline: 2px solid {COBALT} !important; outline-offset: 2px; }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; animation: none !important; }} }}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, lede: str | None = None):
    st.title(title)
    if lede:
        st.markdown(f"<p class='fh-lede'>{lede}</p>", unsafe_allow_html=True)


def card(title: str, body: str):
    st.markdown(f"<div class='fh-card'><h4>{title}</h4><p>{body}</p></div>", unsafe_allow_html=True)


def chips(items, on=()):
    html = "".join(f"<span class='fh-chip{' on' if i in on else ''}'>{i}</span>" for i in items)
    st.markdown(html, unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 420, legend: bool = True) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=64, r=16, t=40, b=52),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family=FONT, color=INK, size=13),
        hovermode="x unified",
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="#EEF2F7", zerolinecolor=GRID, linecolor=GRID, showline=True, automargin=True)
    fig.update_yaxes(gridcolor="#EEF2F7", zerolinecolor=GRID, linecolor=GRID, showline=True, automargin=True)
    return fig


def plot(fig, **kw):
    st.plotly_chart(fig, theme=None, config={"displaylogo": False}, **kw)
