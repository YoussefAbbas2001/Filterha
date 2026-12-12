import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import theme as th

import filterha as fh
from filterha.metrics import rmse

st.markdown("<div style='height:.5rem'></div>", unsafe_allow_html=True)
left, right = st.columns([0.36, 0.64], gap="large")

with left:
    st.title("Filterha")
    st.markdown(
        "<p class='fh-lede'>A workbench for digital filters. See what each filter does to a noisy "
        "signal, tune it automatically, and find the right one for your sensor.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        "**Try it.** A car cruises, accelerates and brakes while a noisy sensor measures its position. "
        "Move the slider to decide how much a Kalman filter should trust that sensor."
    )
    trust = st.slider(
        "Trust in the sensor", 0.0, 1.0, 0.45, 0.01, label_visibility="visible", help="Low: smooth but slow to react. High: fast but noisy."
    )
    q = 10 ** (-3 + 7 * trust)

t, z, x, sc = fh.load_scenario("maneuver")
res = fh.create("kalman", model="velocity", q=q, r=0.16).run(z, sc.dt)
err = rmse(res.estimate, x)
raw = rmse(z, x)

with right:
    fig = go.Figure()
    fig.add_trace(go.Scattergl(x=t, y=z, mode="markers", name="Sensor", marker=dict(size=4, color=th.SAMPLE, opacity=0.5)))
    fig.add_trace(go.Scatter(x=t, y=x, mode="lines", name="True position", line=dict(color=th.INK, dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=t, y=res.estimate, mode="lines", name="Kalman estimate", line=dict(color=th.COBALT, width=3)))
    th.style(fig, 400)
    fig.update_layout(hovermode=False, xaxis_title="time (s)", yaxis_title="position (m)")
    th.plot(fig)

with left:
    verdict = (
        "Heavily smoothed: watch it fall behind when the car accelerates."
        if trust < 0.3
        else "Following every jitter of the sensor: little lag, little smoothing."
        if trust > 0.75
        else "A good balance between noise and lag."
    )
    c1, c2 = st.columns(2)
    c1.metric("Error, raw sensor", f"{raw:.3f} m")
    c2.metric("Error, filtered", f"{err:.3f} m", delta=f"{(err / raw - 1) * 100:.0f}%", delta_color="inverse")
    st.caption(verdict)

st.divider()
st.subheader("Where to go next")
cols = st.columns(4, gap="medium")
links = [
    (
        "views/playground.py",
        "Playground",
        ":material/tune:",
        "Pick a dataset and a filter, turn the knobs, read the metrics, export the code.",
    ),
    (
        "views/compare.py",
        "Compare & auto-select",
        ":material/leaderboard:",
        "Tune every filter on your data and rank them by accuracy, lag and smoothness.",
    ),
    (
        "views/kalman_lab.py",
        "Kalman lab",
        ":material/science:",
        "Step through predict and update, then fuse an IMU and track a target in 2-D.",
    ),
    (
        "views/guide.py",
        "Which filter?",
        ":material/alt_route:",
        "Answer five questions about your signal and get a short list of filters to try.",
    ),
]
for col, (page, label, icon, text) in zip(cols, links):
    with col:
        st.page_link(page, label=label, icon=icon)
        st.caption(text)

st.divider()
st.subheader("The filters")
rows = []
for spec in fh.REGISTRY.values():
    f = spec.create()
    rows.append(
        {
            "Filter": spec.name,
            "Family": spec.category,
            "What it does": spec.summary,
            "Reach for it when": spec.when,
            "Real-time": "yes" if f.causal else "offline option",
        }
    )
rows.append(
    {
        "Filter": "Extended / Unscented Kalman",
        "Family": "Kalman",
        "What it does": "Kalman filtering through non-linear models.",
        "Reach for it when": "Non-linear motion or sensors (see Kalman lab).",
        "Real-time": "yes",
    }
)
rows.append(
    {
        "Filter": "Complementary filter",
        "Family": "Sensor fusion",
        "What it does": "Blends a drifting fast sensor with a noisy slow one.",
        "Reach for it when": "IMU tilt from gyro + accelerometer (see Kalman lab).",
        "Real-time": "yes",
    }
)
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

st.subheader("Use it from Python")
st.code(
    """import filterha as fh

t, z, truth, _ = fh.load_scenario("robot")          # or your own numpy array
kf = fh.create("kalman", model="velocity", q=0.05, r=0.25)
res = kf.run(z, dt=0.1)                              # res.estimate, res.extras["std"], ...
print(fh.evaluate(res, z, truth))

ranking = fh.auto_select(z, truth, dt=0.1)           # tune and rank every filter
print(ranking[0].label, ranking[0].params)""",
    language="python",
)
