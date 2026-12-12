import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import theme as th
from ui.widgets import d, param_controls

import filterha as fh
from filterha.analysis import cutoff_frequency, frequency_response, group_delay, impulse_response, poles_zeros, step_response

th.header(
    "Frequency response",
    "Every linear filter is a frequency-dependent gain plus a delay. Compare what each one passes, "
    "what it blocks, and how much it delays the signal.",
)

lti = [k for k, s in fh.REGISTRY.items() if s.lti]
c1, c2 = st.columns([0.7, 0.3])
keys = c1.multiselect(
    "Filters", lti, key=d("p_fr_keys", ["sma", "ema", "iir"]), format_func=lambda k: fh.REGISTRY[k].name, max_selections=6
)
fs = c2.number_input("Sample rate (Hz)", 0.01, 1e6, step=1.0, key=d("p_fr_fs", 10.0))
dt = 1.0 / fs
if not keys:
    st.info("Pick one or more filters to compare their responses.")
    st.stop()

filters = []
with st.expander("Filter parameters", expanded=False):
    cols = st.columns(min(len(keys), 3))
    for i, k in enumerate(keys):
        with cols[i % len(cols)]:
            st.markdown(f"**{fh.REGISTRY[k].name}**")
            params = param_controls(fh.REGISTRY[k], "fr")
            filters.append((k, fh.create(k, **params)))

log_x = st.toggle("Logarithmic frequency axis", key=d("p_fr_logx", True))

mag_fig, ph_fig, gd_fig = go.Figure(), go.Figure(), go.Figure()
rows = []
for i, (k, f) in enumerate(filters):
    color = th.SERIES[i % 8]
    name = fh.REGISTRY[k].name
    fr = frequency_response(f, dt, 2048)
    if fr is None:
        continue
    fq, H = fr
    fq, H = fq[1:], H[1:]
    mag = 20 * np.log10(np.maximum(np.abs(H), 1e-12))
    mag_fig.add_trace(go.Scatter(x=fq, y=mag, name=name, line=dict(color=color, width=2.2)))
    ph_fig.add_trace(go.Scatter(x=fq, y=np.rad2deg(np.unwrap(np.angle(H))), name=name, line=dict(color=color, width=2)))
    g = group_delay(f, dt, 2048)
    if g is not None:
        gd_fig.add_trace(go.Scatter(x=g[0][1:], y=g[1][1:] * dt, name=name, line=dict(color=color, width=2)))
    fc = cutoff_frequency(f, dt)
    gd0 = g[1][1] * dt if g is not None else 0.0
    rows.append(
        {
            "Filter": name,
            "−3 dB cutoff (Hz)": fc,
            "Delay at DC (s)": gd0,
            "Gain at Nyquist (dB)": float(mag[-1]),
            "Causal": "yes" if f.causal else "no (zero-phase)",
        }
    )

mag_fig.add_hline(y=-3, line=dict(color=th.SAMPLE, dash="dot"), annotation_text="−3 dB", annotation_position="bottom left")
for fig, ytitle, h in ((mag_fig, "gain (dB)", 420), (ph_fig, "phase (°)", 320), (gd_fig, "group delay (s)", 320)):
    th.style(fig, h)
    fig.update_layout(xaxis_title="frequency (Hz)", yaxis_title=ytitle)
    if log_x:
        fig.update_xaxes(type="log")
mag_fig.update_yaxes(range=[-80, 6])

st.markdown("#### Magnitude")
th.plot(mag_fig)
st.dataframe(
    pd.DataFrame(rows),
    hide_index=True,
    width="stretch",
    column_config={
        "−3 dB cutoff (Hz)": st.column_config.NumberColumn(format="%.4g"),
        "Delay at DC (s)": st.column_config.NumberColumn(format="%.4g"),
        "Gain at Nyquist (dB)": st.column_config.NumberColumn(format="%.1f"),
    },
)

tabs = st.tabs(["Phase", "Group delay", "Impulse & step", "Poles & zeros"])
with tabs[0]:
    th.plot(ph_fig)
    st.caption("A straight line (linear phase) delays every frequency by the same amount, so the waveform shape is preserved.")
with tabs[1]:
    th.plot(gd_fig)
    st.caption(
        "Group delay is the lag of a narrow-band component at each frequency: the lag you see on slowly varying signals is the value at 0 Hz."
    )
with tabs[2]:
    a, b = st.columns(2)
    fi, fsr = go.Figure(), go.Figure()
    n_imp = int(st.slider("Samples", 10, 400, 60, key="fr_nimp"))
    for i, (k, f) in enumerate(filters):
        color = th.SERIES[i % 8]
        ti, yi = impulse_response(f, n_imp, dt)
        fi.add_trace(go.Scatter(x=ti, y=yi, name=fh.REGISTRY[k].name, mode="lines+markers", marker=dict(size=4), line=dict(color=color)))
        ts, ys = step_response(f, n_imp, dt, pre=5)
        fsr.add_trace(go.Scatter(x=ts, y=ys, name=fh.REGISTRY[k].name, line=dict(color=color, width=2)))
    for fig, title in ((fi, "impulse response"), (fsr, "step response")):
        th.style(fig, 360)
        fig.update_layout(xaxis_title="time (s)", yaxis_title=title)
    with a:
        th.plot(fi)
    with b:
        th.plot(fsr)
with tabs[3]:
    fig = go.Figure()
    ang = np.linspace(0, 2 * np.pi, 400)
    fig.add_trace(
        go.Scatter(x=np.cos(ang), y=np.sin(ang), mode="lines", line=dict(color=th.GRID, width=1.5), name="unit circle", hoverinfo="skip")
    )
    for i, (k, f) in enumerate(filters):
        pz = poles_zeros(f, dt)
        if pz is None:
            continue
        z, p = pz
        color = th.SERIES[i % 8]
        fig.add_trace(
            go.Scatter(
                x=z.real,
                y=z.imag,
                mode="markers",
                name=f"{fh.REGISTRY[k].name} zeros",
                marker=dict(symbol="circle-open", size=11, color=color, line=dict(width=2)),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=p.real, y=p.imag, mode="markers", name=f"{fh.REGISTRY[k].name} poles", marker=dict(symbol="x", size=11, color=color)
            )
        )
    th.style(fig, 560)
    fig.update_layout(xaxis_title="real", yaxis_title="imaginary", hovermode="closest")
    fig.update_xaxes(range=[-1.6, 1.6])
    fig.update_yaxes(range=[-1.3, 1.3], scaleanchor="x", scaleratio=1)
    th.plot(fig)
    st.caption(
        "A causal filter is stable when all its poles (×) are inside the unit circle. "
        "Poles close to the circle mean long memory: heavy smoothing and long delay."
    )
