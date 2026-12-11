"""Reusable controls and charts."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from filterha.base import FilterResult, RecursiveFilter
from filterha.registry import FilterSpec

from . import theme as th


def d(key: str, default):
    """Give a persistent widget its default without passing ``value=``."""
    st.session_state.setdefault(key, default)
    return key


def log_grid(lo, hi, per_decade=24):
    n = int(np.ceil(np.log10(hi / lo) * per_decade)) + 1
    g = np.geomspace(lo, hi, n)
    return [float(f"{v:.4g}") for v in g]


def pkey(prefix: str, spec: FilterSpec, name: str) -> str:
    return f"p_{prefix}_{spec.key}_{name}"


def set_params(prefix: str, spec: FilterSpec, params: dict):
    """Write parameter values into widget state (call from a callback)."""
    for p in spec.params:
        if p.name in params:
            v = params[p.name]
            if p.kind == "int":
                v = int(v)
            elif p.kind == "float":
                v = float(f"{float(v):.4g}")
            st.session_state[pkey(prefix, spec, p.name)] = v


def param_controls(spec: FilterSpec, prefix: str, container=None, n: int | None = None) -> dict:
    """Render one widget per parameter and return the chosen values."""
    c = container or st
    out = {}
    for p in spec.params:
        key = pkey(prefix, spec, p.name)
        st.session_state.setdefault(key, p.default)
        if p.kind == "bool":
            out[p.name] = c.toggle(p.label, key=key, help=p.help or None)
        elif p.kind == "choice":
            opts = list(p.choices)
            if st.session_state[key] not in opts:
                st.session_state[key] = p.default
            out[p.name] = c.selectbox(p.label, opts, format_func=p.choices.get, key=key, help=p.help or None)
        elif p.kind == "int":
            hi = int(p.high)
            if n and p.name in ("window", "period"):
                hi = max(int(p.low) + 1, min(hi, n // 2))
            st.session_state[key] = int(np.clip(st.session_state[key], p.low, hi))
            out[p.name] = c.slider(p.label, int(p.low), hi, step=int(p.step or 1), key=key, help=p.help or None)
        elif p.log:
            grid = log_grid(p.low, p.high)
            cur = float(st.session_state[key])
            opts = sorted(set(grid) | {cur})
            out[p.name] = c.select_slider(p.label, opts, key=key, format_func=lambda v: f"{v:.4g}", help=p.help or None)
        else:
            st.session_state[key] = float(np.clip(st.session_state[key], p.low, p.high))
            out[p.name] = c.slider(p.label, float(p.low), float(p.high), step=float(p.step or 0.01), key=key, help=p.help or None)
    return out


def signal_figure(
    t,
    z,
    truth=None,
    results=(),  # [(label, FilterResult, color)]
    show_pred=False,
    show_band=True,
    residual=True,
    height=520,
    y_unit="",
    t_unit="s",
):
    rows = 2 if residual else 1
    fig = make_subplots(
        rows=rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26] if residual else [1.0],
    )
    fig.add_trace(
        go.Scattergl(x=t, y=z, mode="markers", name="Measured", marker=dict(size=4, color=th.SAMPLE, opacity=0.55)),
        1,
        1,
    )
    if truth is not None:
        fig.add_trace(go.Scattergl(x=t, y=truth, mode="lines", name="Truth", line=dict(color=th.TRUTH, width=1.6, dash="dash")), 1, 1)
    for label, res, color in results:
        if show_band and "std" in res.extras:
            s = res.extras["std"]
            fig.add_trace(
                go.Scatter(
                    x=np.r_[t, t[::-1]],
                    y=np.r_[res.estimate + 2 * s, (res.estimate - 2 * s)[::-1]],
                    fill="toself",
                    fillcolor="rgba(43,89,195,0.13)",
                    line=dict(width=0),
                    name="±2σ",
                    hoverinfo="skip",
                ),
                1,
                1,
            )
        fig.add_trace(go.Scattergl(x=t, y=res.estimate, mode="lines", name=label, line=dict(color=color, width=2.4)), 1, 1)
        if show_pred and res.prediction is not None:
            fig.add_trace(
                go.Scattergl(
                    x=t, y=res.prediction, mode="lines", name=f"{label} · prediction", line=dict(color=th.AMBER, width=1.3, dash="dot")
                ),
                1,
                1,
            )
        if residual:
            ref = truth if truth is not None else z
            err = res.estimate - ref
            fig.add_trace(
                go.Scattergl(x=t, y=err, mode="lines", name=f"error ({label})", showlegend=False, line=dict(color=color, width=1.2)), 2, 1
            )
    if residual:
        fig.update_yaxes(title_text="error vs truth" if truth is not None else "estimate − data", row=2, col=1)
    fig.update_yaxes(title_text=y_unit or "value", row=1, col=1)
    fig.update_xaxes(title_text=f"time ({t_unit})", row=rows, col=1)
    return th.style(fig, height)


def fmt(v, digits=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    if isinstance(v, (int, np.integer)):
        return f"{v}"
    return f"{v:.{digits}g}"


def metric_row(m: dict, has_truth: bool):
    cols = st.columns(5)
    if has_truth:
        cols[0].metric("RMSE", fmt(m["rmse"]), help="Root-mean-square error against the ground truth. Lower is better.")
        cols[1].metric(
            "Noise cut", f"{fmt(m['noise_reduction_db'], 3)} dB", help="10·log10(raw error power / filtered error power). Higher is better."
        )
    else:
        cols[0].metric("Pred. RMSE", fmt(m["pred_rmse"]), help="One-step-ahead prediction error. Needs no ground truth.")
        cols[1].metric("Residual σ", fmt(m["residual_std"]), help="Std of data minus estimate.")
    cols[2].metric("Lag", f"{m['lag']}", help="Delay, in samples, that best aligns the estimate with the reference.")
    cols[3].metric(
        "Roughness", f"{fmt(m['smoothness'], 2)}×", help="Roughness of the output relative to the raw data. 0.1× = ten times smoother."
    )
    cols[4].metric("µs / sample", fmt(m["us_per_sample"], 2), help="Compute time per sample on this machine.")


def code_snippet(spec: FilterSpec, params: dict, dt: float) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in params.items())
    cls = spec.cls.__name__
    code = f"""import numpy as np
import filterha as fh

z = np.loadtxt("measurements.csv", delimiter=",")   # 1-D array of samples
filt = fh.{cls}({args})
res = filt.run(z, dt={dt!r})

estimate = res.estimate            # filtered signal
prediction = res.prediction        # one-step-ahead prediction (if any)
extras = res.extras                # {", ".join(sorted(_extras_names(spec))) or "—"}
"""
    if issubclass(spec.cls, RecursiveFilter):
        code += f"""
# Real-time use, one sample at a time:
filt.reset(z0=z[0])
for sample in sensor_stream():     # your loop
    x_hat = filt.update(sample, dt={dt!r})
"""
    return code


def _extras_names(spec):
    try:
        res: FilterResult = spec.create().run(np.linspace(0, 1, 60), 0.1)
        return list(res.extras)
    except Exception:  # noqa: BLE001
        return []
