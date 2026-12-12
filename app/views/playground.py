import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from ui import theme as th
from ui.data import dataset_sidebar, dataset_summary
from ui.widgets import code_snippet, d, metric_row, param_controls, set_params, signal_figure

import filterha as fh
from filterha.analysis import step_response
from filterha.metrics import evaluate
from filterha.tuning import OBJECTIVES

ds = dataset_sidebar()
th.header("Playground", "Pick a filter, turn its knobs and watch the estimate, the error and the metrics update live.")
dataset_summary(ds)

keys = list(fh.REGISTRY)
st.session_state.setdefault("p_pg_filter", ds.suggested[0] if ds.suggested else "kalman")

# apply parameters produced by "Auto-tune" on the previous run (before widgets render)
pending = st.session_state.pop("pg_pending", None)
if pending:
    set_params("pg", fh.REGISTRY[pending["key"]], pending["params"])

ctrl, main = st.columns([0.27, 0.73], gap="large")
with ctrl:
    key = st.selectbox(
        "Filter",
        keys,
        key="p_pg_filter",
        format_func=lambda k: f"{fh.REGISTRY[k].name}  ({fh.REGISTRY[k].category})",
    )
    spec = fh.REGISTRY[key]
    if ds.suggested:
        th.chips([fh.REGISTRY[k].name for k in ds.suggested if k in fh.REGISTRY], on=[spec.name])
        st.caption("Suggested for this dataset")
    st.markdown(f"<p style='color:#4A5672;font-size:.92rem;margin:.3rem 0 .6rem'>{spec.summary}</p>", unsafe_allow_html=True)
    params = param_controls(spec, "pg", n=len(ds.z))
    if key == "kalman":
        r_est = fh.estimate_noise_std(ds.z) ** 2
        st.caption(f"Noise variance estimated from the data: R ≈ {r_est:.3g}")

    with st.expander("Auto-tune", expanded=False):
        objs = dict(OBJECTIVES)
        if not ds.has_truth:
            objs = {"prediction": OBJECTIVES["prediction"]}
        obj = st.selectbox("Optimise", list(objs), format_func=objs.get, key="p_pg_obj")
        lam = st.slider(
            "Smoothness weight λ",
            0.0,
            5.0,
            step=0.1,
            key=d("p_pg_lam", 0.0),
            help="0 = accuracy only. Larger values prefer smoother outputs.",
        )
        budget = st.slider("Evaluations", 20, 300, step=10, key=d("p_pg_budget", 80))
        if st.button("Tune this filter", type="primary", width="stretch"):
            fixed = {p.name: params[p.name] for p in spec.params if not (p.tunable and p.kind in ("float", "int"))}
            with st.spinner("Searching parameters..."):
                tr = fh.tune(key, ds.z, ds.truth, ds.dt, obj, fixed=fixed, smooth_weight=lam, budget=budget)
            st.session_state["pg_pending"] = {"key": key, "params": tr.params}
            st.session_state["pg_last_tune"] = f"{tr.n_evals} evaluations in {tr.elapsed_s:.2f} s, score {tr.score:.3f}"
            st.rerun()
        if "pg_last_tune" in st.session_state:
            st.caption("Last tune: " + st.session_state["pg_last_tune"])

    c1, c2 = st.columns(2)
    if c1.button("Defaults", width="stretch"):
        st.session_state["pg_pending"] = {"key": key, "params": spec.defaults()}
        st.rerun()
    if c2.button("Theory", width="stretch"):
        st.session_state["p_doc"] = spec.doc
        st.switch_page("views/docs.py")
    show_pred = st.toggle("Show one-step prediction", key=d("p_pg_pred", False))
    show_band = st.toggle("Show ±2σ band (Kalman)", key=d("p_pg_band", True))


@st.cache_data(show_spinner=False, max_entries=64)
def run_filter(key, params_items, z, dt):
    f = fh.create(key, **dict(params_items))
    return f.run(z, dt), f.causal


res, causal = run_filter(key, tuple(sorted(params.items())), ds.z, ds.dt)
m = evaluate(res, ds.z, ds.truth, ds.dt)

with main:
    fig = signal_figure(
        ds.t,
        ds.z,
        ds.truth,
        [(spec.name, res, th.COBALT)],
        show_pred,
        show_band,
        residual=True,
        height=540,
        y_unit=ds.y_unit,
        t_unit=ds.t_unit,
    )
    th.plot(fig)
    metric_row(m, ds.has_truth)
    if not causal:
        st.info(
            "This configuration looks into the future (centred window or forward-backward pass). "
            "Great for offline analysis, impossible in a real-time loop.",
            icon=":material/history:",
        )

tabs = st.tabs(["Internals", "Step response", "Export"])
with tabs[0]:
    ex = {k: v for k, v in res.extras.items() if len(np.atleast_1d(v)) == len(ds.z)}
    if not ex:
        st.caption("This filter has no internal states beyond its output.")
    else:
        labels = {
            "velocity": "Estimated rate (units/s)",
            "acceleration": "Estimated acceleration",
            "std": "Estimate σ",
            "gain": "Kalman gain K (position)",
            "innovation": "Innovation z − Hx⁻",
            "nis": "NIS (normalised innovation²)",
            "cutoff_hz": "Adaptive cutoff (Hz)",
            "residual": "Residual",
            "level": "Level",
            "season": "Seasonal component",
        }
        names = list(ex)
        fig = make_subplots(
            rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.04, subplot_titles=[labels.get(n, n) for n in names]
        )
        for i, n in enumerate(names, 1):
            fig.add_trace(go.Scattergl(x=ds.t, y=ex[n], mode="lines", line=dict(color=th.SERIES[(i - 1) % 8], width=1.6), name=n), i, 1)
            if n == "nis":
                fig.add_hline(
                    y=3.84,
                    line=dict(color=th.BAD, dash="dot"),
                    row=i,
                    col=1,
                    annotation_text="95% χ² bound",
                    annotation_position="top left",
                )
        th.style(fig, 170 * len(names) + 60, legend=False)
        th.plot(fig)
        if "nis" in ex:
            mean_nis = np.nanmean(ex["nis"][len(ex["nis"]) // 10 :])
            st.caption(
                f"Mean NIS = {mean_nis:.2f}. A consistent filter averages about 1; much larger means "
                "q or R is too small (over-confident), much smaller means they are too large."
            )

with tabs[1]:
    f = fh.create(key, **params)
    ts, ys = step_response(f, n=int(min(len(ds.z), 400)), dt=ds.dt)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ts, y=(ts >= 0).astype(float), name="Input step", line=dict(color=th.SAMPLE, dash="dash", shape="hv")))
    fig.add_trace(go.Scatter(x=ts, y=ys, name=spec.name, line=dict(color=th.COBALT, width=2.4)))
    th.style(fig, 340)
    fig.update_layout(xaxis_title=f"time ({ds.t_unit})", yaxis_title="output")
    th.plot(fig)
    post = ys[ts >= 0]
    rise = np.argmax(post >= 0.9) * ds.dt if (post >= 0.9).any() else np.nan
    over = max(post.max() - 1, 0) * 100
    c1, c2 = st.columns(2)
    c1.metric("Time to reach 90%", f"{rise:.3g} {ds.t_unit}")
    c2.metric("Overshoot", f"{over:.1f}%")

with tabs[2]:
    df = pd.DataFrame({"t": ds.t, "measurement": ds.z, "estimate": res.estimate})
    if ds.truth is not None:
        df["truth"] = ds.truth
    if res.prediction is not None:
        df["prediction"] = res.prediction
    for k, v in res.extras.items():
        if len(np.atleast_1d(v)) == len(ds.z):
            df[k] = v
    st.download_button("Download results (CSV)", df.to_csv(index=False).encode(), "filterha_results.csv", "text/csv")
    st.markdown("Reproduce this exact filter in your own code:")
    st.code(code_snippet(spec, params, ds.dt), language="python")
