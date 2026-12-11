import numpy as np
import plotly.graph_objects as go
import streamlit as st
from ui import theme as th
from ui.data import dataset_sidebar, dataset_summary
from ui.widgets import d, fmt, set_params, signal_figure

import filterha as fh
from filterha.metrics import evaluate
from filterha.tuning import OBJECTIVES

ds = dataset_sidebar()
th.header(
    "Tuner",
    "Search one filter's parameters automatically and see the whole error landscape, "
    "so you know how sensitive the result is, not just where the minimum sits.",
)
dataset_summary(ds)

tunable_keys = [k for k, s in fh.REGISTRY.items() if s.tunable()]
c1, c2, c3, c4 = st.columns([0.3, 0.26, 0.22, 0.22])
key = c1.selectbox("Filter", tunable_keys, key=d("p_tn_filter", "gh"), format_func=lambda k: fh.REGISTRY[k].name)
spec = fh.REGISTRY[key]
objs = OBJECTIVES if ds.has_truth else {"prediction": OBJECTIVES["prediction"]}
if st.session_state.get("p_tn_obj") not in objs:
    st.session_state["p_tn_obj"] = next(iter(objs))
obj = c2.selectbox("Objective", list(objs), format_func=objs.get, key="p_tn_obj")
lam = c3.slider("Smoothness weight λ", 0.0, 5.0, step=0.1, key=d("p_tn_lam", 0.0))
budget = c4.slider("Evaluations", 20, 400, step=10, key=d("p_tn_budget", 100))

fixed = {}
extra = [p for p in spec.params if not (p.tunable and p.kind in ("float", "int"))]
if extra:
    cols = st.columns(len(extra))
    for col, p in zip(cols, extra):
        k = f"p_tn_{key}_{p.name}"
        st.session_state.setdefault(k, p.default)
        if p.kind == "choice":
            fixed[p.name] = col.selectbox(p.label, list(p.choices), format_func=p.choices.get, key=k)
        elif p.kind == "bool":
            fixed[p.name] = col.toggle(p.label, key=k)
        elif p.kind == "int":
            fixed[p.name] = int(col.number_input(p.label, int(p.low), int(p.high), key=k))
        else:
            fixed[p.name] = col.number_input(p.label, float(p.low), float(p.high), key=k)
if key == "kalman":
    st.caption(
        "Only the ratio q / R changes the estimate, so R is fixed to the sensor variance estimated "
        f"from the data (≈ {fh.estimate_noise_std(ds.z) ** 2:.3g}) and q is tuned."
    )


@st.cache_data(show_spinner=False, max_entries=16)
def do_tune(key, z, truth, dt, obj, fixed_items, lam, budget):
    return fh.tune(key, z, truth, dt, obj, fixed=dict(fixed_items), smooth_weight=lam, budget=budget)


@st.cache_data(show_spinner=False, max_entries=16)
def do_map(key, z, truth, dt, p1, p2, params_items, n, obj, lam):
    return fh.sensitivity_map(key, z, truth, dt, p1, p2, dict(params_items), n, obj, lam)


with st.spinner("Tuning..."):
    tr = do_tune(key, ds.z, ds.truth, ds.dt, obj, tuple(sorted(fixed.items())), lam, budget)

default_res = spec.create(**{**spec.defaults(), **fixed}).run(ds.z, ds.dt)
m0 = evaluate(default_res, ds.z, ds.truth, ds.dt)
m1 = tr.metrics
main_metric = "rmse" if ds.has_truth else "pred_rmse"

st.markdown("### Result")
cols = st.columns([0.4, 0.2, 0.2, 0.2])
with cols[0]:
    tun_names = [p.name for p in spec.tunable()]
    lines = [f"`{k}` = **{v:.4g}**" if isinstance(v, float) else f"`{k}` = **{v}**" for k, v in tr.params.items() if k in tun_names]
    st.markdown("  \n".join(lines))
    st.caption(f"{tr.n_evals} evaluations in {tr.elapsed_s:.2f} s")
delta = (m1[main_metric] / m0[main_metric] - 1) * 100 if m0[main_metric] else 0
cols[1].metric("RMSE" if ds.has_truth else "Pred. RMSE", fmt(m1[main_metric]), f"{delta:.0f}% vs defaults", delta_color="inverse")
cols[2].metric("Lag (samples)", m1["lag"], f"{m1['lag'] - m0['lag']:+d} vs defaults", delta_color="inverse")
cols[3].metric("Roughness", f"{fmt(m1['smoothness'], 2)}×")
if st.button("Open in playground with these parameters", type="primary"):
    st.session_state["p_pg_filter"] = key
    set_params("pg", spec, tr.params)
    st.switch_page("views/playground.py")

tabs = st.tabs(["Before / after", "Error landscape", "Search history"])
with tabs[0]:
    fig = signal_figure(
        ds.t,
        ds.z,
        ds.truth,
        [("Defaults", default_res, th.AMBER), ("Tuned", tr.result, th.COBALT)],
        show_band=False,
        residual=True,
        height=500,
        y_unit=ds.y_unit,
        t_unit=ds.t_unit,
    )
    th.plot(fig)

with tabs[1]:
    names = [p.name for p in spec.tunable()]
    labels = {p.name: p.label for p in spec.params}
    cc = st.columns(3)
    p1 = cc[0].selectbox("Horizontal axis", names, key=f"tn_p1_{key}", format_func=labels.get)
    rest = [n for n in names if n != p1]
    p2 = cc[1].selectbox("Vertical axis", rest, key=f"tn_p2_{key}", format_func=labels.get) if rest else None
    res_n = cc[2].select_slider("Grid resolution", [11, 15, 21, 31], 21, key="tn_res")
    with st.spinner("Scanning the grid..."):
        v1, v2, S = do_map(key, ds.z, ds.truth, ds.dt, p1, p2, tuple(sorted(tr.params.items())), res_n, obj, lam)
    log1 = next(p for p in spec.params if p.name == p1).log
    if v2 is None:
        fig = go.Figure(go.Scatter(x=v1, y=S, mode="lines+markers", line=dict(color=th.COBALT)))
        fig.add_vline(x=tr.params[p1], line=dict(color=th.AMBER, dash="dash"), annotation_text="tuned")
        th.style(fig, 420, legend=False)
        fig.update_layout(xaxis_title=labels[p1], yaxis_title="score (lower is better)")
        if log1:
            fig.update_xaxes(type="log")
    else:
        log2 = next(p for p in spec.params if p.name == p2).log
        Z = np.log10(np.clip(S, 1e-9, None))
        fig = go.Figure(
            go.Contour(
                x=v1,
                y=v2,
                z=Z,
                colorscale="Blues_r",
                contours=dict(coloring="heatmap", showlabels=False),
                colorbar=dict(title="log₁₀ score"),
                hovertemplate=f"{p1}=%{{x:.4g}}<br>{p2}=%{{y:.4g}}<br>log score=%{{z:.3f}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[tr.params[p1]],
                y=[tr.params[p2]],
                mode="markers",
                name="tuned",
                marker=dict(symbol="star", size=18, color=th.AMBER, line=dict(color="white", width=1.5)),
            )
        )
        th.style(fig, 520)
        fig.update_layout(xaxis_title=labels[p1], yaxis_title=labels[p2], hovermode="closest")
        if log1:
            fig.update_xaxes(type="log")
        if log2:
            fig.update_yaxes(type="log")
    th.plot(fig)
    st.caption(
        "Other parameters are held at their tuned values. A wide, flat valley means the filter is forgiving; "
        "a narrow one means small changes in the data may need re-tuning."
    )

with tabs[2]:
    scores = np.array([s for _, s in tr.history])
    best_so_far = np.minimum.accumulate(np.where(np.isfinite(scores), scores, np.inf))
    fig = go.Figure()
    fig.add_trace(go.Scatter(y=scores, mode="markers", name="evaluated", marker=dict(color=th.SAMPLE, size=6)))
    fig.add_trace(go.Scatter(y=best_so_far, mode="lines", name="best so far", line=dict(color=th.COBALT, width=2.5, shape="hv")))
    n_sobol = min(max(budget // 2, 4), 64)
    fig.add_vrect(
        x0=0,
        x1=n_sobol,
        fillcolor="#EDF1F7",
        opacity=0.6,
        line_width=0,
        annotation_text="Sobol exploration",
        annotation_position="top left",
    )
    th.style(fig, 400)
    fig.update_layout(xaxis_title="evaluation", yaxis_title="score", hovermode="closest")
    fig.update_yaxes(type="log")
    th.plot(fig)
    st.caption(
        "The tuner first spreads points evenly over the parameter box (scrambled Sobol sequence), "
        "then polishes the best one with a bounded Nelder-Mead simplex."
    )
