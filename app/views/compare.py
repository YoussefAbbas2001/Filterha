import hashlib

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ui import theme as th
from ui.data import dataset_sidebar, dataset_summary
from ui.widgets import d, fmt, set_params, signal_figure

import filterha as fh
from filterha.tuning import OBJECTIVES

ds = dataset_sidebar()
th.header(
    "Compare & auto-select",
    "Every candidate filter is tuned on your data with the same budget, then ranked. "
    "The winner is the filter that best fits this signal, not the one with the best defaults.",
)
dataset_summary(ds)

all_keys = list(fh.REGISTRY)
with st.container(border=True):
    c1, c2, c3 = st.columns([0.5, 0.25, 0.25])
    cands = c1.multiselect("Candidates", all_keys, key=d("p_cmp_keys", all_keys), format_func=lambda k: fh.REGISTRY[k].name)
    objs = OBJECTIVES if ds.has_truth else {"prediction": OBJECTIVES["prediction"]}
    if st.session_state.get("p_cmp_obj") not in objs:
        st.session_state["p_cmp_obj"] = next(iter(objs))
    obj = c2.selectbox("Rank by", list(objs), format_func=objs.get, key="p_cmp_obj")
    lam = c3.slider(
        "Smoothness weight λ",
        0.0,
        5.0,
        step=0.1,
        key=d("p_cmp_lam", 0.0),
        help="Adds λ × roughness ratio to the score. Use it when a jittery output is unacceptable.",
    )
    c4, c5, c6, c7 = st.columns([0.25, 0.25, 0.25, 0.25])
    budget = c4.slider("Evaluations per filter", 10, 150, step=5, key=d("p_cmp_budget", 40))
    rt = c5.toggle("Real-time filters only", key=d("p_cmp_rt", False), help="Exclude centred windows, zero-phase and smoothers.")
    period = c6.number_input("Season length (Holt-Winters)", 2, 10000, key=d("p_cmp_period", 24))
    go_btn = c7.button("Tune and rank", type="primary", width="stretch")

sig = hashlib.md5(np.nan_to_num(ds.z).tobytes() + str((ds.dt, sorted(cands), obj, lam, budget, rt, period)).encode()).hexdigest()
store = st.session_state.setdefault("cmp_results", {})

if (go_btn or (sig not in store and len(ds.z) <= 5000)) and cands:
    bar = st.progress(0.0, text="Tuning...")

    def prog(name, i, n):
        bar.progress(min(i / max(n, 1), 1.0), text=f"Tuning {name}")

    ranked = fh.auto_select(
        ds.z, ds.truth, ds.dt, cands, obj, lam, budget, rt, fixed={"holt_winters": {"period": int(period)}}, progress=prog
    )
    bar.empty()
    store.clear()
    store[sig] = ranked

ranked = store.get(sig)
if not ranked:
    st.info("Choose candidates and press **Tune and rank** to compare them on this dataset.", icon=":material/leaderboard:")
    st.stop()

best = ranked[0]
st.success(
    f"**{best.label}** fits this data best.  "
    + (f"RMSE {fmt(best.metrics['rmse'])}, " if ds.has_truth else "")
    + f"lag {best.metrics['lag']} samples, output {1 / max(best.metrics['smoothness'], 1e-9):,.0f}× smoother than the raw data.",
    icon=":material/emoji_events:",
)

rows = []
for i, r in enumerate(ranked, 1):
    m = r.metrics
    p = {
        k: (f"{v:.3g}" if isinstance(v, float) else v)
        for k, v in r.params.items()
        if any(ps.name == k and ps.tunable and ps.kind in ("float", "int") for ps in fh.REGISTRY[r.key].params)
    }
    rows.append(
        {
            "#": i,
            "Filter": r.label,
            "Score": r.score,
            "RMSE": m.get("rmse", np.nan),
            "Noise cut (dB)": m.get("noise_reduction_db", np.nan),
            "Pred. RMSE": m["pred_rmse"],
            "Lag": m["lag"],
            "Roughness": m["smoothness"],
            "µs/sample": m["us_per_sample"],
            "Real-time": "yes" if r.causal else "no",
            "Tuned parameters": ", ".join(f"{k}={v}" for k, v in p.items()),
        }
    )
df = pd.DataFrame(rows)
if not ds.has_truth:
    df = df.drop(columns=["RMSE", "Noise cut (dB)"])
st.dataframe(
    df,
    hide_index=True,
    width="stretch",
    column_config={
        "Score": st.column_config.ProgressColumn(
            "Score (lower is better)", format="%.3f", min_value=0.0, max_value=float(np.nanmax(df["Score"].replace(np.inf, np.nan))) or 1.0
        ),
        "RMSE": st.column_config.NumberColumn(format="%.4g"),
        "Noise cut (dB)": st.column_config.NumberColumn(format="%.1f"),
        "Pred. RMSE": st.column_config.NumberColumn(format="%.4g"),
        "Roughness": st.column_config.NumberColumn(format="%.3f"),
        "µs/sample": st.column_config.NumberColumn(format="%.2f"),
    },
)

left, right = st.columns([0.62, 0.38], gap="large")
with left:
    top_n = st.slider("Overlay the top", 1, min(6, len(ranked)), min(3, len(ranked)), key="cmp_topn")
    results = [(r.label, r.result, th.SERIES[i % 8]) for i, r in enumerate(ranked[:top_n])]
    fig = signal_figure(ds.t, ds.z, ds.truth, results, show_band=False, residual=True, height=520, y_unit=ds.y_unit, t_unit=ds.t_unit)
    th.plot(fig)
with right:
    st.markdown("**Accuracy against smoothness**")
    xs = [r.metrics["smoothness"] for r in ranked]
    ys = [r.metrics["rmse"] if ds.has_truth else r.metrics["pred_rmse"] for r in ranked]
    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=[r.label.split(" (")[0] for r in ranked],
            textposition="top center",
            marker=dict(size=11, color=[th.COBALT if r.causal else th.AMBER for r in ranked], line=dict(color="white", width=1)),
            textfont=dict(size=10),
        )
    )
    th.style(fig, 470, legend=False)
    fig.update_layout(hovermode="closest", xaxis_title="roughness ratio (smoother ←)", yaxis_title="RMSE" if ds.has_truth else "pred. RMSE")
    fig.update_xaxes(type="log")
    th.plot(fig)
    st.caption("Blue: real-time capable. Amber: offline only. The best filters sit in the bottom-left corner.")

st.markdown("**Take one into the playground**")
c1, c2 = st.columns([0.6, 0.4])
pick = c1.selectbox("Filter", range(len(ranked)), format_func=lambda i: ranked[i].label, label_visibility="collapsed")
if c2.button("Open with tuned parameters", width="stretch"):
    r = ranked[pick]
    st.session_state["p_pg_filter"] = r.key
    set_params("pg", fh.REGISTRY[r.key], r.params)
    st.switch_page("views/playground.py")
