"""Shared dataset picker shown in the sidebar of every working page."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import pandas as pd
import streamlit as st

from filterha.signals import NOISE_KINDS, SCENARIOS, SIGNALS, add_noise, make_signal


@dataclass
class Dataset:
    t: np.ndarray
    z: np.ndarray
    truth: np.ndarray | None
    dt: float
    name: str
    t_unit: str = "s"
    y_unit: str = ""
    story: str = ""
    suggested: tuple = ()

    @property
    def has_truth(self):
        return self.truth is not None


@st.cache_data(show_spinner=False)
def _scenario(key, seed, sigma_scale):
    sc = SCENARIOS[key]
    t, x = make_signal(sc.signal, sc.n, sc.dt, sc.amplitude, sc.freq, seed=seed)
    noise = dict(sc.noise)
    noise["sigma"] = noise.get("sigma", 0.3) * sigma_scale
    z = add_noise(x, seed=seed + 1, dt=sc.dt, **noise)
    return t, z, x


@st.cache_data(show_spinner=False)
def _custom(kind, n, dt, amp, freq, seed, noise_kind, sigma, outp, outs, drop, bias, drift, quant):
    t, x = make_signal(kind, n, dt, amp, freq, seed=seed)
    z = add_noise(
        x,
        sigma=sigma,
        kind=noise_kind,
        outlier_prob=outp,
        outlier_scale=outs,
        bias=bias,
        drift=drift,
        dropout_prob=drop,
        quantization=quant,
        seed=seed + 1,
        dt=dt,
    )
    return t, z, x


def _ss(key, default):
    st.session_state.setdefault(key, default)
    return key


def _ss_choice(key, options, default):
    if st.session_state.get(key) not in options:
        st.session_state[key] = default
    return key


def dataset_sidebar() -> Dataset:
    """Render the data-source controls in the sidebar and return the dataset."""
    sb = st.sidebar
    sb.markdown("### Data")
    src = sb.radio("Source", ["Scenario", "Build a signal", "Upload CSV"], key=_ss("p_src", "Scenario"), horizontal=False)

    if src == "Scenario":
        keys = list(SCENARIOS)
        key = sb.selectbox("Scenario", keys, format_func=lambda k: SCENARIOS[k].title, key=_ss("p_sc", "robot"))
        sc = SCENARIOS[key]
        sb.caption(sc.story)
        c1, c2 = sb.columns(2)
        seed = c1.number_input("Seed", 0, 9999, key=_ss("p_seed", 0))
        scale = c2.number_input("Noise ×", 0.0, 10.0, step=0.25, key=_ss("p_nscale", 1.0))
        t, z, x = _scenario(key, int(seed), float(scale))
        return Dataset(t, z, x, sc.dt, sc.title, sc.units[0], sc.units[1], sc.story, sc.suggested)

    if src == "Build a signal":
        kind = sb.selectbox("Signal", list(SIGNALS), format_func=SIGNALS.get, key=_ss("p_kind", "sine"))
        c1, c2 = sb.columns(2)
        n = c1.number_input("Samples", 20, 20000, step=100, key=_ss("p_n", 600))
        dt = c2.number_input("dt (s)", 0.0001, 100.0, step=0.01, format="%.4f", key=_ss("p_dt", 0.05))
        amp = c1.number_input("Amplitude", 0.0, 1e4, step=0.5, key=_ss("p_amp", 1.0))
        freq = c2.number_input("Freq (Hz)", 0.0, 1e3, step=0.05, key=_ss("p_freq", 0.3))
        sb.markdown("**Sensor noise**")
        nk = sb.selectbox("Noise type", list(NOISE_KINDS), format_func=NOISE_KINDS.get, key=_ss("p_nk", "gaussian"))
        sigma = sb.slider("Noise σ", 0.0, 3.0, step=0.01, key=_ss("p_sigma", 0.3))
        with sb.expander("Sensor imperfections"):
            outp = st.slider("Outlier probability", 0.0, 0.2, step=0.005, key=_ss("p_outp", 0.0))
            outs = st.slider("Outlier size (× σ)", 1.0, 30.0, key=_ss("p_outs", 10.0))
            drop = st.slider("Dropped samples", 0.0, 0.5, step=0.01, key=_ss("p_drop", 0.0))
            bias = st.number_input("Bias", -100.0, 100.0, step=0.1, key=_ss("p_bias", 0.0))
            drift = st.number_input("Drift (per s)", -10.0, 10.0, step=0.01, key=_ss("p_drift", 0.0))
            quant = st.number_input("Quantisation step", 0.0, 10.0, step=0.05, key=_ss("p_quant", 0.0))
        seed = sb.number_input("Seed", 0, 9999, key=_ss("p_seed2", 0))
        t, z, x = _custom(kind, int(n), float(dt), amp, freq, int(seed), nk, sigma, outp, outs, drop, bias, drift, quant)
        return Dataset(t, z, x, float(dt), SIGNALS[kind])

    # ---- upload
    up = sb.file_uploader("CSV file", type=["csv", "txt"], help="One column per signal. Optional time and ground-truth columns.")
    if up is not None:
        try:
            st.session_state["uploaded_df"] = pd.read_csv(io.BytesIO(up.getvalue()))
            st.session_state["uploaded_name"] = up.name
        except Exception as exc:  # noqa: BLE001
            sb.error(f"Could not read the file as CSV: {exc}")
    df = st.session_state.get("uploaded_df")
    if df is None:
        sb.info("Upload a CSV to filter your own data. Showing the robot scenario until then.")
        t, z, x = _scenario("robot", 0, 1.0)
        sc = SCENARIOS["robot"]
        return Dataset(t, z, x, sc.dt, sc.title, sc.units[0], sc.units[1], sc.story)
    num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not num:
        sb.error("The file has no numeric columns.")
        st.stop()
    time_like = [c for c in num if str(c).strip().lower() in ("t", "time", "timestamp", "sec", "seconds", "s", "time_s")]
    signal_cols = [c for c in num if c not in time_like] or num
    if st.session_state.get("_upload_cols") != list(df.columns):  # new file: reset sensible defaults
        st.session_state["_upload_cols"] = list(df.columns)
        st.session_state["p_col"] = signal_cols[0]
        st.session_state["p_tcol"] = time_like[0] if time_like else "(none)"
        st.session_state["p_gcol"] = "(none)"
    col = sb.selectbox("Measurement column", num, key=_ss_choice("p_col", num, signal_cols[0]))
    tcol = sb.selectbox("Time column", ["(none)"] + num, key=_ss_choice("p_tcol", ["(none)"] + num, "(none)"))
    gcol = sb.selectbox("Ground-truth column", ["(none)"] + num, key=_ss_choice("p_gcol", ["(none)"] + num, "(none)"))
    z = df[col].to_numpy(float)
    if tcol != "(none)":
        t = df[tcol].to_numpy(float)
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
        sb.caption(f"dt ≈ {dt:.4g} (median spacing)")
    else:
        dt = sb.number_input("dt (s)", 1e-6, 1e6, step=0.01, format="%.4f", key=_ss("p_udt", 1.0))
        t = np.arange(len(z)) * dt
    truth = df[gcol].to_numpy(float) if gcol != "(none)" else None
    return Dataset(t, z, truth, float(dt), st.session_state.get("uploaded_name", "Uploaded"), y_unit=col)


def dataset_summary(ds: Dataset):
    n_nan = int(np.isnan(ds.z).sum())
    bits = [f"**{ds.name}**", f"{len(ds.z):,} samples", f"dt = {ds.dt:g} {ds.t_unit}"]
    if n_nan:
        bits.append(f"{n_nan} missing")
    bits.append("ground truth available" if ds.has_truth else "no ground truth")
    st.caption("  |  ".join(bits))
