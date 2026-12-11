import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from ui import theme as th
from ui.widgets import log_grid

import filterha as fh
from filterha.filters.kalman import KalmanFilter, kinematic_model
from filterha.fusion import (
    ComplementaryFilter,
    imu_kalman,
    pendulum_filters,
    simulate_imu,
    simulate_pendulum,
    simulate_tracking_2d,
    track_2d,
    wrap_angle,
)
from filterha.metrics import rmse

th.header(
    "Kalman lab",
    "Five small experiments that build intuition for the Kalman filter, from a single update step "
    "to sensor fusion and non-linear tracking.",
)

tabs = st.tabs(["One step at a time", "Tuning q and R", "Tracking in 2-D", "IMU sensor fusion", "Non-linear: EKF vs UKF"])


def gauss(x, mu, var):
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2 * np.pi * var)


# ---------------------------------------------------------------- 1. one step
with tabs[0]:
    st.markdown(
        "A Kalman filter keeps a **belief** about the state as a Gaussian. Each step it **predicts** "
        "(the belief moves and widens), then **updates** with a measurement (the belief narrows). "
        "The posterior is the normalised product of prediction and measurement."
    )
    c1, c2, c3 = st.columns(3)
    r_sig = c1.slider("Sensor σ (m)", 0.1, 3.0, 1.0, 0.1, key="kl1_r")
    q1 = c2.select_slider("Process noise q", log_grid(1e-3, 10), 0.1, key="kl1_q", format_func=lambda v: f"{v:.3g}")
    n_steps = 40
    k = c3.slider("Step k", 1, n_steps - 1, 6, key="kl1_k")
    rng = np.random.default_rng(4)
    dt = 1.0
    truth = 10 + 0.8 * np.arange(n_steps)
    z = truth + rng.normal(0, r_sig, n_steps)
    F, H, Q, R = kinematic_model(1, dt, q1, r_sig**2)
    kf = KalmanFilter(F, H, Q, R, x0=[z[0], 0.0], P0=np.diag([r_sig**2, 4.0]))
    out = kf.filter(z)
    mu_p, var_p = out.x_prior[k, 0], out.P_prior[k, 0, 0]
    mu_u, var_u = out.x[k, 0], out.P[k, 0, 0]
    K = out.K[k, 0, 0]
    lo = min(mu_p, z[k]) - 4 * max(np.sqrt(var_p), r_sig)
    hi = max(mu_p, z[k]) + 4 * max(np.sqrt(var_p), r_sig)
    xs = np.linspace(lo, hi, 600)
    left, right = st.columns([0.55, 0.45], gap="large")
    with left:
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=gauss(xs, mu_p, var_p),
                name="Prediction (prior)",
                line=dict(color=th.AMBER, width=2.5),
                fill="tozeroy",
                fillcolor="rgba(217,142,4,.10)",
            )
        )
        fig.add_trace(
            go.Scatter(x=xs, y=gauss(xs, z[k], r_sig**2), name="Measurement likelihood", line=dict(color=th.SAMPLE, width=2, dash="dash"))
        )
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=gauss(xs, mu_u, var_u),
                name="Updated belief (posterior)",
                line=dict(color=th.COBALT, width=3),
                fill="tozeroy",
                fillcolor="rgba(43,89,195,.12)",
            )
        )
        fig.add_vline(x=truth[k], line=dict(color=th.INK, width=1), annotation_text="truth", annotation_position="top")
        th.style(fig, 400)
        fig.update_layout(xaxis_title="position (m)", yaxis_title="probability density", hovermode="closest")
        th.plot(fig)
    with right:
        st.markdown(f"#### Step {k}")
        st.latex(rf"K = \frac{{P^-}}{{P^- + R}} = \frac{{{var_p:.3f}}}{{{var_p:.3f} + {r_sig**2:.3f}}} = {K:.3f}")
        st.latex(r"\hat x = \hat x^- + K\,(z - \hat x^-)")
        st.latex(rf"= {mu_p:.2f} + {K:.3f}\,({z[k]:.2f} - {mu_p:.2f}) = {mu_u:.2f}")
        st.latex(rf"P = (1-K)\,P^- = {var_u:.3f} \;\Rightarrow\; \sigma = {np.sqrt(var_u):.3f}")
        st.caption(
            "The gain K is the fraction of the surprise (innovation) the filter accepts. "
            "A confident prediction (small P⁻) or a bad sensor (large R) gives a small K."
        )
    fig = go.Figure()
    t = np.arange(n_steps)
    fig.add_trace(go.Scatter(x=t, y=z, mode="markers", name="measurements", marker=dict(color=th.SAMPLE, size=6)))
    fig.add_trace(go.Scatter(x=t, y=truth, name="truth", line=dict(color=th.INK, dash="dash", width=1.4)))
    s = np.sqrt(out.P[:, 0, 0])
    fig.add_trace(
        go.Scatter(
            x=np.r_[t[: k + 1], t[: k + 1][::-1]],
            y=np.r_[out.x[: k + 1, 0] + 2 * s[: k + 1], (out.x[: k + 1, 0] - 2 * s[: k + 1])[::-1]],
            fill="toself",
            fillcolor="rgba(43,89,195,.13)",
            line=dict(width=0),
            name="±2σ",
        )
    )
    fig.add_trace(go.Scatter(x=t[: k + 1], y=out.x[: k + 1, 0], name="estimate", line=dict(color=th.COBALT, width=2.5)))
    fig.add_vline(x=k, line=dict(color=th.AMBER, dash="dot"))
    th.style(fig, 300)
    fig.update_layout(xaxis_title="step", yaxis_title="position (m)")
    th.plot(fig)

# --------------------------------------------------------------- 2. tuning
with tabs[1]:
    st.markdown(
        "**q** says how much the true signal may change between samples, **R** how noisy the sensor is. "
        "Only their ratio shapes the estimate, but both shape the uncertainty. The **NIS** test tells you "
        "whether the pair is consistent with the data: its mean should be about 1."
    )
    tt, zz, xx, sc = fh.load_scenario("maneuver")
    c1, c2, c3 = st.columns(3)
    model = c1.selectbox(
        "Motion model", ["constant", "velocity", "acceleration"], index=1, key="kl2_m", format_func=lambda m: fh.filters.kalman.MODELS[m]
    )
    q2 = c2.select_slider("q", log_grid(1e-4, 1e3, 12), 1.0, key="kl2_q", format_func=lambda v: f"{v:.3g}")
    r2 = c3.select_slider("R", sorted(set(log_grid(1e-3, 1e2, 12)) | {0.16}), 0.16, key="kl2_r", format_func=lambda v: f"{v:.3g}")
    res = fh.create("kalman", model=model, q=q2, r=r2).run(zz, sc.dt)
    nis = res.extras["nis"]
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.2, 0.25],
        vertical_spacing=0.05,
        subplot_titles=["Estimate with ±2σ band", "Kalman gain (position)", "NIS with 95% bounds"],
    )
    s = res.extras["std"]
    fig.add_trace(go.Scattergl(x=tt, y=zz, mode="markers", marker=dict(color=th.SAMPLE, size=3, opacity=0.5), name="measured"), 1, 1)
    fig.add_trace(
        go.Scatter(
            x=np.r_[tt, tt[::-1]],
            y=np.r_[res.estimate + 2 * s, (res.estimate - 2 * s)[::-1]],
            fill="toself",
            fillcolor="rgba(43,89,195,.13)",
            line=dict(width=0),
            name="±2σ",
        ),
        1,
        1,
    )
    fig.add_trace(go.Scatter(x=tt, y=xx, line=dict(color=th.INK, dash="dash", width=1.4), name="truth"), 1, 1)
    fig.add_trace(go.Scatter(x=tt, y=res.estimate, line=dict(color=th.COBALT, width=2.2), name="estimate"), 1, 1)
    fig.add_trace(go.Scatter(x=tt, y=res.extras["gain"], line=dict(color=th.SERIES[2]), name="K", showlegend=False), 2, 1)
    fig.add_trace(go.Scattergl(x=tt, y=nis, mode="markers", marker=dict(color=th.SERIES[3], size=3), name="NIS", showlegend=False), 3, 1)
    fig.add_hline(y=3.84, line=dict(color=th.BAD, dash="dot"), row=3, col=1)
    fig.update_yaxes(type="log", row=3, col=1)
    th.style(fig, 640)
    th.plot(fig)
    mean_nis = float(np.nanmean(nis[30:]))
    inside = float(np.nanmean(np.abs(xx - res.estimate) <= 2 * s) * 100)
    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE", f"{rmse(res.estimate, xx):.3f}")
    c2.metric("Mean NIS (ideal ≈ 1)", f"{mean_nis:.2f}")
    c3.metric("Truth inside ±2σ (ideal ≈ 95%)", f"{inside:.0f}%")
    if mean_nis > 2:
        st.warning("NIS is too large: the filter is over-confident. Increase q (the model is too rigid) or R.")
    elif mean_nis < 0.5:
        st.warning("NIS is too small: the filter is under-confident. Decrease q or R.")
    else:
        st.success("NIS is close to 1: the noise model is consistent with the data.")

# ----------------------------------------------------------- 3. 2-D tracking
with tabs[2]:
    st.markdown(
        "A 4-state constant-velocity model `[x, vx, y, vy]` tracks a target from noisy position fixes. "
        "Ellipses show the 95% position uncertainty. The RTS smoother refines the path using future data."
    )
    c1, c2, c3 = st.columns(3)
    sig = c1.slider("Sensor σ (m)", 0.2, 5.0, 1.5, 0.1, key="kl3_s")
    turn = c2.slider("Turn rate (rad/s)", 0.0, 1.0, 0.3, 0.05, key="kl3_t")
    q3 = c3.select_slider("Process noise q", log_grid(1e-2, 1e2, 12), 1.0, key="kl3_q", format_func=lambda v: f"{v:.3g}")
    t3, truth3, meas3 = simulate_tracking_2d(sigma=sig, turn_rate=turn)
    out3, sm3, Ps3 = track_2d(meas3, 0.1, q=q3, r=sig**2)
    est3 = out3.x[:, [0, 2]]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=meas3[:, 0], y=meas3[:, 1], mode="markers", name="measured", marker=dict(color=th.SAMPLE, size=4, opacity=0.6))
    )
    fig.add_trace(go.Scatter(x=truth3[:, 0], y=truth3[:, 1], name="truth", line=dict(color=th.INK, dash="dash", width=1.5)))
    fig.add_trace(go.Scatter(x=est3[:, 0], y=est3[:, 1], name="Kalman filter", line=dict(color=th.COBALT, width=2.4)))
    fig.add_trace(go.Scatter(x=sm3[:, 0], y=sm3[:, 2], name="RTS smoother", line=dict(color=th.SERIES[2], width=2)))
    ang = np.linspace(0, 2 * np.pi, 60)
    for i in range(10, len(est3), 30):
        C = out3.P[i][np.ix_([0, 2], [0, 2])]
        w, V = np.linalg.eigh(C)
        ell = (V @ np.diag(np.sqrt(np.maximum(w, 0) * 5.991)) @ np.vstack([np.cos(ang), np.sin(ang)])).T + est3[i]
        fig.add_trace(
            go.Scatter(x=ell[:, 0], y=ell[:, 1], mode="lines", line=dict(color=th.COBALT, width=1), showlegend=False, hoverinfo="skip")
        )
    th.style(fig, 560)
    fig.update_layout(xaxis_title="x (m)", yaxis_title="y (m)", hovermode="closest")
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    th.plot(fig)
    pos_err = lambda e: float(np.sqrt(np.mean(np.sum((e - truth3) ** 2, axis=1))))  # noqa: E731
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw position error", f"{pos_err(meas3):.2f} m")
    c2.metric("Kalman filter", f"{pos_err(est3):.2f} m")
    c3.metric("RTS smoother", f"{pos_err(sm3[:, [0, 2]]):.2f} m")
    speed = np.hypot(out3.x[:, 1], out3.x[:, 3])
    c4.metric("Estimated speed (true 5.0)", f"{np.median(speed[50:]):.2f} m/s")

# --------------------------------------------------------------- 4. IMU
with tabs[3]:
    st.markdown(
        "Estimate a platform's tilt. A **gyroscope** is smooth but its bias makes the integrated angle drift. "
        "An **accelerometer** gives an absolute angle but is noisy. A complementary filter blends them with a fixed "
        "time constant; a 2-state Kalman filter `[angle, gyro bias]` also *learns the bias*."
    )
    c1, c2, c3, c4 = st.columns(4)
    bias = c1.slider("Gyro bias (°/s)", 0.0, 10.0, 2.0, 0.5, key="kl4_b")
    acc_n = c2.slider("Accelerometer noise σ (°)", 0.5, 10.0, 3.0, 0.5, key="kl4_a")
    tau = c3.slider("Complementary τ (s)", 0.05, 5.0, 0.5, 0.05, key="kl4_tau")
    qb = c4.select_slider("Kalman bias noise", log_grid(1e-5, 1, 6), 0.001, key="kl4_qb", format_func=lambda v: f"{v:.3g}")
    imu = simulate_imu(gyro_bias=bias, accel_noise=acc_n)
    gyro_only = np.cumsum(imu.gyro) * imu.dt + imu.angle[0]
    comp = ComplementaryFilter(tau).run(imu.gyro, imu.accel_angle, imu.dt)
    kfa, kfb, _ = imu_kalman(imu.gyro, imu.accel_angle, imu.dt, q_bias=qb, r=acc_n**2)
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.68, 0.32],
        vertical_spacing=0.06,
        subplot_titles=["Tilt angle (°)", "Gyro bias (°/s)"],
    )
    fig.add_trace(
        go.Scattergl(x=imu.t, y=imu.accel_angle, mode="markers", marker=dict(color=th.SAMPLE, size=3, opacity=0.4), name="accelerometer"),
        1,
        1,
    )
    fig.add_trace(go.Scatter(x=imu.t, y=gyro_only, name="gyro integrated", line=dict(color=th.BAD, width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=imu.t, y=imu.angle, name="truth", line=dict(color=th.INK, dash="dash", width=1.4)), 1, 1)
    fig.add_trace(go.Scatter(x=imu.t, y=comp, name="complementary", line=dict(color=th.AMBER, width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=imu.t, y=kfa, name="Kalman", line=dict(color=th.COBALT, width=2.2)), 1, 1)
    fig.add_trace(
        go.Scatter(x=imu.t, y=imu.bias, name="true bias", line=dict(color=th.INK, dash="dash", width=1.2), showlegend=False), 2, 1
    )
    fig.add_trace(go.Scatter(x=imu.t, y=kfb, name="Kalman bias estimate", line=dict(color=th.COBALT, width=2), showlegend=False), 2, 1)
    lo_, hi_ = imu.angle.min() - 15, imu.angle.max() + 15
    fig.update_yaxes(range=[lo_, hi_], row=1, col=1)
    th.style(fig, 600)
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    th.plot(fig)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gyro only", f"{rmse(gyro_only, imu.angle):.2f}°")
    c2.metric("Accelerometer only", f"{rmse(imu.accel_angle, imu.angle):.2f}°")
    c3.metric("Complementary", f"{rmse(comp, imu.angle):.2f}°")
    c4.metric("Kalman", f"{rmse(kfa, imu.angle):.2f}°")

# ---------------------------------------------------------- 5. non-linear
with tabs[4]:
    st.markdown(
        "A camera measures the bob of a swinging pendulum, `z = (L sin θ, −L cos θ)`, but we want the angle θ and its rate. "
        "The measurement is non-linear in the state, so a plain Kalman filter does not apply. The **EKF** linearises with "
        "Jacobians; the **UKF** pushes sigma points through the true functions."
    )
    c1, c2, c3 = st.columns(3)
    th0 = c1.slider("Release angle (°)", 10, 175, 120, 5, key="kl5_th")
    guess = c2.slider("Filter's initial guess (°)", -180, 180, 0, 5, key="kl5_g")
    sig5 = c3.slider("Camera noise σ (m)", 0.01, 0.5, 0.08, 0.01, key="kl5_s")
    t5, st5, m5 = simulate_pendulum(theta0_deg=th0, sigma=sig5)
    (ex, eP), (ux, uP) = pendulum_filters(m5, 0.05, sigma=sig5, theta0_guess_deg=guess)
    deg = np.rad2deg
    left, right = st.columns([0.65, 0.35], gap="large")
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t5, y=deg(st5[:, 0]), name="true θ", line=dict(color=th.INK, dash="dash", width=1.5)))
        fig.add_trace(go.Scatter(x=t5, y=deg(wrap_angle(ex[:, 0])), name="EKF", line=dict(color=th.AMBER, width=2)))
        fig.add_trace(go.Scatter(x=t5, y=deg(wrap_angle(ux[:, 0])), name="UKF", line=dict(color=th.COBALT, width=2)))
        th.style(fig, 420)
        fig.update_layout(xaxis_title="time (s)", yaxis_title="angle θ (°)")
        th.plot(fig)
    with right:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=m5[:, 0], y=m5[:, 1], mode="markers", name="camera", marker=dict(color=th.SAMPLE, size=4, opacity=0.5)))
        fig.add_trace(go.Scatter(x=np.sin(ux[:, 0]), y=-np.cos(ux[:, 0]), name="UKF bob", line=dict(color=th.COBALT, width=1.5)))
        fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", marker=dict(color=th.INK, size=8, symbol="x"), name="pivot"))
        th.style(fig, 420)
        fig.update_layout(xaxis_title="x (m)", yaxis_title="y (m)", hovermode="closest")
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        th.plot(fig)
    err = lambda a: float(np.rad2deg(np.sqrt(np.mean(wrap_angle(a[:, 0] - st5[:, 0]) ** 2))))  # noqa: E731
    err20 = lambda a: float(np.rad2deg(np.sqrt(np.mean(wrap_angle(a[:20, 0] - st5[:20, 0]) ** 2))))  # noqa: E731
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("EKF angle error", f"{err(ex):.2f}°")
    c2.metric("UKF angle error", f"{err(ux):.2f}°")
    c3.metric("EKF, first second", f"{err20(ex):.1f}°")
    c4.metric("UKF, first second", f"{err20(ux):.1f}°")
    st.caption(
        "Both converge once the pendulum has been observed for a moment. The UKF usually recovers faster from a poor "
        "initial guess because it never relies on a local slope, which is where linearisation hurts most."
    )
