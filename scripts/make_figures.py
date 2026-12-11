"""Generate every figure used in docs/ from the library itself.

python scripts/make_figures.py            # all figures
python scripts/make_figures.py f07        # only figures whose name starts with f07
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import filterha as fh  # noqa: E402
from filterha.analysis import frequency_response, group_delay  # noqa: E402
from filterha.filters.kalman import KalmanFilter, kinematic_model  # noqa: E402
from filterha.fusion import (  # noqa: E402
    ComplementaryFilter,
    imu_kalman,
    pendulum_filters,
    simulate_imu,
    simulate_pendulum,
    simulate_tracking_2d,
    track_2d,
    wrap_angle,
)
from filterha.metrics import rmse  # noqa: E402
from filterha.viz import COLORS as C  # noqa: E402
from filterha.viz import use_style  # noqa: E402

OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)
use_style()
FIGS = {}


def fig(name):
    def deco(fn):
        FIGS[name] = fn
        return fn

    return deco


def save(f, name):
    f.savefig(OUT / f"{name}.png")
    plt.close(f)
    print("wrote", name)


def meas(ax, t, z, **kw):
    ax.plot(t, z, ".", color=C["sample"], ms=3, alpha=0.6, label=kw.pop("label", "measured"), **kw)


def truth_line(ax, t, x, label="truth"):
    ax.plot(t, x, "--", color=C["ink"], lw=1.3, label=label)


# ------------------------------------------------------------ 01 fundamentals
@fig("f01_anatomy")
def _():
    t, z, x, sc = fh.load_scenario("robot")
    res = fh.create("kalman", q=0.02, r=0.25).run(z, sc.dt)
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw=dict(width_ratios=[2, 1]))
    meas(ax[0], t, z)
    truth_line(ax[0], t, x)
    ax[0].plot(t, res.estimate, color=C["cobalt"], label="filtered")
    ax[0].set(title="Measurement = signal + noise", xlabel="time (s)", ylabel="position (m)")
    ax[0].legend()
    ax[1].hist(z - x, bins=40, color=C["sample"], alpha=0.8, label="raw error")
    ax[1].hist(res.estimate - x, bins=40, color=C["cobalt"], alpha=0.7, label="filtered error")
    ax[1].set(title="Error distribution", xlabel="error (m)")
    ax[1].legend()
    save(f, "f01_anatomy")


@fig("f01_tradeoff")
def _():
    t, x = fh.make_signal("sine", 800, 0.05, 1.0, 0.15)
    z = fh.add_noise(x, 0.35, seed=2)
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    meas(ax[0], t, z)
    truth_line(ax[0], t, x)
    for a in (0.02, 0.1, 0.5):
        ax[0].plot(t, fh.ExponentialSmoothing(a).run(z).estimate, lw=1.8, label=f"EMA α={a}")
    ax[0].set(title="More smoothing, more lag", xlabel="time (s)", xlim=(10, 30))
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
    grid = np.geomspace(0.003, 1, 60)
    tot, noise, lag = [], [], []
    for a in grid:
        est = fh.ExponentialSmoothing(a).run(z).estimate
        est_clean = fh.ExponentialSmoothing(a).run(x).estimate  # response to the signal alone
        lag.append(rmse(est_clean, x))
        noise.append(rmse(est - est_clean, 0 * x))
        tot.append(rmse(est, x))
    ax[1].plot(grid, noise, label="noise let through (variance)", color=C["sample"])
    ax[1].plot(grid, lag, label="lag and attenuation (bias)", color=C["amber"])
    ax[1].plot(grid, tot, label="total error", color=C["cobalt"], lw=2.6)
    i = int(np.argmin(tot))
    ax[1].plot(grid[i], tot[i], "o", color=C["cobalt"], ms=8)
    ax[1].annotate(f"best α ≈ {grid[i]:.2f}", (grid[i], tot[i]), xytext=(-20, -28), textcoords="offset points")
    ax[1].set(xscale="log", yscale="log", title="The bias-variance trade-off", xlabel="α (← more smoothing)", ylabel="RMSE")
    ax[1].legend(loc="lower left")
    save(f, "f01_tradeoff")


@fig("f01_causal")
def _():
    t = np.linspace(0, 10, 1000)
    x = np.exp(-((t - 5) ** 2) / 0.3)
    z = x + np.random.default_rng(0).normal(0, 0.08, len(t))
    dt = t[1] - t[0]
    causal = fh.IIRFilter("butter", 4, 0.03).run(z, dt).estimate
    zero = fh.IIRFilter("butter", 4, 0.03, zero_phase=True).run(z, dt).estimate
    f, ax = plt.subplots(figsize=(10, 3.6))
    meas(ax, t, z)
    truth_line(ax, t, x)
    ax.plot(t, causal, label="causal Butterworth (real-time)")
    ax.plot(t, zero, label="zero-phase filtfilt (offline)")
    ax.set(title="Causal filters delay; zero-phase filters need the future", xlabel="time (s)", xlim=(3, 7.5))
    ax.legend()
    save(f, "f01_causal")


@fig("f01_spectrum")
def _():
    t, z, x, sc = fh.load_scenario("audio")
    fs = 1 / sc.dt
    fz, Pz = signal.welch(z, fs, nperseg=256)
    fx, Px = signal.welch(x, fs, nperseg=256)
    filt = fh.IIRFilter("butter", 4, 0.09)
    fr, H = frequency_response(filt, sc.dt, 512)
    f, ax = plt.subplots(figsize=(10, 3.6))
    ax.semilogy(fz, Pz, color=C["sample"], label="measured spectrum")
    ax.semilogy(fx, Px, color=C["ink"], lw=1.2, label="signal spectrum")
    ax2 = ax.twinx()
    ax2.plot(fr, np.abs(H), color=C["cobalt"], lw=2.4, label="low-pass gain")
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("filter gain", color=C["cobalt"])
    ax2.grid(False)
    ax.axvspan(0, 4.5, color=C["cobalt"], alpha=0.05)
    ax.set(
        title="In the frequency domain: keep the signal band, cut the rest", xlabel="frequency (Hz)", ylabel="power density", xlim=(0, 50)
    )
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right")
    save(f, "f01_spectrum")


# ---------------------------------------------------------- 02 moving average
@fig("f02_kernels")
def _():
    N = 15
    f, ax = plt.subplots(figsize=(10, 3.4))
    k = np.arange(N)
    ax.bar(k - 0.3, np.ones(N) / N, 0.2, label="SMA (equal weights)")
    w = np.arange(N, 0, -1)
    ax.bar(k - 0.1, w / w.sum(), 0.2, label="WMA (linear)")
    a = 2 / (N + 1)
    ax.bar(k + 0.1, a * (1 - a) ** k, 0.2, label=f"EMA α={a:.3f} (infinite tail)")
    sg = signal.savgol_coeffs(N, 3)
    ax.bar(k + 0.3, sg, 0.2, label="Savitzky-Golay (centred, order 3)")
    ax.axhline(0, color=C["ink"], lw=0.8)
    ax.set(title="Weights given to past samples (age 0 = newest)", xlabel="sample age", ylabel="weight")
    ax.legend(ncol=2)
    save(f, "f02_kernels")


@fig("f02_windows")
def _():
    t, z, x, sc = fh.load_scenario("chirp")
    f, ax = plt.subplots(figsize=(10, 3.6))
    meas(ax, t, z)
    truth_line(ax, t, x)
    for N in (5, 15, 40):
        ax.plot(t, fh.MovingAverage(N).run(z).estimate, lw=1.8, label=f"SMA N={N}")
    ax.set(title="Longer windows: smoother, more lag, and fast wiggles disappear", xlabel="time (s)", xlim=(2, 9))
    ax.legend(ncol=5, loc="lower left")
    save(f, "f02_windows")


@fig("f02_sma_freq")
def _():
    f, ax = plt.subplots(figsize=(10, 3.6))
    for N in (5, 10, 20):
        fr, H = frequency_response(fh.MovingAverage(N), 1.0, 2048)
        ax.plot(fr, 20 * np.log10(np.abs(H) + 1e-9), label=f"SMA N={N}")
    fr, H = frequency_response(fh.ExponentialSmoothing(2 / 11), 1.0, 2048)
    ax.plot(fr, 20 * np.log10(np.abs(H)), "--", color=C["ink"], label="EMA, same average age as N=10")
    ax.set(
        ylim=(-50, 3),
        title="SMA frequency response: a sinc with notches at multiples of fs/N",
        xlabel="frequency (× sample rate)",
        ylabel="gain (dB)",
    )
    ax.legend()
    save(f, "f02_sma_freq")


@fig("f02_median")
def _():
    t, z, x, sc = fh.load_scenario("temperature")
    f, ax = plt.subplots(figsize=(10, 3.6))
    meas(ax, t, z)
    truth_line(ax, t, x)
    ax.plot(t, fh.MovingAverage(7).run(z).estimate, label="SMA N=7", color=C["amber"])
    ax.plot(t, fh.MedianFilter(7).run(z).estimate, label="median N=7", color=C["cobalt"])
    ax.set(title="Spikes drag an average but not a median", xlabel="time (s)", ylim=(x.min() - 1.2, x.max() + 1.2))
    ax.legend(ncol=4)
    save(f, "f02_median")


@fig("f02_savgol")
def _():
    t = np.linspace(0, 10, 800)
    x = np.exp(-((t - 3) ** 2) / 0.02) + 0.7 * np.exp(-((t - 6) ** 2) / 0.2)
    z = x + np.random.default_rng(1).normal(0, 0.06, len(t))
    f, ax = plt.subplots(figsize=(10, 3.6))
    meas(ax, t, z)
    truth_line(ax, t, x)
    ax.plot(t, fh.MovingAverage(31, centered=True).run(z).estimate, label="centred SMA N=31", color=C["amber"])
    ax.plot(t, fh.SavitzkyGolay(31, 4).run(z).estimate, label="Savitzky-Golay N=31, order 4", color=C["cobalt"])
    ax.set(title="Savitzky-Golay keeps peak height and width", xlabel="time", xlim=(1.5, 8))
    ax.legend()
    save(f, "f02_savgol")


# ------------------------------------------------------------ 03 exponential
@fig("f03_weights")
def _():
    f, ax = plt.subplots(figsize=(10, 3.4))
    k = np.arange(40)
    for a in (0.05, 0.2, 0.5):
        ax.plot(k, a * (1 - a) ** k, "o-", ms=3, label=f"α={a}  (half-life {np.log(0.5) / np.log(1 - a):.1f} samples)")
    ax.set(title="An EMA weights the past with a geometric decay", xlabel="sample age", ylabel="weight")
    ax.legend()
    save(f, "f03_weights")


@fig("f03_holt")
def _():
    t, z, x, sc = fh.load_scenario("robot")
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    meas(ax[0], t, z)
    truth_line(ax[0], t, x)
    ax[0].plot(t, fh.ExponentialSmoothing(0.1).run(z).estimate, label="EMA α=0.1", color=C["amber"])
    ax[0].plot(t, fh.HoltLinear(0.1, 0.05).run(z, sc.dt).estimate, label="Holt α=0.1, β=0.05", color=C["cobalt"])
    ax[0].set(title="On a ramp an EMA lags forever; Holt catches up", xlabel="time (s)", xlim=(20, 35), ylim=(7, 15))
    ax[0].legend()
    e1 = fh.ExponentialSmoothing(0.1).run(z).estimate - x
    e2 = fh.HoltLinear(0.1, 0.05).run(z, sc.dt).estimate - x
    ax[1].plot(t, e1, color=C["amber"], label="EMA error")
    ax[1].plot(t, e2, color=C["cobalt"], label="Holt error")
    slope = x[1] - x[0]
    ax[1].axhline(-slope * 0.9 / 0.1, color=C["amber"], ls=":", label="theory: −slope·(1−α)/α")
    ax[1].set(title="Error vs truth", xlabel="time (s)")
    ax[1].legend()
    save(f, "f03_holt")


@fig("f03_holt_winters")
def _():
    t, z, x, sc = fh.load_scenario("seasonal")
    res = fh.HoltWinters(0.15, 0.01, 0.3, 24).run(z, sc.dt)
    f, ax = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[2, 1, 1]))
    meas(ax[0], t, z)
    truth_line(ax[0], t, x)
    ax[0].plot(t, res.estimate, color=C["cobalt"], label="Holt-Winters ℓ + s")
    ax[0].plot(t, fh.ExponentialSmoothing(0.15).run(z).estimate, color=C["amber"], lw=1.3, label="EMA α=0.15")
    ax[0].set(title="Holt-Winters separates level, trend and season")
    ax[0].legend(ncol=4, loc="upper left")
    ax[1].plot(t, res.extras["level"], color=C["green"])
    ax[1].set_ylabel("level ℓ")
    ax[2].plot(t, res.extras["season"], color=C["red"])
    ax[2].set(ylabel="season s", xlabel="time (h)")
    save(f, "f03_holt_winters")


# -------------------------------------------------------------------- 04 g-h
@fig("f04_cycle")
def _():
    rng = np.random.default_rng(7)
    xs = 160 + np.arange(8) * 1.0
    zs = xs + rng.normal(0, 1.2, 8)
    g, h = 0.4, 0.2
    est, dx = zs[0], 0.0
    pts = []
    for k in range(1, 8):
        pred = est + dx
        r = zs[k] - pred
        est = pred + g * r
        dx = dx + h * r
        pts.append((k, pred, zs[k], est))
    f, ax = plt.subplots(figsize=(10, 3.8))
    prev = (0, zs[0])
    for k, p, zm, e in pts:
        ax.annotate("", (k, p), prev, arrowprops=dict(arrowstyle="->", color=C["amber"], lw=1.2))
        ax.plot([k, k], [p, zm], color=C["sample"], lw=1, ls=":")
        prev = (k, e)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "s", color=C["amber"], label="prediction x⁻")
    ax.plot(range(8), zs, "o", mfc="white", color=C["sample"], mew=1.5, label="measurement z")
    ax.plot([0] + [p[0] for p in pts], [zs[0]] + [p[3] for p in pts], "D-", color=C["cobalt"], label="estimate x")
    truth_line(ax, range(8), xs)
    k, p, zm, e = pts[3]
    ax.annotate(
        "residual r = z − x⁻",
        (k, (p + zm) / 2),
        xytext=(-150, 45),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color=C["ink"], lw=0.8),
    )
    ax.annotate(
        "estimate x = x⁻ + g·r",
        (k, e),
        xytext=(30, -45),
        textcoords="offset points",
        arrowprops=dict(arrowstyle="->", color=C["cobalt"], lw=0.8),
        color=C["cobalt"],
    )
    ax.set(title="Predict, measure, correct: the g-h loop", xlabel="step k", ylabel="weight (kg)")
    ax.legend(loc="upper left")
    save(f, "f04_cycle")


@fig("f04_gh_sweep")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for a, (vary, vals) in zip(ax, (("g", (0.05, 0.2, 0.7)), ("h", (0.001, 0.02, 0.2)))):
        for v in vals:
            kw = {"g": v, "h": 0.02} if vary == "g" else {"g": 0.2, "h": v}
            e = fh.GHFilter(**kw).run(z, sc.dt).estimate - x
            a.plot(t, e, lw=1.3, label=f"{vary}={v}  (RMSE {np.sqrt(np.mean(e**2)):.2f})")
        a.axhline(0, color=C["ink"], lw=0.8)
        a.set(title=f"Error vs truth, varying {vary} ({'h=0.02' if vary == 'g' else 'g=0.2'})", xlabel="time (s)", ylim=(-2.5, 1.5))
        a.legend(loc="lower left")
    ax[0].set_ylabel("error (m)")
    save(f, "f04_gh_sweep")


@fig("f04_stability")
def _():
    g = np.linspace(0.001, 0.999, 400)
    f, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.fill_between(g, 0, 2 * (2 - g), color=C["cobalt"], alpha=0.08, label="stable: 0<g<1, 0<h<2(2−g)")
    ax.plot(g, 4 - 2 * g, color=C["cobalt"], lw=1)
    ax.plot(g, g * g / (2 - g), color=C["amber"], label="Benedict-Bordner h = g²/(2−g)")
    th = np.linspace(0, 1, 200)
    gc, hc = fh.critically_damped_gh(th) if False else (1 - th**2, (1 - th) ** 2)
    ax.plot(gc, hc, color=C["green"], label="critically damped (θ)")
    lam = np.geomspace(1e-3, 30, 200)
    kg = np.array([fh.kalata_gh(v) for v in lam])
    ax.plot(kg[:, 0], kg[:, 1], color=C["red"], ls="--", label="steady-state Kalman (Kalata)")
    ax.set(xlim=(0, 1), ylim=(0, 1.2), xlabel="g", ylabel="h", title="Where good g-h pairs live")
    ax.legend(loc="upper left")
    save(f, "f04_stability")


@fig("f04_ghk")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    f, ax = plt.subplots(figsize=(10, 3.6))
    gh, ghk = fh.GHFilter(0.1, 0.005), fh.GHKFilter(0.12, 0.008, 0.0003)
    ax.plot(t, gh.run(z, sc.dt).estimate - x, color=C["amber"], lw=0.8, alpha=0.35)
    ax.plot(t, ghk.run(z, sc.dt).estimate - x, color=C["cobalt"], lw=0.8, alpha=0.35)
    ax.plot(t, gh.run(x, sc.dt).estimate - x, color=C["amber"], lw=2.4, label="g-h: systematic error (noise-free run)")
    ax.plot(t, ghk.run(x, sc.dt).estimate - x, color=C["cobalt"], lw=2.4, label="g-h-k: systematic error")
    ax.axvspan(t[int(0.3 * len(t))], t[int(0.45 * len(t))], color=C["sample"], alpha=0.12, label="accelerating")
    ax.axvspan(t[int(0.7 * len(t))], t[-1], color=C["red"], alpha=0.06, label="braking")
    ax.axhline(0, color=C["ink"], lw=0.8)
    ax.set(
        title="Under acceleration a g-h filter lags; the k term removes the bias (thin lines: with noise)",
        xlabel="time (s)",
        ylabel="error (m)",
        ylim=(-1.6, 1.2),
    )
    ax.legend(ncol=2, loc="lower left")
    save(f, "f04_ghk")


# ------------------------------------------------------------------- 05 IIR
@fig("f05_designs")
def _():
    f, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for d in ("butter", "cheby1", "cheby2", "bessel", "ellip"):
        filt = fh.IIRFilter(d, 4, 0.2)
        fr, H = frequency_response(filt, 1.0, 2048)
        ax[0].plot(fr, 20 * np.log10(np.abs(H) + 1e-12), label=d)
        gfr, gd = group_delay(filt, 1.0, 2048)
        ax[1].plot(gfr, gd, label=d)
    ax[0].axvline(0.1, color=C["ink"], lw=0.8, ls=":")
    ax[0].set(ylim=(-70, 4), title="Order-4 low-pass, cutoff 0.1·fs", xlabel="frequency (× fs)", ylabel="gain (dB)")
    ax[1].set(ylim=(0, 25), title="Group delay (samples)", xlabel="frequency (× fs)")
    ax[0].legend()
    save(f, "f05_designs")


@fig("f05_order")
def _():
    f, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for n in (1, 2, 4, 8):
        filt = fh.IIRFilter("butter", n, 0.2)
        fr, H = frequency_response(filt, 1.0, 2048)
        ax[0].plot(fr, 20 * np.log10(np.abs(H) + 1e-12), label=f"order {n}")
        ts, ys = fh.step_response(filt, 60, 1.0, pre=5)
        ax[1].plot(ts, ys, label=f"order {n}")
    ax[0].set(
        ylim=(-80, 3),
        title="Butterworth: −20·n dB per decade",
        xlabel="frequency (× fs)",
        ylabel="gain (dB)",
        xscale="log",
        xlim=(0.005, 0.5),
    )
    ax[1].set(title="Step response: steeper filters ring and delay", xlabel="samples")
    ax[0].legend()
    save(f, "f05_order")


# -------------------------------------------------------------- 06 adaptive
@fig("f06_one_euro")
def _():
    t, z, x, sc = fh.load_scenario("hand")
    oe = fh.OneEuroFilter(0.5, 8.0).run(z, sc.dt)
    slow = fh.FirstOrderLowPass(0.5).run(z, sc.dt).estimate
    fast = fh.FirstOrderLowPass(5.0).run(z, sc.dt).estimate
    f, ax = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    meas(ax[0], t, z)
    truth_line(ax[0], t, x)
    ax[0].plot(t, slow, color=C["sample"], lw=1.4, label="low-pass 0.5 Hz (smooth, laggy)")
    ax[0].plot(t, fast, color=C["amber"], lw=1.2, label="low-pass 5 Hz (fast, jittery)")
    ax[0].plot(t, oe.estimate, color=C["cobalt"], label="1€ filter")
    lo, hi = np.nanmin(x), np.nanmax(x)
    pad = 0.15 * (hi - lo)
    ax[0].set(title="The 1€ filter: low cutoff at rest, high cutoff in motion", ylim=(lo - pad, hi + pad))
    ax[0].legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    ax[1].plot(t, oe.extras["cutoff_hz"], color=C["cobalt"])
    ax[1].set(ylabel="cutoff (Hz)", xlabel="time (s)", yscale="log")
    save(f, "f06_one_euro")


# --------------------------------------------------------------- 07 Kalman
def _gauss(x, m, v):
    return np.exp(-0.5 * (x - m) ** 2 / v) / np.sqrt(2 * np.pi * v)


@fig("f07_gaussians")
def _():
    x = np.linspace(4, 16, 600)
    mp, vp, zm, r = 9.0, 2.0**2, 11.5, 1.2**2
    K = vp / (vp + r)
    mu, v = mp + K * (zm - mp), (1 - K) * vp
    f, ax = plt.subplots(figsize=(10, 3.6))
    ax.fill_between(x, _gauss(x, mp, vp), color=C["amber"], alpha=0.15)
    ax.plot(x, _gauss(x, mp, vp), color=C["amber"], label=f"prediction  N({mp}, {vp:.2f})")
    ax.plot(x, _gauss(x, zm, r), "--", color=C["sample"], label=f"measurement  N({zm}, {r:.2f})")
    ax.fill_between(x, _gauss(x, mu, v), color=C["cobalt"], alpha=0.15)
    ax.plot(x, _gauss(x, mu, v), color=C["cobalt"], lw=2.6, label=f"posterior  N({mu:.2f}, {v:.2f}),  K={K:.2f}")
    ax.set(title="Update = product of Gaussians: narrower than either input", xlabel="state", ylabel="density")
    ax.legend()
    save(f, "f07_gaussians")


@fig("f07_q_r")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    f, ax = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for a, q, title in zip(ax, (0.01, 3.0, 1000.0), ("q/R small: rigid model", "q/R balanced", "q/R large: trusts the sensor")):
        res = fh.create("kalman", q=q, r=0.16).run(z, sc.dt)
        s_ = res.extras["std"]
        e = res.estimate - x
        a.plot(t, z - x, ".", color=C["sample"], ms=2, alpha=0.4)
        a.fill_between(t, -2 * s_, 2 * s_, color=C["cobalt"], alpha=0.15, lw=0)
        a.plot(t, e, color=C["cobalt"], lw=1.4)
        a.axhline(0, color=C["ink"], lw=0.8)
        a.set(title=f"{title}\nq={q:g}, RMSE={rmse(res.estimate, x):.3f}", xlabel="time (s)", ylim=(-1.5, 1.5))
    ax[0].set_ylabel("error vs truth (m), band = ±2σ")
    save(f, "f07_q_r")


@fig("f07_convergence")
def _():
    dt, r = 0.1, 0.25
    f, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for q in (0.01, 0.1, 1.0):
        F, H, Q, R = kinematic_model(1, dt, q, r)
        kf = KalmanFilter(F, H, Q, R, x0=[0, 0], P0=np.diag([r, 100]))
        out = kf.filter(np.zeros(80))
        ax[0].plot(out.K[:, 0, 0], label=f"q={q}")
        ax[1].plot(np.sqrt(out.P[:, 0, 0]), label=f"q={q}")
    ax[0].set(title="Kalman gain K settles to a constant", xlabel="step", ylabel="K (position)")
    ax[1].set(title="Position σ shrinks, then levels off", xlabel="step", ylabel="σ")
    ax[0].legend()
    save(f, "f07_convergence")


@fig("f07_nis")
def _():
    rng = np.random.default_rng(0)
    dt, q, r, n = 0.1, 0.5, 0.04, 1500
    F, H, Q, R = kinematic_model(1, dt, q, r)
    L = np.linalg.cholesky(Q)
    s = np.zeros(2)
    zs = np.empty(n)
    for k in range(n):
        s = F @ s + L @ rng.normal(size=2)
        zs[k] = s[0] + rng.normal(0, np.sqrt(r))
    f, ax = plt.subplots(figsize=(10, 3.5))
    for qq, lab in ((q / 50, "q too small (over-confident)"), (q, "true q (consistent)"), (q * 50, "q too large (under-confident)")):
        nis = fh.create("kalman", q=qq, r=r).run(zs, dt).extras["nis"]
        run = np.convolve(nis, np.ones(50) / 50, mode="valid")
        ax.plot(run, label=f"{lab}: mean {np.nanmean(nis[50:]):.2f}")
    ax.axhline(1, color=C["ink"], lw=1, ls=":")
    ax.set(yscale="log", title="NIS (50-sample running mean) should hover around 1", xlabel="step", ylabel="NIS")
    ax.legend()
    save(f, "f07_nis")


@fig("f07_rts")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    kf = fh.create("kalman", model="acceleration", q=2.0, r=0.16).run(z, sc.dt)
    sm = fh.create("kalman", model="acceleration", q=2.0, r=0.16, smoother=True).run(z, sc.dt)
    f, ax = plt.subplots(figsize=(10, 3.6))
    for res, col, lab in ((kf, C["amber"], "filter"), (sm, C["cobalt"], "RTS smoother")):
        s = res.extras["std"]
        ax.fill_between(t, res.estimate - x - 2 * s, res.estimate - x + 2 * s, color=col, alpha=0.15, lw=0)
        ax.plot(t, res.estimate - x, color=col, label=f"{lab}: RMSE {rmse(res.estimate, x):.3f}")
    ax.axhline(0, color=C["ink"], lw=0.8)
    ax.set(title="Error and ±2σ: the smoother uses future samples to shrink both", xlabel="time (s)", ylabel="error (m)")
    ax.legend()
    save(f, "f07_rts")


@fig("f07_missing")
def _():
    t, x = fh.make_signal("sine", 300, 0.1, 1.0, 0.1)
    z = fh.add_noise(x, 0.15, seed=3)
    z[90:140] = np.nan
    z[200:215] = np.nan
    res = fh.create("kalman", q=0.05, r=0.0225).run(z, 0.1)
    s = res.extras["std"]
    f, ax = plt.subplots(figsize=(10, 3.4))
    meas(ax, t, z)
    truth_line(ax, t, x)
    ax.fill_between(t, res.estimate - 2 * s, res.estimate + 2 * s, color=C["cobalt"], alpha=0.15, lw=0, label="±2σ")
    ax.plot(t, res.estimate, color=C["cobalt"], label="Kalman estimate")
    for a, b in ((90, 140), (200, 215)):
        ax.axvspan(t[a], t[b], color=C["amber"], alpha=0.08)
    ax.set(title="Missing data: the filter coasts on its model and its uncertainty grows", xlabel="time (s)", ylim=(-3, 3))
    ax.legend(ncol=4, loc="lower left")
    save(f, "f07_missing")


# ------------------------------------------------- 08 non-linear and fusion
@fig("f08_unscented")
def _():
    rng = np.random.default_rng(2)
    mean, cov = np.array([1.0, np.pi / 2]), np.diag([0.02**2, 0.35**2])  # range, bearing

    def h(p):
        return np.array([p[0] * np.cos(p[1]), p[0] * np.sin(p[1])])

    pts = rng.multivariate_normal(mean, cov, 4000)
    mc = np.array([h(p) for p in pts])
    J = np.array([[np.cos(mean[1]), -mean[0] * np.sin(mean[1])], [np.sin(mean[1]), mean[0] * np.cos(mean[1])]])
    lin_m, lin_c = h(mean), J @ cov @ J.T
    n, alpha, beta, kappa = 2, 1.0, 2.0, 1.0
    lam = alpha**2 * (n + kappa) - n
    U = np.linalg.cholesky((n + lam) * cov).T
    sig = np.vstack([mean, mean + U, mean - U])
    Wm = np.full(2 * n + 1, 0.5 / (n + lam))
    Wc = Wm.copy()
    Wm[0] = lam / (n + lam)
    Wc[0] = Wm[0] + 1 - alpha**2 + beta
    Ys = np.array([h(s) for s in sig])
    ut_m = Wm @ Ys
    ut_c = (Wc[:, None] * (Ys - ut_m)).T @ (Ys - ut_m)

    def ell(m, c, ax, **kw):
        w, V = np.linalg.eigh(c)
        a = np.linspace(0, 2 * np.pi, 100)
        e = (V @ np.diag(np.sqrt(w * 5.991)) @ np.vstack([np.cos(a), np.sin(a)])).T + m
        ax.plot(e[:, 0], e[:, 1], **kw)

    f, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(mc[:, 0], mc[:, 1], ".", color=C["sample"], ms=2, alpha=0.35, label="true distribution (Monte Carlo)")
    ax.plot(*mc.mean(0), "o", color=C["ink"], ms=7, label="true mean")
    ax.plot(*lin_m, "s", color=C["amber"], ms=7, label="EKF (linearised) mean")
    ell(lin_m, lin_c, ax, color=C["amber"], lw=2)
    ax.plot(*ut_m, "D", color=C["cobalt"], ms=7, label="UKF (unscented) mean")
    ell(ut_m, ut_c, ax, color=C["cobalt"], lw=2)
    ax.plot(Ys[:, 0], Ys[:, 1], "x", color=C["cobalt"], ms=9, mew=2, label="transformed sigma points")
    ax.set(aspect="equal", title="Range-bearing to x-y: linearisation vs. sigma points", xlabel="x", ylabel="y")
    ax.legend(loc="lower left", fontsize=8.5)
    save(f, "f08_unscented")


@fig("f08_imu")
def _():
    d = simulate_imu()
    gyro = np.cumsum(d.gyro) * d.dt + d.angle[0]
    comp = ComplementaryFilter(0.5).run(d.gyro, d.accel_angle, d.dt)
    kf, b, _ = imu_kalman(d.gyro, d.accel_angle, d.dt)
    f, ax = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[2.2, 1]))
    ax[0].plot(d.t, d.accel_angle, ".", color=C["sample"], ms=2, alpha=0.4, label=f"accelerometer ({rmse(d.accel_angle, d.angle):.1f}°)")
    ax[0].plot(d.t, gyro, color=C["red"], lw=1.3, label=f"gyro integrated ({rmse(gyro, d.angle):.1f}°)")
    truth_line(ax[0], d.t, d.angle)
    ax[0].plot(d.t, comp, color=C["amber"], lw=1.6, label=f"complementary ({rmse(comp, d.angle):.2f}°)")
    ax[0].plot(d.t, kf, color=C["cobalt"], label=f"Kalman ({rmse(kf, d.angle):.2f}°)")
    ax[0].set(title="Tilt from a gyro and an accelerometer (RMSE in legend)", ylabel="angle (°)", ylim=(-70, 65))
    ax[0].legend(ncol=3, loc="lower left", fontsize=8.5)
    ax[1].plot(d.t, d.bias, "--", color=C["ink"], lw=1.2, label="true gyro bias")
    ax[1].plot(d.t, b, color=C["cobalt"], label="Kalman bias estimate")
    ax[1].set(ylabel="bias (°/s)", xlabel="time (s)")
    ax[1].legend()
    save(f, "f08_imu")


@fig("f08_pendulum")
def _():
    t, s_, m = simulate_pendulum(theta0_deg=150, sigma=0.08)
    (ex, _), (ux, _) = pendulum_filters(m, 0.05, sigma=0.08, theta0_guess_deg=-60)
    f, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[2, 1]))
    for a in ax:
        a.plot(t, np.rad2deg(s_[:, 0]), "--", color=C["ink"], lw=1.3, label="true θ")
        a.plot(t, np.rad2deg(wrap_angle(ex[:, 0])), color=C["amber"], label="EKF")
        a.plot(t, np.rad2deg(wrap_angle(ux[:, 0])), color=C["cobalt"], label="UKF")
    ax[0].set(title="Pendulum seen by a camera, z = (L sin θ, −L cos θ)", xlabel="time (s)", ylabel="θ (°)")
    ax[1].set(title="First second, filters start at θ = −60°", xlabel="time (s)", xlim=(0, 1.0))
    ax[0].legend(loc="lower right")
    save(f, "f08_pendulum")


@fig("f08_tracking")
def _():
    t, tr, me = simulate_tracking_2d()
    out, sm, _ = track_2d(me, 0.1)
    f, ax = plt.subplots(figsize=(8, 5))
    ax.plot(me[:, 0], me[:, 1], ".", color=C["sample"], ms=3, alpha=0.6, label="measured")
    ax.plot(tr[:, 0], tr[:, 1], "--", color=C["ink"], lw=1.3, label="truth")
    ax.plot(out.x[:, 0], out.x[:, 2], color=C["cobalt"], label="Kalman filter")
    ax.plot(sm[:, 0], sm[:, 2], color=C["green"], label="RTS smoother")
    a = np.linspace(0, 2 * np.pi, 60)
    for i in range(10, len(t), 30):
        c = out.P[i][np.ix_([0, 2], [0, 2])]
        w, V = np.linalg.eigh(c)
        e = (V @ np.diag(np.sqrt(w * 5.991)) @ np.vstack([np.cos(a), np.sin(a)])).T + out.x[i, [0, 2]]
        ax.plot(e[:, 0], e[:, 1], color=C["cobalt"], lw=0.8)
    ax.set(aspect="equal", title="2-D constant-velocity tracking with 95% ellipses", xlabel="x (m)", ylabel="y (m)")
    ax.legend()
    save(f, "f08_tracking")


# ------------------------------------------------------ 09 choosing & tuning
@fig("f09_leaderboard")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    ranked = fh.auto_select(z, x, sc.dt, budget=40)
    f, ax = plt.subplots(figsize=(10, 4.6))
    labels = [r.label for r in ranked][::-1]
    vals = [r.metrics["rmse"] for r in ranked][::-1]
    cols = [C["cobalt"] if r.causal else C["amber"] for r in ranked][::-1]
    ax.barh(labels, vals, color=cols)
    ax.axvline(rmse(z, x), color=C["red"], ls=":", label="raw sensor")
    ax.set(title="Auto-select on the maneuvering-target scenario (blue: real-time, amber: offline)", xlabel="RMSE after tuning")
    ax.legend(loc="center right")
    save(f, "f09_leaderboard")


@fig("f09_landscape")
def _():
    t, z, x, sc = fh.load_scenario("maneuver")
    v1, v2, S = fh.sensitivity_map("gh", z, x, sc.dt, n=31)
    best = fh.tune("gh", z, x, sc.dt, budget=80)
    f, ax = plt.subplots(figsize=(7.5, 4.8))
    cs = ax.contourf(v1, v2, np.log10(S), levels=24, cmap="Blues_r")
    f.colorbar(cs, label="log₁₀ normalised RMSE")
    ax.plot(best.params["g"], best.params["h"], "*", ms=16, color=C["amber"], mec="white")
    ax.annotate("tuner's optimum", (best.params["g"], best.params["h"]), xytext=(12, 10), textcoords="offset points", color="white")
    ax.set(xscale="log", yscale="log", xlabel="g", ylabel="h", title="Error landscape of a g-h filter (maneuvering target)")
    save(f, "f09_landscape")


if __name__ == "__main__":
    only = sys.argv[1:]
    for name, fn in FIGS.items():
        if not only or any(name.startswith(o) for o in only):
            fn()
