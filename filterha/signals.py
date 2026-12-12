"""Synthetic signals, noise models and ready-made scenarios.

Everything is seeded and deterministic, so a scenario + seed always gives the
same data - handy for teaching and for fair filter comparisons.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "SIGNALS",
    "NOISE_KINDS",
    "make_signal",
    "add_noise",
    "Scenario",
    "SCENARIOS",
    "load_scenario",
    "estimate_noise_std",
]

SIGNALS = {
    "constant": "Constant",
    "ramp": "Ramp (constant velocity)",
    "parabola": "Parabola (constant acceleration)",
    "sine": "Sine wave",
    "multisine": "Sum of sines",
    "step": "Steps",
    "square": "Square wave",
    "chirp": "Chirp (frequency sweep)",
    "random_walk": "Random walk",
    "maneuver": "Maneuvering target",
    "seasonal": "Trend + seasonality",
    "damped": "Damped oscillation",
    "reach": "Rest-and-move (minimum-jerk reaches)",
}

NOISE_KINDS = {
    "gaussian": "Gaussian (white)",
    "uniform": "Uniform",
    "laplace": "Laplace (heavy tails)",
    "pink": "Pink (1/f, correlated)",
}


def make_signal(kind: str, n: int = 500, dt: float = 0.1, amplitude: float = 1.0, freq: float = 0.2, seed: int = 0):
    """Return ``(t, truth)`` for one of :data:`SIGNALS`.

    ``amplitude`` scales the signal, ``freq`` (Hz) is used by periodic kinds.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    T = max(t[-1], dt)
    A, f = amplitude, freq
    if kind == "constant":
        x = np.full(n, A)
    elif kind == "ramp":
        x = A * t / T * 5
    elif kind == "parabola":
        x = A * 5 * (t / T) ** 2
    elif kind == "sine":
        x = A * np.sin(2 * np.pi * f * t)
    elif kind == "multisine":
        x = A * (np.sin(2 * np.pi * f * t) + 0.5 * np.sin(2 * np.pi * 3.1 * f * t + 1) + 0.25 * np.sin(2 * np.pi * 7.3 * f * t))
    elif kind == "step":
        levels = rng.uniform(-A, A, size=max(n // 100, 2))
        x = np.repeat(levels, int(np.ceil(n / len(levels))))[:n]
    elif kind == "square":
        x = A * np.sign(np.sin(2 * np.pi * f * t) + 1e-12)
    elif kind == "chirp":
        f1 = 10 * f
        x = A * np.sin(2 * np.pi * (f * t + (f1 - f) * t**2 / (2 * T)))
    elif kind == "random_walk":
        x = np.cumsum(rng.normal(0, A * np.sqrt(dt) * 0.3, n))
    elif kind == "maneuver":
        acc = np.zeros(n)
        k1, k2, k3 = int(0.3 * n), int(0.45 * n), int(0.7 * n)
        acc[k1:k2] = 1.0
        acc[k3:] = -0.6
        v = 0.5 + np.cumsum(acc) * dt * A / max(T, 1) * 10
        x = np.cumsum(v) * dt
    elif kind == "seasonal":
        x = A * (0.3 * t / T * 5 + np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t + 0.5))
    elif kind == "reach":
        n_moves = max(n // 150, 2)
        targets = rng.uniform(-A, A, n_moves + 1)
        x = np.empty(n)
        seg = int(np.ceil(n / n_moves))
        for i in range(n_moves):
            k0, k1 = i * seg, min((i + 1) * seg, n)
            m = k1 - k0
            move = max(int(0.25 * m), 2)  # 25% moving, 75% resting
            s_ = np.clip(np.arange(m) / move, 0, 1)
            blend = 10 * s_**3 - 15 * s_**4 + 6 * s_**5  # minimum-jerk profile
            x[k0:k1] = targets[i] + (targets[i + 1] - targets[i]) * blend
    elif kind == "damped":
        x = A * np.exp(-t / (0.4 * T)) * np.cos(2 * np.pi * f * t)
    else:
        raise ValueError(f"unknown signal kind {kind!r}")
    return t, x.astype(float)


def _pink(n, rng):
    white = rng.normal(size=n)
    spec = np.fft.rfft(white)
    freqs = np.arange(len(spec))
    freqs[0] = 1
    pink = np.fft.irfft(spec / np.sqrt(freqs), n)
    return pink / pink.std()


def add_noise(
    truth,
    sigma: float = 0.2,
    kind: str = "gaussian",
    outlier_prob: float = 0.0,
    outlier_scale: float = 10.0,
    bias: float = 0.0,
    drift: float = 0.0,
    dropout_prob: float = 0.0,
    quantization: float = 0.0,
    seed: int = 1,
    dt: float = 1.0,
):
    """Corrupt a clean signal with a realistic sensor model.

    Parameters
    ----------
    sigma : float
        Standard deviation of the main noise.
    kind : str
        One of :data:`NOISE_KINDS`.
    outlier_prob, outlier_scale : float
        Probability of an impulsive outlier and its size in units of sigma.
    bias, drift : float
        Constant offset and linear drift per second.
    dropout_prob : float
        Probability of a missing sample (NaN).
    quantization : float
        ADC step size (0 = off).
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(truth, float)
    n = len(x)
    if kind == "gaussian":
        e = rng.normal(0, 1, n)
    elif kind == "uniform":
        e = rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    elif kind == "laplace":
        e = rng.laplace(0, 1 / np.sqrt(2), n)
    elif kind == "pink":
        e = _pink(n, rng)
    else:
        raise ValueError(f"unknown noise kind {kind!r}")
    z = x + sigma * e + bias + drift * np.arange(n) * dt
    if outlier_prob > 0:
        mask = rng.random(n) < outlier_prob
        z[mask] += rng.choice([-1, 1], mask.sum()) * outlier_scale * max(sigma, 1e-9) * rng.uniform(0.5, 1.5, mask.sum())
    if quantization > 0:
        z = np.round(z / quantization) * quantization
    if dropout_prob > 0:
        z[rng.random(n) < dropout_prob] = np.nan
    return z


def estimate_noise_std(z) -> float:
    """Robust estimate of white measurement noise sigma from the data alone.

    Uses the MAD of second differences: for white noise the second difference
    has variance 6 sigma^2, while a smooth signal contributes almost nothing.
    """
    z = np.asarray(z, float)
    z = z[~np.isnan(z)]
    if len(z) < 4:
        return float(np.std(z)) if len(z) else 0.0
    d2 = np.diff(z, 2)
    mad = np.median(np.abs(d2 - np.median(d2)))
    return float(1.4826 * mad / np.sqrt(6))


@dataclass
class Scenario:
    """A named, reproducible dataset used by the app, tests and docs."""

    key: str
    title: str
    story: str
    signal: str
    n: int = 600
    dt: float = 0.1
    amplitude: float = 1.0
    freq: float = 0.1
    noise: dict = field(default_factory=lambda: {"sigma": 0.3})
    units: tuple[str, str] = ("s", "")
    suggested: tuple[str, ...] = ()

    def generate(self, seed: int = 0):
        t, x = make_signal(self.signal, self.n, self.dt, self.amplitude, self.freq, seed=seed)
        z = add_noise(x, seed=seed + 1, dt=self.dt, **self.noise)
        return t, z, x


SCENARIOS: dict[str, Scenario] = {
    s.key: s
    for s in [
        Scenario(
            "weight",
            "Bathroom scale (the classic g-h example)",
            "A person slowly gains weight; the scale is noisy. Estimate the true weight.",
            "ramp",
            n=120,
            dt=1.0,
            amplitude=1.0,
            noise={"sigma": 1.5},
            units=("day", "kg"),
            suggested=("gh", "holt", "kalman"),
        ),
        Scenario(
            "robot",
            "Robot moving at constant velocity",
            "Wheel odometry is unavailable; a noisy range sensor measures position at 10 Hz.",
            "ramp",
            n=500,
            dt=0.1,
            amplitude=4.0,
            noise={"sigma": 0.5},
            units=("s", "m"),
            suggested=("kalman", "gh", "holt"),
        ),
        Scenario(
            "maneuver",
            "Maneuvering target",
            "A vehicle cruises, accelerates, then brakes. Constant-velocity filters lag during maneuvers.",
            "maneuver",
            n=600,
            dt=0.05,
            amplitude=2.0,
            noise={"sigma": 0.4},
            units=("s", "m"),
            suggested=("kalman", "ghk", "one_euro"),
        ),
        Scenario(
            "temperature",
            "Temperature sensor with glitches",
            "A slowly varying temperature; the cable occasionally produces huge spikes and dropped samples.",
            "random_walk",
            n=600,
            dt=1.0,
            amplitude=0.15,
            noise={"sigma": 0.15, "outlier_prob": 0.03, "outlier_scale": 15, "dropout_prob": 0.02},
            units=("s", "°C"),
            suggested=("median", "kalman"),
        ),
        Scenario(
            "seasonal",
            "Energy demand (trend + daily cycle)",
            "Hourly demand grows slowly and repeats every 24 samples.",
            "seasonal",
            n=24 * 21,
            dt=1.0,
            amplitude=1.0,
            freq=1 / 24,
            noise={"sigma": 0.25},
            units=("h", "GW"),
            suggested=("holt_winters", "savgol"),
        ),
        Scenario(
            "audio",
            "Noisy multi-tone signal",
            "Three tones buried in noise. Separate the signal band from the hiss.",
            "multisine",
            n=1000,
            dt=0.01,
            amplitude=1.0,
            freq=1.0,
            noise={"sigma": 0.5},
            units=("s", "V"),
            suggested=("iir", "savgol"),
        ),
        Scenario(
            "steps",
            "Step changes (set-point)",
            "A set-point jumps between levels. Good smoothing must not smear the edges.",
            "step",
            n=600,
            dt=0.1,
            amplitude=2.0,
            noise={"sigma": 0.3},
            units=("s", ""),
            suggested=("median", "one_euro", "savgol"),
        ),
        Scenario(
            "chirp",
            "Chirp (frequency sweep)",
            "Frequency increases with time - shows where each filter starts to attenuate and lag.",
            "chirp",
            n=1000,
            dt=0.01,
            amplitude=1.0,
            freq=0.2,
            noise={"sigma": 0.2},
            units=("s", ""),
            suggested=("iir", "one_euro"),
        ),
        Scenario(
            "hand",
            "Hand-tracking jitter",
            "A hand rests, then moves quickly. Remove jitter at rest without adding lag in motion.",
            "reach",
            n=900,
            dt=1 / 60,
            amplitude=0.3,
            noise={"sigma": 0.01},
            units=("s", "m"),
            suggested=("one_euro", "kalman"),
        ),
    ]
}


def load_scenario(key: str, seed: int = 0):
    """Return ``(t, z, truth, scenario)``."""
    sc = SCENARIOS[key]
    t, z, x = sc.generate(seed)
    return t, z, x, sc
