"""Catalogue of every filter with UI-friendly parameter specifications.

The Streamlit app, the tuner and the docs are all driven from this table, so
adding a filter here is enough to make it appear everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import BaseFilter
from .filters import (
    ExponentialSmoothing,
    FirstOrderLowPass,
    GHFilter,
    GHKFilter,
    HoltLinear,
    HoltWinters,
    IIRFilter,
    KalmanSmoother1D,
    MedianFilter,
    MovingAverage,
    OneEuroFilter,
    SavitzkyGolay,
    ScalerFilter,
    WeightedMovingAverage,
)
from .filters.iir import DESIGN_LABELS
from .filters.kalman import MODELS

__all__ = ["ParamSpec", "FilterSpec", "REGISTRY", "CATEGORIES", "create", "get"]


@dataclass
class ParamSpec:
    name: str
    label: str
    kind: str  # "float" | "int" | "bool" | "choice"
    default: Any
    low: float | None = None
    high: float | None = None
    step: float | None = None
    log: bool = False
    choices: dict | None = None  # value -> label
    help: str = ""
    tunable: bool = True


@dataclass
class FilterSpec:
    key: str
    name: str
    category: str
    cls: type[BaseFilter]
    params: list[ParamSpec]
    summary: str
    when: str
    doc: str
    icon: str = "📈"
    lti: bool = True
    tags: tuple[str, ...] = field(default_factory=tuple)

    def defaults(self) -> dict:
        return {p.name: p.default for p in self.params}

    def create(self, **params) -> BaseFilter:
        kw = self.defaults()
        kw.update({k: v for k, v in params.items() if k in kw})
        return self.cls(**kw)

    def tunable(self) -> list[ParamSpec]:
        return [p for p in self.params if p.tunable and p.kind in ("float", "int")]


P = ParamSpec

CATEGORIES = {
    "Moving average": "Average a window of recent samples.",
    "Exponential smoothing": "Exponentially decaying memory of the past (Brown, Holt, Winters).",
    "α-β (g-h) family": "Fixed-gain predictor-correctors with a motion model.",
    "Classical IIR": "Frequency-selective filters designed in the frequency domain.",
    "Adaptive": "Smoothing that adapts to how fast the signal moves.",
    "Kalman": "Optimal Bayesian estimation with explicit noise models.",
}

_SPECS = [
    FilterSpec(
        "sma",
        "Moving average (SMA)",
        "Moving average",
        MovingAverage,
        [
            P("window", "Window length N", "int", 10, 1, 200, 1, help="Samples averaged. Lag ≈ (N−1)/2 samples."),
            P("centered", "Centered (zero-phase, offline)", "bool", False, tunable=False),
        ],
        "Mean of the last N samples.",
        "Quick baseline; white noise on slowly-varying signals.",
        "02-moving-average.md",
        "▭",
        tags=("fir", "simple"),
    ),
    FilterSpec(
        "wma",
        "Weighted moving average",
        "Moving average",
        WeightedMovingAverage,
        [P("window", "Window length N", "int", 10, 1, 200, 1, help="Newest sample weight N, oldest 1.")],
        "Linearly weighted average, newest samples count more.",
        "Need a bit less lag than SMA with similar cost.",
        "02-moving-average.md",
        "◿",
        tags=("fir",),
    ),
    FilterSpec(
        "median",
        "Median filter",
        "Moving average",
        MedianFilter,
        [
            P("window", "Window length N", "int", 5, 1, 101, 2, help="Removes up to (N−1)/2 consecutive outliers."),
            P("centered", "Centered (offline)", "bool", False, tunable=False),
        ],
        "Running median - robust to spikes, preserves edges.",
        "Impulsive noise, outliers, salt-and-pepper glitches.",
        "02-moving-average.md",
        "⫶",
        lti=False,
        tags=("robust", "nonlinear"),
    ),
    FilterSpec(
        "savgol",
        "Savitzky-Golay",
        "Moving average",
        SavitzkyGolay,
        [
            P("window", "Window length", "int", 21, 5, 201, 2, help="Odd number of samples in each local fit."),
            P("polyorder", "Polynomial order", "int", 3, 1, 6, 1, help="Higher keeps sharper peaks, smooths less."),
        ],
        "Local least-squares polynomial fit (offline).",
        "Offline smoothing that must keep peak shape; spectroscopy; derivatives.",
        "02-moving-average.md",
        "∿",
        tags=("offline", "fir"),
    ),
    FilterSpec(
        "ema",
        "Exponential smoothing (EMA)",
        "Exponential smoothing",
        ExponentialSmoothing,
        [P("alpha", "Smoothing factor α", "float", 0.2, 0.001, 1.0, 0.001, log=True, help="1 = no smoothing; small = heavy smoothing.")],
        "x̂ₖ = α·zₖ + (1−α)·x̂ₖ₋₁ - one multiply-add per sample.",
        "Tiny memory footprint, embedded MCUs, level signals.",
        "03-exponential-smoothing.md",
        "⤵",
        tags=("iir", "simple"),
    ),
    FilterSpec(
        "holt",
        "Holt linear (double exp.)",
        "Exponential smoothing",
        HoltLinear,
        [
            P("alpha", "Level α", "float", 0.3, 0.001, 1.0, 0.001, log=True),
            P("beta", "Trend β", "float", 0.05, 0.0001, 1.0, 0.0001, log=True),
            P("phi", "Trend damping φ", "float", 1.0, 0.8, 1.0, 0.005, help="φ<1 damps the trend (Gardner)."),
        ],
        "Level + trend: follows ramps with no steady-state lag.",
        "Signals with a trend; forecasting a few steps ahead.",
        "03-exponential-smoothing.md",
        "↗",
        tags=("trend",),
    ),
    FilterSpec(
        "holt_winters",
        "Holt-Winters (triple exp.)",
        "Exponential smoothing",
        HoltWinters,
        [
            P("alpha", "Level α", "float", 0.2, 0.001, 1.0, 0.001, log=True),
            P("beta", "Trend β", "float", 0.02, 0.0001, 1.0, 0.0001, log=True),
            P("gamma", "Season γ", "float", 0.2, 0.001, 1.0, 0.001, log=True),
            P("period", "Season length m", "int", 24, 2, 400, 1, help="Samples per cycle.", tunable=False),
        ],
        "Level + trend + repeating season.",
        "Periodic data with known period: demand, traffic, daily cycles.",
        "03-exponential-smoothing.md",
        "≋",
        lti=False,
        tags=("seasonal",),
    ),
    FilterSpec(
        "scaler",
        "Scaler (g) filter",
        "α-β (g-h) family",
        ScalerFilter,
        [
            P("scale_factor", "Gain g", "float", 0.4, 0.001, 1.0, 0.001, log=True, help="Fraction of the residual accepted."),
            P("gain_rate", "Known rate (units/s)", "float", 0.0, -10.0, 10.0, 0.01, tunable=False),
        ],
        "The original Filterha filter: predict with a known rate, correct with g.",
        "You already know the rate of change.",
        "04-gh-filters.md",
        "g",
        tags=("legacy",),
    ),
    FilterSpec(
        "gh",
        "g-h (α-β) filter",
        "α-β (g-h) family",
        GHFilter,
        [
            P("g", "Position gain g (α)", "float", 0.4, 0.001, 1.0, 0.001, log=True),
            P("h", "Velocity gain h (β)", "float", 0.05, 0.0001, 1.0, 0.0001, log=True),
        ],
        "Estimates position *and* velocity with two fixed gains.",
        "Tracking with roughly constant velocity; cheap radar/encoder smoothing.",
        "04-gh-filters.md",
        "αβ",
        tags=("tracking",),
    ),
    FilterSpec(
        "ghk",
        "g-h-k (α-β-γ) filter",
        "α-β (g-h) family",
        GHKFilter,
        [
            P("g", "Position gain g", "float", 0.5, 0.001, 1.0, 0.001, log=True),
            P("h", "Velocity gain h", "float", 0.1, 0.0001, 1.0, 0.0001, log=True),
            P("k", "Acceleration gain k", "float", 0.01, 0.00001, 0.5, 0.00001, log=True),
        ],
        "Adds an acceleration state - no lag on accelerating targets.",
        "Maneuvering targets, parabolic motion.",
        "04-gh-filters.md",
        "αβγ",
        tags=("tracking",),
    ),
    FilterSpec(
        "rc",
        "First-order low-pass (RC)",
        "Classical IIR",
        FirstOrderLowPass,
        [P("cutoff_hz", "Cutoff frequency (Hz)", "float", 1.0, 0.001, 50.0, 0.001, log=True)],
        "Analog RC low-pass, discretised - the EMA with a knob in Hertz.",
        "You think in frequencies; anti-jitter for sensors.",
        "05-iir-filters.md",
        "RC",
        tags=("iir",),
    ),
    FilterSpec(
        "iir",
        "IIR low/high-pass",
        "Classical IIR",
        IIRFilter,
        [
            P("design", "Design", "choice", "butter", choices=DESIGN_LABELS, tunable=False),
            P("order", "Order", "int", 4, 1, 10, 1, help="Steeper roll-off, more phase lag."),
            P("cutoff", "Cutoff (× Nyquist)", "float", 0.1, 0.001, 0.99, 0.001, log=True, help="fc / (fs/2)."),
            P("btype", "Type", "choice", "lowpass", choices={"lowpass": "Low-pass", "highpass": "High-pass"}, tunable=False),
            P("zero_phase", "Zero-phase (filtfilt, offline)", "bool", False, tunable=False),
        ],
        "Butterworth, Chebyshev, Bessel or elliptic designs.",
        "Noise lives in a known frequency band; audio, vibration, biosignals.",
        "05-iir-filters.md",
        "∫",
        tags=("iir", "frequency"),
    ),
    FilterSpec(
        "one_euro",
        "One Euro (1€) filter",
        "Adaptive",
        OneEuroFilter,
        [
            P("min_cutoff", "Min cutoff (Hz)", "float", 1.0, 0.001, 20.0, 0.001, log=True, help="Lower = less jitter at rest."),
            P("beta", "Speed coefficient β", "float", 0.01, 0.00001, 10.0, 0.00001, log=True, help="Higher = less lag when moving fast."),
            P("d_cutoff", "Derivative cutoff (Hz)", "float", 1.0, 0.01, 20.0, 0.01, log=True, tunable=False),
        ],
        "Low-pass whose cutoff rises with speed: smooth at rest, responsive in motion.",
        "Human input, pointers, hand/pose tracking, UI.",
        "06-adaptive-filters.md",
        "1€",
        lti=False,
        tags=("adaptive",),
    ),
    FilterSpec(
        "kalman",
        "Kalman filter",
        "Kalman",
        KalmanSmoother1D,
        [
            P("model", "Motion model", "choice", "velocity", choices=MODELS, tunable=False),
            P("q", "Process noise q", "float", 0.1, 1e-6, 1e3, 1e-6, log=True, help="How much the truth can wander."),
            P("r", "Measurement noise R (σ²)", "float", 0.25, 1e-6, 1e3, 1e-6, log=True, help="Sensor variance."),
            P("smoother", "RTS smoother (offline)", "bool", False, tunable=False),
        ],
        "Optimal linear estimator with uncertainty bounds and velocity.",
        "You can describe the motion and the sensor noise; sensor fusion; need ± confidence.",
        "07-kalman-filter.md",
        "K",
        tags=("optimal", "tracking"),
    ),
]

REGISTRY: dict[str, FilterSpec] = {s.key: s for s in _SPECS}


def get(key: str) -> FilterSpec:
    return REGISTRY[key]


def create(key: str, **params) -> BaseFilter:
    """Instantiate a filter from its registry key: ``create('ema', alpha=0.1)``."""
    return REGISTRY[key].create(**params)
