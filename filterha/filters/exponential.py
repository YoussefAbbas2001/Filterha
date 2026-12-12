"""Exponential smoothing family (Brown, Holt, Holt-Winters)."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from ..base import BaseFilter, RecursiveFilter

__all__ = [
    "ExponentialSmoothing",
    "HoltLinear",
    "HoltWinters",
    "alpha_from_half_life",
    "alpha_from_span",
    "alpha_from_time_constant",
]


def alpha_from_span(span: float) -> float:
    """alpha equivalent to an N-sample SMA (same average age): 2/(N+1)."""
    return 2.0 / (span + 1.0)


def alpha_from_half_life(half_life: float) -> float:
    """alpha such that a sample's weight halves after ``half_life`` samples."""
    return 1.0 - 0.5 ** (1.0 / half_life)


def alpha_from_time_constant(tau: float, dt: float) -> float:
    """alpha of a first-order RC low-pass with time constant tau (seconds)."""
    return dt / (tau + dt)


class ExponentialSmoothing(BaseFilter):
    """Simple exponential smoothing / exponential moving average (EMA).

    .. math:: \\hat x_k = \\alpha z_k + (1-\\alpha)\\,\\hat x_{k-1}

    Equivalent to a first-order IIR low-pass. Implemented with
    :func:`scipy.signal.lfilter`, so it runs at C speed.
    """

    name = "Exponential smoothing (EMA)"

    def __init__(self, alpha: float = 0.2):
        self.alpha = float(np.clip(alpha, 1e-6, 1.0))

    def _run(self, z, dt):
        a = self.alpha
        b, den = [a], [1.0, a - 1.0]
        est, _ = signal.lfilter(b, den, z, zi=[(1 - a) * z[0]])
        pred = np.r_[z[0], est[:-1]]
        return est, pred, {}

    def transfer_function(self, dt=1.0):
        a = self.alpha
        return np.array([a]), np.array([1.0, a - 1.0])

    @property
    def equivalent_window(self) -> float:
        """SMA length with the same average sample age: (2 - alpha)/alpha."""
        return (2.0 - self.alpha) / self.alpha


class HoltLinear(RecursiveFilter):
    """Holt's linear (double) exponential smoothing - level + trend.

    .. math::
        \\ell_k &= \\alpha z_k + (1-\\alpha)(\\ell_{k-1} + \\phi b_{k-1})\\\\
        b_k &= \\beta(\\ell_k - \\ell_{k-1}) + (1-\\beta)\\,\\phi b_{k-1}

    ``phi < 1`` gives the damped-trend variant (Gardner & McKenzie, 1985).
    Tracks ramps without the steady-state lag of an EMA.
    """

    name = "Holt linear (double exp.)"

    def __init__(self, alpha: float = 0.3, beta: float = 0.05, phi: float = 1.0):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.phi = float(phi)
        self.reset()

    def reset(self, z0=None):
        self._level = 0.0 if z0 is None else float(z0)
        self._trend = 0.0
        self._prev_level = self._level
        self._dt = 1.0

    def predict(self, dt=1.0):
        self._dt = dt
        self._prev_level = self._level
        self._pred = self._level + self.phi * self._trend
        self._level = self._pred
        self._trend = self.phi * self._trend
        return self._pred

    def correct(self, z):
        a, b = self.alpha, self.beta
        level = a * z + (1 - a) * self._level
        self._trend = b * (level - self._prev_level) + (1 - b) * self._trend
        self._level = level
        return level

    def _output(self):
        return self._level

    def _extras(self):
        return {"velocity": self._trend / self._dt}

    def transfer_function(self, dt=1.0):
        # Holt's method is an alpha-beta filter with g = alpha, h = alpha*beta
        from .gh import closed_loop_tf

        F = np.array([[1.0, self.phi], [0.0, self.phi]])
        K = np.array([[self.alpha], [self.alpha * self.beta]])
        return closed_loop_tf(F, K, np.array([[1.0, 0.0]]))


class HoltWinters(BaseFilter):
    """Holt-Winters additive triple exponential smoothing (level+trend+season).

    .. math::
        \\ell_k &= \\alpha(z_k - s_{k-m}) + (1-\\alpha)(\\ell_{k-1}+b_{k-1})\\\\
        b_k &= \\beta(\\ell_k-\\ell_{k-1}) + (1-\\beta)b_{k-1}\\\\
        s_k &= \\gamma(z_k-\\ell_{k-1}-b_{k-1}) + (1-\\gamma)s_{k-m}

    The smoothed signal is :math:`\\ell_k + s_k`. ``period`` is the season
    length *m* in samples.
    """

    name = "Holt-Winters (triple exp.)"

    def __init__(self, alpha: float = 0.2, beta: float = 0.02, gamma: float = 0.2, period: int = 50):
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.period = max(int(period), 2)

    def _run(self, z, dt):
        n, m = len(z), self.period
        a, b_, g = self.alpha, self.beta, self.gamma
        if n < 2 * m:  # not enough data for a seasonal start - degrade to Holt
            res = HoltLinear(a, b_)._run(z, dt)
            res[2]["season"] = np.zeros(n)
            return res
        level = float(np.mean(z[:m]))
        trend = float((np.mean(z[m : 2 * m]) - level) / m)
        season = list(z[:m] - level)
        est = np.empty(n)
        pred = np.empty(n)
        lv = np.empty(n)
        tr = np.empty(n)
        se = np.empty(n)
        for k in range(n):
            s_old = season[k % m]
            pred[k] = level + trend + s_old
            new_level = a * (z[k] - s_old) + (1 - a) * (level + trend)
            new_trend = b_ * (new_level - level) + (1 - b_) * trend
            s_new = g * (z[k] - level - trend) + (1 - g) * s_old
            season[k % m] = s_new
            level, trend = new_level, new_trend
            est[k] = level + s_new
            lv[k], tr[k], se[k] = level, trend / dt, s_new
        return est, pred, {"level": lv, "velocity": tr, "season": se}


def ema_cutoff_hz(alpha: float, dt: float) -> float:
    """-3 dB cutoff frequency (Hz) of an EMA with smoothing factor alpha."""
    # |H(e^jw)|^2 = 1/2  ->  cos w = 1 - a^2 / (2(1-a))
    a = float(alpha)
    if a >= 1:
        return 0.5 / dt
    c = 1 - a * a / (2 * (1 - a))
    c = max(min(c, 1.0), -1.0)
    return math.acos(c) / (2 * math.pi * dt)
