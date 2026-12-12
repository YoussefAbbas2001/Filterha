"""Adaptive smoothers whose amount of smoothing changes with the signal."""

from __future__ import annotations

import math

from ..base import RecursiveFilter

__all__ = ["OneEuroFilter"]


def _smoothing_factor(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2 * math.pi * max(cutoff, 1e-12))
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter(RecursiveFilter):
    """The 1€ filter (Casiez, Roussel & Vogel, CHI 2012).

    A first-order low-pass whose cutoff rises with the (smoothed) speed of the
    signal:

    .. math:: f_c = f_{c,\\min} + \\beta\\,|\\dot{\\hat x}|

    Slow movement -> low cutoff -> little jitter. Fast movement -> high
    cutoff -> little lag. Very popular for pointing devices, hand / pose
    tracking and any human-in-the-loop signal.

    Parameters
    ----------
    min_cutoff : float
        Minimum cutoff frequency in Hz (decrease to reduce jitter).
    beta : float
        Speed coefficient (increase to reduce lag).
    d_cutoff : float
        Cutoff (Hz) used to smooth the derivative.
    """

    name = "One Euro (1€) filter"

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self.reset()

    def reset(self, z0=None):
        self._x = 0.0 if z0 is None else float(z0)
        self._dx = 0.0
        self._dt = 1.0
        self._fc = self.min_cutoff

    def predict(self, dt=1.0):
        self._dt = dt
        return self._x  # zero-order hold

    def correct(self, z):
        dt = self._dt
        raw_dx = (z - self._x) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        self._dx = a_d * raw_dx + (1 - a_d) * self._dx
        self._fc = self.min_cutoff + self.beta * abs(self._dx)
        a = _smoothing_factor(dt, self._fc)
        self._x = a * z + (1 - a) * self._x
        return self._x

    def _output(self):
        return self._x

    def _extras(self):
        return {"velocity": self._dx, "cutoff_hz": self._fc}
