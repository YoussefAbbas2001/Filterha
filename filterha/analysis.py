"""Frequency- and time-domain analysis of filters."""

from __future__ import annotations

import numpy as np
from scipy import signal

from .base import BaseFilter

__all__ = ["frequency_response", "group_delay", "step_response", "impulse_response", "poles_zeros", "cutoff_frequency"]


def frequency_response(filt: BaseFilter, dt: float = 1.0, n: int = 1024):
    """Return ``(freq_hz, H)`` or ``None`` if the filter is not LTI."""
    tf = filt.transfer_function(dt)
    if tf is None:
        return None
    b, a = tf
    w, H = signal.freqz(b, a, worN=n)
    if not filt.causal:  # zero-phase versions: |H|^2 with no phase
        if getattr(filt, "zero_phase", False):
            H = np.abs(H) ** 2
        elif getattr(filt, "centered", False) or type(filt).__name__ == "SavitzkyGolay":
            H = np.abs(H)
    return w / (2 * np.pi * dt), H


def group_delay(filt: BaseFilter, dt: float = 1.0, n: int = 1024):
    """Group delay in **samples**, or ``None`` if not LTI / non-causal."""
    tf = filt.transfer_function(dt)
    if tf is None or not filt.causal:
        return None
    b, a = tf
    with np.errstate(all="ignore"):
        w, gd = signal.group_delay((b, a), w=n)
    return w / (2 * np.pi * dt), gd


def cutoff_frequency(filt: BaseFilter, dt: float = 1.0) -> float | None:
    """First frequency (Hz) where the gain drops below -3 dB."""
    fr = frequency_response(filt, dt, 4096)
    if fr is None:
        return None
    f, H = fr
    mag = np.abs(H) / max(np.abs(H[0]), 1e-12)
    below = np.nonzero(mag < 1 / np.sqrt(2))[0]
    return float(f[below[0]]) if len(below) else None


def step_response(filt: BaseFilter, n: int = 200, dt: float = 1.0, pre: int = 20):
    """Empirical step response - works for *any* filter, linear or not."""
    z = np.r_[np.zeros(pre), np.ones(n)]
    return np.arange(-pre, n) * dt, filt.run(z, dt).estimate


def impulse_response(filt: BaseFilter, n: int = 100, dt: float = 1.0):
    tf = filt.transfer_function(dt)
    if tf is None:
        z = np.zeros(n)
        z[0] = 1.0
        return np.arange(n) * dt, filt.run(np.r_[np.zeros(1), z][1:], dt).estimate
    b, a = tf
    x = np.zeros(n)
    x[0] = 1.0
    return np.arange(n) * dt, signal.lfilter(b, a, x)


def poles_zeros(filt: BaseFilter, dt: float = 1.0):
    tf = filt.transfer_function(dt)
    if tf is None:
        return None
    z, p, _ = signal.tf2zpk(*tf)
    return z, p
