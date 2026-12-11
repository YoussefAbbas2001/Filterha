"""Classical frequency-selective IIR filters (RC, Butterworth, Chebyshev, ...)."""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from ..base import BaseFilter

__all__ = ["FirstOrderLowPass", "IIRFilter", "DESIGNS"]

DESIGNS = ("butter", "cheby1", "cheby2", "bessel", "ellip")
DESIGN_LABELS = {
    "butter": "Butterworth (maximally flat)",
    "cheby1": "Chebyshev I (pass-band ripple)",
    "cheby2": "Chebyshev II (stop-band ripple)",
    "bessel": "Bessel (linear phase, no overshoot)",
    "ellip": "Elliptic (sharpest roll-off)",
}


class FirstOrderLowPass(BaseFilter):
    """Discrete first-order RC low-pass, parameterised by cutoff frequency.

    .. math::
        \\hat x_k = \\hat x_{k-1} + a\\,(z_k - \\hat x_{k-1}),\\qquad
        a = \\frac{\\Delta t}{RC + \\Delta t},\\; RC = \\frac{1}{2\\pi f_c}

    Mathematically the same as an EMA - but the knob is in Hertz.
    """

    name = "First-order low-pass (RC)"

    def __init__(self, cutoff_hz: float = 1.0):
        self.cutoff_hz = float(cutoff_hz)

    def alpha(self, dt):
        rc = 1.0 / (2 * math.pi * max(self.cutoff_hz, 1e-12))
        return dt / (rc + dt)

    def _run(self, z, dt):
        a = self.alpha(dt)
        est, _ = signal.lfilter([a], [1.0, a - 1.0], z, zi=[(1 - a) * z[0]])
        return est, np.r_[z[0], est[:-1]], {}

    def transfer_function(self, dt=1.0):
        a = self.alpha(dt)
        return np.array([a]), np.array([1.0, a - 1.0])


class IIRFilter(BaseFilter):
    """Higher-order IIR filter designed with :mod:`scipy.signal`.

    Parameters
    ----------
    design : {"butter", "cheby1", "cheby2", "bessel", "ellip"}
    order : int
    cutoff : float
        Cutoff as a fraction of the Nyquist frequency (0 < cutoff < 1).
    btype : {"lowpass", "highpass"}
    zero_phase : bool
        Run forwards and backwards (``sosfiltfilt``): no phase lag, doubled
        attenuation, but *non-causal*.
    ripple_db, stop_db : float
        Pass-band ripple / stop-band attenuation for Chebyshev & elliptic.
    """

    name = "IIR filter"

    def __init__(
        self,
        design: str = "butter",
        order: int = 4,
        cutoff: float = 0.1,
        btype: str = "lowpass",
        zero_phase: bool = False,
        ripple_db: float = 1.0,
        stop_db: float = 40.0,
    ):
        if design not in DESIGNS:
            raise ValueError(f"design must be one of {DESIGNS}")
        self.design = design
        self.order = max(int(order), 1)
        self.cutoff = float(np.clip(cutoff, 1e-4, 0.999))
        self.btype = btype
        self.zero_phase = bool(zero_phase)
        self.ripple_db = float(ripple_db)
        self.stop_db = float(stop_db)

    @property
    def causal(self):  # type: ignore[override]
        return not self.zero_phase

    def sos(self):
        kw = dict(N=self.order, Wn=self.cutoff, btype=self.btype, output="sos")
        if self.design == "butter":
            return signal.butter(**kw)
        if self.design == "cheby1":
            return signal.cheby1(rp=self.ripple_db, **kw)
        if self.design == "cheby2":
            return signal.cheby2(rs=self.stop_db, **kw)
        if self.design == "bessel":
            return signal.bessel(norm="phase", **kw)
        return signal.ellip(rp=self.ripple_db, rs=self.stop_db, **kw)

    def _run(self, z, dt):
        sos = self.sos()
        if self.zero_phase:
            padlen = min(3 * (2 * len(sos) + 1), len(z) - 1)
            return signal.sosfiltfilt(sos, z, padlen=max(padlen, 0)), None, {}
        x0 = z[0] if self.btype == "lowpass" else 0.0
        zi = signal.sosfilt_zi(sos) * x0
        est, _ = signal.sosfilt(sos, z, zi=zi)
        return est, None, {}

    def transfer_function(self, dt=1.0):
        return signal.sos2tf(self.sos())

    def __repr__(self):
        return (
            f"IIRFilter(design={self.design!r}, order={self.order}, cutoff={self.cutoff:g}, "
            f"btype={self.btype!r}, zero_phase={self.zero_phase})"
        )
