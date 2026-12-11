"""Window based smoothers: SMA, WMA, median and Savitzky-Golay."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import ndimage, signal

from ..base import BaseFilter

__all__ = ["MovingAverage", "WeightedMovingAverage", "MedianFilter", "SavitzkyGolay"]


def _trailing_mean(z: np.ndarray, w: int) -> np.ndarray:
    """Causal moving average; the first w-1 samples use an expanding window."""
    c = np.cumsum(np.insert(z, 0, 0.0))
    out = np.empty_like(z)
    k = np.arange(len(z))
    lo = np.maximum(k - w + 1, 0)
    out[:] = (c[k + 1] - c[lo]) / (k + 1 - lo)
    return out


class MovingAverage(BaseFilter):
    """Simple moving average (boxcar / FIR with equal taps).

    .. math:: \\hat x_k = \\frac{1}{N}\\sum_{i=0}^{N-1} z_{k-i}

    Parameters
    ----------
    window : int
        Number of samples averaged (N).
    centered : bool
        If True the window is centred on k (zero phase, *non-causal*).
    """

    name = "Moving average (SMA)"

    def __init__(self, window: int = 10, centered: bool = False):
        self.window = max(int(window), 1)
        self.centered = bool(centered)

    @property
    def causal(self):  # type: ignore[override]
        return not self.centered

    def _run(self, z, dt):
        w = min(self.window, len(z))
        if self.centered:
            est = ndimage.uniform_filter1d(z, size=w, mode="nearest")
            return est, None, {}
        est = _trailing_mean(z, w)
        pred = np.r_[z[0], est[:-1]]
        return est, pred, {}

    def transfer_function(self, dt=1.0):
        return np.ones(self.window) / self.window, np.array([1.0])


class WeightedMovingAverage(BaseFilter):
    """Linearly weighted moving average (newest sample has weight N).

    .. math:: \\hat x_k = \\frac{\\sum_{i=0}^{N-1}(N-i)\\,z_{k-i}}{\\sum_{i=0}^{N-1}(N-i)}

    Less lag than an SMA of the same length, slightly less smoothing.
    """

    name = "Weighted moving average (WMA)"

    def __init__(self, window: int = 10):
        self.window = max(int(window), 1)

    def _taps(self):
        w = np.arange(self.window, 0, -1, dtype=float)  # newest first
        return w / w.sum()

    def _run(self, z, dt):
        w = min(self.window, len(z))
        taps = np.arange(w, 0, -1, dtype=float)
        num = np.convolve(z, taps)[: len(z)]
        den = np.convolve(np.ones_like(z), taps)[: len(z)]
        est = num / den
        pred = np.r_[z[0], est[:-1]]
        return est, pred, {}

    def transfer_function(self, dt=1.0):
        return self._taps(), np.array([1.0])


class MedianFilter(BaseFilter):
    """Running median - the go-to filter for impulsive noise / outliers.

    Non-linear, so it has no transfer function. A median of N samples removes
    up to (N-1)/2 consecutive outliers while preserving sharp edges.
    """

    name = "Median filter"

    def __init__(self, window: int = 5, centered: bool = False):
        self.window = max(int(window), 1)
        self.centered = bool(centered)

    @property
    def causal(self):  # type: ignore[override]
        return not self.centered

    def _run(self, z, dt):
        w = min(self.window, len(z))
        if self.centered:
            return ndimage.median_filter(z, size=w, mode="nearest"), None, {}
        padded = np.r_[np.full(w - 1, z[0]), z]
        est = np.median(sliding_window_view(padded, w), axis=1)
        pred = np.r_[z[0], est[:-1]]
        return est, pred, {}


class SavitzkyGolay(BaseFilter):
    """Savitzky-Golay smoother: local least-squares polynomial fit.

    Keeps peak heights and widths much better than a moving average of the
    same length. Centred window, so it is *non-causal* (offline use).
    """

    name = "Savitzky-Golay"
    causal = False

    def __init__(self, window: int = 21, polyorder: int = 3):
        self.window = int(window)
        self.polyorder = int(polyorder)

    def _fixed(self, n):
        w = max(self.window, self.polyorder + 2)
        w = w if w % 2 else w + 1
        w = min(w, n if n % 2 else n - 1)
        p = min(self.polyorder, w - 1)
        return w, p

    def _run(self, z, dt):
        if len(z) < 3:
            return z.copy(), None, {}
        w, p = self._fixed(len(z))
        est = signal.savgol_filter(z, w, p, mode="interp")
        deriv = signal.savgol_filter(z, w, p, deriv=1, delta=dt, mode="interp") if p >= 1 else None
        extras = {"velocity": deriv} if deriv is not None else {}
        return est, None, extras

    def transfer_function(self, dt=1.0):
        w, p = self._fixed(10**6)
        return signal.savgol_coeffs(w, p), np.array([1.0])
