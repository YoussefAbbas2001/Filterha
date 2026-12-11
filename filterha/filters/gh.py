"""The g-h (alpha-beta) family of fixed-gain tracking filters.

These are the ancestors of the Kalman filter: predict with a simple motion
model, then correct the prediction by a fixed fraction of the residual.

* :class:`ScalerFilter` - the original Filterha "g filter" (known rate)
* :class:`GHFilter`     - alpha-beta filter (position + velocity)
* :class:`GHKFilter`    - alpha-beta-gamma filter (+ acceleration)
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

from ..base import RecursiveFilter

__all__ = [
    "ScalerFilter",
    "GHFilter",
    "GHKFilter",
    "critically_damped_gh",
    "benedict_bordner_h",
    "kalata_gh",
]


def closed_loop_tf(F: np.ndarray, K: np.ndarray, H: np.ndarray):
    """(b, a) from measurement z_k to estimate H x_k|k of a fixed-gain filter.

    With s_k = (I - K H) F s_{k-1} + K z_k and y_k = H s_k.
    """
    n = F.shape[0]
    A = (np.eye(n) - K @ H) @ F
    b, a = signal.ss2tf(A, K, H @ A, H @ K)
    return np.atleast_1d(np.squeeze(b)), np.atleast_1d(a)


# --------------------------------------------------------------- gain helpers
def critically_damped_gh(theta: float) -> tuple[float, float]:
    """g, h giving a critically damped response (Brookner, 1998).

    ``theta`` in (0, 1): larger = more smoothing, slower response.
    """
    return 1.0 - theta**2, (1.0 - theta) ** 2


def benedict_bordner_h(g: float) -> float:
    """Benedict-Bordner (1962) optimal h for a given g: h = g^2 / (2 - g)."""
    return g * g / (2.0 - g)


def kalata_gh(tracking_index: float) -> tuple[float, float]:
    """Steady-state optimal (Kalman) g, h for the tracking index (Kalata, 1984).

    ``tracking_index = sigma_accel * dt**2 / sigma_meas``.
    """
    lam = float(tracking_index)
    r = math.sqrt(lam * lam + 8 * lam)
    g = -(lam * lam + 8 * lam - (lam + 4) * r) / 8.0
    h = (lam * lam + 4 * lam - lam * r) / 4.0
    return g, h


# ------------------------------------------------------------------- filters
class ScalerFilter(RecursiveFilter):
    """The original Filterha filter: a *g filter* with a known constant rate.

    .. math::
        \\hat x_{k|k-1} &= \\hat x_{k-1} + \\dot x\\,\\Delta t\\\\
        \\hat x_k &= \\hat x_{k|k-1} + g\\,(z_k - \\hat x_{k|k-1})

    ``scale_factor`` (g) and ``gain_rate`` (known rate) keep the old names
    from the first version of the repository.
    """

    name = "Scaler (g) filter"

    def __init__(self, scale_factor: float = 0.4, gain_rate: float = 0.0, init_estimate: float | None = None):
        self.scale_factor = float(scale_factor)
        self.gain_rate = float(gain_rate)
        self.init_estimate = init_estimate
        self.reset()

    def reset(self, z0=None):
        x0 = self.init_estimate if self.init_estimate is not None else z0
        self._x = 0.0 if x0 is None else float(x0)

    def predict(self, dt=1.0):
        self._x = self._x + self.gain_rate * dt
        return self._x

    def correct(self, z):
        self._x = self._x + self.scale_factor * (z - self._x)
        return self._x

    def _output(self):
        return self._x

    def transfer_function(self, dt=1.0):
        g = self.scale_factor  # the known rate is an input offset, not dynamics
        return np.array([g]), np.array([1.0, g - 1.0])


class GHFilter(RecursiveFilter):
    """alpha-beta (g-h) filter with a constant-velocity model.

    .. math::
        x^- &= x + \\dot x\\,\\Delta t, \\qquad r = z - x^-\\\\
        x &= x^- + g\\,r, \\qquad \\dot x = \\dot x + \\frac{h}{\\Delta t}\\,r

    Stable for ``0 < g < 1`` and ``0 < h < 2(2-g)``.
    """

    name = "g-h (alpha-beta) filter"

    def __init__(self, g: float = 0.4, h: float = 0.05, dx0: float = 0.0):
        self.g = float(g)
        self.h = float(h)
        self.dx0 = float(dx0)
        self.reset()

    def reset(self, z0=None):
        self._x = 0.0 if z0 is None else float(z0)
        self._dx = self.dx0
        self._dt = 1.0
        self._r = 0.0

    def predict(self, dt=1.0):
        self._dt = dt
        self._x = self._x + self._dx * dt
        return self._x

    def correct(self, z):
        r = z - self._x
        self._r = r
        self._x += self.g * r
        self._dx += self.h * r / self._dt
        return self._x

    def _output(self):
        return self._x

    @property
    def velocity(self) -> float:
        """Current velocity estimate (units per second)."""
        return self._dx

    def _extras(self):
        return {"velocity": self._dx, "residual": self._r}

    def transfer_function(self, dt=1.0):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        K = np.array([[self.g], [self.h / dt]])
        return closed_loop_tf(F, K, np.array([[1.0, 0.0]]))


class GHKFilter(RecursiveFilter):
    """alpha-beta-gamma (g-h-k) filter with a constant-acceleration model.

    Removes the steady-state lag a g-h filter has on accelerating targets.
    """

    name = "g-h-k (alpha-beta-gamma) filter"

    def __init__(self, g: float = 0.5, h: float = 0.1, k: float = 0.01):
        self.g = float(g)
        self.h = float(h)
        self.k = float(k)
        self.reset()

    def reset(self, z0=None):
        self._x = 0.0 if z0 is None else float(z0)
        self._dx = 0.0
        self._ddx = 0.0
        self._dt = 1.0

    def predict(self, dt=1.0):
        self._dt = dt
        self._x = self._x + self._dx * dt + 0.5 * self._ddx * dt * dt
        self._dx = self._dx + self._ddx * dt
        return self._x

    def correct(self, z):
        dt = self._dt
        r = z - self._x
        self._x += self.g * r
        self._dx += self.h * r / dt
        self._ddx += 2.0 * self.k * r / (dt * dt)
        return self._x

    def _output(self):
        return self._x

    def _extras(self):
        return {"velocity": self._dx, "acceleration": self._ddx}

    def transfer_function(self, dt=1.0):
        F = np.array([[1.0, dt, 0.5 * dt * dt], [0.0, 1.0, dt], [0.0, 0.0, 1.0]])
        K = np.array([[self.g], [self.h / dt], [2.0 * self.k / dt**2]])
        return closed_loop_tf(F, K, np.array([[1.0, 0.0, 0.0]]))
