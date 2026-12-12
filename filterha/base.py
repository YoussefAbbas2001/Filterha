"""Common interface shared by every filter in Filterha.

Every filter takes a 1-D array of measurements ``z`` sampled every ``dt``
seconds and returns a :class:`FilterResult`:

* ``estimate``   - the filtered signal :math:`\\hat x_{k|k}` (same length as ``z``)
* ``prediction`` - the one-step-ahead prediction :math:`\\hat x_{k|k-1}` made
  *before* ``z[k]`` was seen. It is what the filter "expected" and is used to
  score filters when no ground truth is available.
* ``extras``     - filter specific signals (velocity, variance, gain, ...)

Recursive (sample-by-sample) filters also expose ``reset()`` / ``update(z)`` so
they can be used in real-time loops on a robot.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

__all__ = ["FilterResult", "BaseFilter", "RecursiveFilter", "fill_missing"]


@dataclass
class FilterResult:
    """Output of :meth:`BaseFilter.run`."""

    estimate: np.ndarray
    prediction: np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    runtime_s: float = 0.0
    name: str = ""

    @property
    def us_per_sample(self) -> float:
        n = max(len(self.estimate), 1)
        return 1e6 * self.runtime_s / n


def fill_missing(z: np.ndarray) -> np.ndarray:
    """Linearly interpolate NaNs (edges are held constant)."""
    z = np.asarray(z, dtype=float)
    mask = np.isnan(z)
    if not mask.any():
        return z
    if mask.all():
        return np.zeros_like(z)
    idx = np.arange(len(z))
    out = z.copy()
    out[mask] = np.interp(idx[mask], idx[~mask], z[~mask])
    return out


class BaseFilter(ABC):
    """Abstract base class for all filters."""

    #: Human readable name.
    name: str = "Filter"
    #: True if the output at time k only depends on samples <= k.
    causal: bool = True
    #: True if the filter natively handles NaN (missing) measurements.
    handles_missing: bool = False

    # ------------------------------------------------------------------ API
    def run(self, z, dt: float = 1.0) -> FilterResult:
        """Filter a whole measurement sequence."""
        z = np.asarray(z, dtype=float).ravel()
        if not self.handles_missing:
            z = fill_missing(z)
        if len(z) == 0:
            return FilterResult(np.array([]), np.array([]), {}, 0.0, self.name)
        t0 = time.perf_counter()
        est, pred, extras = self._run(z, float(dt))
        elapsed = time.perf_counter() - t0
        return FilterResult(
            np.asarray(est, dtype=float),
            None if pred is None else np.asarray(pred, dtype=float),
            extras or {},
            elapsed,
            self.name,
        )

    @abstractmethod
    def _run(self, z: np.ndarray, dt: float):
        """Return ``(estimate, prediction | None, extras_dict)``."""

    def transfer_function(self, dt: float = 1.0):
        """Return ``(b, a)`` of the equivalent LTI system, or ``None``.

        Only defined for linear time-invariant filters; used for the
        frequency-response analysis.
        """
        return None

    def get_params(self) -> dict:
        return {k: v for k, v in vars(self).items() if not k.startswith("_")}

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.get_params().items())
        return f"{type(self).__name__}({args})"


class RecursiveFilter(BaseFilter):
    """Filter that processes one sample at a time.

    Subclasses implement :meth:`reset`, :meth:`predict` and :meth:`update`.
    ``run`` simply loops over the data, which also makes these filters usable
    in streaming / real-time code::

        f = GHFilter(g=0.4, h=0.1)
        f.reset(z0)
        for z in sensor_stream():
            x = f.update(z, dt)
    """

    handles_missing = True

    @abstractmethod
    def reset(self, z0: float | None = None) -> None:
        """Re-initialise the internal state (optionally from a first sample)."""

    @abstractmethod
    def predict(self, dt: float = 1.0) -> float:
        """Advance the state one step and return the predicted output."""

    @abstractmethod
    def correct(self, z: float) -> float:
        """Fuse a measurement with the current prediction and return estimate."""

    def update(self, z: float, dt: float = 1.0) -> float:
        """Predict + correct (skips the correction for NaN measurements)."""
        self.predict(dt)
        if z is None or np.isnan(z):
            return self._output()
        return self.correct(z)

    def _output(self) -> float:  # pragma: no cover - overridden
        raise NotImplementedError

    def _extras(self) -> dict[str, float]:
        """Per-step diagnostic values to record (override)."""
        return {}

    def _run(self, z, dt):
        first = z[~np.isnan(z)]
        self.reset(float(first[0]) if len(first) else 0.0)
        n = len(z)
        est = np.empty(n)
        pred = np.empty(n)
        extras: dict[str, list] = {}
        for k in range(n):
            pred[k] = self.predict(dt) if k else self._output()
            zk = z[k]
            est[k] = self._output() if np.isnan(zk) else self.correct(zk)
            for key, val in self._extras().items():
                extras.setdefault(key, []).append(val)
        return est, pred, {k: np.asarray(v) for k, v in extras.items()}
