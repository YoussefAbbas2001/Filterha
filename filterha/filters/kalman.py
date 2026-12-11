"""Kalman filters: linear KF + RTS smoother, EKF and UKF.

The linear filter follows the classic two-step recursion (Kalman, 1960):

Predict::

    x⁻ = F x + B u
    P⁻ = F P Fᵀ + Q

Update::

    y = z - H x⁻              (innovation)
    S = H P⁻ Hᵀ + R           (innovation covariance)
    K = P⁻ Hᵀ S⁻¹             (Kalman gain)
    x = x⁻ + K y
    P = (I - K H) P⁻
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import linalg

from ..base import BaseFilter
from .gh import closed_loop_tf

__all__ = [
    "KalmanFilter",
    "KalmanOutput",
    "KalmanSmoother1D",
    "ExtendedKalmanFilter",
    "UnscentedKalmanFilter",
    "kinematic_model",
    "continuous_white_noise",
    "discrete_white_noise",
    "MODELS",
]

MODELS = {
    "constant": "Constant (random walk)",
    "velocity": "Constant velocity",
    "acceleration": "Constant acceleration",
}
_ORDER = {"constant": 0, "velocity": 1, "acceleration": 2}


# --------------------------------------------------------------- model helpers
def continuous_white_noise(order: int, dt: float, q: float) -> np.ndarray:
    """Q for a kinematic model driven by continuous white noise of PSD ``q``
    on its highest derivative (Bar-Shalom et al., 2001, §6.2)."""
    if order == 0:
        return np.array([[q * dt]])
    if order == 1:
        return q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    if order == 2:
        return q * np.array(
            [
                [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                [dt**3 / 6, dt**2 / 2, dt],
            ]
        )
    raise ValueError("order must be 0, 1 or 2")


def discrete_white_noise(order: int, dt: float, var: float) -> np.ndarray:
    """Q = var * Γ Γᵀ for the piecewise-constant noise models of Bar-Shalom:

    * order 0 - random walk, white *velocity* of variance ``var``: Γ = [dt]
    * order 1 - DWNA, white *acceleration* per step: Γ = [dt²/2, dt]
    * order 2 - DWPA, white acceleration *increment*: Γ = [dt²/2, dt, 1]
    """
    gammas = {0: [dt], 1: [dt**2 / 2, dt], 2: [dt**2 / 2, dt, 1.0]}
    if order not in gammas:
        raise ValueError("order must be 0, 1 or 2")
    gamma = np.array(gammas[order])
    return var * np.outer(gamma, gamma)


def kinematic_model(order: int, dt: float, q: float, r: float, noise: str = "continuous"):
    """Return ``(F, H, Q, R)`` of a 1-D position/velocity/acceleration model."""
    n = order + 1
    F = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            F[i, j] = dt ** (j - i) / math.factorial(j - i)
    H = np.zeros((1, n))
    H[0, 0] = 1.0
    Q = continuous_white_noise(order, dt, q) if noise == "continuous" else discrete_white_noise(order, dt, q)
    R = np.array([[r]])
    return F, H, Q, R


# ----------------------------------------------------------------- linear KF
@dataclass
class KalmanOutput:
    x: np.ndarray  # (N, n) posterior means
    P: np.ndarray  # (N, n, n) posterior covariances
    x_prior: np.ndarray  # (N, n)
    P_prior: np.ndarray  # (N, n, n)
    K: np.ndarray  # (N, n, m) gains
    innovation: np.ndarray  # (N, m)
    S: np.ndarray  # (N, m, m)
    nis: np.ndarray  # (N,) normalised innovation squared
    log_likelihood: float


class KalmanFilter:
    """General linear Kalman filter (any state / measurement dimension).

    Measurements containing NaN are treated as missing: the filter only
    predicts for that step.
    """

    def __init__(self, F, H, Q, R, x0=None, P0=None, B=None):
        self.F = np.atleast_2d(np.asarray(F, float))
        self.H = np.atleast_2d(np.asarray(H, float))
        self.Q = np.atleast_2d(np.asarray(Q, float))
        self.R = np.atleast_2d(np.asarray(R, float))
        self.B = None if B is None else np.atleast_2d(np.asarray(B, float))
        n = self.F.shape[0]
        self.x = np.zeros(n) if x0 is None else np.asarray(x0, float).ravel().copy()
        self.P = np.eye(n) * 1e3 if P0 is None else np.atleast_2d(np.asarray(P0, float)).copy()
        self.dim_x, self.dim_z = n, self.H.shape[0]

    # -- single steps -------------------------------------------------------
    def predict(self, u=None):
        self.x = self.F @ self.x
        if u is not None and self.B is not None:
            self.x = self.x + self.B @ np.atleast_1d(u)
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z):
        z = np.atleast_1d(np.asarray(z, float))
        if np.isnan(z).any():
            return self.x
        y = z - self.H @ self.x
        PHt = self.P @ self.H.T
        S = self.H @ PHt + self.R
        K = linalg.solve(S.T, PHt.T, assume_a="pos").T
        self.x = self.x + K @ y
        I_KH = np.eye(self.dim_x) - K @ self.H
        # Joseph form: numerically safe, keeps P symmetric positive definite
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T
        return self.x

    # -- batch ----------------------------------------------------------------
    def filter(self, zs, us=None) -> KalmanOutput:
        zs = np.asarray(zs, float)
        if zs.ndim == 1:
            zs = zs[:, None]
        N, n, m = len(zs), self.dim_x, self.dim_z
        xs, Ps = np.empty((N, n)), np.empty((N, n, n))
        xp, Pp = np.empty((N, n)), np.empty((N, n, n))
        Ks, ys = np.zeros((N, n, m)), np.full((N, m), np.nan)
        Ss, nis = np.full((N, m, m), np.nan), np.full(N, np.nan)
        ll = 0.0
        F, H, Q, R = self.F, self.H, self.Q, self.R
        I = np.eye(n)
        x, P = self.x, self.P
        scalar = m == 1
        h = H[0]
        r = R[0, 0]
        for k in range(N):
            if k:
                x = F @ x
                if us is not None and self.B is not None:
                    x = x + self.B @ np.atleast_1d(us[k])
                P = F @ P @ F.T + Q
            xp[k], Pp[k] = x, P
            z = zs[k]
            if not np.isnan(z).any():
                if scalar:  # fast path: no matrix inverse
                    Ph = P @ h
                    s = float(h @ Ph + r)
                    y = float(z[0] - h @ x)
                    K = Ph / s
                    x = x + K * y
                    P = P - np.outer(K, Ph)
                    P = 0.5 * (P + P.T)
                    Ks[k, :, 0], ys[k, 0], Ss[k, 0, 0] = K, y, s
                    nis[k] = y * y / s
                    ll += -0.5 * (math.log(2 * math.pi * s) + y * y / s)
                else:
                    y = z - H @ x
                    PHt = P @ H.T
                    S = H @ PHt + R
                    K = linalg.solve(S.T, PHt.T, assume_a="pos").T
                    x = x + K @ y
                    I_KH = I - K @ H
                    P = I_KH @ P @ I_KH.T + K @ R @ K.T
                    Ks[k], ys[k], Ss[k] = K, y, S
                    Sinv_y = linalg.solve(S, y, assume_a="pos")
                    nis[k] = float(y @ Sinv_y)
                    _, logdet = np.linalg.slogdet(S)
                    ll += -0.5 * (m * math.log(2 * math.pi) + logdet + nis[k])
            xs[k], Ps[k] = x, P
        self.x, self.P = x, P
        return KalmanOutput(xs, Ps, xp, Pp, Ks, ys, Ss, nis, ll)

    def rts_smooth(self, out: KalmanOutput):
        """Rauch-Tung-Striebel fixed-interval smoother (Rauch et al., 1965)."""
        xs, Ps = out.x.copy(), out.P.copy()
        F = self.F
        for k in range(len(xs) - 2, -1, -1):
            Pp = out.P_prior[k + 1]
            C = linalg.solve(Pp.T, (Ps[k] @ F.T).T, assume_a="pos").T
            xs[k] = xs[k] + C @ (xs[k + 1] - out.x_prior[k + 1])
            Ps[k] = Ps[k] + C @ (Ps[k + 1] - Pp) @ C.T
        return xs, Ps

    def steady_state(self):
        """Steady-state prior covariance and gain (discrete algebraic Riccati)."""
        P = linalg.solve_discrete_are(self.F.T, self.H.T, self.Q, self.R)
        S = self.H @ P @ self.H.T + self.R
        K = P @ self.H.T @ np.linalg.inv(S)
        return P, K


# ------------------------------------------------------ registry-friendly 1-D
class KalmanSmoother1D(BaseFilter):
    """Kalman filter for a scalar signal with a kinematic motion model.

    Parameters
    ----------
    model : {"constant", "velocity", "acceleration"}
        Which derivative is assumed (piece-wise) constant.
    q : float
        Process-noise spectral density - how much the true signal is allowed
        to wander. Larger q -> trusts measurements more (less lag, more noise).
    r : float
        Measurement-noise variance (sensor sigma squared).
    smoother : bool
        Also run a backward RTS pass (optimal offline estimate, non-causal).
    """

    name = "Kalman filter"
    handles_missing = True

    def __init__(self, model: str = "velocity", q: float = 0.1, r: float = 1.0, smoother: bool = False):
        if model not in _ORDER:
            raise ValueError(f"model must be one of {list(_ORDER)}")
        self.model = model
        self.q = float(q)
        self.r = float(r)
        self.smoother = bool(smoother)

    @property
    def causal(self):  # type: ignore[override]
        return not self.smoother

    def build(self, dt=1.0, z0=0.0) -> KalmanFilter:
        order = _ORDER[self.model]
        F, H, Q, R = kinematic_model(order, dt, self.q, self.r)
        x0 = np.zeros(order + 1)
        x0[0] = z0
        P0 = np.diag([self.r] + [1e3 * max(self.r, 1.0) / dt ** (2 * i) for i in range(1, order + 1)])
        return KalmanFilter(F, H, Q, R, x0=x0, P0=P0)

    def _run(self, z, dt):
        finite = z[~np.isnan(z)]
        kf = self.build(dt, float(finite[0]) if len(finite) else 0.0)
        out = kf.filter(z)
        x, P = out.x, out.P
        if self.smoother:
            x, P = kf.rts_smooth(out)
        extras = {
            "std": np.sqrt(np.maximum(P[:, 0, 0], 0)),
            "gain": out.K[:, 0, 0],
            "innovation": out.innovation[:, 0],
            "nis": out.nis,
        }
        if x.shape[1] > 1:
            extras["velocity"] = x[:, 1]
        if x.shape[1] > 2:
            extras["acceleration"] = x[:, 2]
        extras["log_likelihood"] = np.array([out.log_likelihood])
        pred = out.x_prior[:, 0]
        return x[:, 0], pred, extras

    def transfer_function(self, dt=1.0):
        if self.smoother:
            return None
        kf = self.build(dt)
        _, K = kf.steady_state()
        return closed_loop_tf(kf.F, K, kf.H)


# ------------------------------------------------------------------ nonlinear
class ExtendedKalmanFilter:
    """EKF: linearise f and h around the current estimate with Jacobians."""

    def __init__(
        self,
        fx: Callable,
        F_jac: Callable,
        hx: Callable,
        H_jac: Callable,
        Q,
        R,
        x0,
        P0,
    ):
        self.fx, self.F_jac, self.hx, self.H_jac = fx, F_jac, hx, H_jac
        self.Q, self.R = np.atleast_2d(Q), np.atleast_2d(R)
        self.x, self.P = np.asarray(x0, float).copy(), np.atleast_2d(P0).astype(float)

    def predict(self, dt):
        F = self.F_jac(self.x, dt)
        self.x = self.fx(self.x, dt)
        self.P = F @ self.P @ F.T + self.Q

    def update(self, z):
        z = np.atleast_1d(z)
        if np.isnan(z).any():
            return
        H = np.atleast_2d(self.H_jac(self.x))
        y = z - np.atleast_1d(self.hx(self.x))
        S = H @ self.P @ H.T + self.R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(len(self.x)) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def filter(self, zs, dt):
        xs, Ps = [], []
        for k, z in enumerate(zs):
            if k:
                self.predict(dt)
            self.update(z)
            xs.append(self.x.copy())
            Ps.append(self.P.copy())
        return np.array(xs), np.array(Ps)


class UnscentedKalmanFilter:
    """UKF with Van der Merwe's scaled sigma points (Wan & van der Merwe, 2000).

    Propagates 2n+1 deterministically chosen *sigma points* through the true
    non-linear functions instead of linearising them - no Jacobians needed and
    accurate to second order.
    """

    def __init__(self, fx, hx, Q, R, x0, P0, alpha=0.1, beta=2.0, kappa=0.0):
        self.fx, self.hx = fx, hx
        self.Q, self.R = np.atleast_2d(Q), np.atleast_2d(R)
        self.x, self.P = np.asarray(x0, float).copy(), np.atleast_2d(P0).astype(float)
        n = len(self.x)
        self.n = n
        lam = alpha**2 * (n + kappa) - n
        self._c = n + lam
        self.Wm = np.full(2 * n + 1, 0.5 / self._c)
        self.Wc = self.Wm.copy()
        self.Wm[0] = lam / self._c
        self.Wc[0] = lam / self._c + (1 - alpha**2 + beta)
        self._sig_f = None

    def sigma_points(self, x, P):
        U = linalg.cholesky(self._c * P, lower=False)
        return np.vstack([x, x + U, x - U])

    def predict(self, dt):
        sig = self.sigma_points(self.x, self.P)
        self._sig_f = np.array([self.fx(s, dt) for s in sig])
        self.x = self.Wm @ self._sig_f
        d = self._sig_f - self.x
        self.P = (self.Wc[:, None] * d).T @ d + self.Q

    def update(self, z):
        z = np.atleast_1d(z)
        if np.isnan(z).any():
            return
        sig = self._sig_f if self._sig_f is not None else self.sigma_points(self.x, self.P)
        Zs = np.array([np.atleast_1d(self.hx(s)) for s in sig])
        zp = self.Wm @ Zs
        dz = Zs - zp
        dx = sig - self.x
        S = (self.Wc[:, None] * dz).T @ dz + self.R
        Pxz = (self.Wc[:, None] * dx).T @ dz
        K = Pxz @ np.linalg.inv(S)
        self.x = self.x + K @ (z - zp)
        self.P = self.P - K @ S @ K.T
        self.P = 0.5 * (self.P + self.P.T)

    def filter(self, zs, dt):
        xs, Ps = [], []
        for k, z in enumerate(zs):
            if k:
                self.predict(dt)
            else:
                self._sig_f = None
            self.update(z)
            self._sig_f = None
            xs.append(self.x.copy())
            Ps.append(self.P.copy())
        return np.array(xs), np.array(Ps)
