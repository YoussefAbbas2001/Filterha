"""Multi-sensor and multi-dimensional demos used by the Kalman Lab.

* IMU tilt estimation - fuse a drifting gyroscope with a noisy accelerometer
  (complementary filter vs. 2-state Kalman filter with bias estimation)
* 2-D target tracking with a constant-velocity Kalman filter
* Pendulum observed through a non-linear sensor - EKF vs. UKF
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .filters.kalman import ExtendedKalmanFilter, KalmanFilter, UnscentedKalmanFilter

__all__ = [
    "ComplementaryFilter",
    "IMUData",
    "simulate_imu",
    "imu_kalman",
    "simulate_tracking_2d",
    "track_2d",
    "simulate_pendulum",
    "pendulum_filters",
    "wrap_angle",
]


# ------------------------------------------------------------------ IMU tilt
@dataclass
class IMUData:
    t: np.ndarray
    angle: np.ndarray  # true tilt (deg)
    gyro: np.ndarray  # measured rate (deg/s) incl. bias + noise
    accel_angle: np.ndarray  # tilt from accelerometer (deg)
    bias: np.ndarray  # true gyro bias (deg/s)
    dt: float


def simulate_imu(n=2000, dt=0.01, gyro_noise=0.5, gyro_bias=2.0, bias_walk=0.05, accel_noise=3.0, vibration=0.0, seed=0):
    """Simulate a tilting platform measured by a gyro and an accelerometer."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    T = t[-1]
    angle = 30 * np.sin(2 * np.pi * t / T * 2) * np.exp(-t / T) + 15 * (t > 0.5 * T) * np.sin(2 * np.pi * 0.8 * t) ** 2
    rate = np.gradient(angle, dt)
    bias = gyro_bias + np.cumsum(rng.normal(0, bias_walk * np.sqrt(dt), n))
    gyro = rate + bias + rng.normal(0, gyro_noise, n)
    accel_err = rng.normal(0, accel_noise, n)
    if vibration:
        accel_err += vibration * np.abs(np.gradient(rate, dt)) / 50 * rng.normal(0, 1, n)
    return IMUData(t, angle, gyro, angle + accel_err, bias, dt)


class ComplementaryFilter:
    """theta = a (theta + omega dt) + (1 - a) theta_accel, a = tau/(tau + dt).

    High-pass on the integrated gyro, low-pass on the accelerometer: the two
    filters are complementary (they sum to one), hence the name.
    """

    def __init__(self, tau: float = 0.5):
        self.tau = float(tau)

    def run(self, gyro, accel_angle, dt):
        a = self.tau / (self.tau + dt)
        out = np.empty(len(gyro))
        th = accel_angle[0]
        for k in range(len(gyro)):
            th = a * (th + gyro[k] * dt) + (1 - a) * accel_angle[k]
            out[k] = th
        return out


def imu_kalman(gyro, accel_angle, dt, q_angle=0.01, q_bias=0.003, r=9.0):
    """2-state Kalman filter [angle, gyro_bias] with the gyro as control input."""
    F = np.array([[1.0, -dt], [0.0, 1.0]])
    B = np.array([[dt], [0.0]])
    H = np.array([[1.0, 0.0]])
    Q = np.diag([q_angle * dt, q_bias * dt])
    kf = KalmanFilter(F, H, Q, [[r]], x0=[accel_angle[0], 0.0], P0=np.diag([r, 10.0]), B=B)
    out = kf.filter(accel_angle, us=gyro)
    return out.x[:, 0], out.x[:, 1], np.sqrt(out.P[:, 0, 0])


# --------------------------------------------------------------- 2-D tracking
def simulate_tracking_2d(n=300, dt=0.1, speed=5.0, turn_rate=0.25, sigma=1.5, seed=0):
    """Target with constant speed that starts turning half-way."""
    rng = np.random.default_rng(seed)
    heading = np.where(np.arange(n) < n // 2, 0.3, 0.3 + turn_rate * (np.arange(n) - n // 2) * dt)
    vx, vy = speed * np.cos(heading), speed * np.sin(heading)
    x, y = np.cumsum(vx) * dt, np.cumsum(vy) * dt
    truth = np.c_[x, y]
    meas = truth + rng.normal(0, sigma, truth.shape)
    return np.arange(n) * dt, truth, meas


def track_2d(meas, dt, q=1.0, r=2.25):
    """4-state [x, vx, y, vy] constant-velocity Kalman filter."""
    f1 = np.array([[1, dt], [0, 1]])
    q1 = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    F = np.kron(np.eye(2), f1)
    Q = np.kron(np.eye(2), q1)
    H = np.array([[1, 0, 0, 0], [0, 0, 1, 0]], float)
    R = np.eye(2) * r
    x0 = [meas[0, 0], 0, meas[0, 1], 0]
    kf = KalmanFilter(F, H, Q, R, x0=x0, P0=np.diag([r, 100, r, 100]))
    out = kf.filter(meas)
    sm, Ps = kf.rts_smooth(out)
    return out, sm, Ps


# ------------------------------------------------------- non-linear pendulum
def _pend_deriv(s, g_over_l, c):
    th, om = s
    return np.array([om, -g_over_l * np.sin(th) - c * om])


def simulate_pendulum(n=400, dt=0.05, theta0_deg=120.0, length=1.0, damping=0.05, sigma=0.08, seed=0):
    """Pendulum observed by a camera that measures the bob position (x, y).

    The state is the angle and angular rate; the measurement
    ``(L sin θ, -L cos θ)`` is a non-linear function of the state.
    Returns ``(t, states (n, 2), meas (n, 2))``.
    """
    rng = np.random.default_rng(seed)
    g_over_l = 9.81 / length
    s = np.array([np.deg2rad(theta0_deg), 0.0])
    states = np.empty((n, 2))
    sub = 10
    for k in range(n):
        states[k] = s
        for _ in range(sub):
            s = _rk4(s, dt / sub, g_over_l, damping)
    th = states[:, 0]
    meas = np.c_[length * np.sin(th), -length * np.cos(th)] + rng.normal(0, sigma, (n, 2))
    return np.arange(n) * dt, states, meas


def _rk4(s, h, g_over_l, c):
    k1 = _pend_deriv(s, g_over_l, c)
    k2 = _pend_deriv(s + h / 2 * k1, g_over_l, c)
    k3 = _pend_deriv(s + h / 2 * k2, g_over_l, c)
    k4 = _pend_deriv(s + h * k3, g_over_l, c)
    return s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def _num_jacobian(f, x, eps=1e-6):
    fx0 = f(x)
    J = np.empty((len(fx0), len(x)))
    for i in range(len(x)):
        dx = np.zeros(len(x))
        dx[i] = eps
        J[:, i] = (f(x + dx) - f(x - dx)) / (2 * eps)
    return J


def wrap_angle(a):
    """Wrap angles to (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def pendulum_filters(meas, dt, length=1.0, damping=0.05, sigma=0.08, q=0.5, theta0_guess_deg=60.0):
    """Run an EKF and a UKF on the pendulum camera measurements.

    Returns ``((ekf_x, ekf_P), (ukf_x, ukf_P))``.
    """
    g_over_l = 9.81 / length

    def fx(x, dt_):
        return _rk4(np.asarray(x, float), dt_, g_over_l, damping)

    def F_jac(x, dt_):
        return _num_jacobian(lambda s: fx(s, dt_), np.asarray(x, float))

    def hx(x):
        return np.array([length * np.sin(x[0]), -length * np.cos(x[0])])

    def H_jac(x):
        return np.array([[length * np.cos(x[0]), 0.0], [length * np.sin(x[0]), 0.0]])

    Q = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    R = np.eye(2) * sigma**2
    x0 = [np.deg2rad(theta0_guess_deg), 0.0]
    P0 = np.diag([1.0, 4.0])
    ekf = ExtendedKalmanFilter(fx, F_jac, hx, H_jac, Q, R, x0, P0)
    ukf = UnscentedKalmanFilter(fx, hx, Q, R, x0, P0, alpha=0.5)
    return ekf.filter(meas, dt), ukf.filter(meas, dt)
