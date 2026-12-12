# 8. Non-linear filters and sensor fusion

Real robots rarely live in a linear world. A camera measures angles, a radar measures range and
bearing, a pendulum swings along an arc. This chapter covers the two standard extensions of the
Kalman filter, then shows how filters **fuse** sensors whose weaknesses complement each other.

## 8.1 The problem with non-linear models

$$
x_k = f(x_{k-1}, u_k) + w_k, \qquad z_k = h(x_k) + v_k
$$

A Gaussian pushed through a non-linear $f$ or $h$ is no longer Gaussian. Its mean is not $f$ of the
old mean. Both filters below approximate the result with a Gaussian again; they differ in *how*.

![A Gaussian in range-bearing pushed into x-y. The linearised mean (EKF) sits off the true mean; the sigma-point mean (UKF) is much closer.](images/f08_unscented.png)

## 8.2 Extended Kalman filter (EKF)

Linearise around the current estimate with the Jacobians
$F_k = \frac{\partial f}{\partial x}\big|_{\hat x_{k-1}}$ and $H_k = \frac{\partial h}{\partial x}\big|_{\hat x^-_k}$,
then use the linear equations for the covariances:

$$
\begin{aligned}
\hat x^- &= f(\hat x_{k-1}), & P^- &= F_k P F_k^\top + Q\\
y &= z - h(\hat x^-), & S &= H_k P^- H_k^\top + R, \quad K = P^- H_k^\top S^{-1}\\
\hat x &= \hat x^- + K y, & P &= (I - K H_k) P^-
\end{aligned}
$$

* Cheap and widely used (it navigated the Apollo missions).
* Needs Jacobians, analytic or numerical.
* Can diverge when the function is strongly curved over the width of the uncertainty, typically with
  a poor initial guess.

## 8.3 Unscented Kalman filter (UKF)

Rather than linearising the function, **sample the distribution** deterministically
(Julier & Uhlmann, 1997; Wan & van der Merwe, 2000). For an $n$-dimensional state choose $2n+1$
sigma points:

$$
\chi_0 = \hat x, \qquad \chi_{i} = \hat x + \Big(\sqrt{(n+\lambda)P}\Big)_i, \qquad \chi_{n+i} = \hat x - \Big(\sqrt{(n+\lambda)P}\Big)_i
$$

with $\lambda = \alpha^2(n+\kappa) - n$ and weights

$$
W^m_0 = \frac{\lambda}{n+\lambda}, \quad W^c_0 = W^m_0 + 1 - \alpha^2 + \beta, \quad W^m_i = W^c_i = \frac{1}{2(n+\lambda)}
$$

Push every point through the real $f$ (or $h$) and recompute a weighted mean and covariance. The
result is accurate to second order for any non-linearity, needs no Jacobians, and costs about $2n+1$
function evaluations per step. Filterha uses $\alpha = 0.1$ (0.5 in the demo), $\beta = 2$
(optimal for Gaussians) and $\kappa = 0$ by default.

### Demo: a pendulum seen by a camera

The state is the angle $\theta$ and rate $\dot\theta$; the dynamics $\ddot\theta = -\frac{g}{L}\sin\theta - c\dot\theta$
are non-linear, and so is the camera, which reports the bob position $(L\sin\theta, -L\cos\theta)$.

![EKF and UKF on the pendulum. Right: the first second, starting from a wrong initial angle.](images/f08_pendulum.png)

Both filters lock on within a fraction of a second. The UKF typically recovers slightly faster from
a poor initial guess, because it never depends on a local slope evaluated at the wrong place. Try
other release angles and guesses in **Kalman lab → Non-linear: EKF vs UKF**.

```python
from filterha import ExtendedKalmanFilter, UnscentedKalmanFilter

ukf = UnscentedKalmanFilter(fx, hx, Q, R, x0, P0)  # fx(x, dt) -> x, hx(x) -> z
xs, Ps = ukf.filter(measurements, dt)
```

## 8.4 Sensor fusion: gyroscope + accelerometer

Estimating the tilt of a robot or a drone is the textbook fusion problem:

| Sensor | Strength | Weakness |
|---|---|---|
| Gyroscope (rate) | smooth, fast, unaffected by vibration | integrating it drifts because of bias |
| Accelerometer (gravity direction) | absolute angle, no drift | noisy, disturbed by linear acceleration |

The gyro is good at **high frequencies**, the accelerometer at **low frequencies**.

### Complementary filter

High-pass the integrated gyro and low-pass the accelerometer with complementary filters that sum to one:

$$
\hat\theta_k = a\,\big(\hat\theta_{k-1} + \omega_k\,\Delta t\big) + (1-a)\,\theta^{\text{acc}}_k, \qquad a = \frac{\tau}{\tau + \Delta t}
$$

$\tau$ is the crossover time constant: below $1/(2\pi\tau)$ Hz the accelerometer wins, above it the gyro.
One line of code, no matrices, and it is the default in many flight controllers (see Mahony et al., 2008,
for the 3-D version).

### Kalman filter with bias estimation

Put the gyro bias $b$ in the state and use the gyro reading as the control input:

$$
\begin{bmatrix}\theta\\ b\end{bmatrix}_k = \begin{bmatrix}1 & -\Delta t\\ 0 & 1\end{bmatrix}\begin{bmatrix}\theta\\ b\end{bmatrix}_{k-1} + \begin{bmatrix}\Delta t\\ 0\end{bmatrix}\omega_k + w_k,
\qquad z_k = \theta^{\text{acc}}_k = [\,1\ \ 0\,]\begin{bmatrix}\theta\\ b\end{bmatrix}_k + v_k
$$

The filter **learns the bias** and removes it, which a fixed complementary filter cannot do.

![Tilt estimation: gyro-only drifts, the accelerometer is noisy, the complementary filter is good and the Kalman filter, which also estimates the bias, is best.](images/f08_imu.png)

```python
from filterha.fusion import ComplementaryFilter, imu_kalman, simulate_imu

d = simulate_imu(gyro_bias=2.0, accel_noise=3.0)
theta_cf = ComplementaryFilter(tau=0.5).run(d.gyro, d.accel_angle, d.dt)
theta_kf, bias, sigma = imu_kalman(d.gyro, d.accel_angle, d.dt)
```

## 8.5 Multi-dimensional tracking

The same linear Kalman filter works in any dimension. For a target moving in a plane, stack two
constant-velocity models into a 4-state filter $[x, \dot x, y, \dot y]$ that measures $(x, y)$:

![2-D tracking with 95% uncertainty ellipses; the RTS smoother hugs the true path.](images/f08_tracking.png)

```python
from filterha.fusion import simulate_tracking_2d, track_2d

t, truth, meas = simulate_tracking_2d(sigma=1.5)
out, smoothed, P_smoothed = track_2d(meas, dt=0.1, q=1.0, r=1.5**2)
```

Next: [choosing and tuning a filter](09-choosing-and-tuning.md).
