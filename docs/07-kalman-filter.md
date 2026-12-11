# 7. The Kalman filter

The Kalman filter (Kalman, 1960) is the optimal estimator for a linear system with Gaussian noise:
no other filter, linear or not, gives a smaller mean squared error under those assumptions. More
practically, it is a g-h filter that **computes its own gains** at every step from an explicit
description of the motion and of the sensor, and that **knows how uncertain it is**.

## 7.1 The model

$$
\begin{aligned}
x_k &= F\,x_{k-1} + B\,u_k + w_k, &\qquad w_k &\sim \mathcal N(0, Q) &&\text{(motion / process model)}\\
z_k &= H\,x_k + v_k, &\qquad v_k &\sim \mathcal N(0, R) &&\text{(measurement model)}
\end{aligned}
$$

| Symbol | Name | Example: 1-D position + velocity, position sensor |
|---|---|---|
| $x$ | state vector | $[\,p,\ \dot p\,]^\top$ |
| $F$ | state transition | $\begin{bmatrix}1 & \Delta t\\ 0 & 1\end{bmatrix}$ |
| $B, u$ | control model and input | e.g. a commanded acceleration, or a gyro rate |
| $Q$ | process noise covariance | how much the true motion departs from the model |
| $H$ | measurement matrix | $[\,1\ \ 0\,]$: we measure position only |
| $R$ | measurement noise covariance | $\sigma_{\text{sensor}}^2$ |
| $P$ | estimate covariance | the filter's own uncertainty |

The filter keeps a Gaussian belief $\mathcal N(\hat x, P)$ about the state and updates it with two
steps, forever.

```mermaid
flowchart LR
    A["Belief at k−1<br/>x̂, P"] --> B["Predict<br/>x⁻ = F x̂ + B u<br/>P⁻ = F P Fᵀ + Q"]
    B --> C["Innovation<br/>y = z − H x⁻<br/>S = H P⁻ Hᵀ + R"]
    M(["Measurement z"]) --> C
    C --> D["Gain<br/>K = P⁻ Hᵀ S⁻¹"]
    D --> E["Update<br/>x̂ = x⁻ + K y<br/>P = (I − K H) P⁻"]
    E --> A
```

## 7.2 Predict and update

**Predict**: push the belief through the motion model. The mean moves, the uncertainty grows by $Q$.

$$
\hat x^-_k = F\,\hat x_{k-1} + B\,u_k, \qquad P^-_k = F\,P_{k-1}F^\top + Q
$$

**Update**: compare the measurement with what was expected and correct.

$$
\begin{aligned}
y_k &= z_k - H\,\hat x^-_k &&\text{innovation (the surprise)}\\
S_k &= H\,P^-_k H^\top + R &&\text{how big the surprise should be}\\
K_k &= P^-_k H^\top S_k^{-1} &&\text{Kalman gain}\\
\hat x_k &= \hat x^-_k + K_k\, y_k\\
P_k &= (I - K_k H)\,P^-_k
\end{aligned}
$$

### The scalar case makes it obvious

With one state and a direct measurement ($F = H = 1$):

$$
K = \frac{P^-}{P^- + R}, \qquad \hat x = \hat x^- + K\,(z - \hat x^-), \qquad P = (1-K)\,P^-
$$

* confident prediction ($P^- \ll R$): $K \to 0$, ignore the sensor;
* poor prediction ($P^- \gg R$): $K \to 1$, trust the sensor;
* the posterior variance is always **smaller than both** $P^-$ and $R$.

This is just the product of two Gaussians, the prediction and the measurement likelihood:

![The update step as a product of Gaussians.](images/f07_gaussians.png)

> [!TIP]
> Step through this interactively in **Kalman lab → One step at a time**: the page shows the three
> Gaussians and the numbers of every update.

## 7.3 Motion models

Filterha's `KalmanSmoother1D` (registry key `kalman`) builds the standard kinematic models:

| `model` | State | $F$ | Follows without lag |
|---|---|---|---|
| `constant` | $p$ | $[1]$ | constant level (random walk) |
| `velocity` | $p,\dot p$ | $\begin{bmatrix}1&\Delta t\\0&1\end{bmatrix}$ | ramps |
| `acceleration` | $p,\dot p,\ddot p$ | $\begin{bmatrix}1&\Delta t&\Delta t^2/2\\0&1&\Delta t\\0&0&1\end{bmatrix}$ | parabolas, braking |

$Q$ uses the **continuous white-noise** model (Bar-Shalom et al., 2001): the highest derivative is
driven by white noise of spectral density $q$. For the velocity model:

$$
Q = q\begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\ \Delta t^2/2 & \Delta t\end{bmatrix}
$$

This form stays consistent when $\Delta t$ changes. The piecewise-constant (discrete) models are
available as `discrete_white_noise`.

## 7.4 Tuning q and R

* **R** is a property of the sensor: its noise variance. Read it from the datasheet, measure it with
  the sensor at rest, or estimate it from the data (`fh.estimate_noise_std(z)**2`).
* **q** describes how much the true motion departs from the model. It is the real tuning knob.

The estimate depends only on the **ratio** $q/R$; both together set the reported uncertainty.

![Error vs truth for three values of q with R fixed. The band is the filter's own ±2σ.](images/f07_q_r.png)

The gain starts high (the initial guess is uncertain) and settles within a few dozen steps to a
**steady-state** value. That steady state is the solution of a discrete algebraic Riccati equation
(`KalmanFilter.steady_state()`), and the resulting fixed-gain filter is a g-h filter.

![Kalman gain and position uncertainty converge to constants.](images/f07_convergence.png)

## 7.5 Is my filter consistent? The NIS test

If the model is right, the innovations are white, zero-mean and have covariance $S_k$. So the
**normalised innovation squared**

$$
\epsilon_k = y_k^\top S_k^{-1} y_k
$$

follows a $\chi^2$ distribution with $m$ degrees of freedom ($m$ = measurement size). For a scalar
measurement its mean is **1**, and 95% of values lie below 3.84.

* mean NIS **much greater than 1**: the filter is over-confident ($q$ or $R$ too small);
* mean NIS **much less than 1**: the filter is under-confident ($q$ or $R$ too large).

![Running mean of NIS for an over-confident, a consistent and an under-confident filter.](images/f07_nis.png)

The NIS needs no ground truth, so you can check it on real data. Filterha returns it as
`res.extras["nis"]`, and the Playground's **Internals** tab plots it with the 95% bound.

## 7.6 Missing measurements

When a measurement is missing (NaN in Filterha), skip the update and only predict. The estimate
coasts on the motion model and the covariance grows, honestly reporting that the filter knows less.

![Through gaps the estimate follows the model and the ±2σ band widens.](images/f07_missing.png)

## 7.7 Smoothing: the RTS smoother

Offline, the estimate at time $k$ can also use later measurements. The Rauch-Tung-Striebel smoother
(1965) runs the filter forwards, then corrects every estimate in a backward pass:

$$
C_k = P_k F^\top \big(P^-_{k+1}\big)^{-1}, \qquad
\hat x^s_k = \hat x_k + C_k\big(\hat x^s_{k+1} - \hat x^-_{k+1}\big), \qquad
P^s_k = P_k + C_k\big(P^s_{k+1} - P^-_{k+1}\big)C_k^\top
$$

![Filter vs RTS smoother: lower error and tighter bounds.](images/f07_rts.png)

Use `smoother=True` in `KalmanSmoother1D`, or `KalmanFilter.rts_smooth(out)` for any model.

## 7.8 Implementation notes

* **Joseph form.** For general models Filterha updates the covariance with
  $P = (I-KH)P^-(I-KH)^\top + KRK^\top$, which keeps $P$ symmetric and positive definite even with
  rounding errors.
* **No explicit inverse.** $S^{-1}$ is applied with a linear solve; for scalar measurements the
  filter uses a fast path with plain divisions.
* **Initialisation.** The first measurement initialises the position; unknown derivatives get a
  large initial variance so the filter learns them quickly.
* **Log-likelihood.** `KalmanFilter.filter` returns
  $\sum_k -\tfrac12\big(\ln|2\pi S_k| + \epsilon_k\big)$, which can be maximised to fit $q$ and $R$.

```python
import numpy as np
import filterha as fh

# 1. The ready-made scalar filter
res = fh.create("kalman", model="velocity", q=0.05, r=0.25).run(z, dt=0.1)
res.estimate, res.extras["velocity"], res.extras["std"], res.extras["nis"]

# 2. Any linear model
F, H, Q, R = fh.kinematic_model(order=1, dt=0.1, q=0.05, r=0.25)
kf = fh.KalmanFilter(F, H, Q, R, x0=[z[0], 0.0])
out = kf.filter(z)  # means, covariances, gains, innovations, NIS, log-likelihood
xs, Ps = kf.rts_smooth(out)  # offline smoothing
```

Next: [non-linear filters and sensor fusion](08-nonlinear-and-fusion.md).
