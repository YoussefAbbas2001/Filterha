# 4. The g-h (α-β) family

The g-h filter is the bridge between simple smoothing and the Kalman filter. It was used in radar
tracking long before Kalman's paper and is still everywhere in embedded tracking code, because it
needs only a handful of multiplications per sample. (The names g-h, α-β and f-g are all used for the
same filter.)

The idea, in three words: **predict, measure, correct.**

![The g-h loop on the classic bathroom-scale example.](images/f04_cycle.png)

## 4.1 The Scaler (g) filter: where Filterha started

The first version of this repository implemented the simplest member of the family: estimate a
weight that is known to grow by a fixed `gain_rate` per day, from a noisy scale.

$$
\begin{aligned}
\hat x_{k\mid k-1} &= \hat x_{k-1} + \dot x\,\Delta t &&\text{(predict with the known rate)}\\
\hat x_k &= \hat x_{k\mid k-1} + g\,\big(z_k - \hat x_{k\mid k-1}\big) &&\text{(correct by a fraction } g \text{ of the residual)}
\end{aligned}
$$

It is kept as `ScalerFilter(scale_factor=g, gain_rate=rate)` with its original parameter names.
With `gain_rate=0` it is exactly an EMA with $\alpha = g$.

## 4.2 The g-h filter

Usually the rate is *not* known, so estimate it too. The state is position $x$ and velocity $\dot x$:

$$
\begin{aligned}
x^- &= \hat x_{k-1} + \dot{\hat x}_{k-1}\,\Delta t, \qquad \dot x^- = \dot{\hat x}_{k-1} &&\text{predict (constant velocity)}\\
r_k &= z_k - x^- &&\text{residual}\\
\hat x_k &= x^- + g\, r_k &&\text{correct position}\\
\dot{\hat x}_k &= \dot x^- + \frac{h}{\Delta t}\, r_k &&\text{correct velocity}
\end{aligned}
$$

* **g** (α) sets how much the position estimate trusts the measurement.
* **h** (β) sets how quickly the velocity estimate reacts to persistent residuals. A residual
  that keeps the same sign means the velocity is wrong, and h fixes it.

Because the filter models velocity, it follows a **ramp with zero steady-state error**, which an
EMA cannot do.

![Error vs truth on a maneuvering target. Small g: smooth but large lag errors. Large g: little lag but noisy. Small h: slow to learn the new velocity.](images/f04_gh_sweep.png)

## 4.3 Stability and good gain pairs

The g-h filter is stable for

$$
0 < g < 1, \qquad 0 < h < 2(2-g)
$$

but most of that region gives ringing or overshoot. Three classic recipes pick one good $h$ for each $g$:

| Recipe | Formula | Character |
|---|---|---|
| Benedict-Bordner (1962) | $h = \dfrac{g^2}{2-g}$ | best trade-off between noise and transient error; slight overshoot |
| Critically damped (Brookner, 1998) | $g = 1-\theta^2,\; h = (1-\theta)^2$, $0<\theta<1$ | no overshoot; $\theta$ is a single smoothing knob |
| Kalata (1984), steady-state Kalman | from the tracking index $\lambda = \dfrac{\sigma_a \Delta t^2}{\sigma_v}$ | optimal for random accelerations of std $\sigma_a$ and sensor noise $\sigma_v$ |

Kalata's formulas:

$$
g = -\frac{\lambda^2 + 8\lambda - (\lambda + 4)\sqrt{\lambda^2 + 8\lambda}}{8}, \qquad
h = \frac{\lambda^2 + 4\lambda - \lambda\sqrt{\lambda^2 + 8\lambda}}{4}
$$

![The stable region and the three gain recipes in the (g, h) plane.](images/f04_stability.png)

```python
import filterha as fh

g, h = fh.critically_damped_gh(theta=0.8)
h_bb = fh.benedict_bordner_h(g=0.3)
g, h = fh.kalata_gh(tracking_index=0.5 * 0.1**2 / 0.3)
```

> [!NOTE]
> The Kalata gains are exactly the gains a Kalman filter converges to for a constant-velocity
> model with piecewise-constant white acceleration noise. Filterha's tests check this to six
> decimal places. A g-h filter is a Kalman filter that has stopped adapting its gain.

## 4.4 Lag under acceleration, and the g-h-k filter

With a constant acceleration $a$, a g-h filter settles at a constant lag: its prediction trails the
truth by $a\,\Delta t^2/h$ and its estimate by $(1-g)\,a\,\Delta t^2/h$. The
**g-h-k** (α-β-γ) filter adds an acceleration state:

$$
\begin{aligned}
x^- &= \hat x + \dot{\hat x}\,\Delta t + \tfrac12 \ddot{\hat x}\,\Delta t^2, \quad \dot x^- = \dot{\hat x} + \ddot{\hat x}\,\Delta t\\
\hat x &= x^- + g\,r, \qquad \dot{\hat x} = \dot x^- + \frac{h}{\Delta t}\,r, \qquad \ddot{\hat x} = \ddot{\hat x} + \frac{2k}{\Delta t^2}\,r
\end{aligned}
$$

![Systematic error of g-h and g-h-k on the same maneuver.](images/f04_ghk.png)

The price: a third state amplifies more noise, and the filter overshoots more after sudden changes.
Use it when acceleration is sustained (orbits, ballistic paths, braking vehicles).

## 4.5 When to use the g-h family

* Tracking with roughly constant velocity: encoders, radar, vision tracking at a fixed rate.
* Very small microcontrollers: 4 multiplications and 2 stored values per sample.
* When you want a velocity estimate without differentiating noisy data.

If the noise level or the sample time changes over time, or you need confidence bounds, move to
the Kalman filter, which computes these gains for you at every step.

Next: [classical IIR filters](05-iir-filters.md).
