# 6. Adaptive smoothing: the One Euro filter

A fixed low-pass filter must choose between **jitter** (cutoff too high) and **lag** (cutoff too
low). For many human-driven signals (a mouse pointer, a hand tracked by a camera, a VR controller),
the signal alternates between *resting*, where jitter is very visible, and *moving fast*, where lag
is very visible. An adaptive filter can choose differently in each phase.

## 6.1 The algorithm

The 1€ filter (Casiez, Roussel & Vogel, CHI 2012) is a first-order low-pass whose cutoff grows with
the speed of the signal:

$$
\begin{aligned}
\dot z_k &= \frac{z_k - \hat x_{k-1}}{\Delta t} &&\text{raw speed}\\
\dot{\hat x}_k &= \text{LowPass}_{f_d}\big(\dot z_k\big) &&\text{smoothed speed}\\
f_c &= f_{c,\min} + \beta\,\big|\dot{\hat x}_k\big| &&\text{adaptive cutoff}\\
\hat x_k &= \text{LowPass}_{f_c}\big(z_k\big), \quad a = \frac{1}{1 + \tau/\Delta t},\; \tau = \frac{1}{2\pi f_c}
\end{aligned}
$$

![At rest the cutoff stays near its minimum and the output is steady; during each movement the cutoff jumps up and the output follows without lag.](images/f06_one_euro.png)

## 6.2 Tuning in two steps

The authors' procedure, which works remarkably well:

1. Set $\beta = 0$. With the signal **at rest**, lower `min_cutoff` until the jitter is acceptable.
2. **Move** quickly and raise `beta` until the lag is acceptable.

`d_cutoff` (the derivative smoothing) rarely needs changing; 1 Hz is the usual value.

## 6.3 When to use it

* human input and interaction: pointers, touch, hand/head/pose tracking, gaze;
* any signal that alternates between holding still and moving fast;
* you need something better than an EMA but cannot write a motion model.

It is cheap (two exponential smoothers), causal and has intuitive knobs. If the motion is
predictable and you know the noise, a Kalman filter will do better.

```python
import filterha as fh

f = fh.OneEuroFilter(min_cutoff=1.0, beta=0.007)
res = f.run(z, dt=1 / 60)
res.extras["cutoff_hz"]  # see the adaptation at work
```

Next: [the Kalman filter](07-kalman-filter.md).
