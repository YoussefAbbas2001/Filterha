# 1. Fundamentals of filtering

A sensor never gives you the quantity you care about. It gives you that quantity **plus noise**,
sampled at discrete instants. A *filter* turns this stream of imperfect measurements into a better
estimate of the truth.

$$
z_k = x_k + v_k
$$

| Symbol | Meaning |
|---|---|
| $x_k$ | the true value at sample $k$ (position, temperature, angle, ...) |
| $z_k$ | the measurement the sensor reports |
| $v_k$ | measurement noise |
| $\hat x_k$ | the filter's estimate of $x_k$ |
| $\Delta t$ | the sample period (`dt` everywhere in Filterha); the sample rate is $f_s = 1/\Delta t$ |

![A noisy ramp, its truth and a filtered estimate. Right: the filtered error is far narrower than the raw error.](images/f01_anatomy.png)

## 1.1 What noise looks like

Real sensors misbehave in different ways, and the right filter depends on *which* way.
Every one of these can be simulated in the app (**Playground → Build a signal → Sensor imperfections**).

| Noise | What you see | Typical cause | Filters that cope well |
|---|---|---|---|
| White Gaussian | fine, random jitter around the truth | thermal / electronic noise | almost all; Kalman is optimal |
| Heavy-tailed / outliers | rare, huge spikes | EMI, loose cables, multipath | median filter |
| Coloured (pink, 1/f) | slow wander, correlated samples | drift in electronics, flicker noise | hard: model it as a state |
| Bias and drift | constant or slowly growing offset | calibration, temperature | none alone; needs a second sensor (fusion) |
| Quantisation | staircase values | low-resolution ADC | any smoother |
| Dropouts | missing samples | packet loss, sensor timeouts | Kalman, g-h (predict through the gap) |

> [!NOTE]
> No filter can remove a **bias** from a single sensor: a constant offset looks exactly like the
> signal. Removing it needs extra information, for example a second sensor (see
> [sensor fusion](08-nonlinear-and-fusion.md)).

## 1.2 The one trade-off you cannot escape: noise vs. lag

Every smoother averages measurements together. Averaging over a **longer memory** removes more
noise, but the estimate then reflects *older* data, so it **lags** behind a moving signal and
flattens fast details.

![Left: three EMAs with different memory. Right: total error is the sum of a noise term and a lag term, and has a sweet spot.](images/f01_tradeoff.png)

This is the **bias-variance trade-off**. The mean squared error splits into two parts:

$$
\mathbb{E}\big[(\hat x_k - x_k)^2\big] = \underbrace{\big(\mathbb{E}[\hat x_k] - x_k\big)^2}_{\text{bias}^2\text{: lag, distortion}} + \underbrace{\operatorname{Var}(\hat x_k)}_{\text{variance: noise let through}}
$$

* too little smoothing: low bias, high variance (jittery output);
* too much smoothing: low variance, high bias (laggy, rounded output);
* the best setting depends on **how fast the signal moves relative to how noisy the sensor is**.

Filters with a **motion model** (g-h, Holt, Kalman) beat this trade-off for signals that match the
model: a filter that knows the signal is a ramp can average heavily *without* lagging behind it.

> [!TIP]
> This is why the [Tuner](09-choosing-and-tuning.md) exists: the sweet spot is data-dependent, so
> let the computer find it, and look at the error landscape to see how sharp it is.

## 1.3 Causal vs. non-causal

A **causal** filter computes $\hat x_k$ from $z_0 \dots z_k$ only. That is the only kind you can run
live on a robot. A **non-causal** filter also uses future samples $z_{k+1}, z_{k+2}, \dots$: it can
centre its window on $k$ and therefore has **no lag**, but only works offline on a recording.

![A causal Butterworth filter delays the pulse; the same filter run forwards and backwards (filtfilt) does not.](images/f01_causal.png)

In Filterha, every filter has a `causal` attribute. Options that make a filter non-causal are
labelled *offline* in the app: centred moving average/median, Savitzky-Golay, zero-phase IIR and
the Kalman RTS smoother.

## 1.4 The frequency view

A smooth signal changes slowly, so its energy sits at **low frequencies**. White noise spreads its
energy evenly over **all frequencies** up to the Nyquist frequency $f_s/2$. A low-pass filter keeps
the band where the signal lives and attenuates the rest.

![Power spectrum of a three-tone signal buried in white noise, with a low-pass filter's gain on top.](images/f01_spectrum.png)

Filters that are **linear and time-invariant** (LTI) are fully described by their transfer function

$$
H(z) = \frac{b_0 + b_1 z^{-1} + \dots + b_M z^{-M}}{1 + a_1 z^{-1} + \dots + a_N z^{-N}}
\quad\Longleftrightarrow\quad
\hat x_k = \sum_{i=0}^{M} b_i z_{k-i} - \sum_{j=1}^{N} a_j \hat x_{k-j}
$$

Evaluating $H$ on the unit circle, $H(e^{j2\pi f/f_s})$, gives the **frequency response**:

* **gain** $|H|$: how much each frequency is kept (in dB: $20\log_{10}|H|$);
* **cutoff frequency** $f_c$: where the gain falls to $-3$ dB (half the power);
* **phase** $\angle H$ and **group delay** $\tau_g = -\frac{d\angle H}{d\omega}$: how long each
  frequency is delayed. The group delay at 0 Hz is exactly the lag you see on slow signals.

Filterha computes $(b, a)$ for every LTI filter, *including* the g-h, Holt and Kalman filters in
their steady state, so you can compare all of them on the **Frequency response** page.

> [!IMPORTANT]
> Frequencies above $f_s/2$ cannot be represented: they fold back (alias) onto lower ones.
> Filtering after sampling cannot undo aliasing. If your noise is above $f_s/2$, filter in hardware
> before the ADC, or sample faster.

## 1.5 Two families of implementations

| | FIR / window filters | IIR / recursive filters |
|---|---|---|
| Output depends on | the last $N$ inputs | the last inputs *and* previous outputs |
| Examples | SMA, WMA, Savitzky-Golay | EMA, RC low-pass, Butterworth, g-h, Kalman |
| Memory | $N$ samples | a few state variables |
| Phase | can be exactly linear | non-linear in general |
| Stability | always stable | needs poles inside the unit circle |

## 1.6 Judging a filter

Filterha reports the same metrics everywhere (`filterha.metrics.evaluate`):

| Metric | Needs truth? | Meaning |
|---|---|---|
| RMSE, MAE, max error | yes | accuracy of $\hat x$ against $x$ |
| Noise reduction (dB) | yes | $10\log_{10}\frac{\overline{(z-x)^2}}{\overline{(\hat x-x)^2}}$; +10 dB means 10× less error power |
| Lag | no | delay (samples) that best aligns $\hat x$ with the truth, or with $z$ |
| Roughness ratio | no | RMS of the second difference of $\hat x$ divided by that of $z$. 0.1 = ten times smoother |
| One-step prediction RMSE | no | RMS of $z_k - \hat x_{k\mid k-1}$: how well the filter predicts the next sample |
| Speed | no | microseconds of compute per sample |

With real data you rarely have the truth. The **one-step prediction error** is then the standard
way to compare and tune causal filters, because it only uses the measurements.

## 1.7 In code

```python
import filterha as fh

t, z, truth, scenario = fh.load_scenario("robot")  # reproducible demo data
f = fh.create("ema", alpha=0.2)  # or fh.ExponentialSmoothing(0.2)
res = f.run(z, dt=scenario.dt)

res.estimate  # x̂_k|k
res.prediction  # x̂_k|k-1 (what the filter expected before seeing z_k)
res.extras  # velocity, std, gain, ... depending on the filter
fh.evaluate(res, z, truth)
```

Recursive filters can also run one sample at a time:

```python
f = fh.GHFilter(g=0.3, h=0.05)
f.reset(z0=first_sample)
while robot.running:
    x_hat = f.update(read_sensor(), dt=0.01)
```

Next: [moving averages and friends](02-moving-average.md).
