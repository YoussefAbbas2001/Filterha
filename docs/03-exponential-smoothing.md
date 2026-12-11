# 3. Exponential smoothing

Exponential smoothing keeps a single running estimate and nudges it towards every new sample. It
was developed for inventory forecasting by Brown (1956), extended to trends by Holt (1957) and to
seasonality by Winters (1960), and it is still one of the most used filters in embedded code and
forecasting.

## 3.1 Simple exponential smoothing (EMA)

$$
\hat x_k = \alpha\,z_k + (1-\alpha)\,\hat x_{k-1} = \hat x_{k-1} + \alpha\,(z_k - \hat x_{k-1}), \qquad 0 < \alpha \le 1
$$

The second form reads: *move a fraction α of the way towards the new measurement.* Unrolling the
recursion shows that the EMA is a weighted average of **all** past samples with geometrically
decaying weights:

$$
\hat x_k = \sum_{i=0}^{\infty} \alpha(1-\alpha)^i\, z_{k-i}
$$

![Weights for three values of α. Small α means long memory.](images/f03_weights.png)

### Useful formulas

| Quantity | Formula |
|---|---|
| Average age of the data (lag on slow signals) | $(1-\alpha)/\alpha$ samples |
| SMA with the same average age | $N = 2/\alpha - 1$, i.e. $\alpha = 2/(N+1)$ (`alpha_from_span`) |
| Half-life (weight halves after) | $\ln 0.5 / \ln(1-\alpha)$ samples (`alpha_from_half_life`) |
| From an RC time constant $\tau$ | $\alpha = \Delta t/(\tau + \Delta t)$ (`alpha_from_time_constant`) |
| Noise variance factor | $\alpha/(2-\alpha)$ |
| Lag on a ramp of slope $s$ per sample | $s\,(1-\alpha)/\alpha$, forever |
| Transfer function | $H(z) = \dfrac{\alpha}{1-(1-\alpha)z^{-1}}$ (one pole at $1-\alpha$) |

The EMA needs one multiply-add and one stored value per sample. Filterha runs it through
`scipy.signal.lfilter`, so it is effectively free even on millions of samples. It is mathematically
identical to the **first-order RC low-pass** (chapter 5), which is parameterised in Hz instead.

> [!WARNING]
> On a signal with a **trend** an EMA never catches up: the lag error $s(1-\alpha)/\alpha$ is
> permanent. If your signal ramps, use Holt or a g-h filter.

## 3.2 Holt's linear method (double exponential smoothing)

Track a **level** $\ell$ and a **trend** $b$ (change per sample):

$$
\begin{aligned}
\ell_k &= \alpha\,z_k + (1-\alpha)(\ell_{k-1} + \phi\, b_{k-1})\\
b_k &= \beta\,(\ell_k - \ell_{k-1}) + (1-\beta)\,\phi\, b_{k-1}
\end{aligned}
$$

The level is predicted forward with the trend before it is corrected, so a ramp produces **no
steady-state lag**. The forecast $h$ steps ahead is $\ell_k + (\phi + \dots + \phi^h)\, b_k$.

![On a ramp, the EMA error settles at the theoretical lag; Holt's error stays centred on zero.](images/f03_holt.png)

* $\alpha$ controls how fast the level reacts, $\beta$ how fast the trend adapts.
* $\phi < 1$ (Gardner & McKenzie, 1985) **damps** the trend so long forecasts flatten out instead
  of shooting off; $\phi = 1$ is the classic method.

> [!NOTE]
> Holt's method **is** a g-h filter. Substituting the equations gives $g = \alpha$ and
> $h = \alpha\beta$ (with $\Delta t = 1$). Filterha's test-suite checks that both produce identical
> output. Forecasters and radar engineers found the same filter independently.

## 3.3 Holt-Winters (triple exponential smoothing)

Add a **seasonal** component $s$ with period $m$ samples (additive form):

$$
\begin{aligned}
\ell_k &= \alpha\,(z_k - s_{k-m}) + (1-\alpha)(\ell_{k-1} + b_{k-1})\\
b_k &= \beta\,(\ell_k - \ell_{k-1}) + (1-\beta)\, b_{k-1}\\
s_k &= \gamma\,(z_k - \ell_{k-1} - b_{k-1}) + (1-\gamma)\, s_{k-m}
\end{aligned}
$$

The smoothed signal is $\ell_k + s_k$; the one-step forecast is $\ell_{k-1} + b_{k-1} + s_{k-m}$.
Filterha initialises the level with the mean of the first season, the trend from the difference of
the first two seasons, and the seasonal indices from the first season's deviations.

![Holt-Winters on hourly data with a daily cycle: fit, level and seasonal component.](images/f03_holt_winters.png)

Use it when the period is **known and fixed** (24 h, 7 days, one revolution). If the seasonal
amplitude grows with the level, the *multiplicative* form ($z/s$ instead of $z - s$) fits better.

## 3.4 Fitting the parameters

The classical way to fit exponential smoothing needs **no ground truth**: choose
$\alpha, \beta, \gamma$ to minimise the one-step-ahead forecast error

$$
\text{SSE} = \sum_k \big(z_k - \hat z_{k\mid k-1}\big)^2
$$

This is exactly the `prediction` objective of Filterha's tuner, and the default when your dataset
has no truth column. See [choosing and tuning](09-choosing-and-tuning.md).

```python
import filterha as fh

fh.ExponentialSmoothing(alpha=fh.alpha_from_span(20)).run(z)
fh.HoltLinear(alpha=0.2, beta=0.05).run(z, dt=0.1).extras["velocity"]
fh.HoltWinters(alpha=0.2, beta=0.01, gamma=0.3, period=24).run(z)

best = fh.tune("holt", z, objective="prediction")  # fit without truth
```

Next: [the g-h family](04-gh-filters.md).
